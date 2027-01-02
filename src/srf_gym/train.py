"""RSL-RL PPO 로 배운다.
  python -m srf_gym.train <과제> [--num_envs N] [--max_iterations N] [--label 이름] [--checkpoint model_N.pt] [--picture_interval 초] [--picture_envs N] [--video_interval N] [--video_envs N] [env.이름=값 … agent.이름=값 …]
<과제>/runs/<시각>[_이름]/ 에 checkpoints/model_N.pt · params/{env,agent}.yaml · log.jsonl · report.html · policy/ 가 나온다.
체크포인트마다 채점하고 정책 폴더와 보고서를 고친다. --checkpoint: 그 모델에서 이어 배운다 (새 run 폴더에서).
--picture_interval 10: 10 초마다 배우던 세상 --picture_envs 개 (4) 를 pictures/ 에 그린다 (보고서가 거기서 보여 준다). 안 적으면 안 그린다.
--video_interval 100: iteration 100 번마다 아무 세상 --video_envs 개 (1) 를 골라 한 판을 videos/ 에 찍는다. 안 적으면 안 찍는다.
배우는 동안 보기: python -m srf_gym.board <과제>/runs"""
import argparse
import contextlib
import dataclasses
import json
import os
from datetime import datetime
from pathlib import Path

import torch
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from . import lang
from .configclass import to_yaml
from .evaluate import summary
from .export import export
from .pictures import Pictures, Videos
from .registry import Task
from .report import Report
from .rsl_rl import RunLog, VecEnvAdapter


class Trainer:
    """run 폴더: checkpoints/model_<iteration>.pt · log.jsonl. agent 는 BaseAgentCfg (RSL-RL 설정과 같은 모양)."""

    def __init__(self, env, agent, run, on_checkpoint=None, recorders=()):
        self.env, self.run, self.on_checkpoint = env, Path(run), on_checkpoint
        self.steps_per_iteration = agent.num_steps_per_env * env.num_envs
        runner = DistillationRunner if hasattr(agent, "student") else OnPolicyRunner  # 따라 배우기 (agents/distillation_agent.py)
        on_step = lambda: [recorder(self.runner.current_learning_iteration) for recorder in recorders]
        self.runner = runner(VecEnvAdapter(env, on_step), dataclasses.asdict(agent), str(self.run / "checkpoints"), getattr(agent, "device", None) or str(env.device))
        self.runner.logger.git_status_repos = []  # 체크포인트 옆에 git diff 를 적지 않는다

    @property
    def policy(self):
        return self.runner.alg.get_policy()

    def load(self, checkpoint):
        """배운 것 · optimizer · iteration 을 이어받는다. 환경의 난수는 이어지지 않는다. 그때까지의 기록도 옮겨 곡선이 이어진다."""
        checkpoint = Path(checkpoint)
        self.runner.load(str(checkpoint), map_location=self.runner.device)
        log, last = checkpoint.parent.parent / "log.jsonl", self.runner.current_learning_iteration
        if log.exists() and not (self.run / "log.jsonl").exists():
            rows = [line for line in log.read_text(encoding="utf-8").splitlines() if json.loads(line)["iteration"] <= last]
            self.run.mkdir(parents=True, exist_ok=True)
            (self.run / "log.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
        self.runner.current_learning_iteration += 1  # 저장된 것은 마지막으로 끝낸 번호다

    def learn(self, iterations):
        (self.run / "checkpoints").mkdir(parents=True, exist_ok=True)
        self.runner.cfg["logger"] = {"class_name": RunLog, "path": self.run / "log.jsonl", "on_checkpoint": self._checkpoint}
        self.runner.learn(iterations, init_at_random_ep_len=True)
        if hasattr(self.env.world, "overflowed") and (bad := self.env.world.overflowed()):
            raise RuntimeError(f"접촉 · 구속 자리가 모자랐던 세상 {bad} 개: contacts · constraints 를 키운다")

    @contextlib.contextmanager
    def scoring(self):
        """채점 · 내보내기를 하는 동안의 정책. 그 뒤에는 배우던 대로 돌려놓는다."""
        self.runner.alg.eval_mode()
        memory = self.policy.get_hidden_state()  # 기억이 있는 망: 채점은 빈 기억에서 하고, 배우던 판의 것은 돌려놓는다
        self.policy.reset()
        self.policy.to(self.env.device)  # 채점 · 내보내기는 환경이 있는 곳에서
        with torch.inference_mode():
            yield self.policy
        self.policy.to(self.runner.device)
        self.policy.reset(hidden_state=memory)
        self.runner.alg.train_mode()

    def _checkpoint(self, path, iteration):
        if self.on_checkpoint is not None:
            with self.scoring() as policy:
                self.on_checkpoint(policy, iteration, lambda tag, value: self.runner.logger.writer.add_scalar(tag, value, iteration))


def load_policy(env, agent, checkpoint):
    """체크포인트의 정책 (관측 → 행동). 학습은 하지 않는다."""
    trainer = Trainer(env, agent, Path(checkpoint).parent.parent)
    trainer.runner.load(str(checkpoint), map_location=trainer.runner.device)
    return trainer.runner.get_inference_policy(str(env.device))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task")
    parser.add_argument("--num_envs", type=int)
    parser.add_argument("--max_iterations", type=int)
    parser.add_argument("--label")
    parser.add_argument("--checkpoint")
    parser.add_argument("--picture_interval", type=float, default=0.0, help="초")
    parser.add_argument("--picture_envs", type=int, default=4)
    parser.add_argument("--video_interval", type=int, default=0, help="iteration")
    parser.add_argument("--video_envs", type=int, default=1)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_intermixed_args()
    if min(args.picture_envs, args.video_envs) < 1 or min(args.picture_interval, args.video_interval) < 0:
        parser.error("--picture_envs · --video_envs 는 1 부터, --picture_interval · --video_interval 은 0 부터")
    task = Task(args.task)
    short = [f"{path}={value}" for path, value in (("env.scene.num_envs", args.num_envs), ("agent.max_iterations", args.max_iterations)) if value is not None]
    cfg, agent = task.cfgs(short + args.overrides)
    torch.set_num_threads(4)
    torch.manual_seed(cfg.seed)
    run = task.folder / "runs" / (datetime.now().strftime("%Y%m%d-%H%M%S") + (f"_{args.label}" if args.label else ""))
    (run / "params").mkdir(parents=True)
    settings = {name: to_yaml(value) for name, value in (("env", cfg), ("agent", agent))}  # 물려받은 값까지 전부
    for name, text in settings.items():
        (run / "params" / f"{name}.yaml").write_text(text, encoding="utf-8")

    env, eval_env = task.env(cfg), task.env(cfg.play())
    evaluation = task.evaluation(eval_env)
    with torch.inference_mode():
        baselines = {name: evaluation.rollout(act(eval_env)) for name, act in evaluation.baselines.items()}
    report, texts = Report(run), lang.tables(lang.OURS, task.folder / "lang")
    report.explain(evaluation.main, evaluation.headline, {f"evaluate/{name}": m for name, m in evaluation.fields.items()} | evaluation.notes, lang.tables(task.folder / "lang"))
    for name, result in baselines.items():
        report.score(result, evaluation.groups(), baseline=name)

    def on_checkpoint(policy, iteration, record):
        result = evaluation.rollout(policy)
        for name, value in evaluation.curves(result).items():
            record(name, value)
        difference = export(policy, eval_env, task, cfg.seed, (iteration + 1) * trainer.steps_per_iteration, run / "policy")
        report.score(result, evaluation.groups(), iteration=iteration)
        report.write(evaluation.figures(result))
        print(f"[{iteration + 1}] " + " · ".join(f"{lang.say(texts, f'evaluate/{name}')} {value:.2f}" for name, value in summary(result).items()) + f" · torch · onnx 차이 {difference:.0e} · load {os.getloadavg()[0]:.0f}", flush=True)
    pictures = [Pictures(env, run / "pictures", args.picture_interval, args.picture_envs)] if args.picture_interval else []
    videos = [Videos(env, run / "videos", args.video_interval, args.video_envs)] if args.video_interval else []
    trainer = Trainer(env, agent, run, on_checkpoint, pictures + videos)
    if args.checkpoint:
        trainer.load(args.checkpoint)
        report.carry(Path(args.checkpoint).parents[1])
        with trainer.scoring() as policy:  # 이어 배우기 전의 실력: 세상이 바뀌었으면 여기서부터 견준다
            report.score(evaluation.rollout(policy), evaluation.groups(), iteration=trainer.runner.current_learning_iteration - 1)
    trainer.learn(agent.max_iterations - trainer.runner.current_learning_iteration)
    for video in videos:
        video.close()
    if videos:
        report.write()  # 마지막 영상까지
    print(run.relative_to(task.folder.parent))


if __name__ == "__main__":
    main()
