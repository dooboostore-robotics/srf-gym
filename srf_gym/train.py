"""RSL-RL PPO 로 배운다.
  python -m srf_gym.train <과제> [--num_envs N] [--max_iterations N] [--label 이름] [--checkpoint model_N.pt] [--picture_interval 초] [env.이름=값 … agent.이름=값 …]
<과제>/runs/<시각>[_이름]/ 에 checkpoints/model_N.pt · params/{env,agent}.yaml · log.jsonl · report.html · policy/ 가 나온다.
체크포인트마다 채점하고 정책 폴더와 보고서를 고친다. --checkpoint: 그 모델에서 이어 배운다 (새 run 폴더에서).
--picture_interval 10: 10 초마다 배우던 세상 넷을 pictures/ 에 그리고 보고서에도 넣는다. 안 적으면 안 그린다."""
import argparse
import dataclasses
import json
import os
import time
from datetime import datetime
from pathlib import Path

import torch
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from .configclass import to_yaml
from .evaluate import summary
from .export import export
from .pictures import Pictures
from .registry import Task
from .report import Report
from .rsl_rl import RunLog, VecEnvAdapter


class Trainer:
    """run 폴더: checkpoints/model_<iteration>.pt · log.jsonl. agent 는 BaseAgentCfg (RSL-RL 설정과 같은 모양)."""

    def __init__(self, env, agent, run, on_checkpoint=None, pictures=None):
        self.env, self.run, self.on_checkpoint = env, Path(run), on_checkpoint
        self.steps_per_iteration = agent.num_steps_per_env * env.num_envs
        runner = DistillationRunner if hasattr(agent, "student") else OnPolicyRunner  # 따라 배우기 (agents/distillation_agent.py)
        on_step = (lambda: pictures(self.runner.current_learning_iteration)) if pictures else (lambda: None)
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

    def _checkpoint(self, path, iteration):
        if self.on_checkpoint is None:
            return
        self.runner.alg.eval_mode()
        memory = self.policy.get_hidden_state()  # 기억이 있는 망: 채점은 빈 기억에서 하고, 배우던 판의 것은 돌려놓는다
        self.policy.reset()
        self.policy.to(self.env.device)  # 채점 · 내보내기는 환경이 있는 곳에서
        with torch.inference_mode():
            self.on_checkpoint(self.policy, iteration, lambda tag, value: self.runner.logger.writer.add_scalar(tag, value, iteration))
        self.policy.to(self.runner.device)
        self.policy.reset(hidden_state=memory)
        self.runner.alg.train_mode()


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
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_intermixed_args()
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
        baselines = {title: evaluation.rollout(act(eval_env)) for title, act in evaluation.baselines.values()}
    report, began = Report(run), time.time()

    def on_checkpoint(policy, iteration, record):
        result = evaluation.rollout(policy)
        score = summary(result)
        for name, value in evaluation.curves(result).items():
            record(name, value)
        steps = (iteration + 1) * trainer.steps_per_iteration
        difference = export(policy, eval_env, task, cfg.seed, steps, run / "policy")
        report.write(
            f"{task.name}: iteration {iteration + 1}",
            [*[(f"{score[name]:.0%}", evaluation.fields[name]) for name in evaluation.headline], (f"{steps / 1e6:.2f} M", "환경 걸음"), (f"{(time.time() - began) / 60:.1f} 분", "이번 실행"), (f"{difference:.0e}", "torch · onnx 차이")],
            evaluation.main,
            evaluation.tables({"배운 정책": result, **baselines}),
            evaluation.figures(result),
            "\n".join(f"# {name}\n{text}" for name, text in settings.items()),
        )
        print(f"[{iteration + 1}] " + " · ".join(f"{evaluation.fields[name]} {value:.2f}" for name, value in score.items()) + f" · load {os.getloadavg()[0]:.0f}", flush=True)
    trainer = Trainer(env, agent, run, on_checkpoint, Pictures(env, run / "pictures", args.picture_interval) if args.picture_interval > 0 else None)
    if args.checkpoint:
        trainer.load(args.checkpoint)
    trainer.learn(agent.max_iterations - trainer.runner.current_learning_iteration)
    print(run.relative_to(task.folder.parent))


if __name__ == "__main__":
    main()
