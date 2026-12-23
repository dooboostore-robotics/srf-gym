"""RSL-RL PPO 로 배운다. 체크포인트마다 on_checkpoint(정책, iteration, record(이름, 값)) 를 부르고, 체크포인트에서 이어 배운다."""
import copy
import json
from pathlib import Path

import torch
from rsl_rl.runners import OnPolicyRunner

from .report import RunLog
from .rsl_rl import VecEnvAdapter


class Trainer:
    """run 폴더: checkpoints/model_<iteration>.pt · log.jsonl. ppo 는 RSL-RL 설정 그대로 (전부 명시)."""

    def __init__(self, env, ppo, run, on_checkpoint=None):
        self.env, self.run, self.on_checkpoint = env, Path(run), on_checkpoint
        self.steps_per_iteration = ppo["num_steps_per_env"] * env.num_worlds
        # RSL-RL 은 받은 설정에서 class_name 을 꺼내 지운다: 복사본을 준다
        self.runner = OnPolicyRunner(VecEnvAdapter(env), copy.deepcopy(ppo), str(self.run / "checkpoints"), str(env.device))
        self.runner.logger.git_status_repos = []  # 체크포인트 옆에 git diff 를 적지 않는다

    @property
    def policy(self):
        return self.runner.alg.get_policy()

    def load(self, checkpoint):
        """배운 것 · optimizer · iteration 을 이어받는다. 환경의 난수는 이어지지 않는다. 그때까지의 기록도 옮겨 곡선이 이어진다."""
        checkpoint = Path(checkpoint)
        self.runner.load(str(checkpoint), map_location=str(self.env.device))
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
        with torch.inference_mode():
            self.on_checkpoint(self.policy, iteration, lambda tag, value: self.runner.logger.writer.add_scalar(tag, value, iteration))
        self.runner.alg.train_mode()
