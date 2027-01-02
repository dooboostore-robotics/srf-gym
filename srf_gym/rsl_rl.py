"""RSL-RL 과 잇는 곳: Env 를 VecEnv 로, 기록을 log.jsonl 로."""
from rsl_rl.env import VecEnv
from rsl_rl.utils.log_writer import LogWriter
from tensordict import TensorDict

from .report import log_line


class VecEnvAdapter(VecEnv):
    def __init__(self, env, on_step=lambda: None):
        self.on_step = on_step
        self.env, self.cfg, self.device = env, env.cfg, env.device
        self.num_envs, self.num_actions, self.max_episode_length = env.num_envs, env.actions.size, env.max_steps
        self.obs = self._pack(env.reset())

    @property
    def episode_length_buf(self):
        return self.env.steps

    @episode_length_buf.setter
    def episode_length_buf(self, value):
        self.env.steps[:] = value

    def _pack(self, observations):
        return TensorDict(observations, batch_size=[self.num_envs], device=self.device)

    def get_observations(self):
        return self.obs

    def step(self, actions):
        observations, reward, terminated, truncated, log = self.env.step(actions)
        self.obs = self._pack(observations)
        extras = {"time_outs": truncated}
        if log:  # RSL-RL 은 첫 걸음의 이름들로 표를 만든다: 끝난 세상이 없으면 아예 안 준다
            extras["log"] = {f"/{name}": value for name, value in log.items()}
        self.on_step()
        return self.obs, reward, (terminated | truncated).long(), extras


class RunLog(LogWriter):
    """RSL-RL 의 기록을 log.jsonl 한 줄씩으로. 체크포인트가 생길 때마다 on_checkpoint(경로, iteration)."""

    def __init__(self, log_dir, path, on_checkpoint):
        self.file, self.on_checkpoint = open(path, "a", buffering=1, encoding="utf-8"), on_checkpoint  # 한 줄마다 적는다: 보고서가 학습 도중에 읽는다

    def add_scalar(self, tag, scalar_value, global_step):
        self.file.write(log_line(global_step, tag.lstrip("/"), scalar_value))

    def save_model(self, model_path, it):
        self.on_checkpoint(model_path, it)

    def stop(self):
        self.file.close()
