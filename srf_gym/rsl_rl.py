"""Env 를 RSL-RL 의 VecEnv 로."""
from rsl_rl.env import VecEnv
from tensordict import TensorDict


class VecEnvAdapter(VecEnv):
    def __init__(self, env):
        self.env, self.cfg, self.device = env, env.config, env.device
        self.num_envs, self.num_actions, self.max_episode_length = env.num_worlds, env.actions.size, env.max_steps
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
        return self.obs, reward, (terminated | truncated).long(), extras
