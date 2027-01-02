"""수레를 밀어 막대를 세운다. 새 과제는 이 폴더를 베껴 시작한다. 커지면 env · env_cfg · agent · evaluate 로 파일을 나눈다.

과제가 정하는 것: 설정 · 보는 것 · 하는 것 · 보상 · 끝 · 새 판의 시작 (set_terms), 행동을 물리에 쓰는 법 (apply_action), 채점.
"""
from pathlib import Path

import torch
from srf_gym.agents.base_agent import ActorCfg, BaseAgentCfg, CriticCfg, PPOCfg
from srf_gym.common_terms import action_change, alive, joint_position, joint_velocity, time_out
from srf_gym.configclass import configclass
from srf_gym.envs.base_env import BaseEnv
from srf_gym.envs.base_env_cfg import BaseEnvCfg, SceneCfg
from srf_gym.evaluate import BaseEvaluation, random, zero
from srf_gym.report import Measure
from srf_gym.terms import ActionTerm, EventTerm, RewardTerm, TerminationTerm


@configclass
class CartPoleEnvCfg(BaseEnvCfg):
    policy_task = "cart_pole"
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    sim_dt = 0.005
    decimation = 4              # 행동 50 Hz
    ticks = 1
    episode_length_s = 5.0
    scene = SceneCfg(num_envs=64, path="world", contacts=4, constraints=8)
    eval_num_envs = 32
    sample_every = 20
    robot = None
    push = 10.0                 # N
    fallen = 0.4                # rad: 이보다 기울면 끝
    edge = 1.5                  # m: 이보다 멀리 가면 끝


@configclass
class CartPoleAgentCfg(BaseAgentCfg):
    num_steps_per_env = 32
    max_iterations = 60
    save_interval = 20
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    actor = ActorCfg(hidden_dims=[32, 32], obs_normalization=True, distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"})
    critic = CriticCfg(hidden_dims=[32, 32], obs_normalization=True)
    algorithm = PPOCfg(learning_rate=1e-3, entropy_coef=0.0)


class CartPoleEnv(BaseEnv):
    folder = Path(__file__).resolve().parent

    def __init__(self, cfg):
        super().__init__(cfg)
        self.set_terms(
            actions=[ActionTerm("push", "N", -cfg.push, cfg.push)],
            observations={"policy": [joint_position([0], "m", "cart"), joint_position([1], "rad", "pole"), joint_velocity([0], "m/s", "cart_speed"), joint_velocity([1], "rad/s", "pole_speed")]},
            rewards=[
                RewardTerm("alive", 1.0, alive),
                RewardTerm("lean", -1.0, lambda e: e.world.qpos[:, 1].square() * e.dt),
                RewardTerm("away", -0.2, lambda e: e.world.qpos[:, 0].square() * e.dt),
                RewardTerm("action_change", -0.002, action_change),
            ],
            terminations=[
                TerminationTerm("fallen", lambda e: e.world.qpos[:, 1].abs() > cfg.fallen),
                TerminationTerm("edge", lambda e: e.world.qpos[:, 0].abs() > cfg.edge),
                time_out(),
            ],
            events=[EventTerm("start", CartPoleEnv.start)],
        )

    def start(self, mask):
        self.world.set_state(mask, self.qpos0 + self.uniform(-0.15, 0.15, 2), torch.zeros_like(self.world.qvel))

    def apply_action(self, tick):
        self.world.ctrl[:] = self.action

    def raw(self, world):
        return {"joint_positions": self.world.qpos[world].tolist(), "joint_velocities": self.world.qvel[world].tolist()}


class CartPoleEvaluation(BaseEvaluation):
    fields = {"time_out": Measure(1, "%"), "fallen": Measure(-1, "%"), "edge": Measure(-1, "%")}
    headline = ("time_out",)
    main = ["Train/mean_reward", "evaluate/time_out"]
    baselines = {"zero": zero, "random": random}
