"""상자 앞에 가서 선다. 상자가 어디 있는지는 뎁스 카메라로만 알 수 있다. 영상 없는 과제 (cart_pole) 와 다른 것은 셋:

  관측  영상은 제 묶음에: "camera": [depth_image(DepthCamera(...))]
  망    actor 는 CnnActorCfg, obs_groups 의 actor 에 "camera" 를 더한다
  critic 은 영상 대신 상자의 참 자리를 본다: 배울 때만 쓰므로 답을 알려 줘도 되고, 훨씬 빨리 배운다
"""
from pathlib import Path

import torch
from srf_gym.agents.base_agent import BaseAgentCfg, CnnActorCfg, CriticCfg, PPOCfg
from srf_gym.common_terms import action_change, depth_image, joint_velocity, time_out
from srf_gym.configclass import configclass
from srf_gym.envs.base_env import BaseEnv
from srf_gym.envs.base_env_cfg import BaseEnvCfg, SceneCfg
from srf_gym.evaluate import BaseEvaluation, random, zero
from srf_gym.report import Measure
from srf_gym.sensors import DepthCamera
from srf_gym.terms import ActionTerm, EventTerm, ObservationTerm, RewardTerm


@configclass
class CartCameraEnvCfg(BaseEnvCfg):
    policy_task = "cart_camera"
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    sim_dt = 0.01
    decimation = 10             # 행동 10 Hz
    ticks = 1
    episode_length_s = 3.0
    scene = SceneCfg(num_envs=64, path="world", contacts=4, constraints=8)
    eval_num_envs = 32
    sample_every = 7
    robot = None
    speed = 0.8                 # m/s
    near = 0.1                  # m: 이 안이면 상자 앞에 선 것
    width = 32
    height = 16
    max_range = 3.0


@configclass
class CartCameraAgentCfg(BaseAgentCfg):
    num_steps_per_env = 24
    max_iterations = 60
    save_interval = 20
    obs_groups = {"actor": ["policy", "camera"], "critic": ["policy", "critic"]}
    actor = CnnActorCfg(hidden_dims=[64], obs_normalization=True, distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.7, "std_type": "scalar"},
                        cnn_cfg={"output_channels": [8, 16], "kernel_size": [5, 3], "stride": [2, 2], "activation": "elu"})
    critic = CriticCfg(hidden_dims=[64, 64], obs_normalization=True)
    algorithm = PPOCfg(learning_rate=1e-3, entropy_coef=0.0)


class CartCameraEnv(BaseEnv):
    folder = Path(__file__).resolve().parent

    def __init__(self, cfg):
        super().__init__(cfg)
        eye = DepthCamera(self.world, "eye", cfg.width, cfg.height, groups=(0,), max_range=cfg.max_range)  # 수레 자신은 group 1: 안 보인다
        self.set_terms(
            actions=[ActionTerm("speed", "m/s", -cfg.speed, cfg.speed)],
            observations={
                "policy": [joint_velocity([0], "m/s", "cart_speed")],
                "camera": [depth_image(eye)],
                "critic": [ObservationTerm("to_box", 1, "m", lambda e: e.gap[:, None])],
            },
            rewards=[RewardTerm("far", -1.0, lambda e: e.gap.abs() * e.dt), RewardTerm("action_change", -0.01, action_change)],
            terminations=[time_out()],
            events=[EventTerm("start", CartCameraEnv.start)],
        )

    def start(self, mask):
        self.world.set_state(mask, self.qpos0 + self.uniform(-0.5, 0.5, 2), torch.zeros_like(self.world.qvel))

    def apply_action(self, tick):
        self.world.ctrl[:] = self.action

    def update(self):
        self.gap = self.world.qpos[:, 1] - self.world.qpos[:, 0]

    def raw(self, world):
        return {"cart_speed": self.world.qvel[world, 0].item()}


class CartCameraEvaluation(BaseEvaluation):
    fields = {"there": Measure(1, "%"), "gap": Measure(-1, "m")}
    headline = ("there",)
    main = ["Train/mean_reward", "evaluate/there", "evaluate/gap"]
    baselines = {"zero": zero, "random": random}

    def measure(self, alive, going):
        if going.any():  # 판은 모두 같이 끝난다. 끝난 걸음에는 벌써 새 판이다
            self.gap = self.env.gap.abs()

    def finish(self):
        return {"there": self.gap < self.env.cfg.near, "gap": self.gap}
