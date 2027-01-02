"""BaseEnvCfg — 환경 설정의 바탕: 세상 · 주기 · 판 길이. 과제의 env_cfg.py 가 상속해 채운다 (빠뜨리면 이름을 모아 멈춘다)."""
import copy

from ..configclass import MISSING, check, configclass


@configclass
class SceneCfg:
    num_envs: int = MISSING
    path = "world/out"          # MJCF (world.xml · qpos0.txt) 가 있는 자리. 과제 폴더 기준
    contacts: int = MISSING     # 세상 하나가 쓸 접촉 · 구속 자리 (GPU)
    constraints: int = MISSING


@configclass
class BaseEnvCfg:
    policy_task: str = MISSING  # policy.yaml 의 task
    seed = 1
    device = "cuda:0"
    sim_dt = 0.002              # 물리 걸음 (s). MJCF 의 것과 다르면 멈춘다
    decimation: int = MISSING   # 행동 하나에 물리 걸음 몇 번
    ticks: int = MISSING        # 행동 하나에 제어 (apply_action) 몇 번
    episode_length_s: float = MISSING
    scene = SceneCfg()
    eval_num_envs: int = MISSING  # 채점할 때의 세상 수
    sample_every: int = MISSING   # samples.json 의 견본을 몇 걸음마다 뽑나
    robot: object = MISSING

    def __post_init__(self):
        if type(self) is not BaseEnvCfg:
            check(self)

    def play(self):
        """채점용 설정 (Isaac Lab 의 _PLAY). 과제가 고정할 것을 더한다."""
        cfg = copy.deepcopy(self)
        cfg.scene.num_envs = cfg.eval_num_envs
        return cfg
