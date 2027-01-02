"""BaseAgentCfg — 학습자 설정의 바탕. **과제와 상관없는 PPO 값만.** 이름과 모양은 RSL-RL 5.4.1 의 설정 그대로다.

과제마다 맞출 값은 MISSING: 과제의 agent.py 가 안 정하면 만들 때 이름을 모아 멈춘다.
"""
from ..configclass import MISSING, check, configclass


@configclass
class ActorCfg:
    class_name = "MLPModel"
    hidden_dims: list = MISSING
    activation = "elu"
    obs_normalization: bool = MISSING
    distribution_cfg: dict = MISSING


@configclass
class CnnActorCfg(ActorCfg):
    """영상 묶음도 보는 정책 (obs_groups 의 actor 에 그 묶음 이름을 더한다)."""
    class_name = "CNNModel"
    cnn_cfg: dict = MISSING     # 예: {"output_channels": [16, 32], "kernel_size": [5, 3], "stride": [2, 2], "activation": "elu"}


@configclass
class RecurrentCnnActorCfg(CnnActorCfg):
    """기억도 있는 것. class_name: 과제의 "모듈:클래스" """
    class_name: str = MISSING
    memory: int = MISSING       # GRU 의 수


@configclass
class CriticCfg:
    class_name = "MLPModel"
    hidden_dims: list = MISSING
    activation = "elu"
    obs_normalization: bool = MISSING


@configclass
class PPOCfg:
    class_name = "PPO"
    rnd_cfg: dict = None
    symmetry_cfg: dict = None
    value_loss_coef = 1.0
    use_clipped_value_loss = True
    clip_param = 0.2            # 한 번에 정책을 너무 크게 안 바꾸게
    entropy_coef: float = MISSING
    num_learning_epochs = 5
    num_mini_batches = 4
    learning_rate: float = MISSING
    schedule = "adaptive"       # desired_kl 을 보고 학습률을 스스로 맞춘다
    gamma = 0.99
    lam = 0.95
    desired_kl = 0.01
    max_grad_norm = 1.0


@configclass
class BaseAgentCfg:
    num_steps_per_env: int = MISSING  # 한 iteration 에 세상마다 모으는 걸음
    max_iterations: int = MISSING     # 이어 배울 때도 이 번호까지 (더하는 수가 아니다)
    save_interval: int = MISSING      # 체크포인트 · 채점 · 보고서
    check_for_nan = True
    device: str = None          # 망이 배우는 곳. None: 환경과 같은 곳. 애플 GPU: mps (물리는 CPU, 배우는 것만 GPU)
    obs_groups = {"actor": ["policy"], "critic": ["policy", "critic"]}  # critic 은 정책이 보는 것 + 시뮬의 답
    actor = ActorCfg()
    critic = CriticCfg()
    algorithm = PPOCfg()

    def __post_init__(self):
        if type(self) is not BaseAgentCfg:
            check(self)
