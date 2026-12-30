"""DistillationAgentCfg — 따라 배우는 학습자의 바탕: student 가 몰고, 그 자리에서 teacher (RL 로 배운 것) 가 할 행동을 배운다 (DAgger). 이름과 모양은 RSL-RL 5.4.1 의 설정 그대로다.

teacher 는 train 의 --checkpoint 로 준다.
"""
from ..configclass import MISSING, check, configclass
from .base_agent import ActorCfg


@configclass
class DistillationCfg:
    class_name = "Distillation"
    num_learning_epochs = 2
    gradient_length = 1         # 걸음 몇 개를 모아 한 번 고치나
    learning_rate: float = MISSING
    max_grad_norm = 1.0
    loss_type = "mse"


@configclass
class DistillationAgentCfg:
    num_steps_per_env: int = MISSING
    max_iterations: int = MISSING
    save_interval: int = MISSING
    check_for_nan = True
    obs_groups: dict = MISSING  # {"student": [...], "teacher": [...]}
    student = ActorCfg()
    teacher = ActorCfg()
    algorithm = DistillationCfg()

    def __post_init__(self):
        if type(self) is not DistillationAgentCfg:
            check(self)
