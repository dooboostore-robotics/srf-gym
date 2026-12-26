"""cart_pole — 가장 작은 과제: 수레를 밀어 막대를 세운다. 모두 task.py 하나에 있다."""
from srf_gym.registry import register

register(
    id="CartPole",
    entry_point=f"{__name__}.task:CartPoleEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.task:CartPoleEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.task:CartPoleAgentCfg",
        "evaluation_entry_point": f"{__name__}.task:CartPoleEvaluation",
    },
)
