"""cart_camera — 뎁스 카메라로 보고 배우는 가장 작은 과제: 상자가 어디 있는지 카메라로만 알 수 있다. 모두 task.py 하나에 있다."""
from srf_gym.registry import register

register(
    id="CartCamera",
    entry_point=f"{__name__}.task:CartCameraEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.task:CartCameraEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.task:CartCameraAgentCfg",
        "evaluation_entry_point": f"{__name__}.task:CartCameraEvaluation",
    },
)
