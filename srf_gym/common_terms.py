"""자주 쓰는 항목. set_terms 의 목록에 그대로 넣는다. 과제에만 있는 것은 terms.py 의 클래스로 직접 적는다."""
import torch

from .terms import ObservationTerm, TerminationTerm


def joint_position(places, unit="rad", name="joint_position"):
    """places: Articulation.joint_q(...)"""
    return ObservationTerm(name, len(places), unit, lambda env: env.world.qpos[:, places])


def joint_velocity(places, unit="rad/s", name="joint_velocity"):
    """places: Articulation.joint_v(...)"""
    return ObservationTerm(name, len(places), unit, lambda env: env.world.qvel[:, places])


def previous_action(size):
    """바로 앞 행동 (진짜 단위). 처음은 0."""
    return ObservationTerm("previous_action", size, "", lambda env: env.action)


def depth_image(camera, name="depth"):
    """DepthCamera 가 본 것. 따로 한 묶음으로 둔다: observations={"policy": [...], "camera": [depth_image(camera)]}"""
    return ObservationTerm(name, camera.size, "m", lambda env: camera.read())


def time_out():
    return TerminationTerm("time_out", lambda env: env.steps >= env.max_steps, truncated=True)


# 보상으로 쓸 함수: RewardTerm("alive", 1.0, alive)

def alive(env):
    """버틴 시간 (s)."""
    return torch.full((env.num_envs,), env.dt, device=env.device)


def action_change(env):
    """행동이 얼마나 갑자기 바뀌었나: (범위의 반을 1 로 본 변화)² 의 합. 벌점으로 쓴다."""
    half = (env.actions.high - env.actions.low) / 2
    return ((env.action - env.previous) / half).square().sum(1)
