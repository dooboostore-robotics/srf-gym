"""명령을 매끄럽게 하는 도구. 단위는 부르는 쪽이 정한다 (m · rad, 초)."""
import torch


def approach(value, target, max_change):
    """value 를 target 쪽으로 한 틱에 max_change 까지만 옮긴다 (nav2 velocity_smoother 의 한 틱)."""
    return value + torch.clamp(target - value, -max_change, max_change)


class VelocityProfile:
    """최대 속도 · 가속으로 목표까지 가서 딱 서는 목표값 (위치 모터 안의 사다리꼴 프로파일)."""

    def __init__(self, position, velocity, acceleration):
        self.position, self.rate = position.clone(), torch.zeros_like(position)
        self.velocity, self.acceleration = velocity, acceleration

    def reset(self, position, mask):
        self.position[mask] = position[mask]
        self.rate[mask] = 0.0

    def step(self, target, dt):
        error = target - self.position
        want = (torch.sign(error) * torch.sqrt(2.0 * self.acceleration * error.abs())).clamp(-self.velocity, self.velocity)  # 이 속도면 줄여서 딱 선다
        self.rate = approach(self.rate, want, self.acceleration * dt)
        arrived = (self.rate * error >= 0.0) & (error.abs() <= self.rate.abs() * dt)
        self.position = torch.where(arrived, target, self.position + self.rate * dt)
        self.rate = torch.where(arrived, 0.0, self.rate)
        return self.position
