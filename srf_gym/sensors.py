"""세상에서 읽는 것."""
import torch


class RayCaster:
    """body 에 달린 줄들 (라이다)."""

    def __init__(self, world, body, directions, groups):
        """directions: body 축 기준 (줄, 3). groups: 보이는 geom group 들."""
        self.world, self.body, self.directions, self.groups = world, body, directions, groups

    def read(self):
        """참 거리 (세상, 줄). 안 맞으면 inf."""
        return self.world.rays(self.body, self.directions, self.groups)


class ContactSensor:
    """first 와 second (geom 마다 참 · 거짓) 가 닿았나. touched 는 되돌릴 때까지 남는다: 걸음 사이에 잠깐 닿은 것도 놓치지 않는다."""

    def __init__(self, world, first, second):
        self.world, self.first, self.second = world, first, second
        self.touched = torch.zeros(world.num_envs, dtype=torch.bool, device=world.device)

    def read(self):
        now = self.world.touching(self.first, self.second)
        self.touched |= now
        return now

    def reset(self, mask):
        self.touched[mask] = False
