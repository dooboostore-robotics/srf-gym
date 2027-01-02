"""세상에서 읽는 것."""
import math

import mujoco
import numpy as np
import torch


class RayCaster:
    """body 에 달린 줄들 (라이다)."""

    def __init__(self, world, body, directions, groups, origin=(0.0, 0.0, 0.0)):
        """directions: body 축 기준 (줄, 3). groups: 보이는 geom group 들. origin: body 안에서 쏘는 자리 (세상마다 다르면 (세상, 3))."""
        self.world, self.body, self.directions, self.groups, self.origin = world, body, directions, groups, origin

    def read(self):
        """참 거리 (세상, 줄). 안 맞으면 inf."""
        return self.world.rays(self.body, self.directions, self.groups, self.origin)


class DepthCamera(RayCaster):
    """MJCF 의 <camera name= fovy=> 자리에서 본 뎁스 영상: 화소마다 줄 하나.
    shortcut: 색은 없다. 색을 보고 배워야 하면 mujoco_warp 의 렌더러를 World 에 붙인다. 화소가 많을수록 느리다 (64 × 48 = 줄 3,072 개)."""

    def __init__(self, world, name, width, height, groups, max_range):
        camera = world.model.camera(name)
        frame = np.zeros(9)
        mujoco.mju_quat2Mat(frame, camera.quat)
        slope = math.tan(math.radians(float(camera.fovy[0])) / 2) / (height / 2)  # 화소 하나의 기울기
        y, x = torch.meshgrid((height - 1) / 2 - torch.arange(height), torch.arange(width) - (width - 1) / 2, indexing="ij")
        out = torch.stack([x * slope, y * slope, -torch.ones_like(x)], -1).reshape(-1, 3)  # 카메라는 −z 를 본다. 첫 줄이 위
        length = out.norm(dim=1, keepdim=True)
        turned = (out / length) @ torch.from_numpy(frame).float().reshape(3, 3).T
        super().__init__(world, int(camera.bodyid[0]), turned, groups, tuple(camera.pos.tolist()))
        self.size, self.max_range, self.straight = (1, height, width), max_range, (1 / length[:, 0]).to(world.device)

    def read(self):
        """렌즈에서 앞으로 잰 거리 (세상, 1, 세로, 가로), m. max_range 보다 멀거나 아무것도 없으면 max_range."""
        return (super().read() * self.straight).clamp(max=self.max_range).view(-1, *self.size)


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
