"""배우는 동안의 그림: 시계로 every 초마다, 그때 배우던 세상 몇 개를 그 순간 그대로 한 장에 그린다 (MuJoCo 의 그림).
<run>/pictures/<iteration>_<시작하고 몇 초>.jpg. 보고서에는 많아도 200 장까지, 고르게 들어간다 (report.py)."""
import copy
import sys
import time
from pathlib import Path

import mujoco
import numpy as np


class Pictures:
    def __init__(self, env, folder, every, across=2, width=480, height=270):
        self.env, self.folder, self.every = env, Path(folder), every
        self.across, self.width, self.height = across, width, height
        self.began = self.next = time.monotonic()
        self.renderer = None

    def __call__(self, iteration):
        """걸음마다 부른다. 때가 아니면 아무 일도 안 한다. 못 그려도 (화면이 없는 서버 …) 학습은 계속한다."""
        now = time.monotonic()
        if now < self.next:
            return
        self.next = now + self.every
        try:
            self.draw(self.folder / f"{iteration:06d}_{now - self.began:06.0f}.jpg")
        except Exception as error:
            self.next = float("inf")
            print(f"그림을 못 그려 그만 그린다 (학습은 계속): {error}. 화면이 없는 리눅스면 MUJOCO_GL=egl", file=sys.stderr, flush=True)

    def draw(self, path):
        from PIL import Image
        world = self.env.world
        if self.renderer is None:
            self.folder.mkdir(parents=True, exist_ok=True)
            self.model = copy.copy(world.model)  # 물리가 쓰는 것은 건드리지 않는다
            self.data, self.renderer = mujoco.MjData(self.model), mujoco.Renderer(self.model, self.height, self.width)
        rows = []
        for i in range(min(self.across**2, world.num_envs)):
            for name in self.env.varied_fields:
                getattr(self.model, name)[:] = world.field(name)[i].cpu().numpy().reshape(getattr(self.model, name).shape)
            self.data.qpos[:] = world.qpos[i].cpu().numpy()
            mujoco.mj_kinematics(self.model, self.data), mujoco.mj_comPos(self.model, self.data), mujoco.mj_camlight(self.model, self.data)
            self.renderer.update_scene(self.data, self.env.camera(i) or -1)
            rows.append(np.pad(self.renderer.render(), ((2, 2), (2, 2), (0, 0)), constant_values=255))  # 흰 테: 어디까지가 한 세상인지
        rows += [np.zeros_like(rows[0])] * (-len(rows) % self.across)
        Image.fromarray(np.vstack([np.hstack(rows[k : k + self.across]) for k in range(0, len(rows), self.across)])).save(path, quality=80)
