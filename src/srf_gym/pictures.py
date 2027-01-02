"""배우는 동안의 그림과 영상: 그때 배우던 세상 몇 개를 그대로, 한 장에 나란히 (MuJoCo 의 그림).
  Pictures  시계로 every 초마다 한 장. <run>/pictures/<iteration>_<시작하고 몇 초>.jpg. 보고서에는 많아도 200 장까지, 고르게 들어간다 (report.py)
  Videos    iteration every 번마다 하나. 아무 세상이나 골라 한 판을 처음부터 끝까지 (길면 most 초까지), 실제 빠르기로. <run>/videos/<iteration>_<시작하고 몇 초>.mp4
둘 다 보드 (board/) 에서 본다."""
import copy
import math
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import mujoco
import numpy as np


class Artist:
    """세상 몇 개를 그린다. 물리가 쓰는 모델은 건드리지 않는다."""

    def __init__(self, env, count):
        self.env, self.across = env, math.ceil(math.sqrt(count))
        self.width, self.height = {1: (960, 540), 2: (480, 270)}.get(self.across, (320, 180))
        self.model = copy.copy(env.world.model)
        self.data, self.renderer = mujoco.MjData(self.model), mujoco.Renderer(self.model, self.height, self.width)

    def draw(self, worlds):
        world, tiles = self.env.world, []
        for i in worlds:
            for name in self.env.varied_fields:
                getattr(self.model, name)[:] = world.field(name)[i].cpu().numpy().reshape(getattr(self.model, name).shape)
            self.data.qpos[:] = world.qpos[i].cpu().numpy()
            mujoco.mj_kinematics(self.model, self.data), mujoco.mj_comPos(self.model, self.data), mujoco.mj_camlight(self.model, self.data)
            self.renderer.update_scene(self.data, self.env.camera(i) or -1)
            tiles.append(np.pad(self.renderer.render(), ((2, 2), (2, 2), (0, 0)), constant_values=255))  # 흰 테: 어디까지가 한 세상인지
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % self.across)
        return np.vstack([np.hstack(tiles[k : k + self.across]) for k in range(0, len(tiles), self.across)])


class Recorder:
    """걸음마다 부른다. 못 그려도 (화면이 없는 서버 …) 학습은 계속한다."""

    def __init__(self, env, folder, every, count):
        self.env, self.folder, self.every, self.count = env, Path(folder), every, min(count, env.num_envs)
        self.began, self.artist, self.broken = time.monotonic(), None, False

    def __call__(self, iteration):
        if self.broken:
            return
        try:
            self.step(iteration)
        except Exception as error:
            self.broken = True
            print(f"{self.folder.name}: 못 그려 그만 그린다 (학습은 계속): {error}. 화면이 없는 리눅스면 MUJOCO_GL=egl", file=sys.stderr, flush=True)

    def draw(self, worlds):
        if self.artist is None:
            self.folder.mkdir(parents=True, exist_ok=True)
            self.artist = Artist(self.env, self.count)
        return self.artist.draw(worlds)

    def name(self, iteration):
        return f"{iteration:06d}_{time.monotonic() - self.began:06.0f}"


class Pictures(Recorder):
    def __init__(self, env, folder, every, count=4):
        super().__init__(env, folder, every, count)
        self.next = self.began

    def step(self, iteration):
        now = time.monotonic()
        if now < self.next:
            return
        from PIL import Image
        self.next = now + self.every
        Image.fromarray(self.draw(range(self.count))).save(self.folder / f"{self.name(iteration)}.jpg", quality=80)


class Videos(Recorder):
    def __init__(self, env, folder, every, count=1, most=20.0):
        super().__init__(env, folder, every, count)
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("영상을 만들려면 ffmpeg 가 있어야 한다 (mac: brew install ffmpeg, 우분투: apt install ffmpeg)")
        self.most, self.taken, self.film = round(most / env.dt), None, None
        self.random = random.Random(0)  # 배우는 데 쓰는 난수는 건드리지 않는다

    def step(self, iteration):
        if self.film is None:
            fresh = (self.env.steps == 0).nonzero().flatten().tolist() if iteration // self.every != self.taken else []
            if not fresh:  # 아직 때가 아니거나, 막 시작한 판이 없다
                return
            first = self.random.choice(fresh)
            self.worlds = [first, *self.random.sample([i for i in range(self.env.num_envs) if i != first], self.count - 1)]
            self.taken, self.frames, self.path = iteration // self.every, 0, self.folder / f"{self.name(iteration)}.mp4"
        elif self.env.steps[self.worlds[0]] == 0 or self.frames >= self.most:  # 첫 세상의 판이 끝났다
            return self.close()
        frame = self.draw(self.worlds)
        if self.film is None:
            self.film = subprocess.Popen(
                ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{frame.shape[1]}x{frame.shape[0]}", "-r", f"{1 / self.env.dt:g}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-f", "mp4", str(self.path.with_suffix(".part"))],
                stdin=subprocess.PIPE, start_new_session=True)  # Ctrl+C 는 학습만 받는다: 찍던 것은 close() 가 마무리한다
        self.film.stdin.write(frame.tobytes())
        self.frames += 1

    def close(self):
        if self.film is not None:
            film, self.film = self.film, None
            film.stdin.close()
            if film.wait() != 0:
                raise RuntimeError("ffmpeg 가 영상을 못 만들었다")
            self.path.with_suffix(".part").rename(self.path)  # 다 만든 것만 보인다
