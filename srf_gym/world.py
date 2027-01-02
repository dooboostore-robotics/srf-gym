"""MJCF 하나를 N 개로 돌린다. WarpWorld (GPU) 와 CpuWorld (답 맞추기 · 디버그) 는 같은 약속을 지킨다.

약속: qpos · qvel · ctrl 은 (세상, 값) 텐서이고 ctrl 은 바로 써 넣는다. field(이름) 은 세상마다 다른 물리값 (만들 때 varied 에 적은 것만).
shortcut: body_mass 를 바꿔도 mj_setConst 가 만드는 값 (dof_M0 · invweight0 …) 은 그대로다. 관절 하나로 혼자 움직이는 물체 (body_simple) 의 무게를 흔들려면 그것도 다시 셈한다.
"""
import copy
import hashlib
import os
import xml.etree.ElementTree as ElementTree
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
import torch


def load_model(path):
    """MJCF 를 읽는다. 학습 물리로 맞춘다: noslip 은 mujoco_warp 에 없어 끈다 (두 세상이 같아야 한다)."""
    # mj_saveXML 이 남기는 이름 없는 빈 default 는 다시 읽을 때 오류다
    model = mujoco.MjModel.from_xml_string(Path(path).read_text().replace("    <default/>\n", "", 1))
    model.opt.noslip_iterations = 0
    return model


def make_world(path, scene, varied, device):
    model = load_model(path)
    if torch.device(device).type == "cpu":
        return CpuWorld(model, scene.num_envs, varied)
    return WarpWorld(model, scene.num_envs, scene.contacts, scene.constraints, varied, device)


def model_sha256(path):
    """MJCF 의 내용 해시: 메시 같은 파일은 경로 대신 그 내용으로 넣는다. 어디에 두었든, 띄어쓰기가 어떻든 같은 세상이면 같다."""
    path = Path(path)
    root = ElementTree.fromstring(path.read_text(encoding="utf-8"))
    for element in root.iter():
        if "file" in element.attrib:
            element.set("file", hashlib.sha256((path.parent / element.get("file")).read_bytes()).hexdigest())
    text = ElementTree.canonicalize(ElementTree.tostring(root, encoding="unicode"), strip_text=True)
    return hashlib.sha256(text.encode()).hexdigest()


class World:
    def __init__(self, model, num_envs, device):
        self.model, self.num_envs, self.device, self.dt = model, num_envs, torch.device(device), model.opt.timestep

    def step(self, count):
        """mj_step 을 count 번."""
        raise NotImplementedError

    def set_state(self, mask, qpos, qvel):
        """mask 인 세상만 이 상태로 놓는다 (qpos · qvel 은 모든 세상 것). ctrl 은 부르는 쪽 것이라 그대로 둔다."""
        raise NotImplementedError

    def rays(self, body, directions, groups, origin=(0.0, 0.0, 0.0)):
        """body 의 origin (body 축) 에서 body 축 기준 directions (줄, 3) 로 쏜 거리 (세상, 줄). 안 맞으면 inf. groups: 보이는 geom group 들."""
        raise NotImplementedError

    def touching(self, first, second):
        """first 와 second (geom 마다 참 · 거짓) 가 닿은 세상."""
        raise NotImplementedError

    def field(self, name):
        raise NotImplementedError


class CpuWorld(World):
    def __init__(self, model, num_envs, varied=(), threads=min(8, os.cpu_count() or 1)):
        super().__init__(model, num_envs, "cpu")
        # ponytail: 세상마다 다른 값이 있으면 모델도 세상마다 하나 (카멜레온은 15 MB, 500 개에 7 GB). 스레드마다 하나 두고 걸음마다 써넣으면 메모리는 아끼지만 물리가 3.7 배 느리다
        self.models = [copy.copy(model) for _ in range(num_envs)] if varied else [model] * num_envs
        self.data = [mujoco.MjData(model) for _ in range(num_envs)]
        self.fields = {name: torch.from_numpy(np.stack([getattr(model, name)] * num_envs)).float() for name in varied}
        self.used = {name: value.numpy().copy() for name, value in self.fields.items()}  # 물리가 쓰는 값: set_state 때 fields 에서 옮긴다
        self.pool, self.threads = ThreadPoolExecutor(threads), threads
        self.qpos, self.qvel, self.ctrl = (torch.zeros(num_envs, n) for n in (model.nq, model.nv, model.nu))
        self._read()

    def _read(self):
        self.qpos[:] = torch.from_numpy(np.stack([d.qpos for d in self.data]))
        self.qvel[:] = torch.from_numpy(np.stack([d.qvel for d in self.data]))
        self.pairs = None

    def _each(self, run):
        """세상마다 run(번호, 그 세상의 모델, 그 세상의 data). 스레드 수만큼 묶어 나눈다: 세상마다 맡기면 주고받는 데 더 쓴다."""
        def part(first):
            for i in range(first, self.num_envs, self.threads):
                run(i, self.models[i], self.data[i])
        list(self.pool.map(part, range(self.threads)))

    def step(self, count):
        qpos, qvel, ctrl = self.qpos.numpy(), self.qvel.numpy(), self.ctrl.numpy()
        def run(i, model, data):
            data.qpos[:], data.qvel[:], data.ctrl[:] = qpos[i], qvel[i], ctrl[i]  # 과제가 써넣은 것 (벨트의 빠르기 …) 도 물리에 닿게
            mujoco.mj_step(model, data, count)
        self._each(run)
        self._read()

    def set_state(self, mask, qpos, qvel):
        for name, value in self.fields.items():
            new, used = value.numpy(), self.used[name]
            for i in (new != used).reshape(self.num_envs, -1).any(1).nonzero()[0]:
                getattr(self.models[i], name)[:] = used[i] = new[i]
        for i in mask.nonzero().flatten().tolist():
            d = self.data[i]
            mujoco.mj_resetData(self.model, d)
            d.qpos[:], d.qvel[:] = qpos[i].numpy(), qvel[i].numpy()
        self._read()

    def rays(self, body, directions, groups, origin=(0.0, 0.0, 0.0)):
        shown = np.array([g in groups for g in range(6)], np.uint8)
        local, count = directions.double().numpy(), len(directions)
        origins = np.broadcast_to(np.asarray(origin, float), (self.num_envs, 3))
        out = np.empty((self.num_envs, count))
        def run(i, m, d):
            mujoco.mj_kinematics(m, d)
            along = (local @ d.xmat[body].reshape(3, 3).T).reshape(-1, 1)
            mujoco.mj_multiRay(m, d, (d.xpos[body] + d.xmat[body].reshape(3, 3) @ origins[i]).reshape(3, 1), along, shown, 1, -1, np.empty((count, 1), np.int32), dist := np.empty((count, 1)), None, count, mujoco.mjMAXVAL)
            out[i] = dist[:, 0]
        self._each(run)
        return torch.from_numpy(np.where(out < 0, np.inf, out)).float()

    def touching(self, first, second):
        if self.pairs is None:  # 센서마다 다시 모으지 않는다
            geom = [d.contact.geom for d in self.data]
            pairs, world = np.concatenate(geom), np.repeat(np.arange(self.num_envs), [len(g) for g in geom])
            live = (pairs >= 0).all(1)
            self.pairs = pairs[live, 0], pairs[live, 1], world[live]
        (one, other, world), a, b = self.pairs, first.numpy(), second.numpy()
        out = np.zeros(self.num_envs, bool)
        out[world[(a[one] & b[other]) | (a[other] & b[one])]] = True
        return torch.from_numpy(out)

    def field(self, name):
        return self.fields[name]


class WarpWorld(World):
    def __init__(self, model, num_envs, contacts, constraints, varied=(), device="cuda:0"):
        """contacts · constraints: 세상 하나가 쓸 자리 수 (모자라면 overflowed 가 센다)."""
        super().__init__(model, num_envs, device)
        import warp
        warp.config.quiet = True  # mujoco_warp 를 읽기 전에
        import mujoco_warp
        from mujoco_warp._src.types import vec6
        self.wp, self.mjw, self.vec6 = warp, mujoco_warp, vec6
        with warp.ScopedDevice(device):
            self.m = mujoco_warp.put_model(model)
            for name in varied:  # 한 벌뿐인 물리값을 세상마다 한 벌로
                one = getattr(self.m, name)
                setattr(self.m, name, warp.array(np.repeat(one.numpy()[:1], num_envs, 0), dtype=one.dtype))
            self.d = mujoco_warp.make_data(model, nworld=num_envs, nconmax=contacts, njmax=constraints)
            self.qpos, self.qvel, self.ctrl = (warp.to_torch(a) for a in (self.d.qpos, self.d.qvel, self.d.ctrl))
        self._steps, self._rays = {}, {}  # 한 번 기록해 두고 다시 쓰는 GPU 명령

    def _record(self, run):
        with self.wp.ScopedDevice(str(self.device)), self.wp.ScopedCapture() as capture:
            run()
        return capture.graph

    def step(self, count):
        if count not in self._steps:
            self._steps[count] = self._record(lambda: [self.mjw.step(self.m, self.d) for _ in range(count)])
        self.wp.capture_launch(self._steps[count])

    def set_state(self, mask, qpos, qvel):
        self.qpos[mask], self.qvel[mask] = qpos[mask], qvel[mask]
        self.wp.to_torch(self.d.qacc_warmstart)[mask] = 0.0

    def rays(self, body, directions, groups, origin=(0.0, 0.0, 0.0)):
        wp, key = self.wp, (body, len(directions), tuple(groups))
        if key not in self._rays:
            shape = (self.num_envs, len(directions))
            with wp.ScopedDevice(str(self.device)):
                start, along, normal = (wp.zeros(shape, dtype=wp.vec3) for _ in range(3))
                distance, geom, skip = wp.zeros(shape, dtype=float), wp.zeros(shape, dtype=int), wp.full(shape[1], -1, dtype=int)
            shown = self.vec6(*[int(g in groups) for g in range(6)])
            cast = self._record(lambda: self.mjw.rays(self.m, self.d, start, along, shown, True, skip, distance, geom, normal))
            place = self._record(lambda: self.mjw.kinematics(self.m, self.d))
            # 기록된 명령은 배열의 주소만 안다: 안 읽는 배열 (skip · geom · normal) 도 쥐고 있어야 그 자리를 남이 쓰지 않는다
            self._rays[key] = place, cast, wp.to_torch(start), wp.to_torch(along), wp.to_torch(distance), (skip, geom, normal)
        place, cast, start, along, distance, _ = self._rays[key]
        wp.capture_launch(place)
        w, x, y, z = wp.to_torch(self.d.xquat)[:, body].unbind(1)  # xmat 은 mujoco_warp 4.2 부터 없다
        turned = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y),
                              2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x),
                              2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], 1).view(-1, 3, 3)  # body 축 세 줄 (회전 행렬의 전치)
        start[:] = wp.to_torch(self.d.xpos)[:, body, None] + torch.as_tensor(origin, dtype=torch.float, device=self.device).view(-1, 1, 3) @ turned
        along[:] = directions.to(self.device) @ turned
        wp.capture_launch(cast)
        return torch.where(distance < 0, torch.inf, distance)

    def touching(self, first, second):
        contact, wp = self.d.contact, self.wp
        g = wp.to_torch(contact.geom).long()
        live = (torch.arange(len(g), device=self.device) < wp.to_torch(self.d.nacon)) & (g >= 0).all(1)
        a, b = g.clamp(min=0).unbind(1)
        hit = live & ((first[a] & second[b]) | (first[b] & second[a]))
        return torch.zeros(self.num_envs, dtype=torch.int, device=self.device).index_add_(0, wp.to_torch(contact.worldid).long().clamp(0, self.num_envs - 1), hit.int()) > 0

    def field(self, name):
        return self.wp.to_torch(getattr(self.m, name))

    def overflowed(self):
        """접촉 · 구속 자리가 모자랐던 세상 수."""
        return int((self.wp.to_torch(self.d.overflow) != 0).sum())
