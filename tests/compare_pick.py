"""합격선: 집기 한 번을 CPU 와 warp 로 돌려 견주고, 팔 프로파일을 C++ 이 적은 모터 명령과 견준다. 어긋나면 0 이 아닌 값으로 끝난다.
  compare_pick.py <폴더> <쥘 물건의 body 이름> <warp 세상 수>
폴더 (C++ 시뮬레이터가 적은 것): world.xml · pick_ctrl.txt (100 Hz 모터 명령) · pick_qpos.txt · pick_qvel0.txt. 단계: 위 200 · 내리기 150 · 닫기 100 · 들기 200 틱.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from srf_gym.control import VelocityProfile
from srf_gym.world import CpuWorld, WarpWorld, load_model

PHASES, CLOSE = (200, 150, 100, 200), 350  # 틱. 닫기 전까지 350
REST = (0.0, -1.0, 0.3, 0.7)  # 기록을 시작하기 전에 멈춰 있던 명령 자세 (rad)
VELOCITY, ACCELERATION = 60 * 0.229 * 2 * np.pi / 60, 20 * 214.577 * 2 * np.pi / 3600  # open_manipulator_x.hpp 의 kProfileVelocity · kProfileAccel


def main(folder, item, count):
    folder = Path(folder)
    model = load_model(folder / "world.xml")
    ctrl, qpos, qvel0 = (torch.tensor(np.loadtxt(folder / name), dtype=torch.float) for name in ("pick_ctrl.txt", "pick_qpos.txt", "pick_qvel0.txt"))

    arm = [model.actuator(f"joint{k}").id for k in range(1, 5)]
    ends = np.cumsum(PHASES)
    profile, worst = VelocityProfile(torch.tensor([REST]), VELOCITY, ACCELERATION), 0.0
    for tick in range(len(ctrl)):  # 목표 = 그 단계 끝의 명령 (단계마다 다 가서 섰다)
        target = ctrl[ends[np.searchsorted(ends, tick, side="right")] - 1, arm][None]
        worst = max(worst, float((profile.step(target, 0.01) - ctrl[tick, arm]).abs().max()))

    adr = model.jnt_qposadr[model.body(item).jntadr[0]]
    def replay(world):
        n, d = world.num_worlds, world.device
        world.set_state(torch.ones(n, dtype=torch.bool, device=d), qpos[:1].repeat(n, 1).to(d), qvel0.repeat(n, 1).to(d))
        out = []
        for command in ctrl.to(d):
            world.ctrl[:] = command
            world.step(5)
            out.append(world.qpos[:, adr : adr + 3].cpu().clone())
        return torch.stack(out)
    cpu, warp = replay(CpuWorld(model, 1)), replay(world := WarpWorld(model, count, 48, 160))
    before = float((warp[CLOSE - 1] - cpu[CLOSE - 1]).norm(dim=1).max()) * 1000
    lifted = lambda track: track[-1, :, 2] - track[0, :, 2] > 0.05
    same = float((lifted(warp) == lifted(cpu)).float().mean())
    print(f"팔 프로파일의 가장 큰 차이 {worst:.5f} rad (합격 0.01)")
    print(f"닫기 전 물건 자리의 가장 큰 차이 {before:.3f} mm (합격 1)")
    print(f"들림이 CPU 와 같은 세상 {same:.1%} (합격 95 %), CPU 들림 {bool(lifted(cpu)[0])}, 자리가 모자란 세상 {world.overflowed()}")
    return worst < 0.01 and before < 1.0 and same >= 0.95 and world.overflowed() == 0


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    torch.set_num_threads(4)
    sys.exit(0 if main(sys.argv[1], sys.argv[2], int(sys.argv[3])) else 1)
