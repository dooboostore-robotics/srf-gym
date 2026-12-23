English · [한국어](README_KO.md)

# srf-gym — tools for learning in the simulator

A Python package, `srf_gym`. It knows no task, reward or robot: those live in the projects that use it (`tests/rl_recycling/ml/rl_nav` in srf-examples). The plan is in [docs/plan.md](docs/plan.md), the design in [docs/design.md](docs/design.md) (both Korean).

| File | What it is |
|---|---|
| `srf_gym/world.py` | One MJCF, N times: `WarpWorld` (GPU, mujoco-warp) and `CpuWorld` (to check it) behind one interface |
| `srf_gym/env.py` · `terms.py` | A step: action → physics → termination → reward → reset → observation, made of named terms |
| `srf_gym/control.py` | `approach` (one tick of a velocity smoother) and `VelocityProfile` (a trapezoid position profile) |
| `srf_gym/train.py` · `rsl_rl.py` | `Trainer`: RSL-RL PPO, checkpoints, a callback at each checkpoint, resume |
| `srf_gym/export.py` | `PolicyFolder`: checkpoint → `policy.onnx` + `policy.yaml` + `samples.json` (raw sensor values → observation → action), and compares the two outputs |
| `srf_gym/report.py` | `log.jsonl` and one self-contained `report.html` |

## Set up

```bash
./setup.sh <a Python 3.12 venv that already has torch, mujoco-warp and onnxruntime>
.venv/bin/python -m unittest discover -s tests
```

The script makes `.venv`, reads the big packages from that venv without changing it, and stops if pip wants to download torch, MuJoCo or Warp again.

`tests/compare_pick.py` replays a pick recorded by the C++ simulator and compares CPU, Warp and the arm profile.

## License

MIT — see [LICENSE](LICENSE).
