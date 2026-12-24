English · [한국어](README_KO.md)

# srf-gym — tools for learning in the simulator

A Python package, `srf_gym`. It knows no task, reward or robot: those live in the projects that use it (`tests/rl_recycling/ml/rl_nav` in srf-examples). The plan is in [docs/plan.md](docs/plan.md), the design in [docs/design.md](docs/design.md) (both Korean).

| File | What it is |
|---|---|
| `srf_gym/envs/` | `BaseEnv` · `BaseEnvCfg`: a step is action → physics → termination → reward → reset → observation |
| `srf_gym/agents/` · `commands/` | `BaseAgentCfg` (the learner; what a task must set is `MISSING` and is asked for by name) · `BaseCommand` (what each episode is asked to do) |
| `srf_gym/configclass.py` · `registry.py` | Settings are classes, changed with `env.x.y=value`; `register(id, entry_point, kwargs)` names a task's classes |
| `srf_gym/terms.py` | Named terms: observation, action, reward, termination, event |
| `srf_gym/articulation.py` · `sensors.py` | Joint and actuator places by name · `RayCaster`, `ContactSensor` |
| `srf_gym/footprint.py` | The robot's body on the floor, from every collision shape of the model, and the gap to what is around it |
| `srf_gym/world.py` | One MJCF, N times: `WarpWorld` (GPU, mujoco-warp) and `CpuWorld` (to check it) behind one interface |
| `srf_gym/control.py` | `approach` (one tick of a velocity smoother) and `VelocityProfile` (a trapezoid position profile) |
| `srf_gym/train.py` · `rsl_rl.py` | `Trainer`: RSL-RL PPO, checkpoints, a score at each checkpoint, resume |
| `srf_gym/evaluate.py` | `BaseEvaluation`: one episode per world, for a policy or for what it is compared with |
| `srf_gym/export.py` | `PolicyFolder`: checkpoint → `policy.onnx` + `policy.yaml` + `samples.json` (raw sensor values → observation → action), and compares the two outputs |
| `srf_gym/report.py` | `log.jsonl` and one self-contained `report.html` |

The layout and names follow Isaac Lab; no code is copied from it. A task is a folder on `PYTHONPATH`:

```text
<task>/__init__.py   register(...)
       env.py  env_cfg.py  agent.py  command.py  reward.py  evaluate.py
```

```bash
python -m srf_gym.train <task> --num_envs 1024 env.episode_length_s=20 agent.algorithm.learning_rate=1e-3
python -m srf_gym.evaluate <task> <model_N.pt or a baseline>     # settings come from that run's params/
python -m srf_gym.export <model_N.pt> [folder]
python -m srf_gym.report <run folder>
```

A run is `<task>/runs/<time>/`: `checkpoints/`, `params/{env,agent}.yaml` (every value, inherited ones too), `log.jsonl`, `report.html`, `policy/`.

## Set up

```bash
./setup.sh <a Python 3.12 venv that already has torch, mujoco-warp and onnxruntime>
.venv/bin/python -m unittest discover -s tests
```

The script makes `.venv`, reads the big packages from that venv without changing it, and stops if pip wants to download torch, MuJoCo or Warp again.

`tests/compare_pick.py` replays a pick recorded by the C++ simulator and compares CPU, Warp and the arm profile.

## License

MIT — see [LICENSE](LICENSE).
