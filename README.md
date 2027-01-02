English · [한국어](README_KO.md)

# srf-gym — tools for learning in the simulator

**It practises in the simulator first.** Python tools for reinforcement learning: many simulated robots practise at once on the GPU, and what they learned is exported for C++. [See it on the site](https://dooboostore-robotics.github.io/learn).

![Four rooms before training and the same four after training](docs/images/front/hero.gif)

*The same four rooms, left before training and right after 610 rounds of it. Simulation, twice real speed.*

| Many at once | Compare before you trust | Out as ONNX |
|---|---|---|
| 1024 rooms on a laptop GPU, about 3,700 steps a second while learning. | Score a policy against a simple baseline, and open the report. | The trained policy leaves as a folder: the network, its settings and sample inputs. |

## Try it: a cart that learns to hold up a pole

```bash
PYTHONPATH=examples .venv/bin/python -m srf_gym.train cart_pole
```

```text
[1] 끝까지 세움 0.00 · 넘어짐 1.00 · 끝에 닿음 0.00
[21] 끝까지 세움 1.00 · 넘어짐 0.00 · 끝에 닿음 0.00
...
cart_pole/runs/20261226-222715
```

Before training the pole falls in every episode, after 21 rounds it stands in all 32. It took 13 seconds on a MacBook without a GPU. The run folder has `report.html` and the policy.

**To start your own task, copy [examples/cart_pole](examples/cart_pole)**: one Python file and one MJCF world.

[Set up](#set-up) needs a Python environment that already has torch and mujoco-warp. The driving task in the picture is [rl_nav](https://github.com/dooboostore-robotics/srf-examples/tree/main/examples/rl_recycling/ml/rl_nav). No policy has run on a real robot yet.

## What is inside

A Python package, `srf_gym`. It knows no task, reward or robot: those live in the projects that use it (`examples/rl_recycling/ml/rl_nav` in srf-examples). The plan is in [docs/plan.md](docs/plan.md), the design in [docs/design.md](docs/design.md).

## Flow

```mermaid
flowchart LR
    T["task<br/>env · reward · agent"] --> TR["train<br/>RSL-RL PPO"]
    W["MJCF world<br/>× N on the GPU"] --> TR
    TR --> C["checkpoint"]
    C --> E["evaluate<br/>against a baseline"]
    C --> X["export"]
    E --> R["report.html"]
    X --> P["policy folder<br/>for C++"]
```

Parts, one step, one training run, and the policy folder field by field: [architecture](docs/architecture.md).

## Contents

| File | What it is |
|---|---|
| `srf_gym/envs/` | `BaseEnv` · `BaseEnvCfg`: a step is action → physics → termination → reward → reset → observation |
| `srf_gym/agents/` · `commands/` | `BaseAgentCfg` (the learner; what a task must set is `MISSING` and is asked for by name) · `RecurrentCnnActorCfg` (pictures and a memory) · `DistillationAgentCfg` (a student drives and learns what a trained teacher would do there) · `BaseCommand` (what each episode is asked to do) |
| `srf_gym/configclass.py` · `registry.py` | Settings are classes, changed with `env.x.y=value`; `register(id, entry_point, kwargs)` names a task's classes |
| `srf_gym/terms.py` · `common_terms.py` | Named terms: observation, action, reward, termination, event · the ones most tasks need, ready to use: joint position and speed, previous action, depth image, staying alive, sudden change of action, time out |
| `srf_gym/articulation.py` · `sensors.py` | Joint and actuator places by name · `RayCaster`, `DepthCamera`, `ContactSensor` |
| `srf_gym/footprint.py` | The robot's body on the floor, from every collision shape of the model, and the gap to what is around it |
| `srf_gym/world.py` | One MJCF, N times: `WarpWorld` (GPU, mujoco-warp) and `CpuWorld` (to check it) behind one interface |
| `srf_gym/control.py` | `approach` (one tick of a velocity smoother) and `VelocityProfile` (a trapezoid position profile) |
| `srf_gym/train.py` · `rsl_rl.py` | `Trainer`: RSL-RL PPO, checkpoints, a score at each checkpoint, resume |
| `srf_gym/supervised.py` | `SupervisedTrainer`: learning from labelled pictures instead of rewards. Epochs, moving average, checkpoints, resume, log; `export_onnx` compares the two outputs |
| `srf_gym/detect/` | An object detector to train on your own pictures: network, loss, reading, training, export and scoring, one class per file. Changes while learning (zoom, patches, brightness, color, blur, noise) are off until the task's cfg turns them on, and things marked `hidden` are neither taught nor called background. The scores of a larger network can be taught beside the answers (`w_teacher`, off). A deeper network (`deep`, `more`) can start from the weights of a shallower one (`Net.start_from`): it answers the same until it learns. The class names come from the task |
| `srf_gym/synthetic/` | Pictures drawn by a program, made to look like a camera's: `photo` (lens, sensor, JPEG) and `PictureSet` (makes a set in pieces, goes on after a stop) |
| `srf_gym/evaluate.py` | `BaseEvaluation`: one episode per world, for a policy or for what it is compared with |
| `srf_gym/export.py` | `PolicyFolder`: checkpoint → `policy.onnx` + `policy.yaml` + `samples.json` (raw sensor values → observation → action), and compares the two outputs |
| `srf_gym/pictures.py` | Pictures while it learns: every so many seconds four of the worlds as they are, into `pictures/` and the report |
| `srf_gym/report.py` | `log.jsonl` and one self-contained `report.html` |

The layout and names follow Isaac Lab; no code is copied from it. A task is a folder on `PYTHONPATH`:

```text
<task>/__init__.py   register(...)
       env.py  env_cfg.py  agent.py  command.py  reward.py  evaluate.py
```

```bash
python -m srf_gym.train <task> --num_envs 1024 env.episode_length_s=20 agent.algorithm.learning_rate=1e-3
python -m srf_gym.train <task> --picture_interval 10                 # a picture every 10 s, in the report too. Without it: none
python -m srf_gym.train <task> --num_envs 800 agent.device=mps      # a Mac: the physics on the CPU, the network on the Apple GPU
python -m srf_gym.evaluate <task> <model_N.pt or a baseline>     # settings come from that run's params/
python -m srf_gym.export <model_N.pt> [folder]
python -m srf_gym.report <run folder>
```

A run is `<task>/runs/<time>/`: `checkpoints/`, `params/{env,agent}.yaml` (every value, inherited ones too), `log.jsonl`, `report.html`, `policy/`, and `pictures/` if asked for. The task says where to look from with `env.camera(world)`.

## Learning to act from a camera

A `DepthCamera` looks from a `<camera>` of the MJCF. [examples/cart_camera](examples/cart_camera) learns to stop in front of a box that only the camera shows. What differs from a task without a camera:

```python
eye = DepthCamera(self.world, "eye", 32, 16, groups=(0,), max_range=3.0)
observations = {"policy": [...], "camera": [depth_image(eye)], "critic": [...]}   # pictures in a group of their own

obs_groups = {"actor": ["policy", "camera"], "critic": ["policy", "critic"]}      # the critic may see the answer, it is used only while learning
actor = CnnActorCfg(..., cnn_cfg={"output_channels": [8, 16], "kernel_size": [5, 3], "stride": [2, 2], "activation": "elu"})
```

It took 62 seconds without a GPU. In 32 test episodes the policy stopped within 10 cm of the box every time, standing still did in 16 %.

- Depth only, no color. Every pixel is one ray, so keep the picture small.
- The picture is a second input of `policy.onnx`, named after its group. The C++ code in srf-examples that runs policies gives the pictures too, in the order of `images` in `policy.yaml`.
- A policy with a memory has one more input `h_in` and output `h_out` (`memory` in `policy.yaml`): 0 at the start of an episode, then the `h_out` of the step before.
- Checked on the CPU only. The speed on a GPU has not been measured.

## Learning from pictures

Finding objects in a picture has answers to copy, not rewards to collect, so there is no environment here. The task fills in four things; the rest is the same for every task:

```python
from srf_gym.supervised import SupervisedTrainer

class MyTrainer(SupervisedTrainer):
    def __init__(self, cfg, run):     # cfg: epochs, lr, weight_decay, ema, seed, device + your own
        super().__init__(cfg, run)
        self.steps = 100              # batches in one epoch
    def make_net(self): ...           # the network
    def batches(self, epoch): ...     # the batches of this epoch (a DataLoader)
    def loss(self, net, batch): ...   # → loss, {"name": part}
    def evaluate(self, net, epoch): ...  # → score (higher is better), {"name": value} for the log, words to print

MyTrainer(cfg, "runs/v1").learn()     # called again it goes on after the last epoch
```

It needs torch only, not RSL-RL or MuJoCo (and onnxruntime for `export_onnx`). The first task built on it is [object-detect](https://github.com/dooboostore-robotics/srf-examples/tree/main/examples/rl_recycling/ml/object-detect). Labels are drawn and checked in [data-studio](https://github.com/dooboostore-robotics/data-studio).

Two projects find objects this way, so that part is ready: `srf_gym.detect.trainer.DetectorTrainer` has the network, batches and loss. A task gives it a `DetectorCfg` with its class names and fills in `rows` (read the labels), `decode` (turn the network's output into boxes, the same code its server uses) and `evaluate`. [object-detect](https://github.com/dooboostore-robotics/srf-examples/tree/main/examples/rl_recycling/ml/object-detect) and [openarm-recycling](https://github.com/dooboostore-robotics/srf-examples/tree/main/tests/openarm-recycling/ml/object-detect) are the two.

## Set up

```bash
./setup.sh <a Python 3.12 venv that already has torch, mujoco-warp and onnxruntime>
.venv/bin/python -m unittest discover -s tests
```

The script makes `.venv`, reads the big packages from that venv without changing it, and stops if pip wants to download torch, MuJoCo or Warp again.

`tests/compare_pick.py` replays a pick recorded by the C++ simulator and compares CPU, Warp and the arm profile.

## Measured

On a laptop (RTX 5060 Laptop 8 GB) that was running other work too, 2026-12-23 and 24, with the driving task of `examples/rl_recycling/ml/rl_nav`: 1024 worlds, 24 steps each, a 360-ray lidar, 2 ms physics, 10 actions a second.

| | |
|---|---|
| Training speed, network and rewards included | 3,700–3,800 environment steps per second in the middle of a run, 4,850 at best, 2,200 in the slow tenth of one run |
| 15 million steps (610 iterations) | a little over an hour at that speed |
| torch against ONNX | the export stops the run above 1e-4 |

The other task, picking, has not been trained yet. How good the driving policy is: [rl_nav](https://github.com/dooboostore-robotics/srf-examples/tree/main/examples/rl_recycling/ml/rl_nav).

## License

MIT — see [LICENSE](LICENSE).
