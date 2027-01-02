English · [한국어](architecture_KO.md)

# Architecture

> **Summary**: One Python package. A task (a folder outside this repository) gives the scene, the terms and the numbers; `srf_gym` runs many copies of the world, trains with RSL-RL, scores every checkpoint and writes a policy folder that C++ can load.

## Parts

```mermaid
flowchart LR
    T["task folder<br/>env · command · reward<br/>evaluate · agent"] -- "register" --> TR["Trainer<br/>RSL-RL PPO"]
    TR -- "action" --> E["BaseEnv"]
    E --> W["WarpWorld (GPU)<br/>or CpuWorld"]
    E -- "observation, reward" --> TR
    TR -- "each checkpoint" --> EV["BaseEvaluation"]
    EV --> R["report.html"]
    EV --> P["PolicyFolder<br/>onnx + yaml + samples"]
```

| Part | Code | What it does |
|---|---|---|
| settings | `configclass`, `override`, `Task` | Settings are classes. `env.x.y=value` changes one; an unknown name or a wrong type stops the run |
| environment | `BaseEnv`, `ActionSet` · `ObservationGroup` · `RewardSet` · `TerminationSet` · `EventSet` | One step for all worlds. The order of the terms is the order of the values in the policy |
| world | `World` → `WarpWorld`, `CpuWorld` | The same MJCF N times: `step`, `set_state`, `rays`, `touching`, `field` |
| learner | `Trainer`, `VecEnvAdapter` | RSL-RL `OnPolicyRunner`, checkpoints, resume |
| learner from labels | `SupervisedTrainer`, `export_onnx` | For tasks with answers instead of rewards. Stands alone: no environment, no RSL-RL |
| score | `BaseEvaluation` | One episode per world, the same for a policy and for what it is compared with |
| export | `PolicyFolder` | Checkpoint → ONNX with normalization, network and action limits inside |
| report | `RunLog`, `Report` | `log.jsonl` and one `report.html`: nothing from the network, pictures and videos from the folders next to it |

## Threads

One Python process, one thread for the logic. `WarpWorld` steps on the GPU; `CpuWorld` steps its worlds on 4 threads by default. Nothing runs in the background: `Trainer` stops while a checkpoint is scored.

## Flow

One environment step (`BaseEnv.step`):

```mermaid
sequenceDiagram
    participant L as learner
    participant E as BaseEnv
    participant W as World
    L->>E: step(network output)
    E->>E: actions: to real units, clipped
    loop ticks per action
        E->>W: apply_action, step
    end
    E->>E: terminations, then rewards
    alt terminated or truncated
        E->>W: reset only those worlds, with events
    end
    E-->>L: observation, reward, terminated, truncated, log
```

Training and what comes out of it:

```mermaid
sequenceDiagram
    participant T as python -m srf_gym.train
    participant L as RSL-RL
    participant V as BaseEvaluation
    participant P as PolicyFolder
    T->>T: write params/env.yaml, params/agent.yaml
    T->>V: score the baselines once
    loop iterations
        T->>L: collect steps, update
        opt a checkpoint is due
            L->>V: score this policy
            V->>P: export, compare torch and ONNX
            alt they differ by more than 1e-4
                P-->>T: error, the run stops
            else
                P-->>T: policy/ and report.html are replaced
            end
        end
    end
    alt a world ran out of contacts or constraints
        T-->>T: error: raise contacts, constraints
    end
```

## The policy folder

What training hands to the robot program. The two sides share nothing else.

| File | Contents |
|---|---|
| `policy.onnx` | Input `obs` (raw observation), output `actions` (real units, already limited) |
| `policy.yaml` | See below |
| `samples.json` | 12 rows of `raw` (sensor values) → `observation` → `action`, so the C++ side can test the code that builds the observation |

| `policy.yaml` field | Type | Meaning |
|---|---|---|
| `format` | int | 1 |
| `task` | string | `policy_task` of the environment settings, such as `nav` |
| `rate_hz` | number | How often to run it |
| `observations` | list of `name`, `size`, `unit` | In input order |
| `actions` | list of `name`, `size`, `unit`, `limit` | `limit` = the larger absolute end of the range |
| `images` | list of `{name, size, terms, unit}` | Only when the policy sees a camera. `size` is channels, height, width; `name` is the input of the ONNX file. `samples.json` then has `images` too |
| `normalization` | `inside_onnx`, `mean`, `std` | For the record: the ONNX file already applies it |
| `onnx_sha256` | string | Of `policy.onnx` |
| `trained` | `commit`, `seed`, `steps`, `model_sha256` | What it was trained with and in which world |

## Messages

This repository defines no message and uses no topic. The robot side is in the project that uses the policy ([rl_recycling](https://github.com/dooboostore-robotics/srf-examples/tree/main/examples/rl_recycling)).
