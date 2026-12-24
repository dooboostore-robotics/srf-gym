[English](README.md) · 한국어

# srf-gym — 시뮬레이터 안에서 배우는 도구

파이썬 패키지 `srf_gym`. 과제 · 보상 · 로봇 이름은 하나도 없다: 그것은 이 도구를 쓰는 프로젝트 (srf-examples 의 `tests/rl_recycling/ml/rl_nav`) 에 있다. 할 일은 [docs/plan.md](docs/plan.md), 설계는 [docs/design.md](docs/design.md).

| 파일 | 무엇 |
|---|---|
| `srf_gym/envs/` | `BaseEnv` · `BaseEnvCfg`: 한 걸음은 행동 → 물리 → 종료 → 보상 → 되돌리기 → 관측 |
| `srf_gym/agents/` · `commands/` | `BaseAgentCfg` (학습자. 과제가 꼭 정할 값은 `MISSING` 이고, 빠지면 이름을 대며 멈춘다) · `BaseCommand` (판마다 무엇을 하라고 할까) |
| `srf_gym/configclass.py` · `registry.py` | 설정은 클래스, 덮어쓰기는 `env.x.y=값`. `register(id, entry_point, kwargs)` 로 과제의 클래스들을 이름 짓는다 |
| `srf_gym/terms.py` | 이름 붙은 항목: 관측 · 행동 · 보상 · 종료 · 사건 |
| `srf_gym/articulation.py` · `sensors.py` | 관절 · 모터의 자리를 이름으로 · `RayCaster` · `ContactSensor` |
| `srf_gym/footprint.py` | 로봇의 몸: 모델의 충돌 모양 전부를 바닥에 비춘 다각형, 둘레까지의 틈 |
| `srf_gym/world.py` | MJCF 하나를 N 개로: `WarpWorld` (GPU, mujoco-warp) 와 답을 맞춰 보는 `CpuWorld`. 약속은 같다 |
| `srf_gym/control.py` | `approach` (velocity smoother 의 한 틱) · `VelocityProfile` (사다리꼴 위치 프로파일) |
| `srf_gym/train.py` · `rsl_rl.py` | `Trainer`: RSL-RL PPO, 체크포인트, 체크포인트마다 채점, 이어 배우기 |
| `srf_gym/evaluate.py` | `BaseEvaluation`: 세상마다 한 판. 정책도 견줄 상대도 같은 자로 |
| `srf_gym/export.py` | `PolicyFolder`: 체크포인트 → `policy.onnx` + `policy.yaml` + `samples.json` (센서 원본값 → 관측 → 행동 견본), 두 출력을 견준다 |
| `srf_gym/report.py` | `log.jsonl` 과 `report.html` 한 장 (밖에서 받는 것 없음) |

짜임과 이름은 Isaac Lab 을 따른다 (코드는 베끼지 않았다). 과제는 `PYTHONPATH` 위의 폴더 하나다:

```text
<과제>/__init__.py   register(...)
       env.py  env_cfg.py  agent.py  command.py  reward.py  evaluate.py
```

```bash
python -m srf_gym.train <과제> --num_envs 1024 env.episode_length_s=20 agent.algorithm.learning_rate=1e-3
python -m srf_gym.evaluate <과제> <model_N.pt 또는 견줄 상대>     # 설정은 그 run 의 params/ 에서
python -m srf_gym.export <model_N.pt> [낼 폴더]
python -m srf_gym.report <run 폴더>
```

run 은 `<과제>/runs/<시각>/`: `checkpoints/` · `params/{env,agent}.yaml` (물려받은 값까지 전부) · `log.jsonl` · `report.html` · `policy/`.

## 준비

```bash
./setup.sh <torch · mujoco-warp · onnxruntime 이 이미 깔린 파이썬 3.12 venv>
.venv/bin/python -m unittest discover -s tests
```

`.venv` 를 만들고, 큰 묶음은 그 venv 에서 읽기만 한다 (고치지 않는다). pip 이 torch · MuJoCo · Warp 를 다시 받으려 하면 멈춘다.

`tests/compare_pick.py` 는 C++ 시뮬레이터가 적은 집기 한 번을 다시 돌려 CPU · Warp · 팔 프로파일을 견준다.

## License

MIT — [LICENSE](LICENSE).
