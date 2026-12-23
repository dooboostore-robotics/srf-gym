[English](README.md) · 한국어

# srf-gym — 시뮬레이터 안에서 배우는 도구

파이썬 패키지 `srf_gym`. 과제 · 보상 · 로봇 이름은 하나도 없다: 그것은 이 도구를 쓰는 프로젝트 (srf-examples 의 `tests/rl_recycling/ml/rl_nav`) 에 있다. 할 일은 [docs/plan.md](docs/plan.md), 설계는 [docs/design.md](docs/design.md).

| 파일 | 무엇 |
|---|---|
| `srf_gym/world.py` | MJCF 하나를 N 개로: `WarpWorld` (GPU, mujoco-warp) 와 답을 맞춰 보는 `CpuWorld`. 약속은 같다 |
| `srf_gym/env.py` · `terms.py` | 한 걸음: 행동 → 물리 → 종료 → 보상 → 되돌리기 → 관측. 이름 붙은 항목으로 짠다 |
| `srf_gym/control.py` | `approach` (velocity smoother 의 한 틱) · `VelocityProfile` (사다리꼴 위치 프로파일) |
| `srf_gym/train.py` · `rsl_rl.py` | `Trainer`: RSL-RL PPO, 체크포인트, 체크포인트마다 부르는 함수, 이어 배우기 |
| `srf_gym/export.py` | `PolicyFolder`: 체크포인트 → `policy.onnx` + `policy.yaml` + `samples.json` (센서 원본값 → 관측 → 행동 견본), 두 출력을 견준다 |
| `srf_gym/report.py` | `log.jsonl` 과 `report.html` 한 장 (밖에서 받는 것 없음) |

## 준비

```bash
./setup.sh <torch · mujoco-warp · onnxruntime 이 이미 깔린 파이썬 3.12 venv>
.venv/bin/python -m unittest discover -s tests
```

`.venv` 를 만들고, 큰 묶음은 그 venv 에서 읽기만 한다 (고치지 않는다). pip 이 torch · MuJoCo · Warp 를 다시 받으려 하면 멈춘다.

`tests/compare_pick.py` 는 C++ 시뮬레이터가 적은 집기 한 번을 다시 돌려 CPU · Warp · 팔 프로파일을 견준다.

## License

MIT — [LICENSE](LICENSE).
