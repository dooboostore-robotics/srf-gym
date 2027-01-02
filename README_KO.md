[English](README.md) · 한국어

# srf-gym — 시뮬레이터 안에서 배우는 도구

**연습은 시뮬레이터에서 먼저.** 강화학습을 하는 Python 도구다. 시뮬레이션 로봇 여럿이 GPU에서 한꺼번에 연습하고, 배운 것을 C++용으로 내보낸다. [소개 페이지](https://dooboostore-robotics.github.io/learn).

![배우기 전의 방 넷과 배운 뒤의 같은 방 넷](docs/images/front/hero.gif)

*같은 방 넷. 왼쪽은 배우기 전, 오른쪽은 610번 되풀이해 배운 뒤다. 시뮬레이션이고 두 배 빠르게 틀었다.*

| 한꺼번에 많이 | 믿기 전에 견준다 | ONNX로 나온다 |
|---|---|---|
| 노트북 GPU에서 방 1024개를 돌린다. 배우는 동안 1초에 3,700걸음쯤이다. | 배운 정책을 단순한 기준과 견줘 채점하고, 보고서를 열어 본다. | 배운 정책은 폴더 하나로 나온다. 신경망과 설정, 견줘 볼 입력 예가 들어 있다. |

## 해 보기: 막대를 세우는 수레

```bash
PYTHONPATH=examples .venv/bin/python -m srf_gym.train cart_pole
```

```text
[1] 끝까지 세움 0.00 · 넘어짐 1.00 · 끝에 닿음 0.00
[21] 끝까지 세움 1.00 · 넘어짐 0.00 · 끝에 닿음 0.00
...
cart_pole/runs/20261226-222715
```

배우기 전에는 판마다 막대가 넘어지고, 21 번 배우면 32 판 모두 끝까지 선다. GPU 없는 맥북에서 13 초 걸렸다. run 폴더에 `report.html` 과 정책이 있다.

**새 과제는 [examples/cart_pole](examples/cart_pole) 을 베껴 시작한다**: 파이썬 파일 하나와 MJCF 세상 하나다.

[준비](#준비)에는 torch와 mujoco-warp가 이미 깔린 Python 환경이 필요하다. 그림의 주행 과제는 [rl_nav](https://github.com/dooboostore-robotics/srf-examples/tree/main/examples/rl_recycling/ml/rl_nav)다. 배운 정책을 진짜 로봇에서 돌려 본 적은 아직 없다.

## 무엇이 들어 있나

파이썬 패키지 `srf_gym`. 과제 · 보상 · 로봇 이름은 하나도 없다: 그것은 이 도구를 쓰는 프로젝트 (srf-examples 의 `examples/rl_recycling/ml/rl_nav`) 에 있다. 할 일은 [docs/plan.md](docs/plan_KO.md), 설계는 [docs/design.md](docs/design_KO.md).

## 흐름

```mermaid
flowchart LR
    T["과제<br/>환경 · 보상<br/>· 학습자"] --> TR["배우기<br/>RSL-RL PPO"]
    W["MJCF 세상<br/>GPU 에서<br/>N 개"] --> TR
    TR --> C["체크포인트"]
    C --> E["채점<br/>견줄 상대와"]
    C --> X["내보내기"]
    E --> R["report.html"]
    X --> P["정책 폴더<br/>C++ 이 읽음"]
```

부분 · 한 걸음 · 학습 한 번 · 정책 폴더의 칸: [architecture](docs/architecture_KO.md).

## 내용

| 파일 | 무엇 |
|---|---|
| `src/srf_gym/envs/` | `BaseEnv` · `BaseEnvCfg`: 한 걸음은 행동 → 물리 → 종료 → 보상 → 되돌리기 → 관측 |
| `src/srf_gym/agents/` · `commands/` | `BaseAgentCfg` (학습자. 과제가 꼭 정할 값은 `MISSING` 이고, 빠지면 이름을 대며 멈춘다) · `RecurrentCnnActorCfg` (영상과 기억) · `DistillationAgentCfg` (student 가 몰면서, 배운 teacher 가 그 자리에서 할 행동을 배운다) · `BaseCommand` (판마다 무엇을 하라고 할까) |
| `src/srf_gym/configclass.py` · `registry.py` | 설정은 클래스, 덮어쓰기는 `env.x.y=값`. `register(id, entry_point, kwargs)` 로 과제의 클래스들을 이름 짓는다 |
| `src/srf_gym/terms.py` · `common_terms.py` | 이름 붙은 항목: 관측 · 행동 · 보상 · 종료 · 사건 · 과제마다 쓰는 것은 만들어 두었다: 관절 자리와 속도 · 앞 행동 · 뎁스 영상 · 버틴 시간 · 갑자기 바뀐 행동 · 시간 초과 |
| `src/srf_gym/articulation.py` · `sensors.py` | 관절 · 모터의 자리를 이름으로 · `RayCaster` · `DepthCamera` · `ContactSensor` |
| `src/srf_gym/footprint.py` | 로봇의 몸: 모델의 충돌 모양 전부를 바닥에 비춘 다각형, 둘레까지의 틈 |
| `src/srf_gym/world.py` | MJCF 하나를 N 개로: `WarpWorld` (GPU, mujoco-warp) 와 답을 맞춰 보는 `CpuWorld`. 약속은 같다 |
| `src/srf_gym/control.py` | `approach` (velocity smoother 의 한 틱) · `VelocityProfile` (사다리꼴 위치 프로파일) |
| `src/srf_gym/train.py` · `rsl_rl.py` | `Trainer`: RSL-RL PPO, 체크포인트, 체크포인트마다 채점, 이어 배우기 |
| `src/srf_gym/supervised.py` | `SupervisedTrainer`: 보상 대신 정답이 달린 그림으로 배운다. 에폭 · 이동 평균 · 체크포인트 · 이어 배우기 · 기록. `export_onnx` 는 두 출력을 견준다 |
| `src/srf_gym/detect/` | 내 그림으로 배우는 물체 검출기: 망 · 손실 · 읽기 · 학습 · 내보내기 · 채점, 클래스마다 파일 하나. 배울 때 그림을 바꾸는 것들 (키우기 · 가리기 · 밝기 · 색 · 흐림 · 잡음) 은 과제의 cfg 가 켤 때까지 꺼져 있고, `hidden` 이라 적은 것은 가르치지도 배경이라 하지도 않는다. 더 큰 망의 점수를 정답과 같이 가르칠 수 있다 (`w_teacher`, 꺼져 있다). 더 깊은 망 (`deep`, `more`) 은 얕은 망의 가중치에서 시작할 수 있다 (`Net.start_from`): 배우기 전에는 답이 똑같다. 종류의 이름은 과제가 준다 |
| `src/srf_gym/synthetic/` | 프로그램이 그린 그림을 카메라 사진처럼: `photo` (렌즈 · 센서 · JPEG) 와 `PictureSet` (나눠 만들고, 멈췄다 이어 만든다) |
| `src/srf_gym/evaluate.py` | `BaseEvaluation`: 세상마다 한 판. 정책도 견줄 상대도 같은 자로 |
| `src/srf_gym/export.py` | `PolicyFolder`: 체크포인트 → `policy.onnx` + `policy.yaml` + `samples.json` (센서 원본값 → 관측 → 행동 견본), 두 출력을 견준다 |
| `src/srf_gym/pictures.py` | 배우는 동안: 몇 초마다 배우던 세상 몇 개의 그림 (`pictures/`), 몇 iteration 마다 한 판의 영상 (`videos/`, ffmpeg 가 있어야 한다) |
| `src/srf_gym/report.py` | run 이 적는 것: `log.jsonl` (곡선) · `scores.jsonl` (채점마다 세상 하나하나의 값: 구간과 퍼진 모양을 그릴 수 있게) · `measures.json` (좋은 쪽과 글) · 보드와 같은 그래프가 든 `report.html`: 잰 것만 들어 있다. 그림과 영상은 옆의 `pictures/` · `videos/` 에서 보여 주므로, 남에게 줄 때 그 폴더도 함께 준다. 우연으로 날 만한 차이는 비슷으로 적는다 |
| `src/srf_gym/board.py` | 폴더의 모든 run 을 한 화면에 (TensorBoard 처럼): 한눈에 (판정 · 점수 카드 · 바닥 × 배운 횟수 표 · 영상), 실력 분석 (95% 구간 · 바닥마다 · 퍼진 모양 · 세상 하나하나), 배우는 과정 (상 · 벌, 판이 끝난 까닭), 학습 진단 (저절로 살펴본 것), run 끼리 비교, 모든 기록. 그래프마다 읽는 법 · 표 · CSV 가 펼쳐진다. 배우는 동안 저절로 이어 그린다. 읽기만 하고 이 컴퓨터에서만 열린다 |
| `configs/lang/` · `<과제>/lang/` · `src/srf_gym/lang.py` | 화면의 글과 과제가 재는 것의 글: `default.yaml` 은 영어, 번역은 그것을 잇는 파일 하나 (`ko.yaml`). 파일을 더하면 오른쪽 위의 고르개에 말이 하나 는다 (`configs/lang` 은 화면을 다시 빌드한다) |
| `src/board-front/` → `artifacts/board-web/` · `src/report-front/` → `artifacts/report-web/` | 보드와 보고서 (`report.py` 가 값을 넣는 한 장) 의 화면: [Simple Web Component](https://github.com/dooboostore-develop/packages/tree/main/%40dooboostore/simple-web-component) 를 쓴 TypeScript 와, 저마다의 `build.sh` 가 그것으로 만든 것. 빌드한 화면이 저장소에 있어서, 고칠 때만 Node 가 필요하다 |

짜임과 이름은 Isaac Lab 을 따른다 (코드는 베끼지 않았다). 과제는 `PYTHONPATH` 위의 폴더 하나다:

```text
<과제>/__init__.py   register(...)
       env.py  env_cfg.py  agent.py  command.py  reward.py  evaluate.py  lang/
```

```bash
python -m srf_gym.train <과제> --num_envs 1024 env.episode_length_s=20 agent.algorithm.learning_rate=1e-3
python -m srf_gym.train <과제> --picture_interval 60 --picture_envs 4  # 60 초마다 세상 4 개의 그림 한 장. 안 적으면 안 그린다
python -m srf_gym.train <과제> --video_interval 100 --video_envs 1     # iteration 100 번마다 아무 세상이나 골라 한 판의 영상. 안 적으면 안 찍는다
python -m srf_gym.board <과제>/runs                                  # http://127.0.0.1:6006: 모든 run 을 한 화면에, 배우는 동안에도
python -m srf_gym.train <과제> --num_envs 800 agent.device=mps      # 맥: 물리는 CPU, 망은 애플 GPU
python -m srf_gym.evaluate <과제> <model_N.pt 또는 견줄 상대>     # 설정은 그 run 의 params/ 에서
python -m srf_gym.export <model_N.pt> [낼 폴더]
python -m srf_gym.report <run 폴더>
```

run 은 `<과제>/runs/<시각>/`: `checkpoints/` · `params/{env,agent}.yaml` (물려받은 값까지 전부) · `log.jsonl` · `scores.jsonl` · `measures.json` · `report.html` · `policy/` · (켰으면) `pictures/` · `videos/`. 어디서 볼지는 과제가 `env.camera(world)` 로 정한다.

## 카메라를 보고 움직이기 배우기

`DepthCamera` 는 MJCF 의 `<camera>` 자리에서 본다. [examples/cart_camera](examples/cart_camera) 는 카메라로만 보이는 상자 앞에 가서 서는 것을 배운다. 카메라 없는 과제와 다른 것:

```python
eye = DepthCamera(self.world, "eye", 32, 16, groups=(0,), max_range=3.0)
observations = {"policy": [...], "camera": [depth_image(eye)], "critic": [...]}   # 영상은 제 묶음에

obs_groups = {"actor": ["policy", "camera"], "critic": ["policy", "critic"]}      # critic 은 답을 봐도 된다: 배울 때만 쓴다
actor = CnnActorCfg(..., cnn_cfg={"output_channels": [8, 16], "kernel_size": [5, 3], "stride": [2, 2], "activation": "elu"})
```

GPU 없이 62 초 걸렸다. 채점 32 판에서 배운 정책은 모두 상자 10 cm 안에 섰고, 가만히 있으면 16 % 다.

- 뎁스만 있고 색은 없다. 화소 하나가 광선 하나라 그림은 작게 한다.
- 영상은 `policy.onnx` 의 둘째 입력이고 이름은 묶음 이름이다. 정책을 돌리는 srf-examples 의 C++ 코드도 `policy.yaml` 의 `images` 차례대로 영상을 준다.
- 기억이 있는 정책은 입력 `h_in` 과 출력 `h_out` 이 하나씩 더 있다 (`policy.yaml` 의 `memory`): 판을 시작할 때 0, 그 뒤는 앞 걸음의 `h_out` 이다.
- CPU 에서만 확인했다. GPU 에서의 빠르기는 재지 않았다.

## 그림을 보고 배우기

그림에서 물건을 찾는 일은 점수를 모으는 것이 아니라 정답을 따라 하는 것이라 환경이 없다. 과제는 넷만 채우고 나머지는 어느 과제나 같다:

```python
from srf_gym.supervised import SupervisedTrainer

class MyTrainer(SupervisedTrainer):
    def __init__(self, cfg, run):     # cfg: epochs · lr · weight_decay · ema · seed · device + 과제의 값
        super().__init__(cfg, run)
        self.steps = 100              # 한 에폭의 묶음 수
    def make_net(self): ...           # 망
    def batches(self, epoch): ...     # 이 에폭의 묶음들 (DataLoader)
    def loss(self, net, batch): ...   # → 손실, {"이름": 항}
    def evaluate(self, net, epoch): ...  # → 점수 (클수록 좋다), 기록할 {"이름": 값}, 화면에 찍을 말

MyTrainer(cfg, "runs/v1").learn()     # 다시 부르면 마지막 에폭 다음부터 이어 한다
```

torch 만 있으면 된다. RSL-RL 과 MuJoCo 는 부르지 않는다 (`export_onnx` 는 onnxruntime 도). 첫 과제는 [object-detect](https://github.com/dooboostore-robotics/srf-examples/tree/main/examples/rl_recycling/ml/object-detect). 정답을 그리고 고치는 곳은 [data-studio](https://github.com/dooboostore-robotics/data-studio).

물체 찾기는 두 과제가 같이 써서 만들어 두었다: `srf_gym.detect.trainer.DetectorTrainer` 에 망 · 묶음 · 손실이 있다. 과제는 종류의 이름을 적은 `DetectorCfg` 를 주고 `rows` (정답 읽기) · `decode` (망의 출력을 상자로. 서버와 같은 코드) · `evaluate` 를 채운다. [object-detect](https://github.com/dooboostore-robotics/srf-examples/tree/main/examples/rl_recycling/ml/object-detect) 와 [openarm-recycling](https://github.com/dooboostore-robotics/srf-examples/tree/main/tests/openarm-recycling/ml/object-detect) 이 그 둘이다.

## 준비

```bash
./setup.sh <torch · mujoco-warp · onnxruntime 이 이미 깔린 파이썬 3.12 venv>
.venv/bin/python -m unittest discover -s tests
```

`.venv` 를 만들고, 큰 묶음은 그 venv 에서 읽기만 한다 (고치지 않는다). pip 이 torch · MuJoCo · Warp 를 다시 받으려 하면 멈춘다.

`tests/compare_pick.py` 는 C++ 시뮬레이터가 적은 집기 한 번을 다시 돌려 CPU · Warp · 팔 프로파일을 견준다.

## 잰 값

다른 일도 돌던 노트북 (RTX 5060 Laptop 8 GB), 2026-12-23 · 24, `examples/rl_recycling/ml/rl_nav` 의 주행 과제: 세상 1024 개 × 24 걸음, 라이다 360 줄, 물리 2 ms, 행동은 초당 10 번.

| | |
|---|---|
| 배우는 빠르기 (망 · 보상까지) | 가운데값 초당 3,700–3,800 환경 걸음, 가장 빠를 때 4,850, 한 run 의 느린 10 % 는 2,200 |
| 1,500 만 걸음 (610 iteration) | 그 빠르기로 한 시간 조금 넘게 |
| torch 와 ONNX | 1e-4 넘게 다르면 내보내기가 멈춘다 |

다른 과제인 집기는 아직 안 배웠다. 주행 정책이 얼마나 잘하는지는 [rl_nav](https://github.com/dooboostore-robotics/srf-examples/tree/main/examples/rl_recycling/ml/rl_nav).

## License

MIT — [LICENSE](LICENSE).
