[English](design.md) · 한국어

# srf-gym 설계 (안)

2026-12-23. 할 일과 사용자가 정한 짜임은 [plan.md](plan_KO.md) 에 있다. 0 · 1 단계 (끼우기 · 학습 도구 · examples/rl_recycling 의 앱과 ml/rl_nav) 는 코드가 있다: 지금 모습은 [architecture.md](architecture_KO.md) 와 examples/rl_recycling/README.md. 나머지는 설계이고, 숫자가 코드와 다르면 코드가 맞다.
표시: **잰 것** = 이 PC 에서 돌려 본 숫자, **읽은 것** = 코드 · 문서 원문에서 확인, **추정** = 계산이나 짐작. 표시 없는 가중치 · 폭은 시작값 제안이다.

## 1. 한눈에

- 배우기 = 파이썬 (PyTorch + RSL-RL + mujoco-warp, GPU). 돌리기 = C++ (ONNX Runtime). 둘 사이는 **정책 폴더** 하나로 잇는다.
- 주행 RL = nav2 컨트롤러 플러그인 자리. 집기 RL = **마지막 내려가 집는 구간만** 매 순간 → `arm_servo/joint_target`. 물건 앞까지 · 닫기 · 들고 나르기는 지금의 MoveIt 그대로.
- `examples/recycling-ws` 는 고치지 않는다: 엔진의 노드별 이름 바꾸기 (`Context::Options::remappings`) 로 `follow_path` 와 `move_action` 서버 자리를 넘겨받는다 (6절. `examples/rl_recycling/main.cpp` 가 이렇게 한다).
- 학습 물리는 첫 판에 **단단한 물건**. 연성 물건은 MuJoCo 판이 달라 결과가 다르다 (3절).

## 2. 세 자리와 파일

의존은 한쪽으로만: `examples/rl_recycling/ml/rl_*` (파이썬, 분리수거 전용 학습) → `libs/srf-gym`, `examples/rl_recycling` (C++ 미션) → `libs/*` (처음에는 `examples/recycling-ws` 의 소스를 썼고, 지금은 복사해 와 혼자 선다). 학습과 미션 사이는 정책 폴더 (파일) 뿐이다.

### libs/srf-gym — 도구만 (파이썬 패키지 `srf_gym`)

| 파일 | 클래스 | 뜻 | Isaac Lab 대응 | 첫 판 |
|---|---|---|---|---|
| `src/srf_gym/envs/` | `BaseEnv` · `BaseEnvCfg` · `SceneCfg` | 여러 세상의 reset · step. 행동 → 물리 → 종료 → 보상 → 되돌리기 → 관측 | ManagerBasedRLEnv · InteractiveSceneCfg | O |
| `src/srf_gym/configclass.py` | `configclass` · `MISSING` · `override` | 설정 = 클래스. `env.x.y=값` 으로 덮어쓴다 | configclass · Hydra | O |
| `src/srf_gym/registry.py` | `register` · `Task` | 과제 이름 → 클래스들 | gym.register · load_cfg_from_registry | O |
| `src/srf_gym/agents/base_agent.py` | `BaseAgentCfg` | 학습자 설정 바탕. 빠뜨린 값은 모아서 알린다 | RslRlOnPolicyRunnerCfg | O |
| `src/srf_gym/commands/base_command.py` | `BaseCommand` | 판마다 줄 일 (장면 · 길 · 물건) 을 뽑는다 | CommandTerm | O |
| `src/srf_gym/terms.py` | `ObservationTerm` · `ActionTerm` · `RewardTerm` · `TerminationTerm` · `EventTerm` | 이름 · 함수 · 무게로 적는 항목. 항목마다 값을 따로 기록 | Observation / Action / Reward / Termination / Event Manager | O |
| `src/srf_gym/articulation.py` · `sensors.py` | `Articulation` · `RayCaster` · `ContactSensor` | 관절 · 모터의 자리 · 라이다 · 닿음 | Articulation · RayCaster · ContactSensor | O |
| `src/srf_gym/footprint.py` | `footprint` · `gap` | 로봇의 몸 (모델의 충돌 모양 전부를 바닥에 비춘 다각형) 과 둘레까지의 틈 | 없음 (nav2 의 footprint) | O |
| `src/srf_gym/world.py` | `WarpWorld` · `CpuWorld` | MJCF 하나를 N 개로 돌린다. CPU 는 답 맞추기와 디버그용 | SimulationContext | O |
| `src/srf_gym/train.py` · `rsl_rl.py` | `Trainer` · `VecEnvAdapter` | RSL-RL `OnPolicyRunner` 를 부른다: 체크포인트 · 중간 채점 · 이어 배우기 | isaaclab_rl 의 train.py · RslRlVecEnvWrapper | O |
| `src/srf_gym/evaluate.py` | `BaseEvaluation` | 세상마다 한 판. 정책과 견줄 상대를 같은 자로 | play.py 에 없는 것 | O |
| `src/srf_gym/export.py` | `PolicyFolder` | pt → onnx + policy.yaml, 내보낸 뒤 두 출력을 견준다 | exporter.py | O |
| `src/srf_gym/report.py` | `Report` | `report.html` 한 장 (인터넷에서 받는 것 없음, 그림과 영상은 옆 폴더의 것) | 없음 | O |
| `src/srf_gym/distill.py` | `Teacher` · `Student` 설정 | RSL-RL `Distillation` 을 부른다 | DistillationRunner | 나중 |
| `src/srf_gym/curriculum.py` | `Curriculum` | 성공률에 따라 폭을 넓힌다 | CurriculumManager | 나중 |

- C++ 뼈대 (`include/srf_gym/{env,tasks,vec}` 빈 폴더 · CMakeLists.txt) 는 1 단계에서 치웠다: 파이썬 패키지뿐이다.
- 이름의 결: 파일 · 파라미터는 snake_case, 토픽은 로봇 이름 그대로 (`joint_states`, `scan`, `cmd_vel`).

### examples/rl_recycling/ml/rl_nav · examples/rl_recycling/ml/rl_pick — 배우는 프로젝트

```text
examples/rl_recycling/ml/
  robot_cfg.py      두 과제가 같이 쓰는 로봇의 숫자
  run-*.sh          실행 넷 (srf_gym 을 부르는 얇은 것)
  rl_pick/
    __init__.py     등록
    env.py          관측 · 행동 · 종료 · 흔들기      env_cfg.py  그 숫자 전부
    command.py      판마다 줄 일                    reward.py   보상 항
    agent.py        학습자 (PPO) 값                 evaluate.py 재는 것 · 견줄 상대
    runs/<시각>/    checkpoints/*.pt · params/ · report.html · policy/   (git 에 안 넣음)
```

### examples/rl_recycling — 미션

| 파일 | 클래스 | 뜻 |
|---|---|---|
| `main.cpp` | — | 세상 + 엔진 (`engine/` · `simulator/`, recycling-ws 에서 복사) + 아래 노드 |
| `policy/policy_folder.{hpp,cpp}` | `PolicyFolder` | policy.yaml 검사 + ONNX Runtime |
| `controllers/rl_nav_controller.*` | `RlNavController : NavControllerPlugin` | 주행 정책. 대체 = RPP |
| `nodes/rl_pick_node.*` | `RlPickNode` | 집기 정책. `move_action` 을 받아 내리기만 정책으로 하고 나머지는 원래 MoveIt 에 넘긴다 |
| `trial.cpp` · `trial.sh` · `pick_report.py` | — | 같은 씨로 원본 · 끔 · 켬을 돌리고 센다 |
| `configs/rl_recycling.yaml` | — | 켜기 · 정책 폴더 경로 |

주행 플러그인의 모양 (켜기 · 대체 컨트롤러 · 까닭 진단) 은 이미 있는 `examples/default-ws/engine/nodes/rl_nav` 를 본으로 한다.

### 가져올 것과 뺄 것 (읽은 것)

| 출처 | 가져온다 | 뺀다 · 까닭 |
|---|---|---|
| Isaac Lab 6.1 (BSD-3) | 매니저 나눔, step 차례, 보상 항목별 기록, 설정 클래스 · 등록 · 덮어쓰기의 모양 | Isaac Sim · USD · Hydra 패키지 · 장면 관리: 우리 세상은 MJCF 하나. 코드는 베끼지 않고 모양만. mimic 부분은 라이선스가 달라 안 본다 |
| RSL-RL 5.4.1 (BSD-3) | PPO · Distillation · 체크포인트 · ONNX 내보내기를 **그대로 의존** (4,710 줄) | PPO 를 새로 짜는 것 |
| Gymnasium | `terminated` / `truncated` 를 나누는 뜻 (시간 초과는 truncated) | 패키지 의존: RSL-RL 은 `VecEnv` 를 쓴다 |

견준 다른 길: 지금 C++ 세상을 그대로 학습 환경으로 쓰기. 물리 차이가 0 이라 가장 정직하지만 4 코어에서 초당 621–891 걸음이라 집기 학습이 하루를 넘는다 (4절). 그래서 **평가용**으로만 쓴다.

## 3. 물리는 한 모델에서

**길**: C++ (`RecyclingWorld` + `WafflePiArm`) 가 mjSpec 으로 지은 세상을 `mj_saveXML` 로 내보내고 파이썬이 읽는다. 손으로 쓴 두 번째 모델은 만들지 않는다. truth 도 같은 로봇 클래스에 물리값만 다르게 준 것이라 근원이 같다.

**잰 것**: 세상 하나, 캔 집기 한 번 (6.5 s) 의 같은 모터 명령을 넣고 캔 자리를 C++ 3.3.0 과 견줌.

| 물건 | 돌린 곳 | 닫기 전 (3.5 s) 차이 | 끝 차이 | 캔이 올라간 높이 (C++) |
|---|---|---|---|---|
| 단단함 | CPU 3.11 | 0.02 mm | 0.7 mm | 8.1 cm (8.1) |
| 단단함 | CPU 3.11, noslip 끔 | 0.03 mm | 2.8 mm | 8.1 cm (8.1) |
| 단단함 | warp, noslip 끔 | 0.05 mm | 0.2–2.4 mm | 8.1 cm (8.1) |
| **연성** | CPU 3.11 | 0.07 mm | **43 mm** | **8.1 cm (3.9)** |
| **연성** | warp, noslip 끔 | 0.25 mm | **43 mm** | **8.1 cm (3.9)** |

- **warp 는 같은 입력에도 세상끼리 갈라진다**: 단단함에서 끝 자리가 가장 멀리 6.7–10.9 mm 벌어졌다 (64–1024 개). 위 표의 0.2–2.4 mm 는 그 가운데 0번 세상이다. 연성은 0.1–0.2 mm, 물건 없는 주행은 0. 닫기 전까지는 모든 세상이 0.05 mm 안이고, 1024 개가 **다 들렸다** (두 번 돌려 두 번 다).
- 연성 차이의 까닭: 같은 XML 을 3.3.0 으로 다시 읽으면 3.3 cm 로 C++ 쪽과 비슷하고, 3.11 에 찌그러짐 규칙을 넣어도 8.1 cm 그대로였다. 그러니 저장이나 규칙이 아니라 **MuJoCo 판 (3.3.0 → 3.11) 의 flex 처리 차이**로 보인다. 다만 3.11 이 읽게 붙인 `dof="trilinear"` 가 3.3.0 의 뜻과 똑같은지는 가르지 못했다 (집기 한 번으로 본 것이다).
- 결정: 첫 판은 `SRF_RECYCLING_WS_SOFT_ITEMS=0` 으로 배운다. 미션은 두 물건 모두에서 재고 차이를 보고한다. **단단한 데서 배운 집기는 연성 미션에서 미끄러질 수 있다.**

넘기는 데 손볼 것 (1–4 는 잰 것):
1. 저장한 XML 에 이름 없는 `<default/>` 가 남아 파이썬이 거절한다 → 그 줄을 지운다.
2. 연성 물건은 `<flex>` 에 `dof="trilinear"` 를 붙여야 3.11 이 읽는다.
3. mujoco-warp 3.11 은 noslip 을 거절한다 (`noslip solver not implemented`) → 0 으로. 타원 마찰 · impratio 10 · implicitfast · MULTICCD · 메시 · 연성은 받았다. 원기둥–상자 · 원기둥–메시는 접촉이 하나뿐이라는 경고가 난다 (바퀴 · 상자 모서리에서 볼 것).
4. `njmax` 를 넉넉히. 기본값은 넘쳤고, 한 번은 NaN 이 났다. 160 (단단함) 이면 넘침 0. 학습은 넘친 세상을 세고 되돌린다.
5. **MJCF 에 없는 것** (읽은 것): 팔 모터의 속도 · 가속 프로파일, ArmServo 의 `servo_step`, 자기 충돌 검사는 C++ 에 있다. torch 로 다시 짜고, C++ 이 적은 명령–자리 기록과 맞는지 시험한다.
6. 물건 모양은 세상마다 `geom_dataid` 로, 상자 · 벽 자리는 `geom_pos` 로 바꿀 수 있게 열려 있다 (읽은 것, 안 해 봄).

## 4. 속도와 학습 시간

**잰 것**: 2 ms 물리 걸음. "환경 걸음" = 20 Hz (물리 25 번). GPU 는 RTX 5060 Laptop 8 GB. 그때 다른 프로그램이 GPU 를 60–75 % 쓰고 있었고 CPU load 는 9–20 이라 **아래쪽 값**이다. 보상 · 되돌리기 · 신경망 · 라이다 광선 시간은 GPU 표에 없다.

| 모델 | 돌린 곳 | 물리 걸음/s | 환경 걸음/s | GPU 메모리 |
|---|---|---|---|---|
| 연성 (지금 미션) | C++ 세상 전체, 1 코어 | 5,339 | 214 | — |
| 연성 | C++ mj_step, 1 / 4 코어 | 6,003 / 15,529 | 240 / 621 | — |
| 단단함 | C++ mj_step, 1 / 4 코어 | 8,466 / 22,283 | 339 / 891 | — |
| 단단함 | warp 64 / 256 | 50,877 / 147,903 | 2,035 / 5,916 | 222 / 350 MiB |
| 단단함 | warp **1024** / 2048 | **258,686** / 259,803 | **10,347** / 10,392 | 958 / 1,758 MiB |
| 연성 | warp 64 / 256 | 29,693 / 59,164 | 1,188 / 2,367 | 258 / 546 MiB |
| 주행용 (물건 뺌) | warp 256 / 1024 / 2048 | 518,711 / 868,207 / 881,695 | 20,748 / 34,728 / 35,268 | 314 / 794 / 1,466 MiB |

CPU 와 warp 1024 (단단함) 는 세 번 재서 가운데값, 나머지 warp 는 한 번. 라이다 36 줄을 더해도 CPU 속도 차이는 실행끼리의 흔들림보다 작았다. 주행용은 바퀴가 선 채로 쟀다. **1024 개에서 더 늘려도 거의 빨라지지 않는다.**

**학습 시간 (추정, 물리만)**

| 과제 | 걸음 수 · 근거 | 시간 |
|---|---|---|
| 집기 | 9,830 만 (Isaac Lab reach: 4096 × 24 × 1000) – 1 억 4,750 만 (lift: 4096 × 24 × 1500) | GPU 2.6–4.0 시간. CPU 4 코어면 31–46 시간 |
| 주행 | 5,000 만 으로 잡음 (우리 과제의 근거는 **없다**), 10 Hz = 초당 17,600 걸음 | GPU 0.8 시간 |

**진짜 학습 속도 (1 단계에서 잼, 2026-12-23)**: 주행 1024 세상 × 24 걸음, 라이다 360 줄 · 보상 · 되돌리기 · 신경망까지 초당 가운데값 2,136 걸음, 가장 빠를 때 4,355 (GPU 를 다른 프로그램과 나눠 썼다, load 12–26). 물리만 잰 17,600 의 1/8–1/4. 신경망은 3 % 도 안 되고 거의 다 세상 돌리기다.
그러면 주행 5,000 만 걸음은 **3.2–6.5 시간** (0.8 이 아니라). 다만 100 iteration (246 만 걸음, 21 분) 에서 이미 고르기 장면의 83 % 에 도착했다. 집기는 아직 재지 않았다.

**논문 · 예제 숫자 (원문에서 읽은 것만)**

| 출처 | 과제 | 숫자 |
|---|---|---|
| MuJoCo Playground (arXiv 2502.08844) | Franka 큐브 집기 (영상) | 행동 3 (y · z · 집게), 15 Hz, RTX 4090 한 장 10 분, 실물 12 / 12. 집게 지연을 250 ms 까지 흔듦 |
| 같은 논문 | LEAP 손 돌리기 | 8192 환경, 2 억 + 1 억 걸음, 20 Hz, 물체 자리 잡음 2 cm · 0.1 rad |
| ClutterDexGrasp (arXiv 2506.14317) | 손 집기, teacher → student | teacher [1024, 512, 256], 실물 15 Hz, 83.9 % (167 번) |
| 해변 청소 주행 (Appl. Sci. 2025, 15, 10719) | 차동 바퀴, 라이다 36 칸 | 관측 41, 60 만 걸음 약 3 시간 (RTX 3060), 도착 +200 · 충돌 −150 |
| Isaac Lab 6.1 예제 | lift / anymal 주행 | [256, 128, 64] · 1500 iter / [128, 128] · 8 걸음 × 1500 iter |

TurtleBot3 급 팔에 PPO 로 집기를 가르친 논문은 찾지 못했다. 가장 가까운 것은 Playground 의 큐브 집기다.

## 5. 과제

아래 표는 설계 때의 값이다. 지금 값은 과제의 `env.py` · `env_cfg.py` · `reward.py` 에 있다.

관측은 진짜 로봇에서도 얻는 것만. 시뮬의 답은 critic (첫 판) 과 teacher (나중) 만 본다.

### examples/rl_recycling/ml/rl_nav (10 Hz, 행동은 다음 걸음까지 유지)

| 무엇 | 정의 |
|---|---|
| 관측 59 | 길 앞쪽 점 5 개 (x, y, 0.30 m 간격, base_link, m) 10 · 라이다 (`scan`) 36 칸 최솟값 (m, 3.5 까지) 36 · 지금 v, w (`odom`) 2 · 자이로 z (`imu`, rad/s) 1 · 앞 행동 2 개 4 · 목표까지 거리 (m) 와 방향 sin · cos 3 · 도착 자세 차이 sin · cos 2 · 팔이 물건을 들었나 1 |
| 행동 2 | v [−0.05, 0.26] m/s, w [−1.0, 1.0] rad/s → 컨트롤러 결과 → `cmd_vel_nav` |
| critic 만 | 참 자세 · 참 속도 · 가장 가까운 벽 거리 · 물리값 |
| 보상 | 길 따라 나아간 거리 +10/m · 길에서 벗어남 −1/m · 벽 · 상자에 0.05 m 안 −1 · 닿음 −20 · 행동 변화 −0.05 · 도착 +20 |
| 종료 | 닿음 (terminated) · 도착 0.20 m, 0.35 rad (terminated) · 30 s (truncated) |
| 흔들기 | 상자 1–3 개 자리, 시작 자세, 길 (지금 계획기가 낸 길을 모아 씀), 바퀴 마찰 · 모터 · 무게, 라이다 잡음 1 cm · 빠짐, 지연 0–100 ms, 위치 추정 오차 |

뒤에 붙는 velocity_smoother (0.5 m/s², 2.0 rad/s²) 와 collision_monitor 는 학습 환경에도 넣는다. 안 넣으면 배운 것과 다르게 움직인다.
**걸림**: recycling-ws 는 기본이 카메라만 (`SRF_RECYCLING_WS_SLAM_SENSORS=camera`) 이라 `scan` 도 collision_monitor 도 없다. 비교는 끔 · 켬 **모두** `lidar+camera` 로 한다 (정할 것 1).

### examples/rl_recycling/ml/rl_pick (20 Hz)

손이 물건 위 8 cm (`pre_grasp_m`) 에 온 때부터 **닫을 자리에 설 때까지**. 최대 6 s. 닫기 · 들기는 미션이 지금처럼 MoveIt 으로 한다.

| 무엇 | 정의 |
|---|---|
| 관측 15 | 관절 4 (`joint_states`, rad) · 집게 위치 1 (m) · 쥘 자리 − 손끝 3 (base_link, m) · 손끝 숙임 1 (rad) · 물건 자리를 마지막으로 본 뒤 지난 시간 1 (s) · 앞 행동 5 |
| 행동 5 | 관절 목표 변화 4 (±0.05 rad/걸음 = 1.0 rad/s, ArmServo 한도와 같음) · "이제 닫아라" 1 (0 보다 크면 정책이 끝나고 미션이 닫는다) |
| critic 만 | 물건 참 자세 · 속도 · 손가락 접촉 힘 · 무게 · 마찰 |
| 보상 | 손끝–물건 거리를 줄인 만큼 +5/m · 끝낸 뒤 닫고 들어서 5 cm 들림 +20 · 물건을 밀어낸 거리 −5/m · 바닥 · 몸 닿음 −1 · 행동 변화 −0.01 |
| 종료 | "닫아라" 뒤 들기 채점까지 · 물건이 15 cm 넘게 밀림 · 넘어짐 · 6 s (truncated) |
| 흔들기 | 물건 셋의 모양 · 무게 · 마찰, 서고 누움, 자리, **자리 오차** (캔 1 cm, 페트 2.4 cm: `pick.cpp` 주석에 적힌 값), 자리 갱신이 끊기는 때, 집게 지연 0–250 ms, 팔 물리값 |

- 학습에서는 "닫아라" 뒤에 정해진 닫기 · 들기 동작을 붙여 "정말 쥐었나" 를 채점한다.
- 쥘 자리는 처음에는 미션이 준 내리기 목표, 그 뒤 새로 본 자리가 오면 그만큼 옮긴다.
- 흔드는 폭은 srf-twin 이 잰 불확실도에서 가져온다. 아직 없으면 `robot_physics.hpp` 의 spread 를 쓴다. truth 의 숨긴 값은 보지 않는다.
- 망은 둘 다 [256, 128, 64] ELU 로 시작 (Isaac Lab lift 와 같음).

**가장 큰 의문**: 매 순간 고치려면 물건 자리도 매 순간 와야 한다. 미션이 주는 것은 시작할 때 한 번이고, 매 장 나오는 것은 `object_detector/shapes` 다. 손목 카메라라 마지막 몇 cm 에서 물건이 손에 가리거나 최소 거리보다 가까울 수 있다. **그때도 자리가 오는지 재지 않았다.** 안 오면 정책이 고칠 수 있는 것은 팔의 오차뿐이고 물건이 밀린 것은 모른다. 2단계에서 잰다.

## 6. 미션에 끼우기

### 지금 코드 (읽은 것)

| 자리 | 사실 |
|---|---|
| 팔 계획기 | `engine.cpp:286` `srf_moveit/CartesianPlanner` 고정. **"끔" 의 기준** |
| 주행 | RPP 고정 (`engine.cpp:429-464`), 밖에서 넣는 자리 없음 |
| `ArmServoNode` | **이미 만들어져 돈다** (`engine.cpp:246`). 화면 서보 · 주행 중 물체 보기 (`track.cpp`, `drive_track.cpp`) 가 `arm_servo/joint_target` 을 쓴다. 집기는 안 쓴다 |
| 집기 | `skill_pick_depth` 한 함수가 위로 · 내리기 · 닫기 · 들기를 차례로 부른다. 각각 따로 `move_action` goal 이라 **밖에서 하나만 가로챌 수 있다**. 넷을 통째로 바꾸는 `vla_pick` 액션도 있다 |

### ArmServo 에 정책을 물리면

| 항목 | 지금 | 뜻 |
|---|---|---|
| 입력 | `JointState` joint1–4 목표 | 정책 행동 (지금 관절 + 변화) 과 **맞는다** |
| 한도 | 1.0 rad/s · 4.0 rad/s² (실행 중 바꿀 수 있음), 100 Hz | 20 Hz 목표를 부드럽게 잇는다. MoveIt 의 집기는 0.35 rad/s × 배율 2–3 이라 비슷하다 |
| 끊김 | `input_timeout` 0.5 s 뒤 감속해 서고 놓는다 | 정책이 죽으면 선다. 안전 쪽 |
| mux | servo 40 > moveit 10, 풀림 0.5 s | 집는 동안 이긴다. **끝나고 MoveIt 이 받기까지 1.0–1.1 s** 걸린다 |
| **집게** | 넘긴 집게 값은 버리고 마지막 명령값을 되풀이 | **정책이 이 토픽만으로는 못 닫는다.** 첫 판은 미션이 닫으므로 괜찮다 |
| 충돌 · 바닥 | 검사 없음. 관절 한도는 ±180° | 정책 노드가 다음 자세의 손끝 높이와 자기 충돌을 보고 막아야 한다 |

나중에 정책이 스스로 닫게 하려면 `ArmServoNode` 가 `joint_target` 에 온 `gripper_joint` 도 받게 한다 (srf-manipulation 몇 줄).

### 끼우는 법: recycling-ws 를 고치지 않고

같은 이름의 서버를 둘 만들면 엔진이 거절한다. 그래서 **노드 하나에만 거는 이름 바꾸기**로 원래 것을 비킨다. 이것은 서버를 노드로 만들었을 때만 걸린다: `move_group` 과 `controller_server` 는 그렇다. `vla_pilot` 은 Context 로 만들어 **안 걸린다** (`vla_pilot_node.cpp:155`).

- **집기**: `move_group` 노드의 `move_action` → `move_action_base`. `RlPickNode` 가 `move_action` 을 받는다.
  - 모든 goal 을 그대로 `move_action_base` 로 넘긴다. **내리기 goal 하나만** 정책이 한다: 바로 앞 goal 이 "집게 열기 (0.0175) 로 위에" 이고 이번이 같은 x · y 에서 8 cm 아래, 집게 유지 (−1) 일 때. 다른 기술 (치우기 · 자리 바꾸기) 은 위로 갈 때 집게를 닫고 가서 이 모양과 겹치지 않는다. 값은 미션 정책에서 읽는다.
  - 정책이 끝나면 ArmServo 가 놓을 때까지 기다린 뒤 (`input_timeout` 0.5 + mux 0.5, 앞의 것은 실행 중 줄일 수 있다) 성공으로 답한다. 이 시간은 비교의 "시간" 에 들어간다.
  - 좋은 점: 서는 자리 · 위로 가기 · 닫기 · 들기 · 쥠 확인이 끔 · 켬에서 **똑같다**. 다른 것은 내리기뿐이라 비교가 깨끗하다.
  - 약한 점: goal 의 모양으로 알아보는 것이라 미션이 집기 차례를 바꾸면 안 걸린다. 가로챈 횟수를 세서 집기 시도 수와 다르면 시험이 실패하게 한다.
- **`vla_pick` 길을 안 고른 까닭**: recycling-ws 한 줄 (`context` → `*this`) 을 고쳐야 하고, 끝내기 · 재시도 규칙이 끔과 달라 (3 번 시도, 못 쥐면 스크립트) 비교가 섞인다.
- **주행**: 엔진 `controller_server` 의 `follow_path` → `follow_path_base`. 우리 `ControllerServerNode` (registry 에 `RlNavController` 등록) 가 `follow_path` 를 받는다. RPP 파라미터는 원래 노드에서 읽어 와 같게 한다. `bt_navigator` 는 이름 그대로 부른다.
- 이 길이 막히면: `EngineOptions` 에 컨트롤러 registry 와 플러그인 이름을 받는 몇 줄 (기본값 = 지금). recycling-ws 변경이라 먼저 묻는다.

### 견줄 안 (집기)

| 안 | 좋은 점 | 나쁜 점 | 판단 |
|---|---|---|---|
| **제어 자리: 집는 구간만 → ArmServo** | 실제 관절을 보며 고친다. 자리가 새로 오면 따라간다. 있는 노드를 쓴다 | 충돌 검사를 따로 챙김. 놓고 넘기는 데 1 s | **기본안** |
| 계획기 자리: 정책을 모델 안에서 끝까지 굴려 궤적으로 | 실행 전에 통째로 검사 | 실행 중 못 고침. 요청에 물건 자리가 없고 플러그인 하나를 모든 팔 동작이 탄다 | 견줄 때만 |
| 새 ros2_control 컨트롤러 | 표준 자리 | mux · 한도를 새로 만들어야 함 | 안 함 |

## 7. 정책 폴더와 켜기 · 끄기

```yaml
# policy.yaml (policy.onnx 옆)
format: 1
task: pick                     # nav | pick
rate_hz: 20.0
observations: [{name: joint_position, size: 4, unit: rad}, ...]   # 차례 = 입력 차례
actions: [{name: joint_delta, size: 4, unit: rad, limit: 0.05}, {name: finish, size: 1}]
normalization: {inside_onnx: true, mean: [...], std: [...]}       # 기록 · 검사용. C++ 은 다시 곱하지 않는다
onnx_sha256: ...
trained: {commit: ..., seed: ..., steps: ..., model_sha256: ...}  # model_sha256 = 배운 세상 (MJCF) 의 내용. 메시는 경로 대신 파일 내용으로 넣어 PC 가 달라도 같다
```

- `limit` 은 범위의 두 끝 가운데 절댓값이 큰 쪽이다 (주행 v 는 0.26). 진짜 범위 (v 는 −0.05 … 0.26) 로 자르는 것은 onnx 안에서 한다.
- `samples.json`: 견본 몇 줄 `[{raw, observation, action}, ...]`. raw 는 센서 원본값 (주행: `pose` · `path` · `goal` 은 map 기준, `scan` 360 줄 (빈 줄 null), `odom` [v, w], `imu` z, `previous_actions` [바로 앞, 그 앞], `holding`). C++ 시험은 raw 로 관측을 만들어 observation 과, 그 관측을 onnx 에 넣어 action 과 견준다 (차이 1e-4 안). 이렇게 하면 관측을 만드는 코드가 틀려도 드러난다.

- 켤 때 검사: 형식 · 과제 · 이름 · 차례 · 크기 · 주기 · onnx 입출력 크기 · 해시. 하나라도 어긋나면 **켜지 않고** 까닭을 로그와 진단에 낸다. 크기를 거꾸로 짐작하거나 "없으면 첫 모델" 은 하지 않는다.
- 주행: 파라미터 `enable` (실행 중 `set_parameters`). 다음 틱부터 바뀌고 끄면 계산도 멈춘다. 정책이 없거나 틀리면 RPP.
- 집기: `RlPickNode` 의 파라미터 `enable`. 끄면 모든 goal 을 그대로 넘긴다 = 지금의 CartesianPlanner. **다음 내리기부터** 바뀐다. 정책이 없거나 틀리면 넘기고 알린다.
- 도는 중 관측이 0.35 s 넘게 낡거나 출력이 NaN 이면: 주행은 RPP 로 넘기고, 집기는 멈추고 실패로 끝낸다. 넘긴 횟수를 세서 비교 표에 적는다.
- 속도 한도 · twist_mux · collision_monitor · ArmServo 한도는 정책 바깥 그대로.

**ONNX 내보내기 (잰 것)**: Isaac Sim 의 파이썬은 `Module onnx is not installed` / `No module named 'onnxscript'` 로 실패. Isaac Lab 6.1 의 파이썬에서는 되고 torch 와 차이 6e-8. 새 학습 환경에 받아야 할 것 (깐 크기): onnx 81 MB · ml_dtypes 24 MB · onnxscript 6.9 MB · tensordict 5.0 MB · onnx_ir 1.6 MB · rsl_rl 0.7 MB, 그리고 protobuf (크기 안 잼).

## 8. 비교

네 조건: 끔 / 주행만 / 집기만 / 둘 다. 같은 씨, 같은 센서 설정, **truth 로봇** (분리수거 세상 + 물리값을 숨긴 로봇).

- 지금 truth 로봇 `VariedTurtleBot` 은 `kind()` 가 달라 분리수거 채점이 로봇을 못 찾는다. `WafflePiArm` 이 더하는 것은 kind · 반지름 · 자세 상수뿐이고 손목 카메라 같은 부품은 URDF 에 있다. 그래서 `examples/rl_recycling` 에 kind 와 반지름을 맞춘 하위 클래스를 두고 recycling-ws URDF 를 준다 (컴파일해 보지 않음).
- 재는 것: 통에 맞게 넣은 수 (주 지표) · 집기 성공 / 시도 · 상자 · 벽 닿음 (`recycling/truth` collisions) · 시간 · 실패 까닭 · 대체로 넘어간 횟수.
- 씨 나눔: 학습 1–999, 고르기 1000–1099, **마지막 비교 2000 부터 (한 번만)**. 고르기에 쓴 씨로 성적을 말하지 않는다.
- 먼저 **끔 대 끔**: 원래 recycling-ws 앱과 우리 앱의 끔이 같은 성적인지. 다르면 비교가 뜻이 없다.

몇 번이면 말할 수 있나 (두 쪽 5 %, 검정력 80 %, 같은 씨 짝 비교, 계산):

| 기본 → 배운 것 | 필요한 짝 (상관 0 / 0.3) |
|---|---|
| 55 % → 65 % | 379 / 267 |
| 55 % → 75 % | 91 / 66 |
| 55 % → 85 % | 39 / 29 |

55 % 는 코드 주석의 집기 벤치 (진실값 자리, 120 번에 연성 61 · 단단함 66) 에서 가져왔다. truth 의 기본 성적은 **아직 모른다**. 그래서 판정은 집기 한 번 · 배달 한 번 단위로 **100 짝**, 온 미션은 조건마다 10 씨로 확인만. 미션 하나가 길면 30 분 (시험 도구의 제한) 이라 4 × 10 은 길면 20 시간이다.

## 9. report.html

보드와 같은 화면을 run 하나만, 파일 한 장으로 (`window.REPORT`): 한눈에 · 실력 분석 · 배우는 과정 · 학습 진단 · 모든 기록. 학습 곡선 (보상 · 성공률 · 길이) · 행동이 끝 값에 붙었나 (흔들기 std · 출력 크기 · 끝 값의 몫 · 명령 변화: 과제가 고르지 않아도 늘) · 보상 항목별 곡선 · 중간 채점 (95% 구간, 바닥마다, 세상 하나하나) · 기본 정책과 견주기 · 넘침과 NaN 수 · 초당 걸음 · 설정 전체 (`params/{env,agent}.yaml` 과 같다) · 커밋 · 씨 · 모델 해시. 토큰 · 주소 · 사용자 이름 · 홈 경로는 넣지 않는다 (경로는 저장소 기준으로).

## 10. 단계와 합격선

| 단계 | 하는 것 | 합격 |
|---|---|---|
| 0 끼우기 | 정책 없이 `examples/rl_recycling` 을 띄우고 이름 바꾸기로 자리를 넘겨받음. 내리기를 정책 대신 단순한 직선으로 ArmServo 에 내 봄 | 끔 = 원래 앱 (집기 30 짝에서 성공 수 차이 3 안, 거친 확인). 직선 내리기로 끝까지 한 번 |
| 1 도구 | srf-gym 첫 판, 주행 100 iteration | 같은 씨 = 같은 결과 (CPU). CPU · warp: 닫기 전 캔 자리 차이 1 mm 안, 들림 여부는 warp 세상의 95 % 이상이 CPU 와 같음. 팔 프로파일 재현 오차 0.01 rad 안. 진짜 학습 속도를 적음 |
| 2 자리 재기 | 손이 내려가는 동안 `object_detector/shapes` 가 오는지 | 손끝 8 → 0 cm 에서 새 자리가 오는 비율 · 오차 표. 안 오면 사용자와 다시 정함 |
| 3 주행 | 학습 → onnx → 미션 | 고르기 씨 100 짝에서 도착률이 RPP 보다 낮지 않고 닿음이 많지 않음 |
| 4 집기 | 학습 → onnx → 미션 | 단단함에서 기본 +20 %p (100 짝). 연성 · truth 에서 기본보다 낮지 않음 |
| 5 비교 | 네 조건, 새 씨 | 표와 보고서. **못 이기면 그렇게 적고 기본은 끔** |

**자리가 틀리거나 밀릴 때의 시험**: 손이 물건 위에 온 뒤 `sim/edit` 으로 물건을 0 · 1 · 2 · 3 cm 옮긴다. 끔과 켬의 성공률 곡선을 견준다. 매 순간 고치는 값어치는 여기서 가장 잘 드러난다. 1 cm (캔) 와 2.4 cm (페트) 에서 켬이 끔보다 낮으면 제어 자리로 둔 까닭이 없으니 관측부터 다시 본다. 계획기 자리 안을 견줄 때도 같은 곡선을 쓴다.

첫 학습은 주행이다 (물리가 단순하고 물건 자리 문제가 없어 학습 → onnx → 미션을 가장 빨리 한 번 끝까지 간다). 집기 끼우기와 자리 재기는 위험을 일찍 보려고 앞에 둔다.

## 11. 위험 (큰 것부터)

1. 내려가는 동안 물건 자리가 안 올 수 있다. 그러면 집기 RL 의 이득이 작다 (2단계).
2. 연성 물건: 배우는 물리와 미션 물리가 다르다 (8.1 대 3.9 cm). 단단한 데서 이겨도 미션에서 질 수 있다.
3. 라이다가 기본으로 꺼져 있어 비교 설정이 지금 examples 의 기본과 다르다.
4. 이름 바꾸기로 자리 넘겨받기는 코드로만 확인했다. 막히면 recycling-ws 를 몇 줄 고쳐야 한다. 내리기를 goal 모양으로 알아보는 것도 깨지기 쉽다.
5. 집기의 진짜 학습 시간은 모른다 (주행은 4절에 잰 값). GPU 를 다른 일과 나눠 쓴다.

## 12. 같이 정할 것

1. **비교할 때 라이다를 켤까?** 추천: 끔 · 켬 모두 `lidar+camera`. 카메라만이면 뒤와 옆을 못 보고 collision_monitor 도 없다.
2. **연성 물건을 어떻게?** 추천: 단단함으로 배우고 둘 다에서 잰다. 대안: 미션 시뮬의 MuJoCo 를 3.11 로 올려 맞춘다 (지금 집기 성적이 바뀐다).
3. **집게를 누가 닫을까?** 추천: 첫 판은 미션이 지금처럼 닫고, 정책은 내리기와 "닫을 때" 만 정한다. 정책이 직접 닫으려면 `ArmServoNode` 를 몇 줄 고친다.
4. **학습용 파이썬 환경을 새로 만들까?** 추천: `libs/srf-gym` 용 venv 하나, 7절의 것을 받는다. 남의 Isaac Lab 환경에 기대지 않는다.
