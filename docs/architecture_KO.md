[English](architecture.md) · 한국어

# 구조

> **한 줄로**: 파이썬 패키지 하나다. 과제 (이 저장소 밖의 폴더) 가 장면 · 항 · 숫자를 주면, `srf_gym` 이 세상을 여러 벌 돌리고, RSL-RL 로 학습하고, 체크포인트마다 채점하고, C++ 이 읽을 정책 폴더를 쓴다.

## 부분

```mermaid
flowchart LR
    T["과제 폴더<br/>env · command · reward<br/>evaluate · agent"] -- "register" --> TR["Trainer<br/>RSL-RL PPO"]
    TR -- "행동" --> E["BaseEnv"]
    E --> W["WarpWorld (GPU)<br/>또는 CpuWorld"]
    E -- "관측, 보상" --> TR
    TR -- "체크포인트마다" --> EV["BaseEvaluation"]
    EV --> R["report.html"]
    EV --> P["PolicyFolder<br/>onnx + yaml + samples"]
```

| 부분 | 코드 | 하는 일 |
|---|---|---|
| 설정 | `configclass`, `override`, `Task` | 설정은 클래스다. `env.x.y=value` 가 하나를 바꾸고, 모르는 이름이나 틀린 타입이면 멈춘다 |
| 환경 | `BaseEnv`, `ActionSet` · `ObservationGroup` · `RewardSet` · `TerminationSet` · `EventSet` | 모든 세상을 한 걸음 나아가게 한다. 항의 차례가 곧 정책 안 값의 차례다 |
| 세상 | `World` → `WarpWorld`, `CpuWorld` | 같은 MJCF 를 N 벌: `step`, `set_state`, `rays`, `touching`, `field` |
| 학습기 | `Trainer`, `VecEnvAdapter` | RSL-RL `OnPolicyRunner`, 체크포인트, 이어서 하기 |
| 정답으로 배우는 학습기 | `SupervisedTrainer`, `export_onnx` | 보상이 아니라 정답이 있는 과제. 따로 선다: 환경도 RSL-RL 도 안 쓴다 |
| 채점 | `BaseEvaluation` | 세상마다 에피소드 하나, 정책과 견줄 상대에게 똑같이 |
| 내보내기 | `PolicyFolder` | 체크포인트 → 정규화 · 망 · 행동 한계가 안에 든 ONNX |
| 보고서 | `RunLog`, `Report` | `log.jsonl` 과, `report.html` 하나: 인터넷에서 받는 것이 없고, 그림과 영상은 옆 폴더의 것이다 |

## 스레드

파이썬 프로세스 하나, 논리는 스레드 하나다. `WarpWorld` 는 GPU 에서 걷고, `CpuWorld` 는 기본으로 스레드 4 개에서 세상들을 걷게 한다. 뒤에서 도는 것은 없다. 체크포인트를 채점하는 동안 `Trainer` 는 멈춘다.

## 흐름

환경의 한 걸음 (`BaseEnv.step`):

```mermaid
sequenceDiagram
    participant L as 학습기
    participant E as BaseEnv
    participant W as World
    L->>E: step(망의 출력)
    E->>E: 행동: 진짜 단위로 바꾸고 자른다
    loop 행동 하나의 tick 수만큼
        E->>W: apply_action, step
    end
    E->>E: 끝남을 보고, 그다음 보상
    alt terminated 또는 truncated
        E->>W: 그 세상들만 되돌리고 event 를 넣는다
    end
    E-->>L: 관측, 보상, terminated, truncated, log
```

학습과 거기서 나오는 것:

```mermaid
sequenceDiagram
    participant T as python -m srf_gym.train
    participant L as RSL-RL
    participant V as BaseEvaluation
    participant P as PolicyFolder
    T->>T: params/env.yaml, params/agent.yaml 을 쓴다
    T->>V: 견줄 상대를 한 번 채점한다
    loop iteration 마다
        T->>L: 걸음을 모으고 갱신한다
        opt 체크포인트 차례
            L->>V: 이 정책을 채점한다
            V->>P: 내보내고 torch 와 ONNX 를 견준다
            alt 차이가 1e-4 를 넘는다
                P-->>T: 오류, 실행을 멈춘다
            else
                P-->>T: policy/ 와 report.html 을 새것으로 바꾼다
            end
        end
    end
    alt 접촉이나 구속의 자리가 모자란 세상이 있다
        T-->>T: 오류: contacts, constraints 를 늘려라
    end
```

## 정책 폴더

학습이 로봇 프로그램에 넘기는 것이다. 둘이 함께 쓰는 것은 이것뿐이다.

| 파일 | 내용 |
|---|---|
| `policy.onnx` | 입력 `obs` (날것의 관측), 출력 `actions` (진짜 단위, 이미 한계 안) |
| `policy.yaml` | 아래를 본다 |
| `samples.json` | `raw` (센서 값) → `observation` → `action` 12 줄. C++ 쪽이 관측을 만드는 코드를 시험하는 데 쓴다 |

| `policy.yaml` 의 칸 | 타입 | 뜻 |
|---|---|---|
| `format` | int | 1 |
| `task` | string | 환경 설정의 `policy_task`, `nav` 처럼 |
| `rate_hz` | number | 얼마나 자주 돌리나 |
| `observations` | `name`, `size`, `unit` 의 목록 | 입력 차례대로 |
| `actions` | `name`, `size`, `unit`, `limit` 의 목록 | `limit` = 범위의 두 끝 가운데 절댓값이 큰 쪽 |
| `images` | `{name, size, terms, unit}` 의 목록 | 카메라를 보는 정책에만 있다. `size` 는 채널 · 세로 · 가로, `name` 은 ONNX 파일의 입력 이름. 이때는 `samples.json` 에도 `images` 가 있다 |
| `normalization` | `inside_onnx`, `mean`, `std` | 적어 두는 것일 뿐: ONNX 파일이 이미 적용한다 |
| `onnx_sha256` | string | `policy.onnx` 의 것 |
| `trained` | `commit`, `seed`, `steps`, `model_sha256` | 무엇으로, 어느 세상에서 배웠나 |

## 메시지

이 저장소가 정한 메시지는 없고 토픽도 쓰지 않는다. 로봇 쪽은 정책을 쓰는 프로젝트에 있다 ([rl_recycling](https://github.com/dooboostore-robotics/srf-examples/tree/main/examples/rl_recycling)).
