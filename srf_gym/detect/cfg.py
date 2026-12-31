import ast
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class DetectorCfg:
    """검출기 학습의 값. 과제는 상속해 name · data · classes 를 정하고 제 값을 더한다. 실행마다 합쳐진 전체가 <run>/params/detector.yaml 에 남는다."""
    name: str = "detector"                                      # 모델 폴더 이름
    # ── 데이터 ──
    data: str = ""                                              # train · val 을 여기서
    classes: list = field(default_factory=list)                 # 종류의 이름, 망이 내는 차례
    one_way: list = field(default_factory=list)                 # 이 종류가 보이는 장은 뒤집지 않는다 (거울상이 다른 것이 되는 태그)
    limit: int = 0                                              # 앞의 N 장만 (0 = 다). 끝까지 도는지 볼 때
    empty: float = 0.4                                          # 정답이 하나도 없는 장은 에폭마다 이만큼만 뽑는다 (배경은 금방 배운다)
    flip: float = 0.5                                           # 좌우 뒤집기 (one_way 가 보이면 안 한다)
    jitter: float = 0.25                                        # 밝기 · 색마다의 배율을 1 ± 이만큼 (데이터에 이미 든 것 위에 조금 더)
    # 진짜 사진과의 거리를 좁히는 것들. 처음 값은 모두 "안 한다"
    zoom: list = field(default_factory=lambda: [1.0, 1.0])      # 키우고 줄이는 배율 (zoom.py)
    patches: int = 0                                            # 가리는 네모를 이만큼까지 (patches.py)
    gamma: list = field(default_factory=lambda: [1.0, 1.0])     # 밝기를 이 거듭제곱으로: 1 보다 작으면 밝게 (여기부터 noise 까지 look.py). 곱하지 않는 까닭: 밝은 곳이 하얗게 날아간다
    hue: float = 0.0                                            # 색상을 한 바퀴의 ± 이만큼
    saturation: list = field(default_factory=lambda: [1.0, 1.0])
    blur: float = 0.0                                           # 가우스 σ (px) 를 이만큼까지
    noise: float = 0.0                                          # 잡음의 σ (0~1 밝기에서) 를 이만큼까지
    min_visible: float = 0.3                                    # zoom · patches 뒤에 이보다 덜 보이는 것은 가르치지 않는다 (배경이라고도 안 한다)
    # ── 망 ── 입력 = 카메라 그대로 640 x 360: 줄이지 않아 먼 것이 덜 뭉개지고, 비율이 같아 각도가 안 틀어진다 (옛 것은 384 x 288)
    width: int = 640
    height: int = 360
    channels: list = field(default_factory=lambda: [32, 48, 96, 160, 224])  # /2 · /4 · /8 · /16 · /32
    deep: int = 3                                               # /32 의 블록 수. 하나면 보는 범위가 400 px 라 화면을 채운 물체의 크기를 못 잰다: 셋이면 655 px
    more: list = field(default_factory=lambda: [0, 0, 0])       # /4 · /8 · /16 에 더 쌓는 블록의 수
    # ── 학습 ──
    epochs: int = 30
    batch: int = 32
    lr: float = 2e-3                                            # AdamW + OneCycle
    weight_decay: float = 1e-4
    ema: float = 0.999                                          # 가중치의 이동 평균. 채점 · 내보내기는 이것으로
    w_size: float = 5.0                                         # 크기 L1 (옛 것과 같다)
    w_giou: float = 2.0                                         # 상자 GIoU: L1 은 작은 물체의 어긋남을 거의 벌하지 않는다
    w_offset: float = 1.0
    w_angle: float = 2.0                                        # (cos 2θ, sin 2θ) 의 제곱 오차. 방향이 없는 것은 (0, 0) 으로 배워 길이가 곧 신뢰도 (L1 은 반 넘는 (0, 0) 에 끌려가 멈춘다)
    w_teacher: float = 0.0                                      # 선생의 종류별 점수 (rows 의 "teacher") 를 가운데 칸에서 닮게. 0 = 안 본다
    workers: int = 6
    val: int = 500                                              # 에폭마다 val 의 앞 N 장으로 채점 (가장 좋은 mAP50-95 가 best.pt)
    seed: int = 0
    device: str = "cuda"

    def save(self, run):
        (run / "params").mkdir(parents=True, exist_ok=True)
        (run / "params/detector.yaml").write_text(yaml.safe_dump(asdict(self), allow_unicode=True, sort_keys=False), encoding="utf-8")

    @classmethod
    def load(cls, changes=(), run=None):
        """changes: 이름=값 들 · run: 지난 실행의 폴더 (그 params 에서 시작). 모르는 이름이나 다른 꼴이면 멈춘다."""
        cfg = cls(**(yaml.safe_load((Path(run) / "params/detector.yaml").read_text(encoding="utf-8")) if run else {}))
        kinds = {f.name: type(getattr(cfg, f.name)) for f in fields(cfg)}
        for change in changes:
            name, _, text = change.partition("=")
            if name not in kinds:
                raise SystemExit(f"모르는 값: {change} (있는 것: {', '.join(kinds)})")
            value = text if kinds[name] is str else ast.literal_eval(text)
            if kinds[name] is float and type(value) is int:
                value = float(value)
            if type(value) is not kinds[name]:
                raise SystemExit(f"{name} 은 {kinds[name].__name__} 이다: {text}")
            setattr(cfg, name, value)
        return cfg
