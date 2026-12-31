import json
from pathlib import Path

import torch

from ..supervised import export_onnx, load_checkpoint
from .net import Net


def export_detector(cfg, run, checkpoint="best.pt", description="CenterNet style network, {run}, epoch {epoch}, val {best:.3f}"):
    """체크포인트 → 서버가 읽는 <run>/models/<이름>/{detector.onnx, classes.json}. → (그 폴더, torch 와 onnx 출력의 가장 큰 차이)"""
    net = Net(len(cfg.classes), cfg.channels, cfg.deep, cfg.more)
    saved = load_checkpoint(net, Path(run) / "checkpoints" / checkpoint)
    folder = Path(run) / "models" / cfg.name
    folder.mkdir(parents=True, exist_ok=True)
    difference = export_onnx(net, torch.rand(1, 3, cfg.height, cfg.width), folder / "detector.onnx", "image", ["heat", "size", "offset", "angle"])
    words = description.format(run=Path(run).resolve().name, epoch=saved["epoch"], best=saved["best"])
    (folder / "classes.json").write_text(json.dumps({"classes": cfg.classes, "width": cfg.width, "height": cfg.height, "format": "centernet", "description": words}, ensure_ascii=False), encoding="utf-8")
    return folder, difference
