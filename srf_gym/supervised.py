"""정답을 보고 배우기 (물체 찾기 같은 이미지 학습): 환경 · 행동 · 보상이 없다. 강화학습 묶음 (RSL-RL · MuJoCo) 을 부르지 않는다.
과제는 SupervisedTrainer 를 상속해 넷을 채운다: make_net · batches · loss · evaluate. 에폭 돌리기 · 이동 평균 · 체크포인트 · 이어 배우기 · 기록은 여기서 한다.

run 폴더: checkpoints/last.pt (이어 배울 것 전부) · best.pt (채점이 가장 좋았던 이동 평균) · log.jsonl (srf_gym.report 가 읽는다)."""
import json
import math
import os
import random
import time
from pathlib import Path

import torch
from torch.optim.swa_utils import AveragedModel

from .report import log_line


def moving_average(decay):
    """처음엔 짧게, 갈수록 decay 까지 길게 평균한다: 늘 decay 면 몇천 걸음 동안 처음의 무작위 가중치가 남아 채점이 0 이 된다."""
    def update(mean, now, count):
        keep = min(decay, (1 + int(count)) / (10 + int(count)))
        if mean[0].is_floating_point():
            torch._foreach_lerp_(mean, now, 1 - keep)
        else:  # BatchNorm 이 센 걸음 수
            for a, b in zip(mean, now):
                a.copy_(b)
    return update


class SupervisedTrainer:
    """cfg 에서 읽는 이름: epochs · lr · weight_decay · ema · seed · device. 나머지는 과제의 것이다."""

    steps = 0  # 한 에폭의 묶음 수. __init__ 에서 정한다
    clip = 10.0  # 기울기의 크기를 여기서 자른다

    def __init__(self, cfg, run):
        """과제는 super().__init__ 을 먼저 부르고 (난수의 씨) 데이터를 읽어 self.steps 를 정한다."""
        self.cfg, self.run = cfg, Path(run)
        torch.set_num_threads(4)
        random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        torch.backends.cudnn.benchmark = True

    # ── 과제가 채운다 ──

    def make_net(self):
        raise NotImplementedError

    def batches(self, epoch):
        """이 에폭의 묶음들 (DataLoader). 부르기 전에 random 의 씨가 에폭마다 다르게 심긴다."""
        raise NotImplementedError

    def loss(self, net, batch):
        """→ (더한 손실, {항의 이름: 값}). 망은 self.autocast() 안에서 부른다."""
        raise NotImplementedError

    def evaluate(self, net, epoch):
        """이동 평균 망을 채점한다 → (점수 하나: 클수록 좋다, 기록할 {이름: 값}, 화면에 찍을 한마디)."""
        raise NotImplementedError

    def saved(self, epoch):
        """체크포인트를 쓴 뒤 에폭마다 (보고서)."""

    # ── 돌린다 ──

    def autocast(self):
        return torch.autocast(self.cfg.device, torch.float16, self.cfg.device == "cuda")

    def learn(self):
        """마지막 체크포인트가 있으면 그다음 에폭부터 cfg.epochs 까지."""
        cfg, folder = self.cfg, self.run / "checkpoints"
        if self.steps < 1:
            raise ValueError("한 묶음도 안 된다: 학습할 것이 묶음 하나보다 적다")
        folder.mkdir(parents=True, exist_ok=True)
        net = self.make_net().to(cfg.device)
        ema = AveragedModel(net, multi_avg_fn=moving_average(cfg.ema), use_buffers=True)
        optimizer = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, cfg.lr, total_steps=cfg.epochs * self.steps + 1, pct_start=0.1)
        scaler = torch.amp.GradScaler(cfg.device, enabled=cfg.device == "cuda")
        parts, last = {"net": net, "ema": ema, "optimizer": optimizer, "schedule": schedule, "scaler": scaler}, folder / "last.pt"
        done, best = 0, -1.0
        if last.exists():
            state = torch.load(last, map_location=cfg.device, weights_only=True)
            for name, part in parts.items():
                part.load_state_dict(state[name])
            done, best = state["epoch"], state["best"]

        for epoch in range(done + 1, cfg.epochs + 1):
            start, sums = time.monotonic(), {}
            random.seed(cfg.seed * 1000 + epoch)  # 이어 배워도 에폭마다 다른 것을 뽑는다
            net.train()
            for batch in self.batches(epoch):
                total, terms = self.loss(net, batch)
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(total).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(net.parameters(), self.clip)
                scaler.step(optimizer)
                scaler.update()
                schedule.step()
                ema.update_parameters(net)
                for name, term in {"total": total, **terms}.items():
                    sums[name] = sums.get(name, 0.0) + term.detach()
            losses = {f"loss/{name}": value.item() / self.steps for name, value in sums.items()}
            if not math.isfinite(losses["loss/total"]):
                raise SystemExit(f"손실이 {losses['loss/total']}: 멈춘다 (마지막으로 좋은 것은 checkpoints/)")
            trained = time.monotonic() - start
            ema.module.eval()
            score, values, words = self.evaluate(ema.module, epoch)
            minutes = (time.monotonic() - start) / 60
            with open(self.run / "log.jsonl", "a", encoding="utf-8") as log:
                for tag, value in {**losses, **values, "time/minutes": minutes, "time/steps_per_s": self.steps / trained}.items():
                    log.write(log_line(epoch, tag, value))
            better, best = score > best, max(score, best)
            state = {name: part.state_dict() for name, part in parts.items()} | {"epoch": epoch, "best": best}
            torch.save(state, last.with_suffix(".tmp"))
            os.replace(last.with_suffix(".tmp"), last)  # 저장하다 죽어도 앞의 것이 남는다
            if better:
                torch.save({"ema": state["ema"], "epoch": epoch, "best": best}, folder / "best.pt")
            self.saved(epoch)
            memory = f" · GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB" if cfg.device == "cuda" else ""
            print(f"[{epoch}/{cfg.epochs}] 손실 {losses['loss/total']:.3f} · {words} · {minutes:.1f} 분{memory}", flush=True)


def averaged(saved):
    """체크포인트의 이동 평균: 망의 이름 → 가중치"""
    return {name.removeprefix("module."): value for name, value in saved["ema"].items() if name.startswith("module.")}


def load_checkpoint(net, path):
    """체크포인트의 이동 평균을 net 에 넣는다 → {"epoch", "best", …}"""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    net.load_state_dict(averaged(saved))
    net.eval()
    return saved


def export_onnx(net, example, path, inputs, outputs, limit=1e-3):
    """net (CPU · eval) → ONNX. example: 입력 하나 (텐서). onnxruntime 으로 다시 돌려 torch 와 견주고 가장 큰 차이를 돌려준다."""
    import numpy as np
    import onnxruntime
    torch.onnx.export(net, example, path, input_names=[inputs], output_names=outputs, opset_version=17, dynamo=False)
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        wanted = net(example)
    wanted = wanted if isinstance(wanted, (tuple, list)) else [wanted]
    difference = max(float(np.abs(a.numpy() - b).max()) for a, b in zip(wanted, session.run(None, {inputs: example.numpy()})))
    if not difference <= limit:  # NaN 도 여기서 걸린다
        raise RuntimeError(f"onnx 가 torch 와 다르다: {difference}")
    return difference
