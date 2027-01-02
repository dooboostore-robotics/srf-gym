import random

import torch

from ..supervised import SupervisedTrainer
from .look import Look
from .loss import loss
from .net import Net
from .pictures import Pictures


class DetectorTrainer(SupervisedTrainer):
    """과제가 채운다: rows · decode · evaluate. cfg 는 DetectorCfg."""

    def __init__(self, cfg, run):
        super().__init__(cfg, run)
        rows, self.val = self.rows("train", cfg.limit), self.rows("val", min(cfg.val, cfg.limit or cfg.val))
        self.full, self.empty = [r for r in rows if len(r["cls"])], [r for r in rows if not len(r["cls"])]
        self.per_epoch = len(self.full) + round(len(self.empty) * cfg.empty)
        self.steps = self.per_epoch // cfg.batch
        self.look = Look(cfg)

    # ── 과제가 채운다 ──

    def rows(self, split, limit):
        """→ Pictures 가 읽는 꼴의 정답들. limit: 앞의 N 장만 (0 = 다)"""
        raise NotImplementedError

    def decode(self, heat, size, offset, angle, width, height, threshold, top, every_class=False):
        """망의 출력 한 장 (numpy) → {"cls", "score", "box", "angle", "confidence"}. 서버와 같은 풀기여야 채점이 맞는다."""
        raise NotImplementedError

    # ── 배운다 ──

    def make_net(self):
        return Net(len(self.cfg.classes), self.cfg.channels, self.cfg.deep, self.cfg.more).to(memory_format=torch.channels_last)

    def batches(self, epoch):
        return Pictures(self.full + random.sample(self.empty, self.per_epoch - len(self.full)), self.cfg, True).loader()

    def loss(self, net, batch):
        cfg, (images, heat, target) = self.cfg, batch
        x = images.to(cfg.device, non_blocking=True).float().div_(255)
        x = (x * (1 + cfg.jitter * (2 * torch.rand(len(x), 1, 1, 1, device=x.device) - 1)) * (1 + cfg.jitter / 2 * (2 * torch.rand(len(x), 3, 1, 1, device=x.device) - 1))).clamp_(0, 1)
        x = self.look(x)
        with self.autocast():
            out = net(x.to(memory_format=torch.channels_last))
        return loss(out, heat.to(cfg.device, non_blocking=True), target.to(cfg.device, non_blocking=True), cfg)

    @torch.no_grad()
    def predict(self, net, rows):
        """→ 영상마다 (mAP 용: 낮은 문턱, 서버가 내는 답). net 은 eval 로."""
        found, served, cfg = [], [], self.cfg
        for images, *_ in Pictures(rows, cfg, False).loader():
            with self.autocast():
                out = net(images.to(cfg.device).float() / 255)
            for one in zip(*(o.cpu().numpy() for o in out)):
                size = rows[len(found)]["size"]
                found.append(self.decode(*one, *size, 0.001, 100, every_class=True))
                served.append(self.decode(*one, *size, 0.4, 20))
        return found, served
