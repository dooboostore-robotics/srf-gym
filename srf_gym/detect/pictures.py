import math
import random

import numpy as np
import torch
from PIL import Image

from .net import STRIDE


def read(path, width, height):
    with Image.open(path) as image:
        image = image.convert("RGB")
        return np.asarray(image if image.size == (width, height) else image.resize((width, height), Image.BILINEAR))


class Pictures(torch.utils.data.Dataset):
    """rows: 영상마다 {"image" 경로, "size" (폭, 높이), "cls" 번호, "box" (px, x0 y0 x1 y1), "angle" 긴 축 (rad, nan = 방향 없음)}
    → 영상 (3, h, w) uint8 · 가운데의 봉우리 (클래스, h/4, w/4) · 칸마다의 정답 (8, h/4, w/4) = 가운데인가 · 크기 2 · 칸 안 2 · 축 2 · 무게"""

    def __init__(self, rows, cfg, train):
        self.rows, self.cfg, self.train = rows, cfg, train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        cfg, row = self.cfg, self.rows[i]
        image, box, angle = read(row["image"], cfg.width, cfg.height), row["box"] / np.tile(row["size"], 2), row["angle"]
        if self.train and random.random() < cfg.flip and not any(cfg.classes[c] in cfg.one_way for c in row["cls"]):
            image, box, angle = image[:, ::-1], np.stack([1 - box[:, 2], box[:, 1], 1 - box[:, 0], box[:, 3]], 1), math.pi - angle
        gw, gh = cfg.width // STRIDE, cfg.height // STRIDE
        heat, target = np.zeros((len(cfg.classes), gh, gw), np.float32), np.zeros((8, gh, gw), np.float32)
        for i in np.argsort(-(box[:, 2:] - box[:, :2]).prod(1)):  # 큰 것부터: 겹친 칸은 작은 것의 몫
            c, (x0, y0, x1, y1), a = row["cls"][i], box[i], angle[i]
            cx, cy = (x0 + x1) / 2 * gw, (y0 + y1) / 2 * gh
            ix, iy = min(int(cx), gw - 1), min(int(cy), gh - 1)
            sx, sy = max(0.8, (x1 - x0) * gw / 6), max(0.8, (y1 - y0) * gh / 6)
            peak = np.exp(-((np.arange(gh) - iy) ** 2 / (2 * sy ** 2)))[:, None] * np.exp(-((np.arange(gw) - ix) ** 2 / (2 * sx ** 2)))
            heat[c] = np.maximum(heat[c], peak)
            axis = (0.0, 0.0) if math.isnan(a) else (math.cos(2 * a), math.sin(2 * a))
            near = peak > 0.6  # 가운데에서 폭 · 높이의 1/6 안
            target[1:, near] = np.array([x1 - x0, y1 - y0, 0, 0, *axis, 1 / near.sum()], np.float32)[:, None]
            target[[0, 3, 4], iy, ix] = 1.0, cx - ix, cy - iy
        return torch.from_numpy(image.transpose(2, 0, 1).copy()), torch.from_numpy(heat), torch.from_numpy(target)

    def loader(self):
        cfg = self.cfg
        return torch.utils.data.DataLoader(self, cfg.batch, shuffle=self.train, drop_last=self.train, num_workers=cfg.workers, pin_memory=True)
