import math
import random

import numpy as np
import torch
from PIL import Image

from .net import STRIDE
from .patches import Patches
from .zoom import Zoom

IGNORED = 0.9999  # 봉우리 (1) 가 아니면서 배경의 벌이 0 이 되는 값: 손실의 (1 - heat) ** 4 (CenterNet 이 무리를 다루는 식)


def read(path, width, height):
    with Image.open(path) as image:
        image = image.convert("RGB")
        return np.asarray(image if image.size == (width, height) else image.resize((width, height), Image.BILINEAR))


def mirrored(box):
    return np.stack([1 - box[:, 2], box[:, 1], 1 - box[:, 0], box[:, 3]], 1)


class Pictures(torch.utils.data.Dataset):
    """rows: 영상마다 {"image" 경로, "size" (폭, 높이), "cls" 번호, "box" (px, x0 y0 x1 y1), "angle" 긴 축 (rad, nan = 방향 없음)}
    있어도 되는 것: "hidden" 너무 가려 가르치지 않는 것의 상자 (거기는 배경이라고도 가르치지 않는다) · "visible" 물건마다 보이는 몫 (0~1) · "teacher" 물건마다 선생의 종류별 점수 (0 = 없음, cfg.w_teacher 일 때만 본다)
    → 영상 (3, h, w) uint8 · 가운데의 봉우리 (클래스, h/4, w/4) · 칸마다의 정답 (8, h/4, w/4) = 가운데인가 · 크기 2 · 칸 안 2 · 축 2 · 무게 (cfg.w_teacher 면 뒤에 선생의 점수: 클래스)"""

    def __init__(self, rows, cfg, train):
        self.rows, self.cfg, self.train = rows, cfg, train
        self.changes = [Zoom(cfg.zoom)] * (cfg.zoom != [1.0, 1.0]) + [Patches(cfg.patches)] * (cfg.patches > 0) if train else []

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        cfg, row = self.cfg, self.rows[i]
        size = np.tile(row["size"], 2)
        image, box, angle, cls = read(row["image"], cfg.width, cfg.height), row["box"] / size, row["angle"], row["cls"]
        hidden = row["hidden"] / size if "hidden" in row else np.zeros((0, 4), np.float32)
        said = row["teacher"] if cfg.w_teacher else np.zeros((len(box), 0), np.float32)
        if self.train and random.random() < cfg.flip and not any(cfg.classes[c] in cfg.one_way for c in row["cls"]):
            image, box, hidden, angle = image[:, ::-1], mirrored(box), mirrored(hidden), math.pi - angle
        if self.changes:
            visible = row.get("visible", np.ones(len(box)))
            for change in self.changes:
                image, box, hidden, visible = change(image, box, hidden, visible)
            keep = visible >= cfg.min_visible
            hidden, box, angle, cls, said = np.concatenate([hidden, box[~keep]]), box[keep], angle[keep], cls[keep], said[keep]
        gw, gh = cfg.width // STRIDE, cfg.height // STRIDE
        heat, target = np.zeros((len(cfg.classes), gh, gw), np.float32), np.zeros((8 + said.shape[1], gh, gw), np.float32)
        for i in np.argsort(-(box[:, 2:] - box[:, :2]).prod(1)):  # 큰 것부터: 겹친 칸은 작은 것의 몫
            c, (x0, y0, x1, y1), a = cls[i], box[i], angle[i]
            cx, cy = (x0 + x1) / 2 * gw, (y0 + y1) / 2 * gh
            ix, iy = min(int(cx), gw - 1), min(int(cy), gh - 1)
            sx, sy = max(0.8, (x1 - x0) * gw / 6), max(0.8, (y1 - y0) * gh / 6)
            peak = np.exp(-((np.arange(gh) - iy) ** 2 / (2 * sy ** 2)))[:, None] * np.exp(-((np.arange(gw) - ix) ** 2 / (2 * sx ** 2)))
            heat[c] = np.maximum(heat[c], peak)
            axis = (0.0, 0.0) if math.isnan(a) else (math.cos(2 * a), math.sin(2 * a))
            near = peak > 0.6  # 가운데에서 폭 · 높이의 1/6 안
            target[1:8, near] = np.array([x1 - x0, y1 - y0, 0, 0, *axis, 1 / near.sum()], np.float32)[:, None]
            target[[0, 3, 4], iy, ix] = 1.0, cx - ix, cy - iy
            target[8:, iy, ix] = said[i]
        ignored = np.zeros((gh, gw), bool)
        for x0, y0, x1, y1 in hidden[(hidden[:, 2:] > hidden[:, :2]).all(1)] * (gw, gh, gw, gh):  # 답이 거기 놓여도 상자가 반 넘게 겹칠 만큼: 가운데의 2/3
            ignored[int(y0 + (y1 - y0) / 6):math.ceil(y1 - (y1 - y0) / 6), int(x0 + (x1 - x0) / 6):math.ceil(x1 - (x1 - x0) / 6)] = True
        heat[:, ignored & (target[7] == 0)] = IGNORED  # 가르치는 것의 가운데는 그대로 가르친다
        return torch.from_numpy(image.transpose(2, 0, 1).copy()), torch.from_numpy(heat), torch.from_numpy(target)

    def loader(self):
        cfg = self.cfg
        return torch.utils.data.DataLoader(self, cfg.batch, shuffle=self.train, drop_last=self.train, num_workers=cfg.workers, pin_memory=True)
