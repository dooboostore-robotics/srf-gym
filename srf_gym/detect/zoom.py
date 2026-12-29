import math
import random

import cv2
import numpy as np


class Zoom:
    """그림을 키워 한 조각만 보거나 줄여 아무 데나 놓는다 (비율은 그대로: 각도가 안 변한다). 상자가 따라가고, 화면 밖으로 나간 몫만큼 visible 이 준다.
    shortcut: 잘린 물건의 상자는 옛 상자를 자른 것이라 비스듬한 것은 조금 크다. 마스크를 읽게 되면 거기서 다시 두른다"""

    def __init__(self, scale):
        self.low, self.high = (math.log(s) for s in scale)

    def __call__(self, image, box, hidden, visible):
        s, (h, w) = math.exp(random.uniform(self.low, self.high)), image.shape[:2]
        x, y = (random.uniform(min(0, 1 - s), max(0, 1 - s)) for _ in range(2))
        turn = np.float32([[s, 0, x * w + (s - 1) / 2], [0, s, y * h + (s - 1) / 2]])  # (s - 1) / 2: 화소의 자리는 그 가운데다
        image = cv2.warpAffine(np.ascontiguousarray(image), turn, (w, h), flags=cv2.INTER_LINEAR, borderValue=[random.randrange(256) for _ in range(3)])
        moved, hidden = (b * s + np.array([x, y, x, y]) for b in (box, hidden))
        inside = moved.clip(0, 1)
        share = (inside[:, 2:] - inside[:, :2]).prod(1) / (moved[:, 2:] - moved[:, :2]).prod(1)
        return image, inside, hidden.clip(0, 1), visible * share
