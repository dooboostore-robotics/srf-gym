import random

import numpy as np


class Patches:
    """한 색의 네모를 most 개까지 아무 데나 붙인다: 물건의 한 군데만 보고 외우지 못하게. 가린 몫만큼 visible 이 준다"""

    def __init__(self, most):
        self.most = most

    def __call__(self, image, box, hidden, visible):
        image, (h, w) = image.copy(), image.shape[:2]
        for _ in range(random.randint(0, self.most)):
            size = np.array([random.uniform(0.02, 0.12), random.uniform(0.03, 0.2)])
            lo = np.array([random.random(), random.random()]) * (1 - size)
            (x0, y0), (x1, y1) = (lo * (w, h)).astype(int), ((lo + size) * (w, h)).astype(int)
            image[y0:y1, x0:x1] = [random.randrange(256) for _ in range(3)]
            over = (np.minimum(box[:, 2:], lo + size) - np.maximum(box[:, :2], lo)).clip(0).prod(1)
            visible = visible * (1 - over / (box[:, 2:] - box[:, :2]).prod(1).clip(1e-9))
        return image, box, hidden, visible
