import io

import cv2
import numpy as np
from PIL import Image


def photo(rgb, config, rng):
    """깨끗한 그림 → 실물 카메라처럼: 초점 흐림 · 움직임 흐림 · 잡음 · JPEG. → (바이트, 품질). 좌표는 바뀌지 않는다."""
    x = rgb.astype(np.float32) / 255.0
    sigma = rng.uniform(*config["defocus"])
    if sigma > 0.2:
        x = cv2.GaussianBlur(x, (0, 0), sigma)
    if rng.random() < config["motion"]["chance"]:
        length, turn = rng.uniform(*config["motion"]["length"]), rng.uniform(0, np.pi)
        size = int(np.ceil(length)) // 2 * 2 + 3
        kernel, c = np.zeros((size, size), np.float32), (size - 1) / 2
        for t in np.linspace(-length / 2, length / 2, 4 * size):
            kernel[int(round(c + t * np.sin(turn))), int(round(c + t * np.cos(turn)))] += 1
        x = cv2.filter2D(x, -1, kernel / kernel.sum())
    shot, read = rng.uniform(*config["noise"]["shot"]), rng.uniform(*config["noise"]["read"])
    x = x + rng.standard_normal(x.shape, np.float32) * np.sqrt(shot ** 2 * np.clip(x, 0, 1) + read ** 2)
    out, quality = io.BytesIO(), int(rng.integers(config["jpeg"][0], config["jpeg"][1] + 1))
    Image.fromarray((np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)).save(out, "JPEG", quality=quality)
    return out.getvalue(), quality
