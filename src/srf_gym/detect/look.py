import math

import torch
import torch.nn.functional as F

YIQ = [[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]]


class Look:
    """배울 때만: 장마다 다른 밝기 · 색 · 흐림 · 잡음 (cfg 의 gamma · hue · saturation · blur · noise). 0~1 RGB 묶음 → 같은 꼴. 상자는 안 변한다"""

    def __init__(self, cfg):
        self.cfg = cfg

    def __call__(self, x):
        cfg, n = self.cfg, len(x)
        draw = lambda lo, hi: lo + (hi - lo) * torch.rand(n, device=x.device)
        if cfg.gamma != [1.0, 1.0]:
            x = x ** draw(*(math.log(v) for v in cfg.gamma)).exp().view(n, 1, 1, 1)
        if cfg.hue or cfg.saturation != [1.0, 1.0]:
            turn, much, yiq = draw(-cfg.hue, cfg.hue) * 2 * math.pi, draw(*cfg.saturation), x.new_tensor(YIQ)
            mix = torch.zeros(n, 3, 3, device=x.device)
            mix[:, 0, 0] = 1
            mix[:, 1, 1] = mix[:, 2, 2] = much * turn.cos()
            mix[:, 2, 1] = much * turn.sin()
            mix[:, 1, 2] = -mix[:, 2, 1]
            x = torch.einsum("nij,njhw->nihw", torch.linalg.inv(yiq) @ mix @ yiq, x)
        if cfg.blur:
            far = torch.arange(-4, 5, device=x.device)
            line = torch.exp(-far ** 2 / (2 * draw(0.05, cfg.blur).view(n, 1) ** 2))
            line = (line / line.sum(1, keepdim=True)).repeat_interleave(3, 0)
            flat = F.pad(x.reshape(1, 3 * n, *x.shape[2:]), (4, 4, 4, 4), mode="replicate")
            x = F.conv2d(F.conv2d(flat, line.view(3 * n, 1, 1, 9), groups=3 * n), line.view(3 * n, 1, 9, 1), groups=3 * n).view_as(x)
        if cfg.noise:
            x = x + torch.randn_like(x) * draw(0, cfg.noise).view(n, 1, 1, 1)
        return x.clamp(0, 1)
