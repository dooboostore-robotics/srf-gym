"""CenterNet 식 검출기: 물체의 가운데를 점으로 찾고 그 자리에서 크기 · 칸 안 자리 · 긴 축을 읽는다 (Zhou 2019, "Objects as Points"). 짜맞추는 칸 (anchor) 이 없다."""
import torch.nn as nn
import torch.nn.functional as F

from .block import Block, conv

STRIDE = 4


class Net(nn.Module):
    def __init__(self, classes, channels, deep):
        super().__init__()
        c0, c1, c2, c3, c4 = channels
        self.stem = conv(3, c0, 2)
        self.e1 = nn.Sequential(conv(c0, c1, 2), Block(c1))
        self.e2 = nn.Sequential(conv(c1, c2, 2), Block(c2), Block(c2))
        self.e3 = nn.Sequential(conv(c2, c3, 2), Block(c3), Block(c3))
        self.e4 = nn.Sequential(conv(c3, c4, 2), *[Block(c4) for _ in range(deep)])
        self.side = nn.ModuleList(nn.Conv2d(c, 128, 1) for c in (c4, c3, c2, c1))  # 깊은 것부터 키워 더한다
        self.smooth = nn.Sequential(conv(128, 128), conv(128, 128))
        self.heat, self.size, self.offset, self.angle = (nn.Sequential(conv(128, 64), nn.Conv2d(64, n, 1)) for n in (classes, 2, 2, 2))
        nn.init.constant_(self.heat[-1].bias, -2.19)  # 처음엔 모두 "없음" (focal loss 의 관례: sigmoid = 0.1)

    def forward(self, x):
        """0~1 RGB → heat (클래스) · size (w, h 0~1) · offset (칸 안 0~1) · angle (cos 2θ, sin 2θ), 모두 1/4 크기"""
        c1 = self.e1(self.stem(x))
        c2 = self.e2(c1)
        c3 = self.e3(c2)
        maps = [self.e4(c3), c3, c2, c1]
        p = self.side[0](maps[0])
        for side, m in zip(self.side[1:], maps[1:]):
            p = F.interpolate(p, size=m.shape[-2:], mode="nearest") + side(m)
        p = self.smooth(p)
        return self.heat(p).float().sigmoid(), self.size(p).float().sigmoid(), self.offset(p).float().sigmoid(), self.angle(p).float().tanh()
