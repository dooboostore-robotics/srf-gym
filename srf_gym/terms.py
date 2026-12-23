"""과제를 이루는 항목들. 항목은 이름과 함수이고 함수는 환경을 받아 텐서를 낸다. 무엇을 재는지는 과제가 정한다."""
from dataclasses import dataclass
from typing import Callable

import torch


@dataclass
class ObservationTerm:
    name: str
    size: int
    unit: str  # 단위가 섞였거나 없으면 ""
    function: Callable  # env → (세상, size)


@dataclass
class ActionTerm:
    """망의 출력 (0 둘레 ±1) → 진짜 단위: middle + half · 출력, 그리고 [low, high] 로 자른다."""
    name: str
    unit: str
    low: float
    high: float
    size: int = 1


@dataclass
class RewardTerm:
    name: str
    weight: float
    function: Callable  # env → (세상,). weight 를 곱해 더한다


@dataclass
class TerminationTerm:
    name: str
    function: Callable  # env → (세상,) 참 · 거짓
    truncated: bool = False  # 시간 초과처럼 과제가 끝난 것이 아닌 끝


@dataclass
class EventTerm:
    name: str
    function: Callable  # (env, mask) → 없음. 새로 시작하는 세상의 자리 · 물리값을 정한다


class ObservationGroup:
    def __init__(self, terms):
        self.terms, self.size = terms, sum(t.size for t in terms)

    def __call__(self, env):
        values = [t.function(env) for t in self.terms]
        for term, value in zip(self.terms, values):
            if value.shape != (env.num_worlds, term.size):
                raise ValueError(f"관측 {term.name}: 크기 {tuple(value.shape)}, 적은 것은 {(env.num_worlds, term.size)}")
        return torch.cat(values, dim=1)


class ActionSet(torch.nn.Module):
    """학습과 ONNX 가 같은 식을 쓰도록 torch 모듈로 둔다."""

    def __init__(self, terms):
        super().__init__()
        self.terms, self.size = terms, sum(t.size for t in terms)
        self.register_buffer("low", torch.tensor([t.low for t in terms for _ in range(t.size)]))
        self.register_buffer("high", torch.tensor([t.high for t in terms for _ in range(t.size)]))

    def forward(self, raw):
        middle, half = (self.high + self.low) / 2, (self.high - self.low) / 2
        return torch.minimum(torch.maximum(middle + half * raw, self.low), self.high)


class RewardSet:
    def __init__(self, terms):
        self.terms, self.last = terms, {}

    def __call__(self, env):
        self.last = {t.name: t.weight * t.function(env).float() for t in self.terms}  # 항목마다 값을 남긴다 (보고서)
        return sum(self.last.values())


class TerminationSet:
    def __init__(self, terms):
        self.terms, self.last = terms, {}

    def __call__(self, env):
        self.last = {t.name: t.function(env).clone() for t in self.terms}  # 되돌리기가 원래 값을 지워도 남게
        none = torch.zeros(env.num_worlds, dtype=torch.bool, device=env.device)
        terminated, truncated = none.clone(), none.clone()
        for t in self.terms:
            (truncated if t.truncated else terminated).logical_or_(self.last[t.name])
        return terminated, truncated & ~terminated


class EventSet:
    def __init__(self, terms):
        self.terms = terms

    def __call__(self, env, mask):
        for t in self.terms:
            t.function(env, mask)
