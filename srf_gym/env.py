"""여러 세상을 한 걸음씩: 행동 → 물리 → 종료 → 보상 → 되돌리기 → 관측."""
from dataclasses import dataclass

import torch

from .terms import ActionSet, EventSet, ObservationGroup, RewardSet, TerminationSet


@dataclass
class EnvConfig:
    seed: int
    rate_hz: float      # 행동 주기
    ticks: int          # 행동 하나 동안 제어 (apply_action) 를 몇 번
    episode_s: float    # 이 시간이 지나면 끊는다 (truncated)


class Env:
    """과제는 이것을 상속해 항목 (set_terms) · apply_action · update 를 채운다."""

    def __init__(self, world, config):
        self.world, self.config = world, config
        self.num_worlds, self.device = world.num_worlds, world.device
        self.dt = 1.0 / config.rate_hz
        self.tick_dt = self.dt / config.ticks
        self.steps_per_tick = round(self.tick_dt / world.dt)
        if abs(self.steps_per_tick * world.dt - self.tick_dt) > 1e-9:
            raise ValueError(f"제어 주기 {self.tick_dt} s 가 물리 걸음 {world.dt} s 로 나누어떨어지지 않는다")
        self.max_steps = round(config.episode_s * config.rate_hz)
        self.random = torch.Generator(self.device).manual_seed(config.seed)
        self.steps = torch.zeros(self.num_worlds, dtype=torch.long, device=self.device)

    def set_terms(self, actions, observations, rewards, terminations, events):
        """observations: {묶음 이름: 항목들}"""
        self.actions = ActionSet(actions).to(self.device)
        self.observations = {name: ObservationGroup(terms) for name, terms in observations.items()}
        self.rewards, self.terminations, self.events = RewardSet(rewards), TerminationSet(terminations), EventSet(events)
        self.action = torch.zeros(self.num_worlds, self.actions.size, device=self.device)  # 진짜 단위
        self.sums = {t.name: torch.zeros(self.num_worlds, device=self.device) for t in rewards}

    def apply_action(self, tick):
        """제어 한 틱: self.action 으로 world.ctrl 을 쓴다."""
        raise NotImplementedError

    def after_tick(self):
        """물리 한 틱 뒤 (닿음처럼 놓치면 안 되는 것)."""

    def update(self):
        """항목들이 같이 쓰는 값을 한 번만 셈한다. 한 걸음 뒤와 되돌린 뒤에 부른다."""

    def uniform(self, low, high, *shape):
        return low + (high - low) * torch.rand(self.num_worlds, *shape, generator=self.random, device=self.device)

    def normal(self, sigma, *shape):
        return sigma * torch.randn(self.num_worlds, *shape, generator=self.random, device=self.device)

    def reset(self):
        self._reset(torch.ones(self.num_worlds, dtype=torch.bool, device=self.device))
        return self.observe()

    def _reset(self, mask):
        self.steps[mask] = 0
        self.action[mask] = 0.0
        for total in self.sums.values():
            total[mask] = 0.0
        self.events(self, mask)
        self.update()

    def observe(self):
        return {name: group(self) for name, group in self.observations.items()}

    def step(self, raw):
        """raw: 망의 출력. 돌려주는 것: 관측 · 보상 · terminated · truncated · 기록 (끝난 세상들의 평균)."""
        before, self.action = self.action, self.actions(raw)
        half, going = (self.actions.high - self.actions.low) / 2, self.steps > 0
        health = {  # 망이 한계에 붙어 끝 값만 내는지 (보고서가 늘 보인다). 섞은 흔들기까지 든 값이다
            "action/size": raw.abs().mean(),
            "action/edge": (raw.abs() > 0.95).float().mean(),
            "action/change": ((self.action - before).abs() / half)[going].mean() if going.any() else raw.new_zeros(()),
        }
        for tick in range(self.config.ticks):
            self.apply_action(tick)
            self.world.step(self.steps_per_tick)
            self.after_tick()
        self.steps += 1
        self.update()
        terminated, truncated = self.terminations(self)
        reward = self.rewards(self)
        for name, value in self.rewards.last.items():
            self.sums[name] += value
        done, log = terminated | truncated, {}
        if done.any():
            log = {f"reward/{name}": total[done].mean() for name, total in self.sums.items()}
            log |= {f"end/{name}": hit[done].float().mean() for name, hit in self.terminations.last.items()} | health
            self._reset(done)
        return self.observe(), reward, terminated, truncated, log
