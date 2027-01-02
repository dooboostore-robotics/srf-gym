"""BaseEnv — 여러 세상을 한 걸음씩: 행동 → 물리 → 종료 → 보상 → 되돌리기 → 관측."""
import numpy as np
import torch

from ..terms import ActionSet, EventSet, ObservationGroup, RewardSet, TerminationSet
from ..world import make_world


class BaseEnv:
    """과제는 이것을 상속해 항목 (set_terms) · apply_action · update 를 채운다."""
    folder = None  # 과제 폴더
    varied_fields = ()  # 세상마다 다르게 흔들 MJCF 값의 이름

    def __init__(self, cfg, world=None):
        if world is None:
            path = self.folder / cfg.scene.path
            world = make_world(path / "world.xml", cfg.scene, self.varied_fields, cfg.device)
            self.qpos0 = torch.tensor(np.loadtxt(path / "qpos0.txt"), dtype=torch.float, device=world.device)
        self.world, self.cfg = world, cfg
        self.num_envs, self.device = world.num_envs, world.device
        if abs(cfg.sim_dt - world.dt) > 1e-9 or cfg.decimation % cfg.ticks:
            raise ValueError(f"물리 걸음 {world.dt} s (설정 {cfg.sim_dt}), 행동 하나 = 물리 {cfg.decimation} 번 = 제어 {cfg.ticks} 번: 나누어떨어지지 않는다")
        self.dt = cfg.sim_dt * cfg.decimation
        self.rate_hz = 1 / self.dt
        self.tick_dt = self.dt / cfg.ticks
        self.steps_per_tick = cfg.decimation // cfg.ticks
        self.max_steps = round(cfg.episode_length_s / self.dt)
        self.random = torch.Generator(self.device).manual_seed(cfg.seed)
        self.steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

    def set_terms(self, actions, observations, rewards, terminations, events):
        """observations: {묶음 이름: 항목들}"""
        self.actions = ActionSet(actions).to(self.device)
        self.observations = {name: ObservationGroup(terms) for name, terms in observations.items()}
        self.rewards, self.terminations, self.events = RewardSet(rewards), TerminationSet(terminations), EventSet(events)
        self.action = torch.zeros(self.num_envs, self.actions.size, device=self.device)  # 진짜 단위
        self.previous = self.action.clone()  # 바로 앞 행동
        self.sums = {t.name: torch.zeros(self.num_envs, device=self.device) for t in rewards}

    def apply_action(self, tick):
        """제어 한 틱: self.action 으로 world.ctrl 을 쓴다."""
        raise NotImplementedError

    def after_tick(self):
        """물리 한 틱 뒤 (닿음처럼 놓치면 안 되는 것)."""

    def update(self):
        """항목들이 같이 쓰는 값을 한 번만 셈한다. 한 걸음 뒤와 되돌린 뒤에 부른다."""

    def raw(self, world):
        """지금 관측을 만든 센서 원본값 (세상 하나). samples.json 에 들어간다."""
        raise NotImplementedError

    def camera(self, world):
        """배우는 동안의 그림 (--picture_interval) 을 어디서 볼지: mujoco.MjvCamera. None 이면 MuJoCo 가 정하는 전체 모습."""
        return None

    def edit_samples(self, samples):
        """견본에 과제가 손볼 것."""

    def uniform(self, low, high, *shape):
        return low + (high - low) * torch.rand(self.num_envs, *shape, generator=self.random, device=self.device)

    def normal(self, sigma, *shape):
        return sigma * torch.randn(self.num_envs, *shape, generator=self.random, device=self.device)

    def reset(self):
        self._reset(torch.ones(self.num_envs, dtype=torch.bool, device=self.device))
        return self.observe()

    def _reset(self, mask):
        self.steps[mask] = 0
        self.action[mask] = self.previous[mask] = 0.0
        for total in self.sums.values():
            total[mask] = 0.0
        self.events(self, mask)
        self.update()

    def observe(self):
        return {name: group(self) for name, group in self.observations.items()}

    def step(self, raw):
        """raw: 망의 출력. 돌려주는 것: 관측 · 보상 · terminated · truncated · 기록 (끝난 세상들의 평균)."""
        self.previous, self.action = self.action, self.actions(raw)
        half, going = (self.actions.high - self.actions.low) / 2, self.steps > 0
        health = {  # 망이 한계에 붙어 끝 값만 내는지 (보고서가 늘 보인다). 섞은 흔들기까지 든 값이다
            "action/size": raw.abs().mean(),
            "action/edge": (raw.abs() > 0.95).float().mean(),
            "action/change": ((self.action - self.previous).abs() / half)[going].mean() if going.any() else raw.new_zeros(()),
        }
        for tick in range(self.cfg.ticks):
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
