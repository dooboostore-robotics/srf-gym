"""정책을 한 판씩 굴려 채점한다. 무엇을 재고 누구와 견주는지는 과제의 evaluate.py (BaseEvaluation 을 상속) 가 정한다.
  python -m srf_gym.evaluate <과제> <model_N.pt | 견줄 상대> [env.이름=값 …]
배운 정책이면 설정은 그 run 의 params/ 에서 읽는다."""
import argparse
from pathlib import Path

import torch

from .registry import Task


def zero(env):
    return lambda obs: -(env.actions.high + env.actions.low) / (env.actions.high - env.actions.low) * torch.ones(env.num_envs, 1, device=env.device)


def random(env):
    return lambda obs: env.normal(1.0, env.actions.size)


def summary(result, mask=slice(None)):
    return {name: value[mask].mean().item() for name, value in result.items()}


class BaseEvaluation:
    fields = {}     # 재는 것: {이름: 제목}. 종료 항목의 이름은 저절로 센다
    headline = ()   # 보고서 맨 위에 크게 보일 것 (비율)
    main = []       # 먼저 보일 학습 곡선
    baselines = {}  # 견줄 상대: {이름: (제목, env → act)}. act(관측) → 망의 출력 (자르기 전)
    extras = {}     # 채점 말고 부를 것: {이름: env → 없음}

    def __init__(self, env):
        self.env = env

    def begin(self):
        """판을 시작한 뒤 (재는 것의 처음 값)."""

    def measure(self, alive, going):
        """한 걸음 뒤. alive: 이 걸음 앞에 살아 있던 세상, going: 아직 안 끝난 세상 (끝난 세상은 벌써 새 판이다)."""

    def finish(self):
        """{이름: 세상마다의 값}"""
        return {}

    def groups(self):
        """{제목: 세상마다 참 · 거짓}"""
        return {"채점 장면": torch.ones(self.env.num_envs, dtype=torch.bool)}

    def curves(self, result):
        """체크포인트마다 기록할 것."""
        return {f"evaluate/{name}": value for name, value in summary(result).items()}

    def tables(self, results):
        """results: {정책 이름: 채점}"""
        return [(f"{title} {int(mask.sum())} 개에서 한 판씩", [["정책", *self.fields.values()], *[[name, *summary(r, mask).values()] for name, r in results.items()]])
                for title, mask in self.groups().items()]

    def figures(self, result):
        """[(제목, HTML)]"""
        return []

    def rollout(self, act):
        """세상마다 한 판. {항목: 세상마다의 값}"""
        env = self.env
        env.random.manual_seed(env.cfg.seed)  # 부를 때마다 같은 흔들기
        obs = env.reset()
        alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        ends = {t.name: ~alive for t in env.terminations.terms}
        self.begin()
        for _ in range(env.max_steps):
            obs, _, terminated, truncated, _ = env.step(act(obs))
            for name in ends:
                ends[name] = ends[name] | (alive & env.terminations.last[name])
            going = alive & ~(terminated | truncated)
            self.measure(alive, going)
            alive = going
            if not alive.any():
                break
        values = ends | self.finish()
        return {name: values[name].float().cpu() for name in self.fields}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task")
    parser.add_argument("policy")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    task = Task(args.task)
    known = {**task.evaluation.baselines, **task.evaluation.extras}
    if args.policy not in known and not Path(args.policy).is_file():
        parser.error(f"체크포인트 파일도 견줄 상대 ({' · '.join(known)}) 도 아니다: {args.policy}")
    torch.set_num_threads(4)
    cfg, agent = task.cfgs(args.overrides, None if args.policy in known else args.policy, play=True)
    env = task.env(cfg)
    evaluation = task.evaluation(env)
    with torch.inference_mode():
        if args.policy in evaluation.extras:
            return evaluation.extras[args.policy](env)
        if args.policy in evaluation.baselines:
            act = evaluation.baselines[args.policy][1](env)
        else:
            from .train import load_policy
            act = load_policy(env, agent, args.policy)
        result = evaluation.rollout(act)
    for title, mask in evaluation.groups().items():
        print(f"{title} ({int(mask.sum())}): " + " · ".join(f"{evaluation.fields[name]} {value:.3f}" for name, value in summary(result, mask).items()))


if __name__ == "__main__":
    main()
