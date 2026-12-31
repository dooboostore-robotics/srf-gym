"""정책 폴더: policy.onnx + policy.yaml + samples.json. 내보낸 뒤 torch 와 onnxruntime 의 출력을 견준다.
  python -m srf_gym.export <과제>/runs/<시각>/checkpoints/model_N.pt [낼 폴더]     안 적으면 그 run 의 policy/"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
import yaml

from .world import model_sha256


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def field(term):
    return {"name": term.name, "size": term.size} | ({"unit": term.unit} if term.unit else {})


class Exported(torch.nn.Module):
    """망 + 행동 단위 · 한계. 입력: 관측, 영상 묶음마다 하나, 그리고 기억이 있으면 그것 (h_in)."""

    def __init__(self, net, actions):
        super().__init__()
        self.net, self.actions = net, actions

    def forward(self, *observations):
        out = self.net(*observations)
        return (self.actions(out[0]), *out[1:]) if isinstance(out, tuple) else self.actions(out)  # 기억이 있는 망은 다음 기억도 낸다


class PolicyFolder:
    """ONNX 안에 정규화 → 망 → 행동 단위 · 한계가 다 들어 있다: 입력은 관측 그대로, 출력은 진짜 단위의 행동."""

    MAX_DIFFERENCE = 1e-4

    def __init__(self, path):
        self.path = Path(path)

    def export(self, model, env, group, task, trained, samples):
        """model: RSL-RL 의 actor. group: 정책이 보는 관측 묶음 이름. trained: {commit, seed, steps, model_sha256}.
        samples: [{raw: 센서 원본값, observation: 그것으로 만든 관측, images: {묶음 이름: 영상} (있을 때만)}, ...]. 행동은 여기서 onnx 로 채운다. 가장 큰 출력 차이를 돌려준다."""
        self.path.mkdir(parents=True, exist_ok=True)
        actions = env.actions
        net, onnx_path = model.as_onnx(verbose=False), self.path / "policy.onnx"
        inputs, images = net.input_names, [name for name in net.input_names if name in env.observations]  # "obs" 와 영상 묶음들 (과 기억)
        memory = {"h_in": net.get_dummy_inputs()[-1].numpy()} if "h_in" in inputs else {}
        policy = Exported(net, type(actions)(actions.terms)).cpu().eval()
        torch.onnx.export(policy, net.get_dummy_inputs(), onnx_path, opset_version=18, input_names=inputs, output_names=net.output_names, external_data=False, verbose=False)
        graph = onnx.load(onnx_path)
        for node in graph.graph.node:  # torch 가 노드마다 파이썬 파일의 경로를 적는다: 배운 사람의 폴더 이름이 정책에 남는다
            del node.metadata_props[:]
        onnx.save(graph, onnx_path)
        normalizer = net.obs_normalizer
        mean, std = normalizer.mean.flatten(), normalizer.std.flatten() + normalizer.eps  # 망이 실제로 나누는 값
        meta = {
            "format": 1,
            "task": task,
            "rate_hz": env.rate_hz,
            "observations": [field(t) for t in env.observations[group].terms],
            **({"images": [{"name": name, "size": list(env.observations[name].size), "terms": [t.name for t in env.observations[name].terms], "unit": env.observations[name].terms[0].unit} for name in images]} if images else {}),
            **({"memory": {"input": "h_in", "output": "h_out", "size": list(memory["h_in"].shape)}} if memory else {}),  # 새 판은 0 에서, 그 뒤는 앞 걸음의 h_out
            "actions": [field(t) | {"limit": max(abs(t.low), abs(t.high))} for t in actions.terms],  # 진짜 [low, high] 는 onnx 안에서 자른다
            "normalization": {"inside_onnx": True, "mean": [round(v, 6) for v in mean.tolist()], "std": [round(v, 6) for v in std.tolist()]},
            "onnx_sha256": sha256(onnx_path),
            "trained": trained,
        }
        # 목록은 한 줄로 (width): srf_engine 의 yaml 은 줄이 바뀐 [ ] 를 못 읽는다
        (self.path / "policy.yaml").write_text(yaml.safe_dump(meta, sort_keys=False, allow_unicode=True, default_flow_style=None, width=float("inf")))
        import onnxruntime
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        session = onnxruntime.InferenceSession(onnx_path, options, providers=["CPUExecutionProvider"])
        for sample in samples:
            seen = {"obs": sample["observation"], **{name: sample["images"][name] for name in images}}
            sample["action"] = session.run(["actions"], {name: np.array([value], np.float32) for name, value in seen.items()} | memory)[0][0].tolist()  # 기억은 빈 것으로
        rows = ",\n".join(json.dumps(sample, allow_nan=False) for sample in samples)
        (self.path / "samples.json").write_text(f"[\n{rows}\n]\n")
        return self.compare(session, policy, mean, std, [env.observations[name].size for name in images], memory)

    def compare(self, session, policy, mean, std, images=(), memory={}, count=1000):
        random = torch.Generator().manual_seed(0)
        obs = [mean + std * torch.randn(count, len(mean), generator=random), *(torch.rand(count, *size, generator=random) for size in images)]
        past = [torch.randn(1, count, value.shape[-1], generator=random) for value in memory.values()]
        with torch.inference_mode():
            wanted = policy(*obs, *past)
        wanted = (wanted[0] if past else wanted).numpy()
        feed = lambda k: [value[k : k + 1].numpy() for value in obs] + [value[:, k : k + 1].numpy() for value in past]
        got = np.concatenate([session.run(["actions"], {i.name: value for i, value in zip(session.get_inputs(), feed(k))})[0] for k in range(count)])
        difference = float(np.abs(wanted - got).max())
        if not difference <= self.MAX_DIFFERENCE:  # NaN 도 여기서 걸린다
            raise RuntimeError(f"내보낸 정책이 다르다: 가장 큰 차이 {difference}")
        return difference


def commit(folder):
    """배운 코드의 commit. 안 넣은 변경이 있으면 -dirty."""
    return subprocess.run(["git", "-C", str(folder), "describe", "--always", "--dirty", "--abbrev=12", "--exclude=*"], capture_output=True, text=True, check=True).stdout.strip()


def record_samples(policy, env, count=12):
    """채점 장면을 굴리며 "센서 원본값 → 관측" 을 적는다: 처음 (앞 행동 0) 과 그 뒤 cfg.sample_every 걸음마다."""
    samples = []
    with torch.inference_mode():
        env.random.manual_seed(env.cfg.seed)
        policy.reset()
        obs = env.reset()
        while len(samples) < count:
            if len(samples) > 0:
                for _ in range(env.cfg.sample_every):
                    obs, *_ = env.step(policy(obs))
            images = {name: group for name, group in env.observations.items() if group.image}
            samples += [{"raw": env.raw(i), "observation": obs["policy"][i].tolist()} | ({"images": {name: obs[name][i].tolist() for name in images}} if images else {}) for i in range(3)]
    env.edit_samples(samples)
    return samples


def export(policy, env, task, seed, steps, folder):
    """env: 채점용 환경. steps: 배운 환경 걸음 수. 가장 큰 출력 차이를 돌려준다."""
    trained = {"commit": commit(task.folder), "seed": seed, "steps": steps, "model_sha256": model_sha256(task.folder / env.cfg.scene.path / "world.xml")}  # 배운 세상
    return PolicyFolder(folder).export(policy, env, "policy", env.cfg.policy_task, trained, record_samples(policy, env))


def main():
    from .registry import Task
    from .train import Trainer
    checkpoint = Path(sys.argv[1]).resolve()
    run = checkpoint.parent.parent
    task = Task(run.parent.parent.name)
    cfg, agent = task.cfgs(checkpoint=checkpoint)
    steps = agent.num_steps_per_env * cfg.scene.num_envs
    play = cfg.play()
    play.device, play.scene.num_envs = "cpu", 4  # 견본을 뽑을 만큼만
    env = task.env(play)
    trainer = Trainer(env, agent, run)
    trainer.runner.load(str(checkpoint), map_location="cpu")
    folder = Path(sys.argv[2]) if len(sys.argv) == 3 else run / "policy"
    print(f"torch 와 onnxruntime 의 가장 큰 차이: {export(trainer.policy, env, task, cfg.seed, (trainer.runner.current_learning_iteration + 1) * steps, folder):.2e}")
    print(folder)


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    main()
