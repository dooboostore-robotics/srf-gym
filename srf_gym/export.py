"""정책 폴더: policy.onnx + policy.yaml + samples.json. 내보낸 뒤 torch 와 onnxruntime 의 출력을 견준다."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def field(term):
    return {"name": term.name, "size": term.size} | ({"unit": term.unit} if term.unit else {})


class PolicyFolder:
    """ONNX 안에 정규화 → 망 → 행동 단위 · 한계가 다 들어 있다: 입력은 관측 그대로, 출력은 진짜 단위의 행동."""

    MAX_DIFFERENCE = 1e-4

    def __init__(self, path):
        self.path = Path(path)

    def export(self, model, env, group, task, trained, samples):
        """model: RSL-RL 의 actor. group: 정책이 보는 관측 묶음 이름. trained: {commit, seed, steps, model_sha256}.
        samples: [{raw: 센서 원본값, observation: 그것으로 만든 관측}, ...]. 행동은 여기서 onnx 로 채운다. 가장 큰 출력 차이를 돌려준다."""
        self.path.mkdir(parents=True, exist_ok=True)
        actions = env.actions
        policy = torch.nn.Sequential(model.as_onnx(verbose=False), type(actions)(actions.terms)).cpu().eval()
        size, onnx_path = env.observations[group].size, self.path / "policy.onnx"
        torch.onnx.export(policy, (torch.zeros(1, size),), onnx_path, opset_version=18, input_names=["obs"], output_names=["actions"], external_data=False, verbose=False)
        normalizer = policy[0].obs_normalizer
        mean, std = normalizer.mean.flatten(), normalizer.std.flatten() + normalizer.eps  # 망이 실제로 나누는 값
        meta = {
            "format": 1,
            "task": task,
            "rate_hz": env.config.rate_hz,
            "observations": [field(t) for t in env.observations[group].terms],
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
            sample["action"] = session.run(["actions"], {"obs": np.array([sample["observation"]], np.float32)})[0][0].tolist()
        rows = ",\n".join(json.dumps(sample, allow_nan=False) for sample in samples)
        (self.path / "samples.json").write_text(f"[\n{rows}\n]\n")
        return self.compare(session, policy, mean, std)

    def compare(self, session, policy, mean, std, count=1000):
        obs = mean + std * torch.randn(count, len(mean), generator=torch.Generator().manual_seed(0))
        with torch.inference_mode():
            wanted = policy(obs).numpy()
        got = np.concatenate([session.run(["actions"], {"obs": row[None]})[0] for row in obs.numpy()])
        difference = float(np.abs(wanted - got).max())
        if not difference <= self.MAX_DIFFERENCE:  # NaN 도 여기서 걸린다
            raise RuntimeError(f"내보낸 정책이 다르다: 가장 큰 차이 {difference}")
        return difference
