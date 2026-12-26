"""정답을 보고 배우는 틀: 이어 배워도 같은 답이 나오나, ONNX 가 같은가. RSL-RL · MuJoCo 없이 돈다."""
import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

import torch
from srf_gym.supervised import SupervisedTrainer, export_onnx, load_checkpoint


class Line(SupervisedTrainer):
    """y = 3x - 1 을 배운다."""

    def __init__(self, cfg, run):
        super().__init__(cfg, run)
        x = torch.linspace(-1, 1, 64)[:, None]
        self.data, self.steps, self.told = torch.utils.data.TensorDataset(x, 3 * x - 1), 4, []

    def make_net(self):
        return torch.nn.Sequential(torch.nn.Linear(1, 8), torch.nn.BatchNorm1d(8), torch.nn.Linear(8, 1))

    def batches(self, epoch):
        return torch.utils.data.DataLoader(self.data, 16, shuffle=True, generator=torch.Generator().manual_seed(epoch))

    def loss(self, net, batch):
        square = (net(batch[0]) - batch[1]).square().mean()
        return square, {"square": square}

    def evaluate(self, net, epoch):
        x, y = self.data.tensors
        with torch.no_grad():
            off = (net(x) - y).abs().mean().item()
        return -off, {"val/off": off}, f"어긋남 {off:.3f}"

    def saved(self, epoch):
        self.told.append(epoch)


def cfg(**changes):
    return types.SimpleNamespace(**dict(epochs=6, lr=0.05, weight_decay=0.0, ema=0.9, seed=0, device="cpu") | changes)


class Supervised(unittest.TestCase):
    def test_learns_resumes_and_exports(self):
        with tempfile.TemporaryDirectory() as folder:
            whole, cut = Path(folder) / "whole", Path(folder) / "cut"
            trainer = Line(cfg(), whole)
            trainer.learn()
            self.assertEqual(trainer.told, [1, 2, 3, 4, 5, 6])

            class Stopped(Line):
                def saved(self, epoch):
                    if epoch == 3:
                        raise KeyboardInterrupt
            with self.assertRaises(KeyboardInterrupt):
                Stopped(cfg(), cut).learn()
            rest = Line(cfg(), cut)
            rest.learn()
            self.assertEqual(rest.told, [4, 5, 6])
            values = [{(row["iteration"], row["tag"]): row["value"] for row in map(json.loads, (run / "log.jsonl").read_text().splitlines()) if not row["tag"].startswith("time/")} for run in (whole, cut)]
            self.assertEqual(*values)  # 멈췄다 이어도 같은 숫자
            self.assertLess(values[0][6, "val/off"], values[0][1, "val/off"] / 1.5)

            net = trainer.make_net()
            self.assertEqual(load_checkpoint(net, whole / "checkpoints/best.pt")["best"], -min(v for (_, tag), v in values[0].items() if tag == "val/off"))
            try:
                import onnxruntime  # noqa: F401
            except ImportError:
                self.skipTest("onnxruntime 이 없다")
            self.assertLess(export_onnx(net, torch.rand(1, 1), Path(folder) / "line.onnx", "x", ["y"]), 1e-5)

    def test_stops_when_it_cannot_learn(self):
        with tempfile.TemporaryDirectory() as run:
            nothing = Line(cfg(), run)
            nothing.steps = 0
            with self.assertRaises(ValueError):
                nothing.learn()
            with self.assertRaises(SystemExit):
                Line(cfg(lr=1e30, weight_decay=1.0), run).learn()
            self.assertFalse((Path(run) / "checkpoints/last.pt").exists())

    def test_needs_no_reinforcement_learning(self):
        code = "import sys, srf_gym.supervised; sys.exit(bool({'rsl_rl', 'mujoco', 'mujoco_warp'} & set(sys.modules)))"
        self.assertEqual(subprocess.run([sys.executable, "-c", code]).returncode, 0)


if __name__ == "__main__":
    unittest.main()
