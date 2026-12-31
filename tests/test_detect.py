""".venv/bin/python -m unittest discover -s tests"""
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from srf_gym.detect.answers import Answers
from srf_gym.detect.cfg import DetectorCfg
from srf_gym.detect.look import Look
from srf_gym.detect.loss import loss
from srf_gym.detect.net import Net
from srf_gym.detect.patches import Patches
from srf_gym.detect.pictures import Pictures
from srf_gym.detect.score import mean_ap, summary
from srf_gym.detect.zoom import Zoom
from srf_gym.synthetic.picture_set import PictureSet


def iou(row, f):
    lo, hi = np.maximum(f["box"][:, None, :2], row["box"][None, :, :2]), np.minimum(f["box"][:, None, 2:], row["box"][None, :, 2:])
    inter = np.clip(hi - lo, 0, None).prod(-1)
    area = [(b[:, 2:] - b[:, :2]).prod(-1) for b in (f["box"], row["box"])]
    return inter / (area[0][:, None] + area[1][None] - inter)


class Dots(PictureSet):
    drawn = 0

    def draw(self, split, raw, count, seed):
        Dots.drawn += 1
        (raw / "images").mkdir(parents=True)
        lines = []
        for i in range(count):
            Image.new("RGB", (64, 48), (90, 120, 60)).save(raw / f"images/{i}.png")
            (raw / "masks").mkdir(exist_ok=True)
            Image.new("L", (64, 48), i).save(raw / f"masks/{i}.png")
            lines.append(json.dumps({"image": f"images/{i}.png", "mask": f"masks/{i}.png", "scene": {"seed": seed * 1000 + i}}))
        (raw / "labels.jsonl").write_text("\n".join(lines) + "\n")


class DetectTest(unittest.TestCase):
    def test_cfg_is_checked_and_kept(self):
        with tempfile.TemporaryDirectory() as folder:
            DetectorCfg.load(["classes=['a', 'b']", "lr=1"]).save(Path(folder))
            again = DetectorCfg.load(run=folder)
            self.assertEqual((again.classes, again.lr), (["a", "b"], 1.0))
        for wrong in ("epoch=3", "epochs=1.5"):
            with self.assertRaises(SystemExit):
                DetectorCfg.load([wrong])

    def test_one_way_things_are_not_mirrored(self):
        with tempfile.TemporaryDirectory() as folder:
            image = np.zeros((64, 64, 3), np.uint8)
            image[:, :32] = 200
            Image.fromarray(image).save(Path(folder) / "a.png")
            row = {"image": str(Path(folder) / "a.png"), "size": (64, 64), "cls": np.array([0]), "box": np.array([[4, 4, 24, 24]], np.float32), "angle": np.array([np.nan], np.float32)}
            for one_way, left in (([], False), (["tag"], True)):
                cfg = DetectorCfg(classes=["tag"], one_way=one_way, width=64, height=64, flip=1.0)
                picture, heat, _ = Pictures([row], cfg, True)[0]
                self.assertEqual(bool(picture[0, 30, 5] > 100), left)
                self.assertEqual(int(heat[0].argmax()) % 16 < 8, left)  # 정답도 같이 뒤집힌다

    def picture(self, folder, train, **values):
        """왼쪽 위에 물건, 오른쪽 아래에 가려진 것"""
        Image.new("RGB", (64, 64), (90, 120, 60)).save(Path(folder) / "a.png")
        row = {"image": str(Path(folder) / "a.png"), "size": (64, 64), "cls": np.array([0]), "box": np.array([[4, 4, 24, 24]], np.float32), "angle": np.array([0.3], np.float32), "visible": np.array([1.0]), "hidden": np.array([[36, 36, 60, 60]], np.float32)}
        return Pictures([row], DetectorCfg(classes=["a", "b"], width=64, height=64, flip=0.0, **values), train)[0]

    def test_a_hidden_thing_is_neither_taught_nor_background(self):
        with tempfile.TemporaryDirectory() as folder:
            _, heat, target = self.picture(folder, False)
        guess = torch.full((1, 2, 16, 16), 0.1)
        cfg, rest = DetectorCfg(), [torch.zeros(1, 2, 16, 16)] * 3
        cost = lambda y, x: float(loss([guess.index_put((torch.tensor([0]), torch.tensor([1]), torch.tensor([y]), torch.tensor([x])), torch.tensor([0.9])), *rest], heat[None], target[None], cfg)[1]["heat"] - loss([guess, *rest], heat[None], target[None], cfg)[1]["heat"])
        self.assertAlmostEqual(cost(12, 12), 0.0, places=4)  # 가려진 것을 찾았다
        self.assertGreater(cost(3, 12), 0.5)                 # 아무것도 없는 곳
        self.assertGreater(cost(3, 3), 0.5)                  # 물건을 다른 종류라 했다
        self.assertEqual(int(target[0].sum()), 1)

    def test_the_teacher_says_which_kind_and_only_where_it_spoke(self):
        with tempfile.TemporaryDirectory() as folder:
            Image.new("RGB", (64, 64)).save(Path(folder) / "a.png")
            row = {"image": str(Path(folder) / "a.png"), "size": (64, 64), "cls": np.array([0, 0]), "box": np.array([[4, 4, 24, 24], [36, 36, 60, 60]], np.float32), "angle": np.full(2, np.nan, np.float32), "teacher": np.array([[0.6, 0.3], [0, 0]], np.float32)}
            (_, heat, plain), (_, same, taught) = (Pictures([row], DetectorCfg(classes=["a", "b"], width=64, height=64, w_teacher=w), False)[0] for w in (0.0, 1.0))
        self.assertTrue(torch.equal(heat, same) and torch.equal(plain, taught[:8]))
        self.assertEqual((len(plain), len(taught), int((taught[8:].sum(0) > 0).sum())), (8, 10, 1))
        rest = [torch.rand(1, 2, 16, 16) for _ in range(3)]
        def cost(w, *there):
            guess = torch.full((1, 2, 16, 16), 0.1)
            for (y, x), kinds in there:
                guess[0, :, y, x] = torch.tensor(kinds)
            return loss([guess, *rest], heat[None], (taught if w else plain)[None], DetectorCfg(w_teacher=w))
        self.assertNotIn("teacher", cost(0.0)[1])
        self.assertAlmostEqual(float(cost(1.0)[0] - cost(1.0)[1]["teacher"]), float(cost(0.0)[0]), places=5)
        at, silent = (3, 3), (12, 12)
        teacher = lambda *there: float(cost(1.0, *there)[1]["teacher"])
        self.assertLess(teacher((at, [0.6, 0.3])), teacher((at, [0.9, 0.05])))
        self.assertLess(teacher((at, [0.6, 0.3])), teacher((at, [0.3, 0.6])))
        self.assertEqual(teacher((silent, [0.1, 0.9])), teacher((silent, [0.9, 0.1])))

    def test_zoom_moves_the_boxes_with_the_picture(self):
        random.seed(1)
        image = np.zeros((90, 160, 3), np.uint8)
        image[20:50, 40:80] = 255
        box, zoom = np.array([[40 / 160, 20 / 90, 80 / 160, 50 / 90]]), Zoom([0.5, 2.0])
        for _ in range(50):
            seen, at, _, visible = zoom(image // 2 + 1, box, np.zeros((0, 4)), np.ones(1))
            ys, xs = np.nonzero(seen[..., 0] == 128)
            if visible[0] > 0.1 and len(ys):  # 테두리의 색이 우연히 같으면 상자가 커져 아래가 잡는다: 씨를 고정했다
                np.testing.assert_allclose(at[0] * [160, 90, 160, 90], [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], atol=1.6)

    def test_what_a_change_hides_is_not_taught(self):
        random.seed(0)
        with tempfile.TemporaryDirectory() as folder:
            counts = {int(self.picture(folder, True, zoom=[2.0, 2.0])[2][0].sum()) for _ in range(40)}
        self.assertEqual(counts, {0, 1})
        box = np.array([[0.0, 0.0, 1.0, 1.0]])
        image, _, _, visible = Patches(8)(np.zeros((60, 80, 3), np.uint8), box, box[:0], np.ones(1))
        self.assertAlmostEqual(float(visible[0]), 1 - (image.any(2)).mean(), delta=0.12)

    def test_look(self):
        x = torch.rand(4, 3, 24, 32)
        self.assertTrue(torch.equal(Look(DetectorCfg())(x), x))  # 처음 값은 아무것도 안 바꾼다
        self.assertLess(float((Look(DetectorCfg(gamma=[2.0, 2.0]))(x) - x ** 2).abs().max()), 1e-5)
        gray = torch.full((4, 3, 24, 32), 0.4)
        self.assertLess(float((Look(DetectorCfg(hue=0.5, saturation=[0.2, 2.0], blur=2.0))(gray) - gray).abs().max()), 0.01)  # 회색은 회색
        self.assertGreater(float((Look(DetectorCfg(hue=0.5))(x) - x).abs().max()), 0.05)

    def test_scores(self):
        row = {"cls": np.array([0, 1]), "box": np.array([[0, 0, 10, 10], [20, 20, 40, 40.0]]), "angle": np.array([0.0, np.nan])}
        said = {"cls": np.array([0, 0]), "score": np.array([0.9, 0.8]), "box": row["box"], "angle": np.array([0.1, 0.0]), "confidence": np.array([1.0, 0.0])}
        out = summary(*mean_ap([row], [said], 2, lambda r, f: {"box": iou(r, f)}), ["a", "b"])
        self.assertEqual((out["classes"]["a"]["AP50"], out["classes"]["b"]["AP50"], out["box"]["mAP50"]), (1.0, 0.0, 0.5))
        answers = Answers([row], [said], iou)
        self.assertEqual(answers.at_threshold(), {"precision": 0.5, "recall": 0.5, "false": 1})
        self.assertAlmostEqual(answers.angle([0, 1])["median"], np.degrees(0.1), places=3)

    def test_a_deeper_net_starts_as_the_one_it_grew_from(self):
        small, deep, picture = Net(2, [4, 4, 8, 8, 8], 1).eval(), Net(2, [4, 4, 8, 8, 8], 2, [1, 0, 2]).eval(), torch.rand(1, 3, 64, 64)
        deep.start_from(small.state_dict())
        for a, b in zip(small(picture), deep(picture)):
            self.assertTrue(torch.equal(a, b))
        deep.train()(picture)[0].sum().backward()
        self.assertGreater(float(deep.e3[3].b[1].weight.grad.abs().sum()), 0.0)  # 새 블록도 배운다
        with self.assertRaises(ValueError):
            deep.start_from({k: v for k, v in small.state_dict().items() if not k.startswith("smooth")})
        with self.assertRaises(RuntimeError):
            Net(2, [4, 4, 8, 8, 8], 1).start_from(deep.state_dict())

    def test_scoring_needs_no_torch(self):
        code = "import sys, srf_gym.detect.answers, srf_gym.detect.cfg; sys.exit('torch' in sys.modules)"
        self.assertEqual(subprocess.run([sys.executable, "-c", code]).returncode, 0)

    def test_picture_set_goes_on_after_a_stop(self):
        photo = yaml.safe_load(PHOTO)
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "data.yaml"
            config.write_text(yaml.safe_dump({"out": "set", "count": {"train": 5}, "seed": {"train": 1}, "chunk": 2, "jobs": 2, "keep_free_gb": 0, "photo": photo}))
            Dots(config).make()
            labels = (Path(folder) / "set/train/labels.jsonl").read_text()
            self.assertEqual((len(labels.splitlines()), Dots.drawn), (5, 3))
            for line in labels.splitlines():
                self.assertTrue((Path(folder) / "set/train" / json.loads(line)["mask"]).exists())
            (Path(folder) / "set/train/part/0001.jsonl").unlink()
            Dots(config).make()
            self.assertEqual(((Path(folder) / "set/train/labels.jsonl").read_text(), Dots.drawn), (labels, 4))  # 없는 조각만 다시
            config.write_text(config.read_text().replace("chunk: 2", "chunk: 3"))
            with self.assertRaises(SystemExit):
                Dots(config)


PHOTO = """defocus: [0.0, 1.2]
motion: {chance: 0.15, length: [2, 7]}
noise: {shot: [0.0, 0.03], read: [0.0, 0.015]}
jpeg: [50, 95]
"""

if __name__ == "__main__":
    unittest.main()
