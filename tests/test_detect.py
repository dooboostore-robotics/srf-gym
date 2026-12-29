""".venv/bin/python -m unittest discover -s tests"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from srf_gym.detect.answers import Answers
from srf_gym.detect.cfg import DetectorCfg
from srf_gym.detect.pictures import Pictures
from srf_gym.detect.score import mean_ap, summary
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
            lines.append(json.dumps({"image": f"images/{i}.png", "scene": {"seed": seed * 1000 + i}}))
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

    def test_scores(self):
        row = {"cls": np.array([0, 1]), "box": np.array([[0, 0, 10, 10], [20, 20, 40, 40.0]]), "angle": np.array([0.0, np.nan])}
        said = {"cls": np.array([0, 0]), "score": np.array([0.9, 0.8]), "box": row["box"], "angle": np.array([0.1, 0.0]), "confidence": np.array([1.0, 0.0])}
        out = summary(*mean_ap([row], [said], 2, lambda r, f: {"box": iou(r, f)}), ["a", "b"])
        self.assertEqual((out["classes"]["a"]["AP50"], out["classes"]["b"]["AP50"], out["box"]["mAP50"]), (1.0, 0.0, 0.5))
        answers = Answers([row], [said], iou)
        self.assertEqual(answers.at_threshold(), {"precision": 0.5, "recall": 0.5, "false": 1})
        self.assertAlmostEqual(answers.angle([0, 1])["median"], np.degrees(0.1), places=3)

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
