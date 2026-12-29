import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from .photo import photo


def seeds(config, count=None):
    """묶음마다 생성기에 줄 씨의 범위. 겹치면 같은 장면이 학습과 시험에 다 들어가니 만들기 전에 멈춘다."""
    out = {split: range(config["seed"][split], config["seed"][split] + -(-(count or n) // config["chunk"])) for split, n in config["count"].items()}
    for a in out:
        for b in out:
            if a < b and max(out[a].start, out[b].start) < min(out[a].stop, out[b].stop):
                raise ValueError(f"씨가 겹친다: {a} {out[a]} · {b} {out[b]}")
    return out


class PictureSet:
    """설정 하나 → <out>/<묶음>/{images/, labels.jsonl}. 과제가 채운다: draw (생성기를 돌린다). 정답에 "mask" (물건의 번호를 화소로 가진 PNG) 가 있으면 손대지 않고 같이 옮긴다.
    조각 (chunk) 마다 PNG 로 그려 렌즈 · 센서 · 압축을 입힌 JPEG 로 바꾼다. 끝난 조각은 <묶음>/part/*.jsonl 로 남아, 멈췄다 다시 부르면 남은 것만 만든다.
    설정에서 읽는 칸: out · count · seed · chunk · jobs · keep_free_gb · photo. count · jobs 를 주면 설정의 것 대신"""

    def __init__(self, config_path, out=None, count=None, jobs=None):
        self.path, text = config_path, config_path.read_text(encoding="utf-8")
        self.config = yaml.safe_load(text)
        self.out = out or (config_path.parent / self.config["out"]).resolve()
        self.count = {split: count or n for split, n in self.config["count"].items()}
        self.jobs, self.seeds = jobs or self.config["jobs"], seeds(self.config, count)
        self.out.mkdir(parents=True, exist_ok=True)
        used = self.out / "data.yaml"
        if used.exists() and used.read_text(encoding="utf-8") != text:
            sys.exit(f"{self.out} was made with other settings: use a new folder (--out, or out in the config)")
        used.write_text(text, encoding="utf-8")

    # ── 과제가 채운다 ──

    def draw(self, split, raw, count, seed):
        """묶음 split 의 그림 count 장을 raw/images/*.png 와 raw/labels.jsonl 로. 못 그리면 던진다"""
        raise NotImplementedError

    def label(self, label):
        """생성기의 정답 한 줄에서 남길 것. image · jpeg_quality 는 여기서 적는다"""
        return label

    def grain(self, label):
        """잡음 · 흐림의 씨"""
        return label["scene"]["seed"]

    def finished(self, folder, labels):
        """묶음 하나가 다 되었을 때 (검사)"""

    # ── 만든다 ──

    def make(self):
        for split, count in self.count.items():
            folder, chunk = self.out / split, self.config["chunk"]
            (folder / "images").mkdir(parents=True, exist_ok=True)
            (folder / "part").mkdir(exist_ok=True)
            with ThreadPoolExecutor(self.jobs) as pool:
                jobs = [pool.submit(self.chunk, folder, i, min(chunk, count - i * chunk), seed) for i, seed in enumerate(self.seeds[split])]
                try:
                    for n, job in enumerate(jobs, 1):
                        job.result()
                        if n % 20 == 0 or n == len(jobs):
                            print(f"[data-make] {time.strftime('%H:%M:%S')} {split} chunk {n}/{len(jobs)}", flush=True)
                except BaseException:
                    pool.shutdown(cancel_futures=True)
                    raise
            text = "".join((folder / "part" / f"{i:04d}.jsonl").read_text(encoding="utf-8") for i in range(len(jobs)))
            (folder / "labels.jsonl").write_text(text, encoding="utf-8")
            files = list((folder / "images").iterdir())
            print(f"[data-make] {split}: {len(files)} pictures, {sum(f.stat().st_size for f in files) / 1e6:.0f} MB -> {folder}", flush=True)
            self.finished(folder, [json.loads(line) for line in text.splitlines()])

    def chunk(self, folder, index, count, seed):
        """조각 하나 → <folder>/images/<조각>_*.jpg 와 <folder>/part/<조각>.jsonl. 이미 있으면 건너뛴다."""
        part = folder / "part" / f"{index:04d}.jsonl"
        if part.exists():
            return
        if shutil.disk_usage(folder).free < self.config["keep_free_gb"] * 1e9:
            raise RuntimeError(f"less than {self.config['keep_free_gb']} GB of disk left. What is made stays in {folder}")
        raw = folder / "part" / f"{index:04d}.raw"
        shutil.rmtree(raw, ignore_errors=True)
        self.draw(folder.name, raw, count, seed)
        lines = []
        for line in (raw / "labels.jsonl").read_text(encoding="utf-8").splitlines():
            label = json.loads(line)
            with Image.open(raw / label["image"]) as image:
                data, quality = photo(np.asarray(image.convert("RGB")), self.config["photo"], np.random.default_rng(self.grain(label)))
            label = self.label(label) | {"jpeg_quality": quality}
            label["image"] = f"images/{index:04d}_{Path(label['image']).stem}.jpg"
            (folder / label["image"]).write_bytes(data)
            if "mask" in label:
                mask = f"masks/{index:04d}_{Path(label['mask']).stem}.png"
                (folder / "masks").mkdir(exist_ok=True)
                shutil.move(raw / label["mask"], folder / mask)
                label["mask"] = mask
            lines.append(json.dumps(label, ensure_ascii=False) + "\n")
        shutil.rmtree(raw)
        part.with_suffix(".tmp").write_text("".join(lines), encoding="utf-8")
        part.with_suffix(".tmp").rename(part)
