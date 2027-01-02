import math

import numpy as np

from .score import match


class Answers:
    """서버가 내는 답 (served) 을 정답과 맞춘 것: IoU 0.5, 종류까지 같아야 맞다. overlap(row, f): 답 x 정답의 IoU"""

    def __init__(self, rows, served, overlap):
        self.pairs = [match(overlap(row, f) * (f["cls"][:, None] == row["cls"][None]), 0.5) for row, f in zip(rows, served)]  # 답마다 맞춘 정답의 번호, -1 = 헛것
        self.rows, self.served = rows, served
        self.hit = np.concatenate([np.isin(np.arange(len(row["cls"])), got) for row, got in zip(rows, self.pairs)])  # 정답마다

    def truths(self, name):
        """정답마다의 값 (hit 과 같은 차례). 넓이는 "area" """
        return np.concatenate([(row["box"][:, 2:] - row["box"][:, :2]).prod(1) if name == "area" else row[name] for row in self.rows])

    def false(self):
        """헛것들 → (장의 번호, 답의 번호)"""
        return [(k, i) for k, got in enumerate(self.pairs) for i in np.flatnonzero(got < 0)]

    def at_threshold(self):
        right, false = int(self.hit.sum()), len(self.false())
        return {"precision": right / max(right + false, 1), "recall": float(self.hit.mean()) if len(self.hit) else None, "false": false}

    def recall(self, mask):
        """정답의 한 조각에서"""
        return {"n": int(mask.sum()), "recall": float(self.hit[mask].mean()) if mask.any() else None}

    def angle(self, classes):
        """classes (번호들) 의 맞춘 것에서: 긴 축의 오차 (도) 와, 각을 믿으라고 (confidence 0.5) 한 몫"""
        errors, lying, standing = [], [], []
        for row, f, got in zip(self.rows, self.served, self.pairs):
            for i, j in enumerate(got):
                if j < 0 or row["cls"][j] not in classes:
                    continue
                (standing if math.isnan(row["angle"][j]) else lying).append(f["confidence"][i] >= 0.5)
                if not math.isnan(row["angle"][j]):
                    d = (f["angle"][i] - row["angle"][j]) % math.pi
                    errors.append(math.degrees(min(d, math.pi - d)))
        share = lambda v: float(np.mean(v)) if v else None
        return {"n": len(errors), "median": float(np.median(errors)) if errors else None, "p90": float(np.percentile(errors, 90)) if errors else None,
                "over_15deg": share([e > 15 for e in errors]), "confident_lying": share(lying), "confident_standing": share(standing)}
