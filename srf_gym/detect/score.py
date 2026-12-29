"""검출기의 채점: AP 와 문턱에서의 답. numpy 만 쓴다 (망을 돌리지 않는 채점에서도 부른다)."""
import numpy as np

LEVELS = np.linspace(0.5, 0.95, 10)


def match(iou, level):
    """점수 순 검출 (행) 마다 맞춘 정답 번호 (-1 = 헛것). 정답 하나는 한 번만."""
    out, free = np.full(len(iou), -1), np.ones(iou.shape[1], bool)
    for i, row in enumerate(iou):
        if free.any():
            j = int(np.argmax(np.where(free, row, -1)))
            if row[j] >= level:
                out[i], free[j] = j, False
    return out


def average_precision(score, hit, truths):
    """COCO 의 101 점 AP."""
    tp = np.cumsum(hit[np.argsort(-score, kind="stable")])
    recall, precision = tp / truths, tp / np.arange(1, len(tp) + 1)
    precision = np.append(np.maximum.accumulate(precision[::-1])[::-1], 0.0)
    return float(precision[np.searchsorted(recall, np.linspace(0, 1, 101))].mean())


def mean_ap(rows, found, classes, overlaps):
    """overlaps(row, f): 그 장의 답 x 정답의 IoU 들 {"box": (n, m), …}. classes: 종류의 수
    → 종류마다 정답의 수 · {"box" …: {종류: [IoU 문턱마다 AP]}}"""
    names = [c for c in range(classes) if any((r["cls"] == c).any() for r in rows)]
    points = {}
    for row, f in zip(rows, found):
        for kind, iou in overlaps(row, f).items():
            for c in names:
                d = f["cls"] == c
                scores, hits = points.setdefault(kind, {}).setdefault(c, ([], []))
                scores.append(f["score"][d])
                hits.append(np.array([match(iou[d][:, row["cls"] == c], level) >= 0 for level in LEVELS]).reshape(len(LEVELS), -1))
    n = {c: sum(int((r["cls"] == c).sum()) for r in rows) for c in names}
    return n, {kind: {c: [average_precision(np.concatenate(scores), hit, n[c]) for hit in np.concatenate(hits, 1)] for c, (scores, hits) in table.items()} for kind, table in points.items()}


def summary(n, ap, classes):
    """mean_ap 의 답 → {"truths", "box" …: {"mAP50", "mAP50-95"}, "classes": {이름: {"n", "AP50", "AP50-95"}}}"""
    out = {"truths": sum(n.values())}
    for kind, table in ap.items():
        out[kind] = {"mAP50": float(np.mean([a[0] for a in table.values()])), "mAP50-95": float(np.mean(list(table.values())))}
    out["classes"] = {classes[c]: {"n": n[c], "AP50": a[0], "AP50-95": float(np.mean(a))} for c, a in ap["box"].items()}
    return out
