import torch


def giou(center, size, truth_center, truth_size):
    """(n, 2) 가운데 · 크기 (0~1) 둘 → 1 - GIoU"""
    lo, hi, tlo, thi = center - size / 2, center + size / 2, truth_center - truth_size / 2, truth_center + truth_size / 2
    inter = (torch.minimum(hi, thi) - torch.maximum(lo, tlo)).clamp(min=0).prod(-1)
    union = size.prod(-1) + truth_size.prod(-1) - inter
    hull = (torch.maximum(hi, thi) - torch.minimum(lo, tlo)).prod(-1).clamp(min=1e-9)
    return 1 - inter / union.clamp(min=1e-9) + (hull - union) / hull


def loss(out, heat, target, cfg):
    """target: (배치, 8, h, w) = 가운데인가 · 크기 2 · 칸 안 2 · 축 2 · 무게 (cfg.w_teacher 면 뒤에 선생의 종류별 점수, 0 = 없음) → 더한 손실 · 항마다. 칸 안 자리와 상자는 가운데 칸에서, 크기와 축은 가운데 둘레의 칸들에서 (무게의 합은 물체마다 1)."""
    p = out[0].clamp(1e-4, 1 - 1e-4)
    peak = heat.eq(1).float()
    focal = -(torch.log(p) * (1 - p) ** 2 * peak + torch.log(1 - p) * p ** 2 * (1 - heat) ** 4 * (1 - peak)).sum() / peak.sum().clamp(min=1)
    b, y, x = torch.nonzero(target[:, 0], as_tuple=True)
    size, offset = (o[b, :, y, x] for o in out[1:3])
    truth, weight = target[b, 1:, y, x], target[:, 7:8]
    n, cell = max(len(b), 1), size.new_tensor([heat.shape[3], heat.shape[2]])
    at = torch.stack([x, y], 1)
    terms = {"heat": focal, "size": cfg.w_size * ((out[1] - target[:, 1:3]).abs() * weight).sum() / n, "offset": cfg.w_offset * (offset - truth[:, 2:4]).abs().sum() / n,
             "giou": cfg.w_giou * giou((at + offset) / cell, size, (at + truth[:, 2:4]) / cell, truth[:, 0:2]).sum() / n, "angle": cfg.w_angle * ((out[3] - target[:, 5:7]) ** 2 * weight).sum() / n}
    if cfg.w_teacher:  # 얼마나 확실한가는 빼고 어느 종류에 가까운가만 (softmax): 선생의 낮은 점수가 우리 점수를 끌어내리지 않는다
        said, ours = target[b, 8:, y, x], p[b, :, y, x]
        has = said.sum(1) > 0
        terms["teacher"] = -cfg.w_teacher * (said[has].clamp(1e-3, 1 - 1e-3).logit().softmax(1) * ours[has].logit().log_softmax(1)).sum() / n
    return sum(terms.values()), terms
