"""로봇의 몸: 바닥에 비춘 볼록 다각형. 크기를 손으로 적지 않고 모델의 충돌 모양 전부에서 얻는다."""
import mujoco
import numpy as np
import torch


def corners(model, data, geom):
    """geom 을 감싸는 점들 (세상 기준). 원기둥 · 구는 바깥에서 감싸는 32 각형으로."""
    kind, size = model.geom_type[geom], model.geom_size[geom]
    angle = (np.arange(32) + 0.5) * np.pi / 16
    circle = np.stack([np.cos(angle), np.sin(angle)], 1) / np.cos(np.pi / 32)
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[geom]
        first = model.mesh_vertadr[mesh]
        local = model.mesh_vert[first : first + model.mesh_vertnum[mesh]]
    elif kind == mujoco.mjtGeom.mjGEOM_BOX:
        local = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * size
    elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        local = np.concatenate([np.c_[circle * size[0], np.full(32, z)] for z in (-size[1], size[1])])
    elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:  # 둥근 바퀴: 그것을 감싸는 원기둥으로 (계획기의 몸과 같게)
        local = np.concatenate([np.c_[circle * size[:2], np.full(32, z)] for z in (-size[2], size[2])])
    elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        return data.geom_xpos[geom] + np.c_[circle * size[0], np.zeros(32)]  # 바닥에 비추면 어느 쪽에서나 원
    else:
        raise ValueError(f"몸에 모르는 모양이 있다: geom {geom} (꼴 {kind})")
    return local @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]


def convex_hull(points):
    """점 (개, 2) 을 감싸는 꼭짓점, 시계 반대. 거의 한 줄인 점 (0.1 mm 안팎) 은 버린다."""
    half = lambda ordered: _chain(ordered)[:-1]
    points = points[np.lexsort((points[:, 1], points[:, 0]))]
    return np.array(half(points) + half(points[::-1]))


def _turn(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _chain(points):
    out = []
    for p in points:
        while len(out) > 1 and _turn(out[-2], out[-1], p) <= 1e-4 * np.linalg.norm(p - out[-2]):
            out.pop()
        out.append(p)
    return out


def footprint(model, root, qpos):
    """root 아래의 충돌 모양 전부를 qpos 자세에서 root 의 바닥에 비춘 볼록 다각형 (꼭짓점, 2), 시계 반대."""
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_kinematics(model, data)
    body = model.body(root).id
    mine = [g for g in range(model.ngeom) if model.body_rootid[model.geom_bodyid[g]] == body and (model.geom_contype[g] or model.geom_conaffinity[g])]
    points = np.concatenate([corners(model, data, g) for g in mine])
    points = ((points - data.xpos[body]) @ data.xmat[body].reshape(3, 3))[:, :2]
    return convex_hull(points)


def rectangle(half):
    """half (…, 2) → 꼭짓점 (…, 4, 2), 시계 반대."""
    return half[..., None, :] * torch.tensor([[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]], device=half.device)


def _edges(a, b):
    """a 의 변마다 (바깥쪽으로 b 가 떨어진 거리의 최솟값, b 의 점까지의 거리). a · b: (…, 꼭짓점, 2), 시계 반대."""
    edge = a.roll(-1, -2) - a
    to = b[..., None, :, :] - a[..., :, None, :]  # (…, 변, 점, 2)
    length = edge.norm(dim=-1)
    outward = (to[..., 0] * edge[..., None, 1] - to[..., 1] * edge[..., None, 0]) / length[..., None]
    along = ((to * edge[..., None, :]).sum(-1) / length.square()[..., None]).clamp(0, 1)
    return outward.amin(-1).amax(-1), (to - along[..., None] * edge[..., None, :]).norm(dim=-1).flatten(-2).amin(-1)


def gap(a, b):
    """볼록 다각형 둘 사이의 틈 (겹치면 0)."""
    (apart_a, near_a), (apart_b, near_b) = _edges(a, b), _edges(b, a)
    return torch.where(torch.maximum(apart_a, apart_b) > 0, torch.minimum(near_a, near_b), 0.0)
