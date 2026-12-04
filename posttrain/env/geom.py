"""Số đo hình học thuần numpy cho reward: hộp bao, điểm bề mặt (Chamfer/F-score/nc), thống kê bộ phận.

Thành phần liên thông / mảnh lơ lửng / tự cắt do Hullyeah đo (env/hullyeah.py, harness.check_mesh).

geometry_stats(parts, npts) với parts = [(tên bộ phận, tri [N,3,3])] (toạ độ thế giới)
→ (res, P [-1,1]^3, Ppart, part_names, N pháp tuyến mặt tại điểm).
"""
import numpy as np


def geometry_stats(parts, npts: int):
    res = {}
    if not parts:
        return res, None, None, [], None
    T = np.concatenate([p[1] for p in parts])
    if not np.isfinite(T).all():
        res["nonfinite"] = True
        T = np.nan_to_num(T, nan=0.0, posinf=0.0, neginf=0.0)
    flat = T.reshape(-1, 3)
    mn, mx = flat.min(0), flat.max(0)
    center, extent = (mn + mx) / 2, float((mx - mn).max())
    res["bbox_size"] = [round(float(x), 6) for x in (mx - mn)]
    res["extent"] = extent
    scale = 2.0 / max(extent, 1e-9)
    Tn = (T - center) * scale
    a, b = Tn[:, 1] - Tn[:, 0], Tn[:, 2] - Tn[:, 0]
    area = np.linalg.norm(np.cross(a, b), axis=1) / 2

    part_names, part_idx = [], []
    for name, tri in parts:
        if name not in part_names:
            part_names.append(name)
        part_idx.append(np.full(len(tri), part_names.index(name), dtype=np.int32))
    part_idx = np.concatenate(part_idx)

    # điểm bề mặt theo diện tích (+ pháp tuyến mặt tại điểm, cho normal consistency)
    P, Ppart, N = None, None, None
    if area.sum() > 0:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(Tn), size=npts, p=area / area.sum())
        u, v = rng.random((npts, 1)), rng.random((npts, 1))
        flip = (u + v) > 1
        u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
        P = (Tn[idx, 0] + u * a[idx] + v * b[idx]).astype(np.float32)
        Ppart = part_idx[idx].astype(np.int16)
        cr = np.cross(a[idx], b[idx])
        N = (cr / (np.linalg.norm(cr, axis=1, keepdims=True) + 1e-12)).astype(np.float32)

    # thống kê bộ phận (bbox theo đơn vị của chương trình, chưa chuẩn hoá)
    tot = max(float(area.sum()), 1e-12)
    res["parts"] = {}
    for i, n in enumerate(part_names):
        Ti = T[part_idx == i].reshape(-1, 3)
        res["parts"][n] = {"tris": int((part_idx == i).sum()), "area_frac": round(float(area[part_idx == i].sum() / tot), 4),
                           "bbox": [[round(float(x), 3) for x in Ti.min(0)], [round(float(x), 3) for x in Ti.max(0)]]}
    return res, P, Ppart, part_names, N
