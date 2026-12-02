"""Test local (không Blender) cho normal/depth map: python -m pytest -q posttrain/tests/test_maps.py

Cảnh tổng hợp có đáp án biết trước (kiểu tests/ của image-to-sculpt): ray-cast cầu và hộp xoay bằng numpy ở đúng
4 camera chuẩn của harness, ghi ảnh theo đúng mã hoá của harness.render_maps, rồi kiểm tra:
  - giống hệt → nrm = 1, lỗi pháp tuyến 0, sai số độ sâu 0;
  - bộ phận dời +X nằm trong bóng đổ → độ dời suy từ độ sâu chỉ về +X, đúng độ lớn;
  - hộp xoay 25° quanh Z → lỗi pháp tuyến của bộ phận lớn;
  - tham chiếu đối xứng, ứng viên có bộ phận lệch → báo đối xứng và đúng bộ phận;
  - reward có thành phần nrm, phản hồi văn bản có các dòng mới.
"""
import json
import math
import os
import sys

import numpy as np
import pytest
from PIL import Image

PT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, PT)
from env import maps as M  # noqa: E402
from env.reward import STD_AZ, RewardConfig, Scorer  # noqa: E402

RES = 112
PAL = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255)]


# ---------------------------------------------------------------------------------------------- ray-cast
def _sphere(c, r):
    return ("s", np.asarray(c, float), float(r))


def _box(c, half, rz_deg=0.0):
    a = math.radians(rz_deg)
    R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
    return ("b", np.asarray(c, float), np.asarray(half, float), R)


def _bounds(prims):
    lo, hi = np.full(3, 1e9), np.full(3, -1e9)
    for p in prims:
        if p[0] == "s":
            lo, hi = np.minimum(lo, p[1] - p[2]), np.maximum(hi, p[1] + p[2])
        else:
            corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * p[2]
            w = corners @ p[3].T + p[1]
            lo, hi = np.minimum(lo, w.min(0)), np.maximum(hi, w.max(0))
    return lo, hi


def _hit(prim, o, D):
    """t (inf nếu trượt) và pháp tuyến thế giới cho các tia o + t·D."""
    n = np.zeros_like(D)
    if prim[0] == "s":
        oc = o - prim[1]
        b = D @ oc
        cc = oc @ oc - prim[2] ** 2
        disc = b * b - cc
        t = np.where(disc > 0, -b - np.sqrt(np.maximum(disc, 0)), np.inf)
        t = np.where(t > 0, t, np.inf)
        P = o + D * np.where(np.isfinite(t), t, 0)[:, None]
        n = (P - prim[1]) / prim[2]
        return t, n
    _, c, h, R = prim
    ol, Dl = (o - c) @ R, D @ R
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (-h - ol) / Dl, (h - ol) / Dl
    tmin, tmax = np.minimum(t1, t2), np.maximum(t1, t2)
    tn, tf = tmin.max(1), tmax.min(1)
    ok = (tn <= tf) & (tn > 0)
    t = np.where(ok, tn, np.inf)
    ax = tmin.argmax(1)
    nl = np.zeros_like(D)
    nl[np.arange(len(D)), ax] = -np.sign(Dl[np.arange(len(D)), ax])
    return t, nl @ R.T


def render(prims, out_dir, names, color=(180, 120, 90)):
    """Ghi view/color/normal/depth/partid cho 4 góc chuẩn + result.json + points.npy như harness."""
    os.makedirs(out_dir, exist_ok=True)
    lo, hi = _bounds(prims)
    ctr, ext = (lo + hi) / 2, float((hi - lo).max())
    d = 5.2 * ext / 2
    tan = math.tan(math.radians(20))
    xs = (np.arange(RES) + 0.5) / RES * 2 - 1
    X, Y = np.meshgrid(xs, -xs)
    for az in STD_AZ:
        r, u, back = M.cam_basis(az)
        o = ctr + d * back
        D = -back[None] + (X.reshape(-1, 1) * tan) * r[None] + (Y.reshape(-1, 1) * tan) * u[None]
        D /= np.linalg.norm(D, axis=1, keepdims=True)
        best_t = np.full(len(D), np.inf)
        best_n = np.zeros_like(D)
        best_p = np.zeros(len(D), int)
        for i, pr in enumerate(prims):
            t, n = _hit(pr, o, D)
            m = t < best_t
            best_t[m], best_n[m], best_p[m] = t[m], n[m], i + 1
        hit = np.isfinite(best_t)
        nc = np.stack([best_n @ r, best_n @ u, best_n @ back], -1)
        zview = np.where(hit, best_t * (D @ -back), 0)
        tq = np.where(hit, np.clip((zview - d) / (2 * ext) + 0.5, 0, 1), 0)
        a = (hit * 255).astype(np.uint8).reshape(RES, RES)
        nrgb = (np.clip((nc + 1) / 2, 0, 1) * 255).round().astype(np.uint8).reshape(RES, RES, 3)
        Image.fromarray(np.dstack([nrgb, a])).save(os.path.join(out_dir, f"normal_{az:03d}.png"))
        Image.fromarray((tq * 65535).round().astype(np.uint16).reshape(RES, RES)).save(
            os.path.join(out_dir, f"depth_{az:03d}.png"))
        shade = np.clip(0.4 + 0.6 * nc[:, 2], 0, 1).reshape(RES, RES, 1)
        grey = (shade * 180).astype(np.uint8)
        Image.fromarray(np.dstack([grey, grey, grey, a])).save(os.path.join(out_dir, f"view_{az:03d}.png"))
        col = (shade * np.array(color)).astype(np.uint8)
        Image.fromarray(np.dstack([col, a])).save(os.path.join(out_dir, f"color_{az:03d}.png"))
        pid = np.zeros((RES * RES, 3), np.uint8)
        for i in range(len(prims)):
            pid[best_p == i + 1] = PAL[i]
        Image.fromarray(np.dstack([pid.reshape(RES, RES, 3), a])).save(os.path.join(out_dir, f"partid_{az:03d}.png"))
    # điểm bề mặt, số điểm theo diện tích như harness (mật độ đều); hộp: chọn mặt đều (đủ cho test)
    rng = np.random.default_rng(0)
    pts, part = [], []
    for i, pr in enumerate(prims):
        area = 4 * math.pi * pr[2] ** 2 if pr[0] == "s" else 8 * (pr[2][0] * pr[2][1] + pr[2][1] * pr[2][2]
                                                                    + pr[2][0] * pr[2][2])
        npt = max(50, int(600 * area))
        if pr[0] == "s":
            v = rng.normal(size=(npt, 3))
            P = pr[1] + pr[2] * v / np.linalg.norm(v, axis=1, keepdims=True)
        else:
            q = rng.uniform(-1, 1, size=(npt, 3))
            k = np.abs(q).argmax(1)
            q[np.arange(len(q)), k] = np.sign(q[np.arange(len(q)), k])
            P = (q * pr[2]) @ pr[3].T + pr[1]
        pts.append(P)
        part.append(np.full(len(P), i, np.int16))
    P = (np.concatenate(pts) - ctr) * (2 / ext)
    np.save(os.path.join(out_dir, "points.npy"), P.astype(np.float32))
    np.save(os.path.join(out_dir, "points_part.npy"), np.concatenate(part))
    res = {"ok": True, "tris": 1000, "extent": ext, "bbox_size": [float(x) for x in hi - lo],
           "part_names": names, "part_ids": {"palette": [list(c) for c in PAL[:len(prims)]]},
           "parts": {n: {"tris": 100, "bbox": None} for n in names}, "main_island_frac": 1.0}
    json.dump(res, open(os.path.join(out_dir, "result.json"), "w"))
    return res


BODY = _sphere((0, 0, 0), 1.0)
NOSE = _sphere((0, -0.85, 0.0), 0.3)


# ---------------------------------------------------------------------------------------------- test
def test_encoding_roundtrip(tmp_path):
    render([BODY], str(tmp_path / "a"), ["body"])
    v = M.load_view(str(tmp_path / "a"), 45)
    assert v["mask"].sum() > 0.2 * RES * RES  # cầu chiếm ~23% khung (camera 2.6·extent, FOV 40°)
    # tâm ảnh nhìn thẳng vào cầu: pháp tuyến hướng về camera, độ sâu ≈ −bán kính (đơn vị extent = 2)
    c = RES // 2
    assert v["n"][c, c, 2] > 0.98
    assert abs(v["z"][c, c] - (-0.5)) < 0.02
    m = M.load_view(str(tmp_path / "a"), 45, mirror=True)
    assert np.allclose(m["n"][:, ::-1, 0][v["mask"]], -v["n"][..., 0][v["mask"]])


def test_identical_is_perfect(tmp_path):
    render([BODY, NOSE], str(tmp_path / "t"), ["body", "nose"])
    for az in STD_AZ:
        T = M.load_view(str(tmp_path / "t"), az)
        m, _ = M.compare(T, T)
        assert m["iou"] == 1.0 and m["nrm"] > 0.99 and m["normal_med"] < 1.0 and m["depth_err"] < 1e-3
        assert abs(m["rough_ratio"] - 1) < 1e-6 and m["outline"] < 1e-9


def _analyze(tmp_path, tgt, cand, names):
    from agent.feedback import analyze, format_report
    render(tgt, str(tmp_path / "t"), names)
    res = render(cand, str(tmp_path / "c"), names)
    rep = analyze(str(tmp_path / "t"), str(tmp_path / "c"), res, {"rot_k": 0, "mirror": False})
    return rep, format_report(rep)


def test_depth_offset_inside_silhouette(tmp_path):
    rep, txt = _analyze(tmp_path, [BODY, NOSE], [BODY, _sphere((0.25, -0.85, 0.0), 0.3)], ["body", "nose"])
    g = next(p for p in rep["parts"] if p["name"] == "nose")["geo"]
    off = np.array(g["offset_xy"])
    assert g["depth_views"] >= 2  # mũi ở mặt trước: chỉ 2 góc (225°, 315°) thấy
    assert off[0] > 0.12 and abs(off[1]) < 0.6 * off[0], g
    body = next(p for p in rep["parts"] if p["name"] == "body")["geo"]
    assert np.hypot(*body["offset_xy"]) < 0.05 and abs(body["bulge"]) < 0.05
    assert rep["sheet"] and os.path.exists(rep["sheet"]) and os.path.exists(rep["nerr"])
    assert "Surface (normal & depth maps)" in txt


def test_bulge_and_sunk(tmp_path):
    rep, _ = _analyze(tmp_path, [_box((0, 0, 0), (1, 1, 1)), _sphere((0, 0, 0), 0.5)],
                      [_box((0, 0, 0), (1, 1, 1)), _sphere((0, 0, 0), 0.5)], ["base", "x"])
    assert abs(next(p for p in rep["parts"] if p["name"] == "base")["geo"]["bulge"]) < 0.02


def test_rotated_part_normal_error(tmp_path):
    rep, txt = _analyze(tmp_path, [_box((0, 0, 0), (1.0, 0.5, 0.4), 0.0)], [_box((0, 0, 0), (1.0, 0.5, 0.4), 25.0)],
                        ["slab"])
    assert rep["parts"][0]["geo"]["normal_med"] >= 15


def test_symmetry_and_proportions(tmp_path):
    legs = [_sphere((-0.6, 0, -0.9), 0.3), _sphere((0.6, 0, -0.9), 0.3)]
    rep, txt = _analyze(tmp_path, [BODY] + legs, [BODY, legs[0], _sphere((0.6, 0.5, -0.9), 0.3)],
                        ["body", "leg_l", "leg_r"])
    sx = rep["symmetry"]["X"]
    assert sx["ref"] > 0.9 and sx["yours"] < sx["ref"] - 0.05
    assert {n for n, _ in sx["breakers"]} & {"leg_l", "leg_r"}
    assert "Symmetry:" in txt
    rep2, txt2 = _analyze(tmp_path / "p", [_box((0, 0, 0), (1, 0.5, 0.5))], [_box((0, 0, 0), (1, 0.5, 0.8))], ["b"])
    assert "Overall size" in txt2 and "Z too long" in txt2


def test_reward_nrm(tmp_path):
    render([BODY, NOSE], str(tmp_path / "t"), ["body", "nose"])
    r1 = render([BODY, NOSE], str(tmp_path / "c1"), ["body", "nose"])
    r2 = render([BODY, _box((0, -0.8, 0), (0.3, 0.3, 0.3), 30)], str(tmp_path / "c2"), ["body", "nose"])
    sc = Scorer(RewardConfig(use_sem=False))
    a = sc.score(r1, str(tmp_path / "c1"), str(tmp_path / "t"))
    b = sc.score(r2, str(tmp_path / "c2"), str(tmp_path / "t"))
    assert a["nrm"] > 0.99 and b["nrm"] < a["nrm"] - 0.02
    assert a["total"] > b["total"]
    assert "map_normal_med" in b and "map_outline" in b
    # target không có bản đồ → không có nrm, tổng như trước
    for f in os.listdir(tmp_path / "t"):
        if f.startswith(("normal_", "depth_")):
            os.remove(tmp_path / "t" / f)
    c = Scorer(RewardConfig(use_sem=False)).score(r1, str(tmp_path / "c1"), str(tmp_path / "t"))
    assert "nrm" not in c


def test_harness_cam_basis_matches():
    sys.path.insert(0, os.path.join(PT, "tests"))
    from test_agent import _harness
    h = _harness()
    for az, el in ((45, 25), (135, 25), (300, -10), (10, 60)):
        for x, y in zip(h.cam_basis(az, el), M.cam_basis(az, el)):
            assert np.allclose(x, y)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
