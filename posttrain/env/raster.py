"""Bộ dựng ảnh thuần numpy (thay Cycles): z-buffer tam giác, một lần raster mỗi góc → mọi bản đồ.

Camera giữ nguyên quy ước harness cũ: nhìn vào tâm hộp bao từ (az, el), Z lên, FOV 40°, khoảng cách d = 2.6·extent
(extent = cạnh lớn nhất của hộp bao). Mỗi góc cho:
  color  : RGBA 8-bit, albedo · (0.6 nền trời + 0.955·max(0, n·L) mặt trời) trong không gian tuyến tính → sRGB
  view   : như color nhưng albedo xám 0.7 (ảnh "grey" cũ)
  normal : RGBA 8-bit, rgb = (n_cam + 1) / 2, n_cam = (phải, lên, về phía camera), alpha = mask
  depth  : xám 16-bit, t = (z_view − d) / (2·extent) + 0.5 (kẹp [0, 1]), nền 0
  matid / partid : mỗi vật liệu / bộ phận một màu phẳng (palette 4×4×4 như harness cũ)
Khử răng cưa: raster ở ss× độ phân giải; ảnh màu/xám/alpha lấy trung bình khối, pháp tuyến trung bình theo mask,
độ sâu/ID lấy mẫu gần tâm khối (không trộn màu ở mép).
"""
from __future__ import annotations

import math

import numpy as np

FOV = math.radians(40.0)
SUN = np.array([0.383, -0.663, 0.643])
SUN = SUN / np.linalg.norm(SUN)
AMBIENT, SUN_K = 0.6, 3.0 / math.pi
ID_LEVELS = (0.0, 1 / 3, 2 / 3, 1.0)


def id_color(i: int):
    """Màu 8-bit của khoá thứ i (1-based): 63 màu cách xa nhau trên lưới 4×4×4, bỏ đen (như harness cũ, Raw)."""
    k = (i - 1) % 63 + 1
    return tuple(int(round(v * 255)) for v in (ID_LEVELS[k % 4], ID_LEVELS[(k // 4) % 4], ID_LEVELS[(k // 16) % 4]))


def cam_basis(az, el):
    """(right, up, back) của camera nhìn vào tâm từ góc (az, el), Z lên."""
    a, e = math.radians(az), math.radians(el)
    back = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    f = -back
    r = np.cross(f, [0.0, 0.0, 1.0])
    r = r / np.linalg.norm(r) if np.linalg.norm(r) > 1e-6 else np.array([-math.sin(a), math.cos(a), 0.0])
    return r, np.cross(r, f), back


def srgb_to_lin(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(c):
    c = np.clip(np.asarray(c, float), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def rasterize(tri: np.ndarray, center, extent: float, az: float, el: float, size: int):
    """tri [N,3,3] thế giới. Trả về (tid [H,W] int (−1 nền), bary [H,W,3], zview [H,W], basis, d)."""
    r, u, b = cam_basis(az, el)
    d = 2.6 * extent
    cam = np.asarray(center, float) + d * b
    V = tri.reshape(-1, 3) - cam
    xc, yc, zc = V @ r, V @ u, -(V @ b)
    f = 1.0 / math.tan(FOV / 2)
    near = max(d * 0.01, 1e-6)
    zc_safe = np.maximum(zc, near)
    px = ((f * xc / zc_safe) + 1) * 0.5 * size
    py = (1 - f * yc / zc_safe) * 0.5 * size
    P = np.stack([px, py], 1).reshape(-1, 3, 2)
    Z = zc.reshape(-1, 3)
    H = W = size
    tid = np.full(H * W, -1, np.int64)
    zbuf = np.full(H * W, np.inf)
    bary = np.zeros((H * W, 3))
    ok = (Z > near).all(1)
    x0 = np.floor(P[:, :, 0].min(1) - 0.5).clip(0, W - 1).astype(np.int64)
    x1 = np.ceil(P[:, :, 0].max(1) - 0.5).clip(0, W - 1).astype(np.int64)
    y0 = np.floor(P[:, :, 1].min(1) - 0.5).clip(0, H - 1).astype(np.int64)
    y1 = np.ceil(P[:, :, 1].max(1) - 0.5).clip(0, H - 1).astype(np.int64)
    a = P[:, 1] - P[:, 0]
    c2 = P[:, 2] - P[:, 0]
    area = a[:, 0] * c2[:, 1] - a[:, 1] * c2[:, 0]
    ok &= np.abs(area) > 1e-12
    ok &= (P[:, :, 0].max(1) >= 0) & (P[:, :, 0].min(1) < W) & (P[:, :, 1].max(1) >= 0) & (P[:, :, 1].min(1) < H)
    idx = np.nonzero(ok)[0]
    if len(idx) and _NB is not None:
        _NB(idx.astype(np.int64), x0, x1, y0, y1, np.ascontiguousarray(P, np.float64),
            np.ascontiguousarray(Z, np.float64), area, W, tid, zbuf, bary)
    elif len(idx):
        bw = (x1 - x0 + 1)[idx]
        bh = (y1 - y0 + 1)[idx]
        n = bw * bh
        # xử lý theo lô để giới hạn bộ nhớ
        lim = 4_000_000
        start = 0
        cum = np.cumsum(n)
        while start < len(idx):
            base = cum[start - 1] if start else 0
            end = int(np.searchsorted(cum, base + lim, side="right"))
            end = max(end, start + 1)
            _raster_chunk(idx[start:end], bw[start:end], bh[start:end], n[start:end], x0, y0, P, Z, area, W,
                          tid, zbuf, bary)
            start = end
    return tid.reshape(H, W), bary.reshape(H, W, 3), np.where(np.isfinite(zbuf), zbuf, 0).reshape(H, W), (r, u, b), d


def _make_nb():
    """Nhân raster biên dịch bằng numba (cùng quy tắc với bản numpy: tâm điểm ảnh +0.5, cạnh ≥ −1e-9, z nhỏ hơn
    hẳn mới ghi đè → hoà giữ tam giác chỉ số nhỏ). Không có numba → None (dùng bản numpy)."""
    try:
        import numba
    except ImportError:
        return None

    @numba.njit(cache=True, nogil=True)
    def kern(idx, x0, x1, y0, y1, P, Z, area, W, tid, zbuf, bary):
        for k in range(idx.shape[0]):
            t = idx[k]
            ax, ay = P[t, 0, 0], P[t, 0, 1]
            bx, by = P[t, 1, 0], P[t, 1, 1]
            cx, cy = P[t, 2, 0], P[t, 2, 1]
            A = area[t]
            z0, z1, z2 = Z[t, 0], Z[t, 1], Z[t, 2]
            for ys in range(y0[t], y1[t] + 1):
                sy = ys + 0.5
                for xs in range(x0[t], x1[t] + 1):
                    sx = xs + 0.5
                    l0 = ((bx - sx) * (cy - sy) - (by - sy) * (cx - sx)) / A
                    if l0 < -1e-9:
                        continue
                    l1 = ((cx - sx) * (ay - sy) - (cy - sy) * (ax - sx)) / A
                    if l1 < -1e-9:
                        continue
                    l2 = ((ax - sx) * (by - sy) - (ay - sy) * (bx - sx)) / A
                    if l2 < -1e-9:
                        continue
                    z = 1.0 / (l0 / z0 + l1 / z1 + l2 / z2)
                    p = ys * W + xs
                    if z < zbuf[p]:
                        zbuf[p] = z
                        tid[p] = t
                        bary[p, 0] = l0 / z0 * z
                        bary[p, 1] = l1 / z1 * z
                        bary[p, 2] = l2 / z2 * z
    return kern


_NB = _make_nb()


def _raster_chunk(ids, bw, bh, n, x0, y0, P, Z, area, W, tid, zbuf, bary):
    t = np.repeat(ids, n)
    off = np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n)
    bwr = np.repeat(bw, n)
    xs = x0[t] + off % bwr
    ys = y0[t] + off // bwr
    sx, sy = xs + 0.5, ys + 0.5
    p0, p1, p2 = P[t, 0], P[t, 1], P[t, 2]
    w0 = (p1[:, 0] - sx) * (p2[:, 1] - sy) - (p1[:, 1] - sy) * (p2[:, 0] - sx)
    w1 = (p2[:, 0] - sx) * (p0[:, 1] - sy) - (p2[:, 1] - sy) * (p0[:, 0] - sx)
    w2 = (p0[:, 0] - sx) * (p1[:, 1] - sy) - (p0[:, 1] - sy) * (p1[:, 0] - sx)
    A = area[t]
    l0, l1, l2 = w0 / A, w1 / A, w2 / A
    inside = (l0 >= -1e-9) & (l1 >= -1e-9) & (l2 >= -1e-9)
    if not inside.any():
        return
    t, xs, ys, l0, l1, l2 = t[inside], xs[inside], ys[inside], l0[inside], l1[inside], l2[inside]
    z0, z1, z2 = Z[t, 0], Z[t, 1], Z[t, 2]
    # nội suy phối cảnh đúng: 1/z tuyến tính trên màn hình
    iz = l0 / z0 + l1 / z1 + l2 / z2
    z = 1.0 / iz
    pix = ys * W + xs
    order = np.lexsort((z, pix))
    pix_s, z_s = pix[order], z[order]
    first = np.ones(len(pix_s), bool)
    first[1:] = pix_s[1:] != pix_s[:-1]
    sel = order[first]
    p = pix[sel]
    better = z[sel] < zbuf[p]
    sel, p = sel[better], p[better]
    zbuf[p] = z[sel]
    tid[p] = t[sel]
    zz = z[sel]
    bary[p] = np.stack([l0[sel] / z0[sel], l1[sel] / z1[sel], l2[sel] / z2[sel]], 1) * zz[:, None]


def render_view(tri, vnorm, tri_color, tri_mat, tri_part, center, extent, az, el, res=256, ss=2):
    """Một góc → dict mảng: color, view (RGBA uint8), normal (RGBA uint8), depth (uint16), matid, partid (RGB uint8
    theo chỉ số 0-based; −1 nền → 0). tri_color: [N,3] sRGB 0..1."""
    S = res * ss
    tid, bary, zv, (r, u, b), d = rasterize(tri, center, extent, az, el, S)
    m = tid >= 0
    mi = np.nonzero(m.reshape(-1))[0]                 # chỉ tính ở điểm ảnh có hình
    t = tid.reshape(-1)[mi]
    bc = bary.reshape(-1, 3)[mi]
    n = np.einsum("pk,pkc->pc", bc, vnorm[t])
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    pts = np.einsum("pk,pkc->pc", bc, tri[t])
    cam = np.asarray(center, float) + d * b
    flip = (n * (cam - pts)).sum(-1) < 0             # quay pháp tuyến về phía camera (như Cycles ở mặt sau)
    n[flip] = -n[flip]
    shade = AMBIENT + SUN_K * np.clip(n @ SUN, 0.0, None)
    col = np.zeros((S * S, 3))
    grey = np.zeros((S * S, 3))
    ncam = np.zeros((S * S, 3))
    col[mi] = lin_to_srgb(srgb_to_lin(tri_color)[t] * shade[:, None])
    grey[mi] = lin_to_srgb(0.7 * shade)[:, None]
    ncam[mi] = np.stack([n @ r, n @ u, n @ b], -1)
    col, grey, ncam = col.reshape(S, S, 3), grey.reshape(S, S, 3), ncam.reshape(S, S, 3)

    def down(x):  # trung bình khối ss×ss (cộng các lát cắt: nhanh hơn reshape().mean() nhiều lần)
        x = x.reshape(S, S, -1)
        acc = np.zeros((res, res, x.shape[-1]))
        for i in range(ss):
            for j in range(ss):
                acc += x[i::ss, j::ss]
        return acc / (ss * ss)

    a = down(m[..., None].astype(float))[..., 0]
    col_d = down(col) / np.maximum(a[..., None], 1e-9)
    grey_d = down(grey) / np.maximum(a[..., None], 1e-9)
    nrm_d = down(ncam)
    nrm_d /= np.linalg.norm(nrm_d, axis=-1, keepdims=True) + 1e-12
    c = ss // 2  # mẫu gần tâm khối cho dữ liệu rời rạc
    mid = m[c::ss, c::ss]
    tmid = tid[c::ss, c::ss]
    zmid = zv[c::ss, c::ss]

    def rgba(rgb, alpha):
        return np.concatenate([np.round(np.clip(rgb, 0, 1) * 255), np.round(alpha[..., None] * 255)], -1).astype(np.uint8)

    out = {"color": rgba(col_d, a), "view": rgba(grey_d, a)}
    nm = np.where(mid[..., None], (nrm_d + 1) / 2, 0.0)
    out["normal"] = rgba(nm, mid.astype(float))
    tdep = np.clip((zmid - d) / (2 * extent) + 0.5, 0, 1)
    out["depth"] = np.where(mid, np.round(tdep * 65535), 0).astype(np.uint16)
    for key, lab in (("matid", tri_mat), ("partid", tri_part)):
        if lab is None:
            continue
        L = np.where(mid, lab[np.where(mid, tmid, 0)], -1)
        pal = np.array([(0, 0, 0)] + [id_color(i + 1) for i in range(int(lab.max()) + 1 if len(lab) else 0)], np.uint8)
        img = pal[L + 1]
        out[key] = np.concatenate([img, (mid * 255).astype(np.uint8)[..., None]], -1)
    out["basis"] = (r, u, b)
    out["d"] = d
    return out
