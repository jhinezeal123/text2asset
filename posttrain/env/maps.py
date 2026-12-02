"""Bản đồ hình học theo góc nhìn (CPU: numpy + PIL + scipy): đọc, so sánh, quy về bộ phận, đối xứng, map sheet.

Ý tưởng lấy từ gokayfem/image-to-sculpt (`i2s/maps.py`, `register.py`, `references/checking.md`), chuyển sang bài
toán "LLM viết code": KHÔNG để một con số đại diện chất lượng, đo song song nhiều bản đồ ở từng góc:
  iou          bóng đổ
  outline      khoảng cách trung bình giữa hai đường viền (px, đối xứng) — còn phân biệt được khi IoU đã bão hoà
  normal_med   góc lệch trung vị giữa pháp tuyến hai bên (độ, trong phần giao, bỏ mép)
  normal_p15   % pixel lệch < 15°
  rough_ratio  độ gồ ghề (góc giữa pháp tuyến và bản làm mờ 3 px) của ứng viên ÷ của tham chiếu: 1 = như nhau,
               > 1 = sần/khối gãy hơn, < 1 = trơn/phẳng hơn
  depth_err    sai số độ sâu trung bình (% kích thước vật) — tham chiếu nhìn thấy mặt ở đâu
  nrm          điểm pháp tuyến [0, 1]: Σ_giao max(0, 1 − góc/45°) / |hợp| (thiếu/thừa tính 0) → vào reward
Theo bộ phận (nhờ ảnh partid của ứng viên):
  - lệch độ sâu Δ = z_ứng viên − z_tham chiếu ở từng góc → bình phương tối thiểu ra độ dời ngang (X, Y) theo đơn vị
    chương trình + thành phần "phồng/lún" chung mọi góc (với 4 góc cùng cao độ 25°, dời dọc Z và phồng không tách
    được bằng độ sâu: dời dọc đã có ở phân tích bóng đổ);
  - pháp tuyến: góc lệch trung vị (sai loại hình / sai hướng). Không ước lượng phép quay theo từng pixel: khi bộ phận
    xoay ~20° trở lên, mặt của nó đổi chỗ trong ảnh và cặp pixel ghép sai mặt (thử Kabsch trên hộp xoay 25°: ra 2.5°).
Đối xứng gương (trên điểm bề mặt): tham chiếu đối xứng qua mặt nào, chương trình có giữ không, bộ phận nào phá vỡ.

Mã hoá ảnh (env/harness.py render_maps): normal_AAA.png rgb = (n_cam + 1)/2 (phải, lên, về camera), alpha = mask;
depth_AAA.png xám 16-bit t = (z_view − d)/(2·extent) + 0.5, nền 0 → z tương đối tâm hộp bao, đơn vị = extent.
"""
from __future__ import annotations

import math
import os

import numpy as np
from PIL import Image

ROUGH_SIGMA = 3.0
NRM_FULL_DEG = 45.0


# ---------------------------------------------------------------------------------------------- đọc
def cam_basis(az: float, el: float = 25.0):
    """(right, up, back) thế giới của camera ở (az, el) — giống harness.cam_basis."""
    a, e = math.radians(az), math.radians(el)
    back = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    r = np.cross(-back, [0.0, 0.0, 1.0])
    n = np.linalg.norm(r)
    r = r / n if n > 1e-6 else np.array([-math.sin(a), math.cos(a), 0.0])
    return r, np.cross(r, -back), back


def _name(prefix, az, el=25):
    return f"{prefix}_{int(az):03d}.png" if el == 25 else f"{prefix}_{int(az):03d}_{int(el):+03d}.png"


def _nearest(a: np.ndarray, hw) -> np.ndarray:
    H, W = hw
    if a.shape[:2] == (H, W):
        return a
    ys = np.minimum((np.arange(H) + 0.5) * a.shape[0] / H, a.shape[0] - 1).astype(int)
    xs = np.minimum((np.arange(W) + 0.5) * a.shape[1] / W, a.shape[1] - 1).astype(int)
    return a[ys][:, xs]


def has_maps(d: str, az: float = 45, el: float = 25) -> bool:
    return os.path.exists(os.path.join(d, _name("normal", az, el))) and os.path.exists(
        os.path.join(d, _name("depth", az, el)))


def load_view(d: str, az: float, el: float = 25, hw=None, mirror: bool = False) -> dict | None:
    """{'mask', 'n' (H,W,3 pháp tuyến camera, đơn vị), 'z' (H,W độ sâu tương đối tâm, đơn vị extent, NaN ngoài vật)}.
    hw=(H, W): đưa về độ phân giải này (lấy mẫu gần nhất, không trộn mép). mirror: lật ngang ảnh (và đổi dấu n_x)."""
    pn, pd = os.path.join(d, _name("normal", az, el)), os.path.join(d, _name("depth", az, el))
    if not (os.path.exists(pn) and os.path.exists(pd)):
        return None
    rgba = np.asarray(Image.open(pn).convert("RGBA"))
    dep = np.asarray(Image.open(pd))
    if dep.ndim == 3:
        dep = dep[..., 0]
    dep = dep.astype(np.float64) / (65535.0 if dep.max() > 255 or dep.dtype != np.uint8 else 255.0)
    if hw is not None:
        rgba, dep = _nearest(rgba, hw), _nearest(dep, hw)
    mask = rgba[..., 3] > 127
    n = rgba[..., :3].astype(np.float64) / 127.5 - 1.0
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
    n = np.where((n[..., 2:3] < -0.2), -n, n)  # mặt quay lưng (pháp tuyến ngược) → quay về camera
    z = np.where(mask & (dep > 0), (dep - 0.5) * 2.0, np.nan)
    if mirror:
        mask, n, z = mask[:, ::-1], n[:, ::-1].copy(), z[:, ::-1]
        n[..., 0] *= -1
    n[~mask] = 0
    return {"mask": mask, "n": n, "z": z}


# ---------------------------------------------------------------------------------------------- so sánh một góc
def _edt(m):
    from scipy import ndimage
    return ndimage.distance_transform_edt(m)


def _edge(m):
    from scipy import ndimage
    return m & ~ndimage.binary_erosion(m)


def roughness(n, mask, sigma=ROUGH_SIGMA):
    """Góc (độ) giữa pháp tuyến và bản làm mờ của nó, NaN ở mép (giống i2s.maps.roughness)."""
    from scipy import ndimage
    m = mask.astype(np.float64)
    nb = np.stack([ndimage.gaussian_filter(n[..., k] * m, sigma) for k in range(3)], -1)
    nb /= np.maximum(np.linalg.norm(nb, axis=-1, keepdims=True), 1e-9)
    ang = np.degrees(np.arccos(np.clip((nb * n).sum(-1), -1, 1)))
    inner = ndimage.binary_erosion(mask, iterations=int(2 * sigma + 2))
    return np.where(inner, ang, np.nan)


def compare(T: dict, C: dict) -> tuple[dict, dict]:
    """So bản đồ ứng viên C với tham chiếu T (cùng camera, cùng kích thước). Trả về (số đo, bản đồ trung gian)."""
    from scipy import ndimage
    tm, cm = T["mask"], C["mask"]
    both, union = tm & cm, tm | cm
    out = {"iou": float(both.sum() / max(union.sum(), 1))}
    H, W = tm.shape
    if tm.any() and cm.any():
        ec, et = _edge(cm), _edge(tm)  # khoảng cách giữa hai tập pixel viền (giống hệt → 0)
        out["outline"] = float((_edt(~et)[ec].mean() + _edt(~ec)[et].mean()) / 2)
        out["outline_frac"] = out["outline"] / max(H, W)
    inner = ndimage.binary_erosion(both, iterations=2) if both.any() else both
    ang = np.full(tm.shape, np.nan)
    cos = np.clip((T["n"] * C["n"]).sum(-1), -1, 1)
    ang[both] = np.degrees(np.arccos(cos[both]))
    if inner.sum() >= 20:
        out["normal_med"] = float(np.median(ang[inner]))
        out["normal_p15"] = float((ang[inner] < 15).mean())
    acc = np.clip(1 - ang / NRM_FULL_DEG, 0, 1)
    out["nrm"] = float(np.nansum(np.where(both, acc, 0)) / max(union.sum(), 1))
    dz = C["z"] - T["z"]  # > 0: bề mặt ứng viên xa camera hơn (lún vào), < 0: gần hơn (nhô ra)
    dsel = inner & np.isfinite(dz)
    if dsel.sum() >= 20:
        out["depth_err"] = float(np.abs(dz[dsel]).mean())
    rt, rc = roughness(T["n"], tm), roughness(C["n"], cm)
    sel = np.isfinite(rt) & np.isfinite(rc)
    if sel.sum() >= 100:
        out["rough_ratio"] = float(np.mean(rc[sel]) / max(np.mean(rt[sel]), 0.5))
    return out, {"ang": ang, "dz": dz, "inner": inner}


def summarize(per_view: list[dict]) -> dict:
    keys = sorted({k for r in per_view for k, v in r.items() if isinstance(v, float)})
    return {k: float(np.nanmean([r[k] for r in per_view if k in r])) for k in keys}


# ---------------------------------------------------------------------------------------------- theo bộ phận
class PartAccumulator:
    """Gom số đo theo bộ phận qua các góc, rồi giải độ dời/quay. Mọi vectơ theo hệ toạ độ của chương trình."""

    def __init__(self, n_parts: int, min_px: int = 30, max_dz: float = 0.35):
        self.n, self.min_px, self.max_dz = n_parts, min_px, max_dz
        self.rows = [[] for _ in range(n_parts + 1)]     # (back, median Δ, số pixel)
        self.ang = [[] for _ in range(n_parts + 1)]

    def add(self, ID: np.ndarray, T: dict, C: dict, inter: dict, basis):
        b = np.asarray(basis[2], dtype=np.float64)
        for p in range(1, self.n + 1):
            sel = (ID == p) & inter["inner"]
            if sel.sum() < self.min_px:
                continue
            self.ang[p].append(inter["ang"][sel])
            dz = inter["dz"][sel]
            dz = dz[np.isfinite(dz) & (np.abs(dz) < self.max_dz)]
            if len(dz) >= self.min_px:
                self.rows[p].append((b, float(np.median(dz)), len(dz)))

    def solve(self, p: int, extent: float) -> dict:
        out = {}
        if self.ang[p]:
            a = np.concatenate(self.ang[p])
            out["normal_med"] = float(np.median(a))
        rows = self.rows[p]
        if len(rows) >= 2:
            # Δ_j = −(o_x b_x + o_y b_y) − h  (h: phồng/lún + dời dọc, không tách được khi các góc cùng cao độ).
            # Phạt nhẹ chỉ trên o: phần không xác định được (vd bộ phận chỉ thấy từ 2 góc: thành phần ngang theo
            # hướng phân giác) dồn vào h thay vì bị báo thành độ dời.
            A = np.array([[-b[0], -b[1], -1.0] for b, _, _ in rows])
            y = np.array([dz for _, dz, _ in rows])
            w2 = np.array([n for _, _, n in rows], dtype=np.float64)
            w2 = w2 / w2.sum()
            sol = np.linalg.solve((A * w2[:, None]).T @ A + np.diag([1e-4, 1e-4, 0.0]), (A * w2[:, None]).T @ y)
            resid = float(np.sqrt(np.average((A @ sol - y) ** 2, weights=w2)))
            out["offset_xy"] = [float(sol[0] * extent), float(sol[1] * extent)]
            out["bulge"] = float(-sol[2] * extent)  # > 0: nhô ra ngoài mặt tham chiếu ở mọi phía
            out["depth_resid"] = resid * extent
            out["depth_views"] = len(rows)
        return out


# ---------------------------------------------------------------------------------------------- đối xứng
def to_cand_frame(P: np.ndarray, k: int, mirror: bool) -> np.ndarray:
    """Ngược của reward._transform_points: điểm tham chiếu → hệ ứng viên (ứng viên = R(90k)·M·tham chiếu)."""
    P = P.copy()
    if mirror:
        P[:, 1] = -P[:, 1]
    t = math.radians(90 * k)
    c, s = math.cos(t), math.sin(t)
    x, y = P[:, 0].copy(), P[:, 1].copy()
    P[:, 0], P[:, 1] = c * x - s * y, s * x + c * y
    return P


def _nn_dist(A, B):
    from scipy.spatial import cKDTree
    return cKDTree(B).query(A)[0]


def sample_tau(P: np.ndarray, tau: float = 0.04) -> float:
    """Dung sai thực tế: không nhỏ hơn 2.5 × khoảng cách trung vị giữa hai điểm mẫu liền kề (điểm thưa thì ảnh gương
    của một điểm hiếm khi trùng một điểm mẫu khác dù bề mặt đối xứng hoàn hảo)."""
    from scipy.spatial import cKDTree
    d = cKDTree(P).query(P, k=2)[0][:, 1]
    return max(tau, 2.5 * float(np.median(d)))  # mẫu kiểu Poisson: 2.5× trung vị phủ ~98% (1.5× chỉ ~79%)


def mirror_score(P: np.ndarray, axis: int, tau: float = 0.04) -> float:
    """Tỉ lệ điểm mà ảnh gương qua mặt phẳng tâm (toạ độ trục `axis` = 0) nằm trong τ của bề mặt."""
    if P is None or len(P) < 50:
        return 0.0
    Q = P.copy()
    Q[:, axis] = -Q[:, axis]
    return float((_nn_dist(Q, P) < sample_tau(P, tau)).mean())


def symmetry(Pc, Pc_part, part_names, Pt, tau: float = 0.04, sym_thr: float = 0.85) -> dict:
    """Pc, Pt: điểm ứng viên / tham chiếu (đã về hệ ứng viên, chuẩn hoá [-1,1]³, tâm hộp bao ở gốc).
    Trả về {axis: {'ref', 'yours', 'breakers': [(tên, tỉ lệ khớp gương)]}} cho các trục X, Y mà tham chiếu đối xứng."""
    out = {}
    for ax, nm in ((0, "X"), (1, "Y")):
        sr = mirror_score(Pt, ax, tau)
        if sr < sym_thr:
            continue
        sc = mirror_score(Pc, ax, tau)
        br = []
        if Pc is not None and Pc_part is not None and sc < sr - 0.05:
            Q = Pc.copy()
            Q[:, ax] = -Q[:, ax]
            ok = _nn_dist(Q, Pc) < sample_tau(Pc, tau)
            for i, name in enumerate(part_names):
                m = Pc_part == i
                if m.sum() >= 20 and ok[m].mean() < 0.6:
                    br.append((name, float(ok[m].mean())))
            br.sort(key=lambda x: x[1])
        out[nm] = {"ref": sr, "yours": sc, "breakers": br}
    return out


# ---------------------------------------------------------------------------------------------- sheet
def heat(a, vmax=NRM_FULL_DEG):
    t = np.clip(np.nan_to_num(a) / vmax, 0, 1)
    return (np.stack([t, 1.6 * t * (1 - t) + 0.15 * (1 - t), 1 - t], -1) * 255).astype(np.uint8)


def nerr_tile(T: dict, C: dict, inter: dict) -> np.ndarray:
    """Ảnh lỗi pháp tuyến: nền tối, xanh lá = thiếu, hồng = thừa, giao = nhiệt (xanh 0° → đỏ ≥ 45°)."""
    H, W = T["mask"].shape
    img = np.zeros((H, W, 3), np.uint8) + 24
    both = T["mask"] & C["mask"]
    img[T["mask"] & ~C["mask"]] = (40, 200, 90)
    img[C["mask"] & ~T["mask"]] = (235, 70, 170)
    img[both] = heat(inter["ang"])[both]
    return img


def dz_tile(T: dict, C: dict, inter: dict, vmax: float = 0.15) -> np.ndarray:
    """Lệch độ sâu: đỏ = mặt của bạn nằm sâu hơn (lún), xanh dương = nhô ra phía camera; trắng = khớp."""
    H, W = T["mask"].shape
    img = np.zeros((H, W, 3), np.uint8) + 24
    dz = np.clip(np.nan_to_num(inter["dz"]) / vmax, -1, 1)
    both = T["mask"] & C["mask"]
    pos, neg = np.clip(dz, 0, 1), np.clip(-dz, 0, 1)
    rgb = np.stack([1 - 0.75 * neg, 1 - 0.75 * (pos + neg), 1 - 0.75 * pos], -1) * 235
    img[both] = rgb[both].astype(np.uint8)
    return img


def sheet(rows: list, out: str, title: str = "", tile: int = 200):
    """rows: [(nhãn, [ảnh HxWx3 | HxWx4 uint8, ...])]. Cột: tham chiếu | của bạn | lỗi pháp tuyến | lệch độ sâu."""
    from PIL import ImageDraw, ImageFont
    try:
        font = ImageFont.load_default(size=14)
    except TypeError:
        font = ImageFont.load_default()
    cols = ["reference", "yours", "normals: blue ok, red 45+", "depth: red sunk, blue out"]
    if not rows:
        return None
    nc = max(len(r[1]) for r in rows)
    head, lab, g = 26 if title else 4, 20, 6
    S = Image.new("RGB", (nc * (tile + g) + g, head + 18 + len(rows) * (tile + lab + g)), (16, 16, 18))
    d = ImageDraw.Draw(S)
    if title:
        d.text((g, 6), title, font=font, fill=(235, 235, 235))
    for i, c in enumerate(cols[:nc]):
        d.text((g + i * (tile + g), head), c[:34], font=font, fill=(160, 160, 160))
    y = head + 18
    for label, ims in rows:
        d.text((g, y + 2), label, font=font, fill=(220, 220, 220))
        for i, im in enumerate(ims):
            a = np.asarray(im)
            if a.ndim == 3 and a.shape[2] == 4:  # ghép nền xám
                al = a[..., 3:4].astype(np.float64) / 255
                a = (a[..., :3] * al + 40 * (1 - al)).astype(np.uint8)
            S.paste(Image.fromarray(a).resize((tile, tile), Image.Resampling.NEAREST), (g + i * (tile + g), y + lab))
        y += tile + lab + g
    S.save(out)
    return out
