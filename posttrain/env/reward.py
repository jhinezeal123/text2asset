"""Reward đa thành phần cho chương trình Forma, so render/điểm của ứng viên với mục tiêu.

    scorer = Scorer(RewardConfig(), device="cuda")
    out = scorer.score(cand_result, cand_dir, target_dir)   # cand_result = dict từ pool.run
    out["total"], out["iou"], out["sem"], out["edge"], out["cd_sim"], out["pen_tris"], ...

Thành phần (bài học từ RLRF / cadrille / CAD-Coder / Visual-ERM):
  gate   : chương trình lỗi/rỗng → cfg.fail (−1)
  iou    : IoU silhouette trung bình các góc (khó hack, rẻ)
  sem    : cosine DINOv2 (ảnh màu nếu cả hai có, ngược lại ảnh xám), chuẩn hóa từ [sem_floor, 1] về [0, 1]
  edge   : F1 cạnh Sobel có dung sai 1px trên ảnh xám → thưởng chi tiết bề mặt (vảy, nếp, khớp) mà IoU không thấy
  cd_sim : exp(−Chamfer/τ) trên điểm bề mặt chuẩn hóa [-1,1]^3
  fscore : F-score@τ (Tatarchenko CVPR'19): precision = tỉ lệ điểm ứng viên cách mục tiêu < τ (không thừa mảnh),
           recall = tỉ lệ điểm mục tiêu được phủ trong τ. τ tính theo cạnh hộp (=2): 2% → 0.04, 5% → 0.10.
           Bền với mảnh văng xa hơn Chamfer, và IoU bóng đổ mức thấp–trung bình không phản ánh hình 3D.
  nc     : normal consistency — |cos| pháp tuyến giữa mỗi điểm và điểm gần nhất bên kia (pháp tuyến chưa định hướng)
  nrm    : điểm pháp tuyến từ normal_AAA.png (env/maps.py, ý tưởng image-to-sculpt): Σ_giao max(0, 1 − góc/45°) / |hợp|
           → thấy được mặt nghiêng sai, khối hộp thay cho khối tròn, bộ phận lún/nhô bên trong bóng đổ — chỗ IoU mù.
           Chỉ tính khi CẢ target và ứng viên có bản đồ (job maps=True); kèm số đo phụ (không vào tổng): outline (px),
           normal_med, normal_p15, rough_ratio, depth_err
  phạt   : vượt ngân sách tris (log2); mảnh lơ lửng (Hullyeah audit, khe > 0.4% đường chéo hộp bao):
           float_pen_macro × số mảnh lớn (> 0.5% thể tích) + float_pen_micro × số mảnh vụn, trần island_pen.
           Hullyeah chỉ trả số mảnh (không trả tỉ lệ diện tích) → phạt theo đếm: mỗi mảnh rời là một lỗi nối khớp.
           Chỉ phạt phần VƯỢT số mảnh của chính mục tiêu (bộ bàn + ghế đứng riêng, asset nhiều mesh rời không bị
           phạt khi dựng đúng như mục tiêu).
Bất biến xoay 90°/lật (tùy chọn, cho mục tiêu từ mesh không có hướng chuẩn): 4 góc chuẩn cách nhau 90° nên
xoay quanh Z = hoán vị vòng ảnh; lật gương = đảo thứ tự góc + lật ngang ảnh. Chọn phép biến đổi theo IoU rồi
dùng chung cho mọi thành phần (kể cả xoay/lật đám điểm cho Chamfer).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass

import numpy as np
from PIL import Image

STD_AZ = [45, 135, 225, 315]


@dataclass
class RewardConfig:
    w_iou: float = 0.25
    w_sem: float = 0.25
    w_edge: float = 0.10
    w_fs: float = 0.30              # F-score tại fs_taus[fs_main]
    w_cd: float = 0.10
    w_nrm: float = 0.15             # chỉ có mặt khi target + ứng viên có normal/depth map
    fail: float = -1.0
    # Hiệu chỉnh trên eval nền (sft_v2_final, 199 mẫu chạy được): cosine DINO trung vị 0.42, P10 0.21 → sàn 0.5 cũ
    # cắt gần hết về 0. Chamfer trung vị 0.19 → τ 0.05 cũ cho cd_sim ≈ 0 với mọi mẫu.
    sem_floor: float = 0.2          # cosine DINO dưới mức này coi như 0
    cd_tau: float = 0.15            # Chamfer (hộp [-1,1]^3) ở mức τ → cd_sim = e^-1
    fs_taus: tuple = (0.04, 0.10)   # 2% và 5% cạnh hộp chuẩn hóa (=2)
    fs_main: int = 1                # F@5% vào tổng
    tri_budget: int = 20000         # giới hạn MeshPart của Roblox
    tri_pen: float = 0.1            # phạt mỗi lần gấp đôi ngân sách
    float_pen_macro: float = 0.1    # mỗi mảnh lơ lửng lớn
    float_pen_micro: float = 0.02   # mỗi mảnh vụn lơ lửng
    island_pen: float = 0.5         # trần tổng phạt mảnh lơ lửng
    rot_invariant: bool = False
    mirror_invariant: bool = False
    sem_model: str = "facebook/dinov2-base"
    use_sem: bool = True
    edge_tol: int = 1
    use_maps: bool = True


def _load_rgba(path, size=None):
    """size=(H, W): đưa ảnh về đúng độ phân giải của target (render ứng viên có thể khác res)."""
    im = Image.open(path).convert("RGBA")
    if size is not None and im.size != (size[1], size[0]):
        im = im.resize((size[1], size[0]), Image.Resampling.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255.0


def _mask(img):
    return img[..., 3] > 0.5


def _grey(img):
    a = img[..., 3:4]
    rgb = img[..., :3] * a + (1 - a)  # ghép nền trắng
    return rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def _sobel_edges(g, m):
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[1:-1, 1:-1] = (g[:-2, 2:] + 2 * g[1:-1, 2:] + g[2:, 2:]) - (g[:-2, :-2] + 2 * g[1:-1, :-2] + g[2:, :-2])
    gy[1:-1, 1:-1] = (g[2:, :-2] + 2 * g[2:, 1:-1] + g[2:, 2:]) - (g[:-2, :-2] + 2 * g[:-2, 1:-1] + g[:-2, 2:])
    mag = np.hypot(gx, gy)
    mag[~_dilate(m, 1)] = 0
    thr = max(0.08, float(np.percentile(mag[mag > 0], 75)) if (mag > 0).any() else 1.0)
    return mag > thr


def _dilate(m, r):
    out = m.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out |= np.roll(np.roll(m, dy, 0), dx, 1)
    return out


def _edge_f1(ea, eb, tol):
    if not ea.any() and not eb.any():
        return 1.0
    if not ea.any() or not eb.any():
        return 0.0
    p = float((ea & _dilate(eb, tol)).sum() / ea.sum())
    r = float((eb & _dilate(ea, tol)).sum() / eb.sum())
    return 2 * p * r / (p + r) if p + r else 0.0


def _nn(A, B):
    """Khoảng cách và chỉ số điểm gần nhất trong B cho mỗi điểm của A."""
    try:
        from scipy.spatial import cKDTree
        d, i = cKDTree(B).query(A)
        return np.asarray(d), np.asarray(i)
    except ImportError:  # dự phòng numpy theo khối
        ds, ix = [], []
        for s in range(0, len(A), 1024):
            D = np.sqrt(((A[s:s + 1024, None] - B[None]) ** 2).sum(-1))
            ix.append(D.argmin(1))
            ds.append(D[np.arange(len(D)), ix[-1]])
        return np.concatenate(ds), np.concatenate(ix)


def _chamfer(P, Q):
    return float((_nn(P, Q)[0].mean() + _nn(Q, P)[0].mean()) / 2)


def _surface_metrics(P, Q, taus, NP=None, NQ=None) -> dict:
    """P: ứng viên, Q: mục tiêu (cùng hệ [-1,1]^3). Chamfer, F-score/precision/recall tại từng τ, normal consistency."""
    dpq, ipq = _nn(P, Q)
    dqp, iqp = _nn(Q, P)
    out = {"chamfer": float((dpq.mean() + dqp.mean()) / 2)}
    for t in taus:
        p, r = float((dpq < t).mean()), float((dqp < t).mean())
        tag = f"{round(t * 50)}"  # τ theo % cạnh hộp (cạnh = 2)
        out.update({f"prec_{tag}": p, f"rec_{tag}": r, f"f_{tag}": 2 * p * r / (p + r) if p + r else 0.0})
    if NP is not None and NQ is not None and len(NP) == len(P) and len(NQ) == len(Q):
        a = np.abs((NP * NQ[ipq]).sum(1)).mean()
        b = np.abs((NQ * NP[iqp]).sum(1)).mean()
        out["nc"] = float((a + b) / 2)
    return out


def _view_index(i: int, k: int, mirror: bool) -> int:
    """Ứng viên = R(90k)·[M]·mục tiêu (M: y→−y). View mục tiêu ở góc a_i ↔ view ứng viên ở góc a_i + 90k
    (không lật) hoặc 90k − a_i rồi lật ngang (có lật). Với a_i = 45 + 90i: −a_i ứng chỉ số 3 − i."""
    return ((3 - i) + k) % 4 if mirror else (i + k) % 4


def _transform_points(P, k, mirror):
    """Đưa điểm ứng viên về hệ mục tiêu: mục tiêu = M·R(−90k)·ứng viên (xoay trước, lật sau).
    Dùng được cho cả pháp tuyến (phép quay/lật tuyến tính, không tịnh tiến)."""
    P = P.copy()
    t = -math.radians(90 * k)
    c, s = math.cos(t), math.sin(t)
    x, y = P[:, 0].copy(), P[:, 1].copy()
    P[:, 0], P[:, 1] = c * x - s * y, s * x + c * y
    if mirror:
        P[:, 1] = -P[:, 1]
    return P


class _Embedder:
    def __init__(self, name, device):
        import torch
        from transformers import AutoImageProcessor, AutoModel
        self.torch, self.device = torch, device
        self.proc = AutoImageProcessor.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(device).eval()

    def __call__(self, imgs: list[np.ndarray]) -> np.ndarray:
        rgb = []
        for im in imgs:
            a = im[..., 3:4]
            rgb.append(Image.fromarray(((im[..., :3] * a + (1 - a)) * 255).astype(np.uint8)))
        with self.torch.no_grad():
            x = self.proc(images=rgb, return_tensors="pt").to(self.device)
            out = self.model(**x)
            e = (out.pooler_output if getattr(out, "pooler_output", None) is not None
                 else out.last_hidden_state[:, 0]).float().cpu().numpy()
        return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8)


class Target:
    """Mục tiêu đã nạp sẵn (ảnh, mask, cạnh, embedding, điểm). Tạo bằng env/targets.py."""

    def __init__(self, d: str, cfg: RewardConfig):
        self.dir = d
        self.meta = json.load(open(os.path.join(d, "result.json"), encoding="utf-8")) if os.path.exists(
            os.path.join(d, "result.json")) else {}
        self.grey = [_load_rgba(os.path.join(d, f"view_{a:03d}.png")) for a in STD_AZ]
        cp = [os.path.join(d, f"color_{a:03d}.png") for a in STD_AZ]
        self.color = [_load_rgba(p) for p in cp] if all(os.path.exists(p) for p in cp) else None
        self.masks = [_mask(im) for im in self.grey]
        self.edges = [_sobel_edges(_grey(im), m) for im, m in zip(self.grey, self.masks)]
        pp = os.path.join(d, "points.npy")
        self.points = np.load(pp) if os.path.exists(pp) else None
        pn = os.path.join(d, "normals.npy")
        self.normals = np.load(pn) if os.path.exists(pn) else None
        self.emb = None
        self._maps = None

    def maps(self):
        """Bản đồ normal/depth của 4 góc (None nếu target dựng khi chưa có job maps)."""
        if self._maps is None:
            from env.maps import has_maps, load_view
            self._maps = [load_view(self.dir, a) for a in STD_AZ] if has_maps(self.dir) else []
        return self._maps or None


class Scorer:
    def __init__(self, cfg: RewardConfig | None = None, device: str = "cpu"):
        self.cfg = cfg or RewardConfig()
        self.device = device
        self._emb = None
        self._targets: dict[str, Target] = {}

    def embedder(self):
        if self._emb is None and self.cfg.use_sem:
            self._emb = _Embedder(self.cfg.sem_model, self.device)
        return self._emb

    def target(self, d: str) -> Target:
        if d not in self._targets:
            self._targets[d] = Target(d, self.cfg)
        return self._targets[d]

    def score(self, res: dict, cand_dir: str, target_dir: str) -> dict:
        cfg = self.cfg
        out = {"total": cfg.fail, "ok": bool(res.get("ok")), "error": res.get("error")}
        if not res.get("ok"):
            return out
        tg = self.target(target_dir)
        hw = tg.grey[0].shape[:2]
        try:
            cg = [_load_rgba(os.path.join(cand_dir, f"view_{a:03d}.png"), hw) for a in STD_AZ]
        except FileNotFoundError:
            out["error"] = "NO_RENDER"
            return out
        cm = [_mask(im) for im in cg]

        # chọn phép xoay/lật tốt nhất theo IoU
        ks = range(4) if cfg.rot_invariant else [0]
        mirrors = (False, True) if cfg.mirror_invariant else (False,)
        best = None
        for mir in mirrors:
            for k in ks:
                idx, ious = [], []
                for i in range(4):
                    j = _view_index(i, k, mir)
                    m = cm[j][:, ::-1] if mir else cm[j]
                    ious.append(_iou(m, tg.masks[i]))
                    idx.append(j)
                v = float(np.mean(ious))
                if best is None or v > best[0]:
                    best = (v, k, mir, idx, ious)
        iou, k, mir, idx, ious = best
        flip = (lambda a: a[:, ::-1]) if mir else (lambda a: a)
        out.update(iou=iou, iou_min=float(min(ious)), rot_k=k, mirror=mir)

        # cạnh
        e = []
        for i, j in enumerate(idx):
            g = flip(cg[j])
            e.append(_edge_f1(_sobel_edges(_grey(g), _mask(g)), tg.edges[i], cfg.edge_tol))
        out["edge"] = float(np.mean(e))

        # ngữ nghĩa
        sem_n = None
        emb = self.embedder()
        if emb is not None:
            use_color = tg.color is not None and all(
                os.path.exists(os.path.join(cand_dir, f"color_{a:03d}.png")) for a in STD_AZ)
            key = "color" if use_color else "grey"
            if tg.emb is None or tg.emb[0] != key:
                tg.emb = (key, emb(tg.color if use_color else tg.grey))
            cimgs = ([_load_rgba(os.path.join(cand_dir, f"color_{a:03d}.png"), hw) for a in STD_AZ]
                     if use_color else cg)
            ce = emb([np.ascontiguousarray(flip(cimgs[j])) for j in idx])
            cos = float((ce * tg.emb[1]).sum(1).mean())
            sem_n = max(0.0, (cos - cfg.sem_floor) / (1 - cfg.sem_floor))
            out.update(sem_cos=cos, sem=sem_n, sem_on=key)

        # hình học 3D
        cd_sim = fs = None
        pp = os.path.join(cand_dir, "points.npy")
        if tg.points is not None and os.path.exists(pp):
            P = _transform_points(np.load(pp), k, mir)
            pn = os.path.join(cand_dir, "normals.npy")
            NP = _transform_points(np.load(pn), k, mir) if os.path.exists(pn) else None
            sm = _surface_metrics(P, tg.points, cfg.fs_taus, NP, tg.normals)
            cd_sim = math.exp(-sm["chamfer"] / cfg.cd_tau)
            fs = sm[f"f_{round(cfg.fs_taus[cfg.fs_main] * 50)}"]
            out.update(sm, cd_sim=cd_sim)

        # bản đồ pháp tuyến / độ sâu
        nrm = None
        tmaps = tg.maps() if cfg.use_maps else None
        if tmaps and all(os.path.exists(os.path.join(cand_dir, f"normal_{a:03d}.png")) for a in STD_AZ):
            from env.maps import compare, load_view, summarize
            per = []
            for i, j in enumerate(idx):
                C = load_view(cand_dir, STD_AZ[j], hw=hw, mirror=mir)
                if C is not None and tmaps[i] is not None:
                    per.append(compare(tmaps[i], C)[0])
            if per:
                sm = summarize(per)
                nrm = sm.get("nrm")
                out.update({f"map_{k}": v for k, v in sm.items() if k != "iou"}, nrm=nrm)

        # phạt
        tris = int(res.get("tris") or 0)
        pen_tris = cfg.tri_pen * max(0.0, math.log2(max(tris, 1) / cfg.tri_budget))
        extra_macro = max(0, int(res.get("floating_macro") or 0) - int(tg.meta.get("floating_macro") or 0))
        extra_micro = max(0, int(res.get("floating_micro") or 0) - int(tg.meta.get("floating_micro") or 0))
        pen_isl = min(cfg.island_pen, cfg.float_pen_macro * extra_macro + cfg.float_pen_micro * extra_micro)
        out.update(pen_tris=pen_tris, pen_islands=pen_isl, tris=tris, n_islands=res.get("n_islands"),
                   floating_parts=res.get("floating_parts"))

        # tổng: chuẩn hóa lại trọng số theo các thành phần có mặt
        parts = [(cfg.w_iou, iou), (cfg.w_edge, out["edge"])]
        if sem_n is not None:
            parts.append((cfg.w_sem, sem_n))
        if cd_sim is not None:
            parts.append((cfg.w_cd, cd_sim))
        if fs is not None:
            parts.append((cfg.w_fs, fs))
        if nrm is not None:
            parts.append((cfg.w_nrm, nrm))
        wsum = sum(w for w, _ in parts)
        base = sum(w * v for w, v in parts) / max(wsum, 1e-9)
        out["base"] = base
        out["total"] = float(max(cfg.fail, min(1.0, base - pen_tris - pen_isl)))
        return out
