"""Phản hồi theo bộ phận từ ảnh render (CPU, chỉ cần numpy + PIL + scipy).

So mask/màu của ứng viên với mục tiêu ở 4 góc chuẩn, rồi quy về TỪNG BỘ PHẬN nhờ ảnh partid_AAA.png do harness render:
  - bộ phận nào thò ra ngoài bóng đổ tham chiếu, thò về hướng nào (theo trục toạ độ của chương trình);
  - vùng tham chiếu còn thiếu, nằm gần bộ phận nào, về hướng nào;
  - tỉ lệ cao/rộng so với tham chiếu;
  - màu từng bộ phận so với màu tham chiếu ở cùng chỗ (cả hai render cùng đèn nên so trực tiếp được).
Chỉ quan sát, không tự tính tham số đề xuất (việc đó thuộc H-08, chưa quyết).

Khi cả hai bên có normal/depth map (job maps=True, env/maps.py — ý tưởng image-to-sculpt), thêm:
  - số đo bản đồ theo góc (lỗi pháp tuyến trung vị, % < 15°, lệch đường viền px, sai số độ sâu, độ gồ ghề);
  - theo bộ phận: lỗi pháp tuyến, độ dời ngang (X, Y) và phồng/lún suy từ độ sâu;
  - tỉ lệ tổng thể X:Y:Z so với tham chiếu; đối xứng gương của tham chiếu và bộ phận nào phá vỡ;
  - sheet.png (mỗi góc một hàng: tham chiếu | của bạn | lỗi pháp tuyến | lệch độ sâu) và nerr.png (lưới 2×2 lỗi
    pháp tuyến có nhãn bộ phận, cho model khi bật SessionConfig.obs_maps).

Lớp phủ (overlay.png, lưới 2×2): trắng xám = khớp, đỏ = tham chiếu có mà ứng viên thiếu, xanh = ứng viên thừa,
viền đen = ranh giới bộ phận, chữ = tên bộ phận.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from env import maps as M  # noqa: E402
from env.reward import STD_AZ, _view_index  # noqa: E402

BG, BOTH, MISS, EXTRA, EDGE = (38, 38, 42), (205, 205, 205), (228, 62, 62), (62, 128, 255), (20, 20, 20)


# ---------------------------------------------------------------------------------------------- ảnh
def _load(path, size=None, resample=Image.Resampling.BILINEAR):
    im = Image.open(path).convert("RGBA")
    if size is not None and im.size != size:
        im = im.resize(size, resample)
    return np.asarray(im)


def _lin(c):
    c = np.asarray(c, dtype=np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _srgb_hex(lin):
    lin = np.clip(np.asarray(lin, dtype=np.float64), 0, 1)
    s = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)
    return "#" + "".join(f"{int(round(v * 255)):02x}" for v in s)


def decode_ids(rgba: np.ndarray, palette: list) -> np.ndarray:
    """Ảnh partid RGBA uint8 → nhãn (0 = nền, i = bộ phận thứ i theo palette, 1-based), gán màu gần nhất."""
    out = np.zeros(rgba.shape[:2], dtype=np.int32)
    if not palette:
        return out
    fg = rgba[..., 3] > 127
    pal = np.asarray(palette, dtype=np.int32)
    px = rgba[..., :3][fg].astype(np.int32)
    d = ((px[:, None, :] - pal[None, :, :]) ** 2).sum(-1)
    out[fg] = d.argmin(1) + 1
    return out


def _right(az_deg: float) -> np.ndarray:
    """Hướng 'sang phải trong ảnh' của camera ở góc az (nhìn vào tâm, Z lên) theo toạ độ thế giới (x, y)."""
    a = math.radians(az_deg)
    return np.array([-math.sin(a), math.cos(a)])


def dir_words(wx: float, wy: float, v: float) -> str:
    comps = {"+Z (up)": v, "-Z (down)": -v, "+X": wx, "-X": -wx, "+Y (back)": wy, "-Y (front)": -wy}
    m = max(abs(wx), abs(wy), abs(v))
    if m < 1e-4:
        return "all around"
    picked = [k for k, val in sorted(comps.items(), key=lambda kv: -kv[1]) if val > 0.5 * m][:2]
    return " and ".join(picked)


def _centroid(mask):
    ys, xs = np.nonzero(mask)
    return (xs.mean(), ys.mean()) if len(xs) else None


# ---------------------------------------------------------------------------------------------- phân tích
def analyze(target_dir: str, cand_dir: str, cand_res: dict, score: dict | None = None) -> dict:
    """Trả về báo cáo (dict) + ghi cand_dir/overlay.png. cand_res = result.json của harness cho ứng viên."""
    try:
        from scipy import ndimage
    except ImportError:  # thiếu scipy: bỏ phần vùng thiếu
        ndimage = None
    score = score or {}
    k, mir = int(score.get("rot_k") or 0), bool(score.get("mirror"))
    part_names = list(cand_res.get("part_names") or [])
    pid = cand_res.get("part_ids") or {}
    palette = pid.get("palette") or []
    rep = {"views": [], "parts": [], "missing": [], "colors": [], "aspect": None, "overlay": None,
           "has_ids": bool(palette), "maps": None, "sheet": None, "nerr": None, "proportions": None,
           "symmetry": None}
    use_maps = M.has_maps(target_dir) and M.has_maps(cand_dir, STD_AZ[0])
    acc = M.PartAccumulator(len(part_names)) if use_maps else None
    map_rows, sheet_rows, nerr_tiles = [], [], []

    n = len(part_names)
    vis = np.zeros(n + 1)
    out_px = np.zeros(n + 1)
    out_vec = np.zeros((n + 1, 3))  # (wx, wy, v) có trọng số theo số pixel thò ra
    col_ref = np.zeros((n + 1, 3))
    col_cand = np.zeros((n + 1, 3))
    col_n = np.zeros(n + 1)
    miss_groups: dict = {}
    tiles, cand_total, hw_ratios = [], 0, []

    for i, az in enumerate(STD_AZ):
        j = _view_index(i, k, mir)
        az_c = STD_AZ[j]
        cpath = os.path.join(cand_dir, f"view_{az_c:03d}.png")
        if not os.path.exists(cpath):
            continue
        cv = _load(cpath)
        H, W = cv.shape[:2]
        flip = (lambda a: a[:, ::-1]) if mir else (lambda a: a)
        C = flip(cv[..., 3] > 127)
        T = _load(os.path.join(target_dir, f"view_{az:03d}.png"), (W, H))[..., 3] > 127
        ID = np.zeros((H, W), np.int32)
        ip = os.path.join(cand_dir, f"partid_{az_c:03d}.png")
        if palette and os.path.exists(ip):
            ID = flip(decode_ids(_load(ip, (W, H), Image.Resampling.NEAREST), palette))
            ID[~C] = 0
        hsign = -1.0 if mir else 1.0
        right = _right(az_c) * hsign

        def to_world(dx, dy):
            w = right * dx
            return np.array([w[0], w[1], -dy])

        tarea = max(int(T.sum()), 1)
        both, miss, extra = C & T, T & ~C, C & ~T
        u = int((C | T).sum())
        rep["views"].append({"az": az, "iou": float(both.sum() / u) if u else 0.0,
                             "missing": float(miss.sum() / tarea), "extra": float(extra.sum() / tarea)})
        cand_total += int(C.sum())

        # tỉ lệ cao/rộng của hộp bao bóng đổ
        def hw(m):
            ys, xs = np.nonzero(m)
            return (ys.max() - ys.min() + 1) / max(xs.max() - xs.min() + 1, 1) if len(xs) else None
        rh, ch = hw(T), hw(C)
        if rh and ch:
            hw_ratios.append(ch / rh)

        # bộ phận: phần thò ra ngoài tham chiếu
        cpart = {}
        for p in range(1, n + 1):
            pm = ID == p
            cnt = int(pm.sum())
            if not cnt:
                continue
            vis[p] += cnt
            cpart[p] = _centroid(pm)
            om = pm & ~T
            oc = int(om.sum())
            if oc:
                out_px[p] += oc
                (ox, oy), (px_, py_) = _centroid(om), cpart[p]
                out_vec[p] += to_world((ox - px_) / W, (oy - py_) / H) * oc
            sel = pm & T
            if sel.sum() >= 20:
                cc = os.path.join(cand_dir, f"color_{az_c:03d}.png")
                tc = os.path.join(target_dir, f"color_{az:03d}.png")
                if os.path.exists(cc) and os.path.exists(tc):
                    a = flip(_load(cc))[..., :3][sel]
                    b = _load(tc, (W, H))[..., :3][sel]
                    col_cand[p] += _lin(a).sum(0)
                    col_ref[p] += _lin(b).sum(0)
                    col_n[p] += len(a)

        # vùng tham chiếu còn thiếu → gán cho bộ phận gần nhất
        if ndimage is not None and miss.any():
            lab, nl = ndimage.label(miss)
            sizes = np.bincount(lab.ravel(), minlength=nl + 1)
            near = None
            if (ID > 0).any():
                _, (iy, ix) = ndimage.distance_transform_edt(ID == 0, return_indices=True)
                near = ID[iy, ix]
            sc = _centroid(C)
            for c in range(1, nl + 1):
                if sizes[c] < max(0.004 * tarea, 12):
                    continue
                cm = lab == c
                p = int(np.bincount(near[cm]).argmax()) if near is not None else 0
                ref_pt = cpart.get(p) or sc
                (mx, my) = _centroid(cm)
                vec = to_world((mx - ref_pt[0]) / W, (my - ref_pt[1]) / H) if ref_pt else np.zeros(3)
                g = miss_groups.setdefault(p, {"frac": 0.0, "views": set(), "vec": np.zeros(3)})
                g["frac"] += sizes[c] / tarea / len(STD_AZ)
                g["views"].add(az)
                g["vec"] += vec * sizes[c]

        tiles.append(_tile(az, T, C, ID, part_names))

        # bản đồ pháp tuyến / độ sâu (cùng khung ảnh đã lật như C)
        if use_maps:
            Tm = M.load_view(target_dir, az, hw=(H, W))
            Cm = M.load_view(cand_dir, az_c, hw=(H, W), mirror=mir)
            if Tm is not None and Cm is not None:
                mv, inter = M.compare(Tm, Cm)
                mv["az"] = az
                map_rows.append(mv)
                r_, u_, b_ = M.cam_basis(az_c)
                acc.add(ID, Tm, Cm, inter, (r_ * hsign, u_, b_))
                ne = M.nerr_tile(Tm, Cm, inter)
                nerr_tiles.append(_tile(az, T, C, ID, part_names, base=ne))
                cc = os.path.join(cand_dir, f"color_{az_c:03d}.png")
                tc = os.path.join(target_dir, f"color_{az:03d}.png")
                ims = [_load(tc, (W, H)) if os.path.exists(tc) else np.zeros((H, W, 4), np.uint8),
                       flip(_load(cc)) if os.path.exists(cc) else np.zeros((H, W, 4), np.uint8),
                       ne, M.dz_tile(Tm, Cm, inter)]
                lab = (f"{az}°  IoU {mv['iou']:.2f}  normals {mv.get('normal_med', float('nan')):.0f}° "
                       f"({100 * mv.get('normal_p15', float('nan')):.0f}% <15°)  outline {mv.get('outline', float('nan')):.1f}px")
                sheet_rows.append((lab, ims))

    # tổng hợp
    extent = float(cand_res.get("extent") or 1.0)
    if map_rows:
        rep["maps"] = {"views": map_rows, **M.summarize(map_rows)}
        rep["sheet"] = M.sheet(sheet_rows, os.path.join(cand_dir, "sheet.png"))
        if nerr_tiles:
            rep["nerr"] = os.path.join(cand_dir, "nerr.png")
            _grid(nerr_tiles).save(rep["nerr"])
    rep["proportions"] = _proportions(target_dir, cand_res, k)
    try:
        rep["symmetry"] = _symmetry(target_dir, cand_dir, part_names, k, mir)
    except Exception:  # thiếu điểm/scipy: bỏ qua phần đối xứng
        rep["symmetry"] = None
    if hw_ratios:
        r = float(np.exp(np.mean(np.log(hw_ratios))))
        rep["aspect"] = {"ratio": r}
    tot = max(cand_total, 1)
    pinfo = cand_res.get("parts") or {}
    for p, name in enumerate(part_names, start=1):
        d = {"name": name, "share": float(vis[p] / tot), "out": float(out_px[p] / vis[p]) if vis[p] else 0.0,
             "visible": bool(vis[p]), "bbox": (pinfo.get(name) or {}).get("bbox"),
             "tris": (pinfo.get(name) or {}).get("tris")}
        if out_px[p]:
            w = out_vec[p] / out_px[p]
            d["dir"] = dir_words(*w)
        if acc is not None:
            d["geo"] = acc.solve(p, extent)
        rep["parts"].append(d)
        if col_n[p] >= 20:
            a, b = col_cand[p] / col_n[p], col_ref[p] / col_n[p]
            ha, hb = _srgb_hex(a), _srgb_hex(b)
            diff = float(np.abs(np.array([int(ha[i:i + 2], 16) for i in (1, 3, 5)]) -
                                np.array([int(hb[i:i + 2], 16) for i in (1, 3, 5)])).max() / 255)
            rep["colors"].append({"name": name, "yours": ha, "ref": hb, "diff": diff})
    for p, g in sorted(miss_groups.items(), key=lambda kv: -kv[1]["frac"]):
        w = g["vec"] / max(np.abs(g["vec"]).sum(), 1e-9)
        rep["missing"].append({"near": part_names[p - 1] if p else None, "frac": float(g["frac"]),
                               "views": sorted(g["views"]), "dir": dir_words(*w)})
    if tiles:
        rep["overlay"] = os.path.join(cand_dir, "overlay.png")
        _grid(tiles).save(rep["overlay"])
    rep["extent"] = extent
    return rep


def _proportions(target_dir: str, cand_res: dict, k: int) -> dict | None:
    """Kích thước hộp bao X, Y, Z chia cho cạnh lớn nhất, của bạn và của tham chiếu (đã về hệ của bạn)."""
    tp = os.path.join(target_dir, "result.json")
    if not os.path.exists(tp) or not cand_res.get("bbox_size"):
        return None
    import json
    tb = (json.load(open(tp, encoding="utf-8")) or {}).get("bbox_size")
    if not tb:
        return None
    tb = list(tb)
    if k % 2:  # xoay 90°: X ↔ Y
        tb[0], tb[1] = tb[1], tb[0]
    cb = list(cand_res["bbox_size"])
    nt, nc = max(tb), max(cb)
    if nt <= 0 or nc <= 0:
        return None
    return {"yours": [x / nc for x in cb], "ref": [x / nt for x in tb]}


def _symmetry(target_dir: str, cand_dir: str, part_names: list, k: int, mir: bool) -> dict | None:
    pt, pc = os.path.join(target_dir, "points.npy"), os.path.join(cand_dir, "points.npy")
    if not (os.path.exists(pt) and os.path.exists(pc)):
        return None
    Pt = M.to_cand_frame(np.load(pt).astype(np.float64), k, mir)
    Pc = np.load(pc).astype(np.float64)
    pp = os.path.join(cand_dir, "points_part.npy")
    Pp = np.load(pp) if os.path.exists(pp) else None
    return M.symmetry(Pc, Pp, part_names, Pt)


# ---------------------------------------------------------------------------------------------- lớp phủ
def _font(size=13):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _tile(az, T, C, ID, names, base=None) -> Image.Image:
    H, W = T.shape
    if base is not None:
        img = np.array(base, dtype=np.uint8, copy=True)
    else:
        img = np.empty((H, W, 3), np.uint8)
        img[:] = BG
        img[C & T] = BOTH
        img[T & ~C] = MISS
        img[C & ~T] = EXTRA
    if ID.any():
        e = np.zeros_like(C)
        e[1:, :] |= ID[1:, :] != ID[:-1, :]
        e[:, 1:] |= ID[:, 1:] != ID[:, :-1]
        img[e & C] = EDGE
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    font = _font(max(11, H // 22))
    try:
        from scipy import ndimage
    except ImportError:
        ndimage = None
    area = max(int(C.sum()), 1)
    for p in np.unique(ID[ID > 0]):
        pm = ID == p
        if pm.sum() < 0.006 * area:
            continue
        if ndimage is not None:
            dist = ndimage.distance_transform_edt(pm)
            y, x = np.unravel_index(dist.argmax(), dist.shape)
        else:
            ys, xs = np.nonzero(pm)
            y, x = int(np.median(ys)), int(np.median(xs))
        label = names[p - 1] if p - 1 < len(names) else str(p)
        _text(dr, (int(x), int(y)), label, font, center=True)
    _text(dr, (4, 3), f"{az}°", font)
    return im


def _text(dr, xy, s, font, center=False):
    x, y = xy
    try:
        l, t, r, b = dr.textbbox((0, 0), s, font=font, stroke_width=2)
        if center:
            x, y = x - (r - l) // 2, y - (b - t) // 2
        dr.text((x, y), s, fill=(255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    except (TypeError, ValueError, OSError):
        dr.text((x, y), s, fill=(255, 255, 0), font=font)


def _grid(tiles) -> Image.Image:
    W, H = tiles[0].size
    g = 4
    out = Image.new("RGB", (2 * W + g, 2 * H + g), (0, 0, 0))
    for i, t in enumerate(tiles[:4]):
        out.paste(t, ((i % 2) * (W + g), (i // 2) * (H + g)))
    return out


# ---------------------------------------------------------------------------------------------- văn bản
def _pct(x):
    return f"{100 * x:.0f}%"


def _bbox_txt(b):
    if not b:
        return ""
    (x0, y0, z0), (x1, y1, z1) = b
    return f"x[{x0:g},{x1:g}] y[{y0:g},{y1:g}] z[{z0:g},{z1:g}]"


AXES = "XYZ"


def _num(x):
    return f"{x:.2g}" if abs(x) < 1 else f"{x:.3g}"


def _geo_flags(d: dict, extent: float) -> list:
    """Cờ theo bộ phận từ normal/depth map. Ngưỡng theo kích thước vật (extent, đơn vị chương trình)."""
    g = d.get("geo") or {}
    out = []
    off = g.get("offset_xy")
    if off and g.get("depth_views", 0) >= 2:
        m = math.hypot(*off)
        if m >= 0.04 * extent and g.get("depth_resid", 9e9) <= 0.6 * m:
            out.append(f"sits ~{_num(m)} too far toward {dir_words(off[0], off[1], 0.0)} (depth)")
    b = g.get("bulge")
    if b is not None and abs(b) >= 0.04 * extent:
        out.append(f"surface {'sticks out of' if b > 0 else 'is sunk into'} the reference by ~{_num(abs(b))} "
                   f"in every view that sees it "
                   f"({'too thick/large or too high' if b > 0 else 'too thin/small or too low'})")
    if g.get("normal_med") is not None and g["normal_med"] >= 25:
        out.append(f"surface direction off by {g['normal_med']:.0f}° (wrong shape type or orientation?)")
    return out


def format_report(rep: dict, stage: str = "shape", max_parts: int = 10) -> str:
    L = []
    if rep["views"]:
        v = rep["views"]
        L.append("Silhouette per view (" + "/".join(f"{x['az']}°" for x in v) + "): IoU "
                 + " ".join(f"{x['iou']:.2f}" for x in v)
                 + f" | missing {_pct(np.mean([x['missing'] for x in v]))} of the reference"
                 + f" | extra {_pct(np.mean([x['extra'] for x in v]))}")
    mp = rep.get("maps")
    if mp:
        bits = []
        if mp.get("normal_med") is not None:
            bits.append(f"median angle error {mp['normal_med']:.0f}°, {_pct(mp.get('normal_p15', 0))} within 15°")
        if mp.get("outline") is not None:
            bits.append(f"outline off by {mp['outline']:.1f} px")
        if mp.get("depth_err") is not None:
            bits.append(f"depth error {_pct(mp['depth_err'])} of the size")
        rr = mp.get("rough_ratio")
        if rr is not None and abs(rr - 1) >= 0.25:
            bits.append(f"surface {'lumpier/more faceted' if rr > 1 else 'smoother/flatter'} than the reference "
                        f"(x{rr:.2f})")
        if bits:
            L.append("Surface (normal & depth maps): " + " | ".join(bits))
    pr = rep.get("proportions")
    if pr:
        ratio = [y / r if r > 1e-6 else 1.0 for y, r in zip(pr["yours"], pr["ref"])]
        bad = [i for i, x in enumerate(ratio) if abs(x - 1) >= 0.08]
        if bad:
            words = ", ".join(f"{AXES[i]} {'too long' if ratio[i] > 1 else 'too short'} (x{ratio[i]:.2f})" for i in bad)
            L.append("Overall size X:Y:Z (relative to the longest side): yours "
                     + ":".join(f"{x:.2f}" for x in pr["yours"]) + " vs reference "
                     + ":".join(f"{x:.2f}" for x in pr["ref"]) + f" -> {words}")
    sym = rep.get("symmetry")
    if sym:
        for ax, sd in sym.items():
            if sd["yours"] < sd["ref"] - 0.1:
                br = ", ".join(n for n, _ in sd["breakers"][:4])
                L.append(f"Symmetry: the reference is mirror-symmetric across the {ax}=center plane "
                         f"({_pct(sd['ref'])}), yours only {_pct(sd['yours'])}"
                         + (f"; parts without a mirrored match: {br}" if br else "")
                         + " (use mirror=True / mirror())")
    asp = rep.get("aspect")
    if asp and abs(asp["ratio"] - 1) >= 0.07:
        r = asp["ratio"]
        L.append(f"Proportions: height/width of your silhouette is {r:.2f}x the reference -> "
                 + ("too tall or too narrow" if r > 1 else "too flat or too wide") + f" (by ~{_pct(abs(r - 1))}).")
    if rep["parts"]:
        L.append("Parts (share of your visible pixels | outside the reference silhouette | bbox in your units):")
        parts = sorted(rep["parts"], key=lambda d: -d["share"])
        for d in parts[:max_parts]:
            if not d["visible"]:
                L.append(f"  {d['name']}: not visible from the 4 views (hidden inside or too small) | {_bbox_txt(d['bbox'])}")
                continue
            flag = ""
            if d["out"] >= 0.2 and d["share"] * d["out"] >= 0.005:
                flag = f"  <- sticks out toward {d.get('dir', '?')}"
            geo = _geo_flags(d, float(rep.get("extent") or 1.0))
            if geo:
                flag += "  <- " + "; ".join(geo) if not flag else "; " + "; ".join(geo)
            L.append(f"  {d['name']}: {_pct(d['share'])} | {_pct(d['out'])} out | {_bbox_txt(d['bbox'])}{flag}")
        if len(parts) > max_parts:
            L.append(f"  ... {len(parts) - max_parts} more parts")
    miss = [m for m in rep["missing"] if m["frac"] >= 0.01]
    if miss:
        L.append("Missing (reference area your shape does not cover):")
        for m in miss[:4]:
            near = f"next to '{m['near']}'" if m["near"] else "near your shape"
            L.append(f"  ~{_pct(m['frac'])} {near}, toward {m['dir']} (views {', '.join(str(a) for a in m['views'])})")
    elif rep["views"]:
        L.append("Missing: nothing large.")
    if rep["colors"] and stage != "shape":
        L.append("Colors as rendered (yours -> reference at the same pixels; same lights for both):")
        for c in sorted(rep["colors"], key=lambda c: -c["diff"]):
            mark = "  <- differs" if c["diff"] >= 0.12 else ""
            L.append(f"  {c['name']}: {c['yours']} -> {c['ref']}{mark}")
    return "\n".join(L)
