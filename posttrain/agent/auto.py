"""Các bước TỰ ĐỘNG, xác định, chạy sau mỗi lượt của LLM (LLM chỉ lo cấu trúc: bộ phận nào, hình gì, đặt đại khái đâu).

  1. ngân sách tam giác : vượt 20K → giảm sides/segments ở các bộ phận nặng nhất (sửa thẳng vào code)
  2. khớp tham số       : tìm kiếm mẫu (pattern search, không ngẫu nhiên) trên các hằng số liên tục của bộ phận vừa sửa
                          (rồi các bộ phận lệch nhiều nhất) theo điểm render rẻ (IoU bóng đổ + F-score, 128 px, 1 sample);
                          giá trị tốt nhất được ghi thẳng vào code
  3. khớp màu           : mỗi vật liệu t2a_lib: màu mới = màu tham chiếu ở cùng pixel ÷ hệ số chiếu sáng ước lượng
                          (render tuyến tính theo albedo, cùng đèn), ghi thẳng vào color=… — 1–2 lượt
Mỗi bước chỉ được nhận khi điểm đầy đủ không giảm.

Viết dạng generator: `yield (kind, [code])` → nhận lại [kết quả]; kind = "fit" (điểm rẻ) | "full" (điểm đầy đủ +
ảnh ID + phân tích). drive() gom yêu cầu của mọi phiên thành một lô cho pool.
"""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field

import numpy as np

from .feedback import _lin, _load, _srgb_hex, decode_ids
from .params import (ensure_import, find_literals, recolor, reduce_sides, repair_block,
                     rewrite)
from .program import SETUP, Program

STD_AZ = (45, 135, 225, 315)


@dataclass
class AutoConfig:
    tris: bool = True
    tri_budget: int = 20000
    fit: bool = True
    fit_evals: int = 24            # số lần chấm rẻ tối đa cho mỗi bộ phận
    fit_parts: int = 3             # số bộ phận khớp mỗi lượt (bộ phận LLM vừa sửa trước, rồi bộ phận lệch nhiều nhất)
    fit_parts_first: int = 8       # lượt đầu: khớp nhiều bộ phận hơn
    polish: bool = True            # cuối phiên: khớp lần lượt MỌI bộ phận của chương trình tốt nhất
    polish_evals: int = 32
    fit_rel_step: float = 0.12     # bước đầu = 12% độ lớn (hoặc 12% × 0.1 kích thước vật với số nhỏ)
    angle_step: float = 10.0       # độ
    min_step_frac: float = 0.1     # dừng khi mọi bước < 10% bước đầu
    colors: bool = True
    color_passes: int = 2
    color_min_px: int = 30


@dataclass
class AutoResult:
    prog: Program
    ev: dict | None
    notes: list = field(default_factory=list)
    steps: list = field(default_factory=list)


def _ok(ev):
    return bool(ev and ev["score"].get("ok"))


def _tot(ev):
    return ev["score"].get("total", -1.0) if ev else -1.0


# ---------------------------------------------------------------------------------------------- 1. tam giác
def tri_step(prog: Program, ev: dict, cfg: AutoConfig):
    tris = int(ev["score"].get("tris") or 0)
    if not cfg.tris or tris <= cfg.tri_budget:
        return prog, ev, None
    cur, cur_ev, changed = prog, ev, []
    for _ in range(4):
        parts = (cur_ev.get("res") or {}).get("parts") or {}
        heavy = sorted(((v.get("tris", 0), n) for n, v in parts.items() if cur.get(n) is not None), reverse=True)
        tot = max(sum(t for t, _ in heavy), 1)
        p, acc, picked = cur.copy(), 0, []
        for t, n in heavy:
            body, k = reduce_sides(p.get(n))
            if k:
                p.parts = [(m, body if m == n else b) for m, b in p.parts]
                picked.append(n)
            acc += t
            if acc >= 0.6 * tot:
                break
        if not picked:
            break
        new_ev = (yield ("full", [p.to_code()]))[0]
        if not _ok(new_ev) or (new_ev["score"].get("tris") or 0) >= (cur_ev["score"].get("tris") or 0):
            break
        cur, cur_ev = p, new_ev
        changed += picked
        if (cur_ev["score"].get("tris") or 0) <= cfg.tri_budget:
            break
    if not changed:
        return prog, ev, f"over the triangle budget ({tris:,}) and could not reduce it automatically"
    return cur, cur_ev, (f"reduced smoothness (sides/segments) in {', '.join(sorted(set(changed)))}: "
                         f"{tris:,} -> {cur_ev['score'].get('tris'):,} triangles")


# ---------------------------------------------------------------------------------------------- 2. khớp tham số
def _with_part(prog: Program, name: str, body: str) -> Program:
    p = prog.copy()
    p.parts = [(n, body if n == name else b) for n, b in p.parts]
    return p


def fit_part(prog: Program, name: str, f0: float, extent: float, cfg: AutoConfig):
    """Tìm kiếm mẫu theo từng toạ độ trên các hằng số liên tục của một bộ phận. Mỗi vòng thử ±bước cho mọi hằng số
    (một lô), rồi thử bước kết hợp mọi hướng tốt. Trả về (prog, f, số hằng số, số lần chấm)."""
    body = prog.get(name)
    lits = [l for l in find_literals(body) if not l.frozen]
    if not lits:
        return prog, f0, 0, 0
    x = np.array([l.value for l in lits], dtype=np.float64)
    s0 = np.array([(math.radians(cfg.angle_step) if l.rad else cfg.angle_step) if l.angle
                   else cfg.fit_rel_step * max(abs(l.value), 0.1 * extent) for l in lits])
    s = s0.copy()
    best_f, evals = f0, 0

    def code(xv):
        return _with_part(prog, name, rewrite(body, dict(zip(lits, xv)))).to_code()
    while evals < cfg.fit_evals:
        active = [i for i in range(len(x)) if s[i] >= cfg.min_step_frac * s0[i]]
        if not active:
            break
        active = sorted(active, key=lambda i: -s[i] / s0[i])[: max(1, (cfg.fit_evals - evals) // 2)]
        probes = [(i, sg) for i in active for sg in (1.0, -1.0)]
        cands = []
        for i, sg in probes:
            xv = x.copy()
            xv[i] += sg * s[i]
            cands.append(xv)
        outs = yield ("fit", [code(c) for c in cands])
        evals += len(cands)
        fs = [o.get("total", -1.0) for o in outs]
        gain = {}
        for (i, sg), f in zip(probes, fs):
            if f > best_f + 1e-4 and f > gain.get(i, (-9.0, 0))[0]:
                gain[i] = (f, sg)
        if not gain:
            s[active] *= 0.5
            continue
        bi = max(gain, key=lambda i: gain[i][0])
        x_single = x.copy()
        x_single[bi] += gain[bi][1] * s[bi]
        f_new, x_new = gain[bi][0], x_single
        if len(gain) > 1 and evals < cfg.fit_evals:
            xc = x.copy()
            for i, (_, sg) in gain.items():
                xc[i] += sg * s[i]
            fc = (yield ("fit", [code(xc)]))[0].get("total", -1.0)
            evals += 1
            if fc > f_new:
                f_new, x_new = fc, xc
        x, best_f = x_new, f_new
        for i in active:
            s[i] *= 1.25 if i in gain else 0.5
    if best_f <= f0 + 1e-4:
        return prog, f0, len(lits), evals
    return _with_part(prog, name, rewrite(body, dict(zip(lits, x)))), best_f, len(lits), evals


def _order_parts(prog: Program, ev: dict, focus: list, k: int, counts: dict | None = None) -> list:
    """Bộ phận LLM vừa sửa trước; còn lại theo độ lệch ÷ (1 + số lần đã khớp) để không khớp mãi một bộ phận."""
    counts = counts or {}
    names = [n for n in prog.names]
    first = [n for n in focus if n in names]
    rep = ev.get("report") or {}
    bad = {}
    for p in rep.get("parts", []):
        bad[p["name"]] = bad.get(p["name"], 0) + p["share"] * p["out"]
    for m in rep.get("missing", []):
        if m.get("near"):
            bad[m["near"]] = bad.get(m["near"], 0) + m["frac"]
    rest = sorted((n for n in names if n not in first), key=lambda n: -bad.get(n, 0) / (1 + counts.get(n, 0)))
    rest = [n for n in rest if bad.get(n, 0) > 0.01]
    return (first + rest)[:k]


def fit_step(prog: Program, ev: dict, focus: list, cfg: AutoConfig, first_turn: bool, counts: dict | None = None):
    """Trả về (prog, ghi chú | None, các bộ phận đã thử khớp)."""
    if not cfg.fit:
        return prog, None, []
    extent = float((ev.get("res") or {}).get("extent") or 1.0)
    order = _order_parts(prog, ev, focus, cfg.fit_parts_first if first_turn else cfg.fit_parts, counts)
    if not order:
        return prog, None, []
    f0 = (yield ("fit", [prog.to_code()]))[0].get("total", -1.0)
    if f0 <= -1.0:
        return prog, None, []
    start, done = f0, []
    for n in order:
        prog, f1, nl, ne = yield from fit_part(prog, n, f0, extent, cfg)
        if f1 > f0:
            done.append(f"{n} ({nl} numbers)")
        f0 = f1
    if not done:
        return prog, None, order
    return prog, f"tuned numbers of {', '.join(done)}: shape score {start:.3f} -> {f0:.3f}", order


# ---------------------------------------------------------------------------------------------- 3. khớp màu
_MAT = re.compile(r"^t2a_([0-9a-f]{6})_(\w+?)(?:\.\d+)?$")


def fit_colors(target_dir: str, cand_dir: str, res: dict, score: dict, min_px: int = 30) -> dict:
    """{tên bộ phận: {rgb8 cũ: '#rrggbb' mới}} — khớp theo từng cặp (bộ phận, vật liệu), để các bộ phận dùng chung một
    màu tạm (vd cùng xám) vẫn nhận màu riêng. Màu mới = màu tham chiếu ở cùng pixel ÷ hệ số chiếu sáng (render tuyến
    tính theo albedo, cùng đèn). Màu cũ của vật liệu lấy từ bảng vật liệu harness ghi (Base Color của Principled BSDF)
    nên chạy được cho cả t2a_lib lẫn bpy thuần; vật liệu phát sáng (neon/emission) và không đọc được màu thì bỏ qua."""
    from PIL import Image

    from env.reward import _view_index
    mid, pid = res.get("mat_ids") or {}, res.get("part_ids") or {}
    names, mpal = mid.get("names") or [], mid.get("palette") or []
    parts, ppal = res.get("part_names") or [], pid.get("palette") or []
    if not names or not parts or not ppal:
        return {}
    k, mir = int(score.get("rot_k") or 0), bool(score.get("mirror"))
    cols, emis = mid.get("colors") or [], mid.get("emissive") or []
    key_of = []
    for i, nm in enumerate(names):
        m = _MAT.match(nm)
        hx = cols[i] if i < len(cols) else None
        if (m and m.group(2) == "neon") or (i < len(emis) and emis[i]):
            key_of.append(None)
        elif hx:
            key_of.append(tuple(int(hx[j:j + 2], 16) for j in (1, 3, 5)))
        elif m:
            key_of.append(tuple(int(m.group(1)[j:j + 2], 16) for j in (0, 2, 4)))
        else:
            key_of.append(None)
    try:
        from scipy import ndimage
    except ImportError:
        ndimage = None
    groups = {}  # (bộ phận, rgb8) → [(màu tham chiếu tuyến tính từng pixel, hệ số chiếu sáng từng pixel)]
    for i, az in enumerate(STD_AZ):
        azc = STD_AZ[_view_index(i, k, mir)]
        pc, pm = os.path.join(cand_dir, f"color_{azc:03d}.png"), os.path.join(cand_dir, f"matid_{azc:03d}.png")
        pp, pt = os.path.join(cand_dir, f"partid_{azc:03d}.png"), os.path.join(target_dir, f"color_{az:03d}.png")
        if not all(os.path.exists(x) for x in (pc, pm, pp, pt)):
            continue
        flip = (lambda a: a[:, ::-1]) if mir else (lambda a: a)
        cc = flip(_load(pc))
        H, W = cc.shape[:2]
        M = flip(decode_ids(_load(pm, (W, H), Image.Resampling.NEAREST), mpal))
        P = flip(decode_ids(_load(pp, (W, H), Image.Resampling.NEAREST), ppal))
        tc = _load(pt, (W, H))
        both = (cc[..., 3] > 200) & (tc[..., 3] > 200)
        combo = np.where(both, P * (len(names) + 1) + M, 0)
        for code in np.unique(combo[combo > 0]):
            pi, mi = divmod(int(code), len(names) + 1)
            if not (1 <= pi <= len(parts)) or not (1 <= mi <= len(names)) or key_of[mi - 1] is None:
                continue
            sel = combo == code
            if ndimage is not None:  # bỏ mép: pixel mép hay rơi sang bộ phận khác của tham chiếu
                inner = ndimage.binary_erosion(sel, iterations=1)
                if inner.sum() >= min_px // 2:
                    sel = inner
            key = (parts[pi - 1], key_of[mi - 1])
            old = _lin(np.array(key[1], dtype=np.float64))
            # hệ số chiếu sáng từng pixel = độ sáng render ứng viên ÷ độ sáng albedo cũ (cùng đèn, cùng hình)
            shade = _lin(cc[..., :3][sel]).sum(1) / max(old.sum(), 1e-3)
            ok = shade > 0.05
            if old.sum() <= 0.05:  # màu cũ gần đen: không ước lượng được chiếu sáng → dùng trung vị chung sau
                ok[:] = True
                shade[:] = np.nan
            groups.setdefault(key, []).append((_lin(tc[..., :3][sel])[ok], shade[ok]))
    # trung vị theo từng pixel (bền với phần bộ phận còn lệch chỗ đè lên màu bộ phận khác của tham chiếu)
    all_shade = np.concatenate([s for lst in groups.values() for _, s in lst] or [np.ones(1)])
    kmed = float(np.nanmedian(all_shade)) if np.isfinite(all_shade).any() else 1.0
    out = {}
    for key, lst in groups.items():
        ref = np.concatenate([r for r, _ in lst])
        if len(ref) < min_px:
            continue
        sh = np.concatenate([s for _, s in lst])
        sh = np.where(np.isfinite(sh), sh, kmed)
        new = np.clip(np.median(ref / np.maximum(sh, 1e-3)[:, None], axis=0), 0, 1)
        hx = _srgb_hex(new)
        new8 = tuple(int(hx[i:i + 2], 16) for i in (1, 3, 5))
        if max(abs(a - b) for a, b in zip(new8, key[1])) >= 6:
            out.setdefault(key[0], {})[key[1]] = hx
    return out


def color_step(prog: Program, ev: dict, task: dict, cfg: AutoConfig):
    """ev: kết quả đầy đủ (có mat_ids + part_ids) của prog. Trả về (prog, ev, ghi chú)."""
    if not cfg.colors or not _ok(ev):
        return prog, ev, None
    changed, touched = 0, set()
    for _ in range(cfg.color_passes):
        mapping = fit_colors(task["target_dir"], ev["out_dir"], ev.get("res") or {}, ev["score"], cfg.color_min_px)
        if not mapping:
            break
        p, n, hit = prog.copy(), 0, set()
        if SETUP in mapping:
            p.setup, k = recolor(p.setup, mapping[SETUP])
            n += k
        parts = []
        for name, body in p.parts:
            k = 0
            if name in mapping:
                body, k = recolor(body, mapping[name])
            parts.append((name, body))
            n += k
            if k:
                hit.add(name)
        p.parts = parts
        if not n:
            break
        new_ev = (yield ("full", [p.to_code()]))[0]
        if not _ok(new_ev) or _tot(new_ev) < _tot(ev) - 1e-4:
            break
        prog, ev, changed, touched = p, new_ev, changed + n, touched | hit
    return prog, ev, (f"fitted colors of {', '.join(sorted(touched)) or 'setup'}" if changed else None)


# ---------------------------------------------------------------------------------------------- toàn bộ
def automate(prog: Program, ev: dict, task: dict, focus: list, cfg: AutoConfig, first_turn: bool = False,
             counts: dict | None = None):
    """Generator: tam giác → khớp tham số → khớp màu. Trả về AutoResult (ev là kết quả đầy đủ của prog cuối)."""
    notes, steps = [], []
    start = _tot(ev)
    prog, ev, note = yield from tri_step(prog, ev, cfg)
    if note:
        notes.append(note)
    p_fit, note, tried = yield from fit_step(prog, ev, focus, cfg, first_turn, counts)
    steps.append({"fit_tried": tried})
    if note:
        ev_fit = (yield ("full", [p_fit.to_code()]))[0]
        if _ok(ev_fit) and _tot(ev_fit) >= _tot(ev) - 1e-4:
            prog, ev = p_fit, ev_fit
            notes.append(note)
        else:
            steps.append({"fit_rejected": _tot(ev_fit)})
    prog, ev, note = yield from color_step(prog, ev, task, cfg)
    if note:
        notes.append(note)
    steps.append({"start": start, "end": _tot(ev)})
    return AutoResult(prog, ev, notes, steps)


def drive(jobs: dict, evaluators: dict, log=None) -> dict:
    """jobs: {khoá: (generator, task)}; evaluators: {kind: f([(task, code)], tag) → [kết quả]}.
    Gom yêu cầu cùng loại của mọi phiên thành một lô. Trả về {khoá: giá trị return của generator}."""
    out, pending = {}, {}
    for key, (g, task) in jobs.items():
        try:
            pending[key] = (g, task, next(g))
        except StopIteration as e:
            out[key] = e.value
    tick = 0
    while pending:
        by_kind = {}
        for key, (g, task, (kind, codes)) in pending.items():
            by_kind.setdefault(kind, []).append((key, task, codes))
        results = {}
        for kind, lst in by_kind.items():
            flat = [(task, c) for _, task, codes in lst for c in codes]
            res = evaluators[kind](flat, f"a{tick}{kind[0]}")
            i = 0
            for key, _, codes in lst:
                results[key] = res[i:i + len(codes)]
                i += len(codes)
        if log:
            log(f"[auto {tick}] " + ", ".join(f"{k}: {sum(len(c) for _, _, c in v)}" for k, v in by_kind.items()))
        for key in list(pending):
            g, task, _ = pending[key]
            try:
                pending[key] = (g, task, g.send(results[key]))
            except StopIteration as e:
                out[key] = e.value
                del pending[key]
        tick += 1
    return out


def repair(prog: Program, names: list) -> tuple:
    """Sửa máy móc các khối vừa đổi + thêm import t2a_lib nếu thiếu. Trả về (prog, ghi chú)."""
    p, notes = prog.copy(), []
    parts = []
    for n, b in p.parts:
        if n in names:
            b2, nn = repair_block(b)
            notes += [f"part '{n}': {x}" for x in nn]
            b = b2
        parts.append((n, b))
    p.parts = parts
    if SETUP in names:
        s2, nn = repair_block(p.setup)
        p.setup = s2
        notes += [f"setup: {x}" for x in nn]
    p.setup, added = ensure_import(p.setup, [b for _, b in p.parts])
    if added:
        notes.append("added the missing " + ", ".join(f"`{x}`" for x in added))
    return p, notes


def polish_config(cfg: AutoConfig) -> AutoConfig:
    from dataclasses import replace
    return replace(cfg, fit_parts=999, fit_parts_first=999, fit_evals=cfg.polish_evals, tris=False)
