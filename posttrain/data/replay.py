"""Dữ liệu "mỗi lượt một bộ phận" bằng cách PHÁT LẠI chương trình sinh sẵn (gen_assets) qua harness thật.

Lõi Forma: chương trình gen_assets (t2a_lib) được dịch sang Forma (compile/t2a_forma) trước khi phát lại; nhãn, bản
"như model viết" và lượt hỏng đều là mã Forma. --from-parquet phát lại đúng các task của parquet pilot cũ.

Mỗi chương trình đáp án (đã chia `# @part`) thành một phiên Session(mode="one_part"). Ở mỗi lượt, chính sách phát lại:
  - ghi NHÃN = việc chuyên gia nên làm ở trạng thái đang thấy (bộ phận kế tiếp với số và màu đúng, sửa, xoá, done);
  - nhưng GỬI vào harness một phiên bản "như model thật": số lệch nhẹ ±3–15%, đôi khi màu gần đúng → các bộ phận đã
    dựng trong quan sát không bao giờ hoàn hảo (giống lúc chạy thật, harness khớp số không về đúng 100%).
  - Mỗi chương trình có một lượt HỎNG: một bộ phận bị lệch nặng/đổi hình, hoặc thêm một bộ phận thừa. Lượt sau đó
    nhãn là sửa đúng bộ phận đó (`fix`) hoặc xoá nó (`delete`) → model học đọc overlay để sửa.
Loại mẫu: first | add | fix | delete | done. Quan sát (văn bản + 4 ref + 4 render + overlay) do harness dựng thật.

  python data/replay.py --out OUT [--n-per-cat 50] [--cats car,house,tree,chest,sword] [--workers 4]
  python data/replay.py --out OUT --from-parquet data/datasets/bpy_v2/pilot_v2_part_000.parquet,... --no-sem

Đầu ra OUT/:
  programs.jsonl       chương trình đáp án (kể cả mẫu bị loại, kèm lý do)
  dataset.jsonl        mỗi lượt một mẫu: obs_text, images (đường dẫn tương đối, webp có alpha), target, kind, …
  system.txt           system prompt dùng lúc chạy (ghép với obs_text khi train)
  images/<task>/...    ảnh webp (ref + render + overlay; nền trong suốt → ghép nền ngẫu nhiên lúc train, R-03)
  gallery_<cat>.png    lưới ảnh target từng loại; sheet_<id>.png vài phiên mẫu; summary.md (số lượng, thời gian)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
PT = os.path.join(HERE, "..")
sys.path.insert(0, PT)
sys.path.insert(0, HERE)
from agent.params import _splice, color_sites, find_literals, fmt, lib_colors, resolve_color, rewrite  # noqa: E402
from agent.program import Program  # noqa: E402

SOURCE = "gen_assets_v1+replay_forma_v1"
EXTRA_NAMES = ["extra", "decor", "panel", "knob", "fin", "post", "block", "cap", "plate", "stub"]
EXTRA_COLORS = ["red", "blue", "yellow", "lime", "orange", "purple", "white", "black", "teal", "hot pink"]
# hình đơn đầu khối: `name = box(a, b, c` | `cyl(r, h` | `sphere(r` (đối số vị trí là số)
NUM = r"(-?\d+(?:\.\d+)?)"
PRIM = re.compile(rf"^(\s*\w+\s*=\s*)(box)\(\s*{NUM}\s*,\s*{NUM}\s*,\s*{NUM}|^(\s*\w+\s*=\s*)(cyl)\(\s*{NUM}\s*,\s*{NUM}"
                  rf"|^(\s*\w+\s*=\s*)(sphere)\(\s*{NUM}")
SWAP_DROP = re.compile(r""",\s*(segs|axis)\s*=\s*("[^"]*"|'[^']*'|[-\w.]+)""")
PIPE_DROP = re.compile(r"\s*\|\s*bevel\([^()]*\)")


def forma_program(cat: str, seed: int, t2a_code: str | None = None) -> dict | None:
    """Chương trình gen_assets (t2a_lib) → Forma (compile/t2a_forma), giữ id/category/style/license. None nếu lỗi."""
    from compile.driver import compile_program
    from gen_assets import generate
    g = generate(cat, seed)
    src = t2a_code if t2a_code is not None else g["code"]
    c = compile_program(src)
    if not c["ok"]:
        return None
    return dict(g, code=c["code"], parts=c["parts"], t2a_code=src)


# ---------------------------------------------------------------------------------------------- biến đổi mã
def _near_rgb(rgb8: tuple, k: int = 5) -> list:
    """k màu thư viện (sRGB 8-bit) gần nhất với rgb8, bỏ màu trùng."""
    cols = set()
    for n in lib_colors():
        c = resolve_color(n)
        if c is not None:
            d = sum((a - b) ** 2 for a, b in zip(c, rgb8))
            if d > 3:                                # lệch làm tròn ≤ 1 mỗi kênh = cùng màu
                cols.add((d, tuple(c)))
    return [c for _, c in sorted(cols)[:k]]


def _rgb_text(c8, kind):
    vals = ", ".join(fmt(x / 255, True) for x in c8)
    return vals if kind == "args" else f"({vals})"


def soften(body: str, rng: random.Random, lo: float = 0.03, hi: float = 0.15, color_p: float = 0.4) -> str:
    """Phiên bản "như model viết": mỗi hằng số hình học lệch ±U(lo, hi); mỗi màu (xác suất color_p) đổi sang màu gần."""
    lits = [l for l in find_literals(body) if not l.frozen and not l.angle]
    out = rewrite(body, {l: l.value * (1 + rng.choice((-1, 1)) * rng.uniform(lo, hi)) for l in lits}) if lits else body
    edits = []
    for l, c, el, ec, rgb, kind in color_sites(out):
        if rng.random() < color_p:
            near = _near_rgb(rgb)
            if near:
                edits.append((l, c, el, ec, _rgb_text(rng.choice(near), kind)))
    return _splice(out, edits) if edits else out


def _swap(line: str, rng: random.Random) -> str | None:
    """Đổi loại hình đầu khối (box ↔ cyl ↔ sphere), quy đổi kích thước; bỏ tham số riêng (segs/axis/bevel)."""
    m = PRIM.match(line)
    if not m:
        return None
    g = [x for x in m.groups() if x is not None]
    head, kind, nums = g[0], g[1], [float(x) for x in g[2:]]
    if kind == "box":
        r, h = max(nums[0], nums[1]) / 2, nums[2]
    elif kind == "cyl":
        r, h = nums[0], nums[1]
    else:
        r, h = nums[0], 2 * nums[0]
    new = rng.choice([k for k in ("box", "cyl", "sphere") if k != kind])
    f = lambda x: fmt(x, False)  # noqa: E731
    call = {"box": f"box({f(2 * r)}, {f(2 * r)}, {f(h)}", "cyl": f"cyl({f(r)}, {f(h)}",
            "sphere": f"sphere({f(max(r, h / 2))}"}[new]
    rest = line[m.end():]
    out = head + call + rest
    out = SWAP_DROP.sub("", out)
    return PIPE_DROP.sub("", out)


def heavy(body: str, rng: random.Random, lo: float = 0.35, hi: float = 0.6, swap_p: float = 0.3) -> str | None:
    """Lượt hỏng kiểu "sai rõ": hằng số lệch ±U(lo, hi) (cùng chiều cho cả bộ phận → to/nhỏ hẳn, dời hẳn chỗ),
    đôi khi đổi loại hình (box ↔ cyl ↔ sphere) khi bộ phận chỉ có một dòng. None nếu không đổi được gì."""
    lines = [ln for ln in body.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if len(lines) == 1 and rng.random() < swap_p:
        new = _swap(lines[0], rng)
        if new is not None:
            return new
    lits = [l for l in find_literals(body) if not l.frozen and not l.angle]
    if not lits:
        return None
    size_sign, pos_sign = rng.choice((-1, 1)), rng.choice((-1, 1))
    m = {}
    for l in lits:
        is_pos = l.kw == "at" or l.func == "move"
        sign = pos_sign if is_pos else size_sign
        m[l] = l.value * (1 + sign * rng.uniform(lo, hi))
    return rewrite(body, m)


def spurious(names: list, parts_bbox: dict, rng: random.Random) -> tuple[str, str]:
    """Bộ phận thừa dính vào mặt trên/bên/trước của vật (vị trí từ bbox bộ phận do harness đo)."""
    name = rng.choice([n for n in EXTRA_NAMES if n not in names] or ["extra_part"])
    bbs = [v["bbox"] for v in parts_bbox.values() if v.get("bbox")]
    lo = [min(b[0][i] for b in bbs) for i in range(3)] if bbs else [-1, -1, 0]
    hi = [max(b[1][i] for b in bbs) for i in range(3)] if bbs else [1, 1, 2]
    ext = max(hi[i] - lo[i] for i in range(3))
    w, d, h = (ext * rng.uniform(0.15, 0.3) for _ in range(3))
    side = rng.choice(["top", "side", "front"])
    U = rng.uniform
    if side == "top":
        at = (U(lo[0], hi[0]) * 0.6, U(lo[1], hi[1]) * 0.6, hi[2] + h / 2 - 0.03)
    elif side == "side":
        s = rng.choice((-1, 1))
        at = ((hi[0] + w / 2 - 0.03) if s > 0 else (lo[0] - w / 2 + 0.03), U(lo[1], hi[1]) * 0.6,
              U(lo[2] + h / 2, max(lo[2] + h / 2, hi[2] - h / 2)))
    else:
        at = (U(lo[0], hi[0]) * 0.6, lo[1] - d / 2 + 0.03, U(lo[2] + h / 2, max(lo[2] + h / 2, hi[2] - h / 2)))
    fn = rng.choice(["box", "cyl", "sphere"])
    f = lambda x: fmt(round(x, 2), False)  # noqa: E731
    at_s = f"at=({f(at[0])}, {f(at[1])}, {f(at[2])})"
    shape = {"box": f"box({f(w)}, {f(d)}, {f(h)}, {at_s})", "cyl": f"cyl({f(max(w, d) / 2)}, {f(h)}, {at_s})",
             "sphere": f"sphere({f(max(w, d, h) / 2)}, {at_s})"}[fn]
    c8 = resolve_color(rng.choice(EXTRA_COLORS))
    code = f"{name} = {shape} | color({_rgb_text(c8, 'args')})"
    return name, code


# ---------------------------------------------------------------------------------------------- chính sách
class ReplayPolicy:
    """act(obs, session) → văn bản gửi harness; nhãn của lượt ghi vào self.labels[(id, turn)]."""

    def __init__(self, gt: dict, seed: int = 0, bad_p: float = 1.0, spurious_p: float = 0.35,
                 soft=(0.03, 0.15), color_p: float = 0.4, hard=(0.35, 0.6), swap_p: float = 0.3):
        self.gt = {k: Program.parse(v) for k, v in gt.items()}
        self.seed, self.bad_p, self.spurious_p = seed, bad_p, spurious_p
        self.soft, self.color_p, self.hard, self.swap_p = soft, color_p, hard, swap_p
        self.st: dict = {}
        self.labels: dict = {}

    def _rng(self, *key) -> random.Random:
        return random.Random(":".join(map(str, (self.seed,) + key)))

    def plan(self, sid: str) -> dict:
        p = self.gt[sid]
        r = self._rng(sid, "plan")
        n = len(p.parts)
        bad_k = r.randint(1, n) if n >= 2 and r.random() < self.bad_p else None
        return {"k": 0, "bad_k": bad_k, "bad_spurious": r.random() < self.spurious_p, "fix": None}

    def _emit(self, s, kind, target, emitted, **meta):
        self.labels[(s.id, s.turn)] = {"kind": kind, "target": target, "emitted": emitted, **meta}
        return emitted

    def _next_label(self, p, k):
        if k < len(p.parts):
            n, b = p.parts[k]
            return "add", f"# @part {n}\n{b}", n
        return "done", "# @done", None

    def act(self, obs, s) -> str:
        p = self.gt[s.id]
        st = self.st.setdefault(s.id, self.plan(s.id))
        r = self._rng(s.id, s.turn)
        if s.turn == 0:
            n, b = p.parts[0]
            st["k"] = 1
            head = p.setup.rstrip() + "\n" if p.setup.strip() else ""
            return self._emit(s, "first", f"{head}# @part {n}\n{b}",
                              f"{head}# @part {n}\n{soften(b, r, *self.soft, self.color_p)}", part=n)
        fix, st["fix"] = st["fix"], None
        last = s.log[-1] if s.log else {}
        if fix is not None and last.get("accepted") and fix[1] in s.cur.names:
            kind, name, how = fix
            tgt = f"# @delete {name}" if kind == "delete" else f"# @part {name}\n{p.get(name)}"
            drop = None
            if isinstance(last.get("total_before"), (int, float)) and isinstance(last.get("total"), (int, float)):
                drop = round(last["total_before"] - last["total"], 4)
            return self._emit(s, kind, tgt, tgt, part=name, drop=drop, bad=how)
        k = st["k"]
        kind, tgt, name = self._next_label(p, k)
        if st["bad_k"] == k and not st.get("bad_done"):
            st["bad_done"] = True
            bad = self._bad_edit(p, s, k, st, r)
            if bad is not None:
                text, st["fix"] = bad
                return self._emit(s, kind, tgt, text, part=name, bad_emitted=True)
        if kind == "add":
            st["k"] = k + 1
            return self._emit(s, kind, tgt, f"# @part {name}\n{soften(p.parts[k][1], r, *self.soft, self.color_p)}",
                              part=name)
        return self._emit(s, kind, tgt, tgt)

    def _bad_edit(self, p, s, k, st, r):
        """→ (văn bản gửi harness, (loại nhãn sửa, tên bộ phận, mô tả)) hoặc None."""
        ev = s.cur_ev or {}
        rep = ev.get("report") or {}
        share = {d["name"]: d.get("share", 0.0) for d in rep.get("parts", [])}
        cands = [n for n in p.names[:k] if n in s.cur.names and share.get(n, 0.0) >= 0.04]
        if not st["bad_spurious"] and cands:
            name = r.choice(cands)
            new = heavy(p.get(name), r, *self.hard, self.swap_p)
            if new is not None and new.strip() != p.get(name).strip():
                return f"# @part {name}\n{new}", ("fix", name, "heavy")
        name, code = spurious(s.cur.names, (ev.get("res") or {}).get("parts") or {}, r)
        return f"# @part {name}\n{code}", ("delete", name, "spurious")


# ---------------------------------------------------------------------------------------------- xuất dữ liệu
class ImageStore:
    """Chép ảnh quan sát sang webp (giữ alpha), mỗi file nguồn một lần."""

    def __init__(self, root: str, quality: int = 90):
        self.root, self.quality, self.map = root, quality, {}
        self.bytes = 0

    def put(self, src: str, task: str) -> str | None:
        if src in self.map:
            return self.map[src]
        if not src or not os.path.exists(src):
            return None
        from PIL import Image
        stem = os.path.splitext(os.path.basename(src))[0]
        h = hashlib.md5(os.path.dirname(os.path.abspath(src)).encode()).hexdigest()[:8]
        rel = f"images/{task}/{h}_{stem}.webp"
        dst = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with Image.open(src) as im:
            im = im.convert("RGBA") if im.mode in ("RGBA", "LA", "P") else im.convert("RGB")
            im.save(dst, "WEBP", quality=self.quality, method=4)
        self.bytes += os.path.getsize(dst)
        self.map[src] = rel
        return rel


def split_of(task_id: str, val_mod: int = 10) -> str:
    return "val" if int(hashlib.md5(task_id.encode()).hexdigest(), 16) % val_mod == 0 else "train"


def export(sessions: list, policy: ReplayPolicy, meta: dict, out_dir: str, store: ImageStore | None = None,
           *, min_done_score: float = 0.0, drop_floating_done: bool = False, min_fix_drop: float = -999.0,
           stats: dict | None = None) -> list:
    """Session.log + nhãn của chính sách → bản ghi dataset (một bản ghi một lượt)."""
    store = store or ImageStore(out_dir)
    rows = []
    dropped = Counter()
    for s in sessions:
        m = meta.get(s.id, {})
        for rec in s.log:
            if rec.get("stage") == "polish" or "obs_text" not in rec:
                continue
            lab = policy.labels.get((s.id, rec["turn"]))
            if lab is None:
                continue
            if lab["kind"] == "done":
                sb = rec.get("total_before")
                if min_done_score > 0 and (sb is None or sb < min_done_score):
                    dropped["done_low_score"] += 1
                    continue
                if drop_floating_done and "Floating pieces:" in rec.get("obs_text", ""):
                    dropped["done_floating"] += 1
                    continue
            if lab["kind"] in ("fix", "delete") and min_fix_drop > -999.0:
                dr = lab.get("drop")
                if dr is not None and dr < min_fix_drop:
                    dropped["fix_small_drop"] += 1
                    continue
            imgs = [store.put(p, s.id) for p in rec.get("obs_images") or []]
            if any(i is None for i in imgs):
                continue
            row = {"id": f"{s.id}_t{rec['turn']:02d}", "task": s.id, "category": m.get("category"),
                   "style": m.get("style"), "turn": rec["turn"], "kind": lab["kind"], "split": split_of(s.id),
                   "obs_text": rec["obs_text"], "images": imgs, "target": lab["target"],
                   "score_before": rec.get("total_before"), "source": SOURCE, "license": m.get("license", "CC0-1.0")}
            if lab["emitted"] != lab["target"]:
                row["emitted"] = lab["emitted"]
                row["emitted_score"] = rec.get("total")
                row["emitted_accepted"] = rec.get("accepted")
            for k in ("part", "drop", "bad", "bad_emitted"):
                if lab.get(k) is not None:
                    row[k] = lab[k]
            rows.append(row)
    if stats is not None:
        stats["dropped"] = dict(dropped)
    return rows


# ---------------------------------------------------------------------------------------------- xem bằng mắt
def gallery(tasks: list, path: str, cols: int = 10, h: int = 128):
    from PIL import Image
    from agent.run import BG
    from algo.prompting import load_images
    if not tasks:
        return
    rows = math.ceil(len(tasks) / cols)
    g = Image.new("RGB", (cols * h, rows * h), (255, 255, 255))
    for i, t in enumerate(tasks):
        g.paste(load_images(t["images"][:1], h, bg=BG)[0], ((i % cols) * h, (i // cols) * h))
    g.save(path)


def _pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else 0


def save_bg_preview(tasks: list, path: str, n_objs: int = 8, sz: int = 128):
    from PIL import Image, ImageDraw
    from sft import bg_aug
    if not tasks:
        return
    picked = tasks[:n_objs]
    kinds = bg_aug.EVAL_KINDS
    cols, rows = len(kinds), len(picked)
    canvas = Image.new("RGB", (cols * sz, rows * sz), (255, 255, 255))
    for r, t in enumerate(picked):
        im_rgba = bg_aug.to_rgba(t["images"][0])
        for c, kind in enumerate(kinds):
            tile = bg_aug.fixed_variant([im_rgba], kind=kind, seed=r * 31 + c, size=sz)[0]
            canvas.paste(tile, (c * sz, r * sz))
    dr = ImageDraw.Draw(canvas)
    for c, kind in enumerate(kinds):
        dr.text((c * sz + 4, 4), kind, fill=(255, 0, 0) if kind == "black" else (20, 20, 20))
    canvas.save(path)


def summarize(a, programs, rejected, tasks, sessions, rows, timing, store, out_dir, export_stats=None) -> str:
    from agent.run import system_text
    by_cat = Counter(t["meta"]["category"] for t in tasks)
    kinds = Counter(r["kind"] for r in rows)
    kc = defaultdict(Counter)
    for r in rows:
        kc[r["category"]][r["kind"]] += 1
    n_eval = sum(1 for s in sessions for rec in s.log if rec.get("out_dir"))
    ex, rd = [], []
    for s in sessions:
        for rec in s.log:
            od = rec.get("out_dir")
            if od and os.path.exists(os.path.join(od, "result.json")):
                rj = json.load(open(os.path.join(od, "result.json"), encoding="utf-8"))
                ex.append(rj.get("exec_s") or 0)
                rd.append(rj.get("render_s") or 0)
    fixes = [r for r in rows if r["kind"] in ("fix", "delete")]
    vis = [r for r in fixes if (r.get("drop") or 0) >= 0.02]
    bad_rej = sum(1 for r in rows if r.get("bad_emitted") and not r.get("emitted_accepted"))
    tl = [len(r["target"]) for r in rows]
    ol = [len(r["obs_text"]) for r in rows]
    n_img = [len(r["images"]) for r in rows]
    sys_len = len(system_text())
    per_sample = timing["sessions"] / max(len(rows), 1)
    per_prog = (timing["sessions"] + timing["targets"]) / max(len(tasks), 1)
    done = [s.total(s.cur_ev) for s in sessions if s.cur_ev and s.ok(s.cur_ev)]
    md = ["# Pilot dữ liệu mỗi lượt một bộ phận (replay)", "",
          f"Máy: {os.cpu_count()} CPU, {a.workers} worker harness Forma, DINO {'tắt' if a.no_sem else 'bật'}, "
          f"tự động {'bật' if a.auto else 'tắt'}, seed {a.seed}", "",
          "## Số lượng", "",
          f"- Chương trình sinh: {len(programs)}; bị loại: {len(rejected)}; phiên chạy: {len(sessions)}",
          f"- Mẫu (lượt) giữ lại: {len(rows)} — " + ", ".join(f"{k} {v}" for k, v in kinds.most_common()),
          f"- Lượt bị lọc chất lượng: {(export_stats or {}).get('dropped') or '-'}",
          f"- Lượt hỏng bị harness từ chối (không có mẫu sửa theo sau): {bad_rej}",
          f"- Mẫu sửa/xoá có điểm tụt rõ (≥ 0.02, nhìn thấy trên overlay): {len(vis)}/{len(fixes)}",
          f"- Điểm chương trình cuối (bản lệch nhẹ, trước '# @done'): TB {sum(done) / max(len(done), 1):.3f}, "
          f"p10 {_pct(done, 0.1):.3f}", "",
          "| loại vật | phiên | first | add | fix | delete | done |", "|---|---|---|---|---|---|---|"]
    for c in sorted(by_cat):
        k = kc[c]
        md.append(f"| {c} | {by_cat[c]} | {k['first']} | {k['add']} | {k['fix']} | {k['delete']} | {k['done']} |")
    md += ["", "Lý do loại: " + (", ".join(f"{k} {v}" for k, v in Counter(x["reason"] for x in rejected).items()) or "-"),
           "", "## Thời gian", "",
           f"- Dựng target: {timing['targets']:.0f}s ({timing['targets'] / max(len(programs), 1):.2f}s/chương trình)",
           f"- Chạy phiên: {timing['sessions']:.0f}s, {n_eval} lần chấm đầy đủ "
           f"({timing['sessions'] / max(n_eval, 1):.2f}s/lần chấm trên cả máy)",
           f"- Trong harness Forma mỗi lần chấm: exec (Forma eval) p50 {_pct(ex, 0.5):.2f}s, render p50 {_pct(rd, 0.5):.2f}s "
           f"(p90 {_pct(rd, 0.9):.2f}s) — tính trên một worker",
           f"- Xuất webp: {timing['export']:.0f}s, {store.bytes / 1e6:.1f} MB ({len(store.map)} ảnh)",
           f"- **{per_sample:.2f}s/mẫu, {per_prog:.1f}s/chương trình** (cả target) → 10.000 chương trình ≈ "
           f"{per_prog * 10000 / 3600:.1f} giờ một kernel CPU Kaggle", "",
           "## Độ dài", "",
           f"- System prompt {sys_len} ký tự; quan sát p50 {_pct(ol, 0.5)} / p90 {_pct(ol, 0.9)} ký tự; "
           f"nhãn p50 {_pct(tl, 0.5)} / max {max(tl or [0])} ký tự; ảnh mỗi mẫu {min(n_img or [0])}–{max(n_img or [0])}",
           f"- Ước lượng token mỗi mẫu (≈ 3.5 ký tự/token, ~200 token/ảnh 448 px): "
           f"p50 ≈ {(sys_len + _pct(ol, 0.5) + _pct(tl, 0.5)) / 3.5 + 200 * _pct(n_img, 0.5):.0f}, "
           f"p90 ≈ {(sys_len + _pct(ol, 0.9) + _pct(tl, 0.9)) / 3.5 + 200 * _pct(n_img, 0.9):.0f}", ""]
    for kind in ("first", "add", "fix", "delete", "done"):
        r = next((x for x in rows if x["kind"] == kind and x["split"] == "train" and (kind != "fix" or (x.get("drop") or 0) >= 0.02)), None)
        if r is None:
            continue
        md += [f"## Mẫu `{kind}`: {r['id']}", "", "```text", r["obs_text"][-2500:], "```", "", "Nhãn:", "```python",
               r["target"], "```"]
        if "emitted" in r:
            md += ["Harness nhận (bản gửi thật):", "```python", r["emitted"], "```"]
        md.append("")
    return "\n".join(md) + "\n"


# ---------------------------------------------------------------------------------------------- main
def programs_from_parquet(paths: list) -> tuple[list, list]:
    """Parquet pilot cũ (mỗi dòng một lượt, nhãn t2a_lib) → chương trình Forma của từng task.
    Đáp án = mã của các nhãn first/add theo thứ tự lượt (nhãn luôn là mã đúng, kể cả lượt hỏng); id dạng <loại>_<seed>."""
    import pyarrow.parquet as pq
    turns = defaultdict(list)
    for path in paths:
        t = pq.read_table(path, columns=["task", "turn", "kind", "target", "category", "license"])
        for r in t.to_pylist():
            turns[r["task"]].append(r)
    programs, bad = [], []
    for task, rows in sorted(turns.items()):
        rows.sort(key=lambda r: r["turn"])
        body = "".join(r["target"].rstrip("\n") + "\n" for r in rows if r["kind"] in ("first", "add"))
        body = re.sub(r"^\s*from\s+t2a_lib\s+import\s+\*\s*\n", "", body, flags=re.M)
        cat, seed = task.rsplit("_", 1)
        fp = forma_program(cat, int(seed), "from t2a_lib import *\n" + body)
        if fp is None or fp["id"] != task:
            bad.append(task)
            continue
        fp["license"] = rows[0].get("license") or fp.get("license")
        programs.append(fp)
    return programs, bad


def main():
    from gen_assets import GENERATORS
    ap = argparse.ArgumentParser()
    ap.add_argument("--blender", default=None, help="bỏ qua (lõi Forma không cần Blender)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="", help="thư mục render tạm (mặc định OUT/_work)")
    ap.add_argument("--n-per-cat", type=int, default=50)
    ap.add_argument("--cats", default=",".join(GENERATORS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--no-sem", action="store_true")
    ap.add_argument("--auto", action="store_true", help="bật bước tự động sau mỗi lượt (chậm hơn nhiều)")
    ap.add_argument("--turns", type=int, default=12, help="ngân sách lượt mỗi phiên (≥ số bộ phận + 3)")
    ap.add_argument("--sheets", type=int, default=2, help="số sheet phiên mẫu mỗi loại chép ra OUT")
    ap.add_argument("--from-parquet", default="", help="phát lại đúng các task của parquet pilot cũ (t2a_lib), "
                                                       "đáp án lấy từ nhãn first/add rồi dịch sang Forma")
    a = ap.parse_args()

    from agent.auto import AutoConfig
    from agent.run import fit_config, run_sessions
    from agent.session import Session, SessionConfig
    from algo.rewarder import Rewarder
    from env.pool import HarnessPool
    from env.reward import RewardConfig
    from env.targets import build as build_targets

    os.makedirs(a.out, exist_ok=True)
    work = a.work or os.path.join(a.out, "_work")
    if not a.no_sem:
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError:
            a.no_sem = True
            print("WARN không có torch/transformers → bỏ DINO", flush=True)
    if a.from_parquet:
        programs, bad = programs_from_parquet(a.from_parquet.split(","))
        a.cats = ",".join(dict.fromkeys(p["category"] for p in programs))
    else:
        programs, bad = [], []
        for c in a.cats.split(","):
            for i in range(a.n_per_cat):
                fp = forma_program(c, a.seed + i)
                (programs.append(fp) if fp else bad.append(f"{c}_{a.seed + i:05d}"))
    if bad:
        print(f"WARN {len(bad)} chương trình không dịch được sang Forma: {bad[:5]}", flush=True)
    by_id = {p["id"]: p for p in programs}
    timing = {}
    with HarnessPool(workers=a.workers, work_dir=work) as pool:
        t0 = time.time()
        tasks = build_targets(pool, [{"id": p["id"], "code": p["code"], "category": p["category"], "style": p["style"],
                                      "license": p["license"]} for p in programs],
                              os.path.join(work, "targets"), res=a.res, samples=a.samples, points=4096,
                              max_floating=0)
        timing["targets"] = time.time() - t0
        got = {t["id"] for t in tasks}
        rejected = [{"id": p["id"], "reason": "lỗi hoặc vỡ mảnh"} for p in programs if p["id"] not in got]
        keep = []
        for t in tasks:
            p = by_id[t["id"]]
            if (t["meta"].get("tris") or 0) > 20000:
                rejected.append({"id": t["id"], "reason": "quá 20K tris"})
            elif t["meta"].get("parts") != len(p["parts"]):
                rejected.append({"id": t["id"], "reason": "số bộ phận lệch"})
            else:
                keep.append(t)
        tasks = keep
        print(f"target: {len(tasks)}/{len(programs)} ({timing['targets']:.0f}s)", flush=True)
        sessions = []
        for t in tasks:
            # ngân sách lượt cố định (như lúc chạy thật), không để "Turn k/N" lộ số bộ phận
            n = max(a.turns, len(by_id[t["id"]]["parts"]) + 3)
            cfg = SessionConfig(max_turns=n, stages=(("shape", n),), plateau=99, accept="always", mode="one_part")
            sessions.append(Session(t, cfg))
        policy = ReplayPolicy({t["id"]: by_id[t["id"]]["code"] for t in tasks}, seed=a.seed)
        rc = RewardConfig(use_sem=not a.no_sem)
        rw = Rewarder(pool, rc, os.path.join(work, "agent"), res=a.res, samples=a.samples)
        auto = fit_rw = None
        if a.auto:
            fit_rw = Rewarder(pool, fit_config(rc), os.path.join(work, "agent"), res=128, samples=1, shading="grey")
            auto = AutoConfig(fit_evals=16, fit_parts=2, fit_parts_first=2, polish=False)
        t0 = time.time()
        run_sessions(sessions, policy, rw, os.path.join(work, "run"), auto_cfg=auto, fit_rewarder=fit_rw)
        timing["sessions"] = time.time() - t0

    t0 = time.time()
    store = ImageStore(a.out)
    meta = {p["id"]: p for p in programs}
    export_stats = {}
    rows = export(sessions, policy, meta, a.out, store,
                  min_done_score=0.65, drop_floating_done=True, min_fix_drop=0.01, stats=export_stats)
    timing["export"] = time.time() - t0
    with open(os.path.join(a.out, "dataset.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rej = {x["id"]: x["reason"] for x in rejected}
    with open(os.path.join(a.out, "programs.jsonl"), "w", encoding="utf-8") as f:
        for p in programs:
            f.write(json.dumps(dict(p, rejected=rej.get(p["id"])), ensure_ascii=False) + "\n")
    from agent.run import system_text
    with open(os.path.join(a.out, "system.txt"), "w", encoding="utf-8") as f:
        f.write(system_text())
    by_cat_first = []
    for c in a.cats.split(","):
        ct = [t for t in tasks if t["meta"]["category"] == c]
        if ct:
            by_cat_first.append(ct[0])
        gallery(ct, os.path.join(a.out, f"gallery_{c}.png"))
        for t in ct[: a.sheets]:
            sp = os.path.join(work, "run", "sheets", f"{t['id']}.png")
            if os.path.exists(sp):
                shutil.copy(sp, os.path.join(a.out, f"sheet_{t['id']}.png"))
    save_bg_preview(by_cat_first, os.path.join(a.out, "bg_preview.png"))
    with open(os.path.join(a.out, "dataset_sample.jsonl"), "w", encoding="utf-8") as f:
        seen = set()
        for r in rows:
            if (r["category"], r["kind"]) not in seen:
                seen.add((r["category"], r["kind"]))
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    md = summarize(a, programs, rejected, tasks, sessions, rows, timing, store, a.out, export_stats=export_stats)
    with open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md[:3000], flush=True)
    print("PILOT_DONE", len(rows), "mẫu", flush=True)


if __name__ == "__main__":
    main()
