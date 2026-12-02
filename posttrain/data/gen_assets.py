"""Bộ sinh chương trình t2a_lib kiểu Roblox, chia bộ phận sẵn — nguồn cho dữ liệu "mỗi lượt một bộ phận".

Mỗi loại vật có biến thể CẤU TRÚC (kiểu xe, kiểu mái, kiểu tán, kiểu nắp, kiểu lưỡi, bộ phận tuỳ chọn) chứ không chỉ
đổi số, để model phải nhìn ảnh mới biết vật có những bộ phận nào (H-02). Bộ phận viết theo thứ tự to → nhỏ.
Thuần Python (không cần Blender); kiểm tra chạy thật bằng data/replay.py.

  python data/gen_assets.py --n-per-cat 50 --seed 0 --out programs.jsonl [--cats car,house,...]

Mỗi dòng: {"id", "category", "style", "seed", "code", "parts", "license": "CC0-1.0", "source": "gen_assets_v2"}
"""
from __future__ import annotations

import argparse
import json
import math
import random

BODY = ["bright red", "red", "bright blue", "blue", "yellow", "bright orange", "lime", "white", "black", "teal",
        "purple", "hot pink", "sky blue", "dark green", "#3a3f4b", "#f0e6d2"]
WOOD = ["wood", "light wood", "brown", "dark brown", "#8b5a2b", "#b07040"]
METAL = ["gold", "silver", "bronze", "dark grey", "copper"]
GREENS = ["green", "dark green", "bright green", "grass", "olive", "#2f7d4a", "#4caf50"]
WALLS = ["sand", "white", "tan", "light wood", "stone", "#f3d9b1", "#e8e0d0", "light grey", "#c9a27c"]
ROOFS = ["dark red", "brown", "slate", "dark green", "blue", "red", "#5b3a29", "#8e3b2e", "navy"]
DOORS = ["brown", "dark brown", "red", "#6b4226", "dark green", "blue"]
GLASS = ["light blue", "sky blue", "cyan", "ice"]
FABRICS = ["red", "bright blue", "navy", "dark red", "purple", "teal", "tan", "white", "#4a5568"]


def F(x: float) -> str:
    s = f"{x:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def T(*xs) -> str:
    return "(" + ", ".join(F(x) for x in xs) + ")"


def C(c: str) -> str:
    return f'"{c}"'


def u(r, a, b):
    return r.uniform(a, b)


class Prog:
    def __init__(self):
        self.parts = []

    def add(self, name, *lines):
        self.parts.append((name, list(lines)))

    def code(self) -> str:
        out = ["from t2a_lib import *"]
        for n, lines in self.parts:
            out.append(f"# @part {n}")
            out += lines
        return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------------------------- ô tô
def gen_car(r):
    style = r.choice(["sedan", "van", "pickup", "sport"])
    L, W = u(r, 3.0, 4.6), u(r, 1.6, 2.2)
    H = u(r, 0.45, 0.6) if style == "sport" else u(r, 0.5, 0.85)
    d = u(r, 0.65, 1.0)
    clear = min(u(r, 0.2, 0.45), d * 0.5)
    zc = clear + H / 2
    col = r.choice(BODY)
    p = Prog()
    p.add("body", f"box({T(W, L, H)}, at={T(0, 0, zc)}, color={C(col)}, bevel={F(u(r, 0.05, 0.15))})")
    cab_col = r.choice(["white", col, "black", "light grey"])
    if style == "sedan":
        Lc, Hc, yc = L * u(r, 0.4, 0.55), u(r, 0.5, 0.8), L * u(r, 0.02, 0.12)
    elif style == "van":
        Lc, Hc, yc = L * u(r, 0.65, 0.8), u(r, 0.8, 1.1), L * u(r, 0.05, 0.1)
    elif style == "pickup":
        Lc, Hc, yc = L * u(r, 0.28, 0.38), u(r, 0.6, 0.85), -L * u(r, 0.05, 0.15)
    else:
        Lc, Hc, yc = L * u(r, 0.3, 0.4), u(r, 0.35, 0.5), L * u(r, 0.0, 0.08)
    p.add("cabin", f"box({T(W * u(r, 0.82, 0.95), Lc, Hc)}, on=\"body\", at={T(0, yc, -0.02)}, color={C(cab_col)}, "
                   f"bevel={F(u(r, 0.05, 0.15))})")
    lw = u(r, 0.35, 0.6) if style != "sport" else u(r, 0.6, 0.9)
    p.add("windshield", f"wedge({T(W * 0.8, lw, Hc * 0.92)}, on=\"body\", at={T(0, yc - Lc / 2 - lw / 2 + 0.04, -0.02)}, "
                        f"color={C(r.choice(GLASS))}, mat=\"glass\")")
    tw = u(r, 0.25, 0.4)
    n = 3 if style == "van" and L > 4.1 and r.random() < 0.5 else 2
    span = L / 2 - d * 0.75
    ys = [-span + 2 * span * i / (n - 1) for i in range(n)]
    wc = r.choice(["black", "dark grey", "#222222"])
    p.add("wheels", f"for y in {T(*ys)}:",
          f"    cylinder({T(tw, d, d)}, at=({F(W / 2 - tw * 0.2)}, y, {F(d / 2)}), axis=\"x\", color={C(wc)}, "
          f"mirror=True)")
    if style == "pickup":
        Lb = L / 2 - (yc + Lc / 2) - 0.1
        yb = yc + Lc / 2 + Lb / 2 + 0.05
        p.add("bed", f"bed = box({T(W, Lb, 0.35)}, on=\"body\", at={T(0, yb, -0.02)}, color={C(col)})",
              f"cut(bed, box({T(W - 0.2, Lb - 0.2, 0.5)}, on=\"body\", at={T(0, yb, 0.06)}))")
    if style == "sport" or r.random() < 0.15:
        sw = W * u(r, 0.8, 1.0)
        p.add("spoiler", f"box({T(sw, 0.35, 0.08)}, on=\"body\", at={T(0, L / 2 - 0.25, 0.24)}, color={C(r.choice([col, 'black']))})",
              f"box({T(0.08, 0.1, 0.3)}, on=\"body\", at={T(sw * 0.35, L / 2 - 0.25, -0.02)}, color=\"black\", mirror=True)")
    p.add("lights", f"box({T(u(r, 0.28, 0.45), 0.14, u(r, 0.14, 0.24))}, at={T(W / 2 - u(r, 0.25, 0.4), -L / 2 - 0.03, zc + H * u(r, 0, 0.2))}, "
                    f"color=\"bright yellow\", mat=\"neon\", mirror=True)")
    if r.random() < 0.5:
        p.add("bumper", f"box({T(W * 1.02, 0.2, 0.18)}, at={T(0, -L / 2 - 0.05, clear + 0.1)}, "
                        f"color={C(r.choice(['dark grey', 'silver', 'black']))})")
    return style, p


# ---------------------------------------------------------------------------------------------- nhà
def gen_house(r):
    style = r.choice(["gable_x", "gable_y", "pyramid", "flat"])
    W, D, H = u(r, 2.4, 4.0), u(r, 2.0, 3.4), u(r, 1.6, 2.6)
    if style == "pyramid":
        D = W
    o, rh = u(r, 0.12, 0.35), u(r, 0.8, 1.6)
    p = Prog()
    p.add("walls", f"box({T(W, D, H)}, at=(0, 0), color={C(r.choice(WALLS))})")
    rc = C(r.choice(ROOFS))
    if style == "gable_x":
        p.add("roof", f"extrude([{T(-D / 2 - o, 0)}, {T(D / 2 + o, 0)}, {T(0, rh)}], {F(W + 2 * o)}, "
                      f"on=\"walls\", at=(0, 0, -0.03), axis=\"x\", color={rc}, bevel=0.03)")
    elif style == "gable_y":
        p.add("roof", f"extrude([{T(-W / 2 - o, 0)}, {T(W / 2 + o, 0)}, {T(0, rh)}], {F(D + 2 * o)}, "
                      f"on=\"walls\", at=(0, 0, -0.03), axis=\"y\", color={rc}, bevel=0.03)")
    elif style == "pyramid":
        s = (W + 2 * o) * math.sqrt(2)
        p.add("roof", f"cone({T(s, s, rh)}, on=\"walls\", at=(0, 0, -0.03), rot=(0, 0, 45), sides=4, color={rc})")
    else:
        t = u(r, 0.18, 0.32)
        p.add("roof", f"box({T(W + 2 * o, D + 2 * o, t)}, on=\"walls\", at=(0, 0, -0.03), color={rc})")
    dw, dh = u(r, 0.55, 0.85), min(u(r, 0.95, 1.35), H * 0.72)
    dx = 0 if r.random() < 0.7 else u(r, -W * 0.25, W * 0.25)
    p.add("door", f"box({T(dw, 0.14, dh)}, at={T(dx, -D / 2 - 0.03, dh / 2)}, color={C(r.choice(DOORS))})")
    ww, wh, zw = u(r, 0.4, 0.65), u(r, 0.4, 0.65), H * u(r, 0.5, 0.65)
    glass = C(r.choice(GLASS))
    win = []
    wx = max(W / 4, abs(dx) + dw / 2 + ww / 2 + 0.15)
    if dx == 0 and wx < W / 2 - ww / 2 - 0.1:
        win.append(f"box({T(ww, 0.14, wh)}, at={T(wx, -D / 2 - 0.02, zw)}, color={glass}, mat=\"glass\", mirror=True)")
    if r.random() < 0.6:
        win.append(f"box({T(0.14, ww, wh)}, at={T(W / 2 + 0.02, 0, zw)}, color={glass}, mat=\"glass\", mirror=True)")
    if win:
        p.add("windows", *win)
    if style in ("gable_x", "gable_y") and r.random() < 0.6:
        cw = u(r, 0.3, 0.5)
        cx, cy = u(r, 0.15, 0.28) * W * r.choice([-1, 1]), u(r, 0.15, 0.28) * D * r.choice([-1, 1])
        ch = u(r, 0.65, 0.95)
        p.add("chimney", "r_ = get(\"roof\")",
              f"box({T(cw, cw, ch)}, at=({F(cx)}, {F(cy)}, r_.bottom + r_.size.z * 0.55), color={C(r.choice(['stone', 'red', 'dark grey', 'brown']))})")
    if r.random() < 0.4:
        p.add("steps", f"box({T(dw + 0.35, 0.45, 0.16)}, at={T(dx, -D / 2 - 0.18)}, color=\"stone\")")
    return style, p


# ---------------------------------------------------------------------------------------------- cây
def gen_tree(r):
    style = r.choice(["pine", "round", "blocky", "apple"])
    tw, th = u(r, 0.32, 0.6), u(r, 0.8, 1.6)
    p = Prog()
    p.add("trunk", f"cylinder({T(tw, tw, th)}, at=(0, 0), color={C(r.choice(WOOD))}, sides=8)")
    g1, g2 = r.choice(GREENS), r.choice(GREENS)
    if style == "pine":
        n, w, z, h = r.randint(2, 4), u(r, 1.8, 2.8), th * 0.7, u(r, 1.0, 1.6)
        tiers = []
        for _ in range(n):
            tiers.append((w, z))
            z += h * u(r, 0.45, 0.6)
            w *= u(r, 0.65, 0.8)
        lst = "[" + ", ".join(T(a, b) for a, b in tiers) + "]"
        col = f'"{g1}" if i % 2 == 0 else "{g2}"' if r.random() < 0.5 else C(g1)
        p.add("leaves", f"for i, (w, z) in enumerate({lst}):",
              f"    cone((w, w, {F(h)}), at=(0, 0, z + {F(h / 2)}), color={col}, sides={r.choice([6, 8, 10, 12])})")
        if r.random() < 0.35:
            p.add("star", "lv = get(\"leaves\")",
                  "extrude(star(5, 0.28, 0.12), 0.1, at=(0, 0, lv.top + 0.08), axis=\"y\", color=\"gold\", mat=\"neon\")")
        _tree_ground(r, p, tw)
        return style, p
    c = u(r, 1.6, 2.6)
    cz = th + c * 0.35
    if style == "blocky":
        lines = [f"box({T(c, c, c * 0.8)}, on=\"trunk\", at={T(0, 0, -c * 0.12)}, color={C(g1)}, bevel=0.05)"]
        if r.random() < 0.6:
            lines.append(f"box({T(c * 0.6, c * 0.6, c * 0.5)}, on=\"trunk\", at={T(0, 0, c * 0.6)}, color={C(g2)}, bevel=0.05)")
    else:
        lines = [f"sphere({T(c, c, c * u(r, 0.8, 1.1))}, on=\"trunk\", at={T(0, 0, -c * 0.15)}, color={C(g1)}, segments=12)"]
        for _ in range(r.randint(0, 2)):
            s, a = c * u(r, 0.5, 0.7), u(r, 0, 2 * math.pi)
            lines.append(f"sphere({F(s)}, at={T(math.cos(a) * c * 0.35, math.sin(a) * c * 0.35, cz + c * u(r, -0.1, 0.15))}, "
                         f"color={C(r.choice([g1, g2]))}, segments=12)")
    p.add("canopy", *lines)
    if style == "apple":
        fd, k = u(r, 0.18, 0.26), r.randint(5, 9)
        p.add("fruit", "cn = get(\"canopy\")",
              f"ring(sphere({F(fd)}, at=(cn.size.x * 0.45, 0, cn.center.z), color={C(r.choice(['red', 'bright red', 'orange', 'yellow']))}, "
              f"segments=8), {k}, center=(0, 0, cn.center.z))")
    _tree_ground(r, p, tw)
    return style, p


def _tree_ground(r, p, tw):
    """Bộ phận dưới gốc: luôn có khi cây mới 2 bộ phận, còn lại 40% — để mọi mẫu có ≥ 3 lượt thêm."""
    if len(p.parts) >= 3 and r.random() >= 0.4:
        return
    kind = r.choice(["roots", "grass", "rocks"])
    if kind == "roots":
        rw, k = tw * u(r, 0.4, 0.55), r.randint(3, 5)
        p.add("roots", f"ring(wedge({T(rw, tw * 0.9, tw * 0.6)}, at={T(0, tw * 0.48, tw * 0.3)}, rot=(0, 0, 180), "
                       f"color={C(r.choice(WOOD))}), {k})")
    elif kind == "grass":
        gd = u(r, 1.4, 2.6)
        p.add("grass", f"cylinder({T(gd, gd, 0.14)}, at=(0, 0), color={C(r.choice(GREENS))}, sides={r.choice([6, 8, 12])})")
    else:
        lines = []
        for _ in range(r.randint(2, 3)):
            s_, a = u(r, 0.28, 0.45), u(r, 0, 2 * math.pi)
            d = tw / 2 + s_ * u(r, 0.25, 0.4)  # chạm gốc cây (mảnh rời bị phạt)
            lines.append(f"box({T(s_, s_ * 0.9, s_ * 0.7)}, at={T(math.cos(a) * d, math.sin(a) * d)}, "
                         f"rot=(0, 0, {r.randint(0, 89)}), color={C(r.choice(['stone', 'dark grey', 'light grey']))}, bevel=0.04)")
        p.add("rocks", *lines)


# ---------------------------------------------------------------------------------------------- rương
def gen_chest(r):
    style = r.choice(["round", "flat"])
    W, D, H = u(r, 1.6, 2.8), u(r, 1.0, 1.6), u(r, 0.7, 1.1)
    p = Prog()
    p.add("base", f"box({T(W, D, H)}, at=(0, 0), color={C(r.choice(WOOD + ['red', 'dark red']))}, bevel=0.04)")
    lc = C(r.choice(WOOD))
    if style == "round":
        k = u(r, 0.6, 1.0)
        hc = D * k / 2 + 0.12
        p.add("lid", "b = get(\"base\")",
              f"lid = cylinder({T(W, D, D * k)}, at=(0, 0, b.top - 0.02), axis=\"x\", color={lc}, sides=16)",
              f"cut(lid, box({T(W + 0.2, D + 0.2, hc)}, at=(0, 0, b.top - 0.02 - {F(hc / 2)})))")
    else:
        p.add("lid", f"box({T(W * 1.04, D * 1.04, u(r, 0.22, 0.36))}, on=\"base\", at=(0, 0, -0.02), color={lc}, bevel=0.04)")
    mc = C(r.choice(METAL))
    nb = r.choice([0, 2, 2, 3])
    if nb:
        xs = [-W * 0.3, W * 0.3] if nb == 2 else [-W * 0.35, 0, W * 0.35]
        p.add("bands", f"for x in {T(*xs)}:",
              f"    box({T(u(r, 0.12, 0.2), D + 0.08, H + 0.04)}, at=(x, 0), color={mc}, mat=\"metal\")")
    lw, lh = u(r, 0.26, 0.4), u(r, 0.3, 0.45)
    p.add("lock", f"box({T(lw, 0.14, lh)}, at={T(0, -D / 2 - 0.03, H - lh * 0.3)}, color={mc}, mat=\"metal\", bevel=0.02)")
    if r.random() < 0.5:
        cs = u(r, 0.14, 0.22)
        p.add("corners", f"for y in {T(-D / 2 + cs / 2 - 0.02, D / 2 - cs / 2 + 0.02)}:",
              f"    box({T(cs, cs, H * 1.02)}, at=({F(W / 2 - cs / 2 + 0.02)}, y), color={mc}, mat=\"metal\", mirror=True)")
    if r.random() < 0.4:
        p.add("handles", f"torus({F(u(r, 0.14, 0.22))}, 0.08, at={T(W / 2 + 0.02, 0, H * 0.6)}, axis=\"x\", color={mc}, "
                         f"mat=\"metal\", mirror=True)")
    return style, p


# ---------------------------------------------------------------------------------------------- kiếm (blade → guard → grip → pommel → gem)
def gen_sword(r):
    style = r.choice(["straight", "broad", "leaf", "curved"])
    bl, bw = u(r, 1.8, 2.8), u(r, 0.22, 0.34)
    if style == "straight":
        pts = [(-bw / 2, 0), (bw / 2, 0), (bw / 2, bl * 0.85), (0, bl), (-bw / 2, bl * 0.85)]
    elif style == "broad":
        w = bw * 1.45
        pts = [(-w / 2, 0), (w / 2, 0), (w / 2 * 0.9, bl * 0.9), (0, bl), (-w / 2 * 0.9, bl * 0.9)]
    elif style == "leaf":
        w = bw * 1.4
        pts = [(-w * 0.38, 0), (w * 0.38, 0), (w / 2, bl * 0.4), (w * 0.32, bl * 0.8), (0, bl), (-w * 0.32, bl * 0.8),
               (-w / 2, bl * 0.4)]
    else:
        c = bw * u(r, 0.55, 1.0)
        pts = [(-bw / 2, 0), (bw / 2, 0), (bw / 2 + c * 0.5, bl * 0.5), (bw / 2 + c, bl * 0.85), (c * 0.9, bl),
               (-bw / 2 + c * 0.6, bl * 0.7), (-bw / 2 + c * 0.2, bl * 0.4)]
    gl, gd = u(r, 0.5, 0.8), u(r, 0.14, 0.18)
    ps = u(r, 0.22, 0.3)
    base_z = ps + gl * 0.85
    p = Prog()
    blade = "[" + ", ".join(T(x, y) for x, y in pts) + "]"
    p.add("blade", f"extrude({blade}, 0.09, at={T(0, 0, base_z + bl / 2)}, axis=\"y\", "
                   f"color={C(r.choice(['silver', 'light grey', 'ice', 'gold']))}, mat=\"metal\")")
    gold = C(r.choice(METAL))
    gw, gh = u(r, 0.65, 1.05), u(r, 0.14, 0.2)
    gk = r.choice(["bar", "cross", "crescent"])
    if gk == "bar":
        p.add("guard", "b = get(\"blade\")",
              f"box({T(gw, 0.2, gh)}, at=(0, 0, b.bottom + 0.03), color={gold}, mat=\"metal\", bevel=0.03)")
    elif gk == "cross":
        p.add("guard", "b = get(\"blade\")",
              f"g = box({T(gw, 0.18, gh)}, at=(0, 0, b.bottom + 0.03), color={gold}, mat=\"metal\")",
              f"sphere({F(gh * 1.45)}, at=(g.max.x - {F(gh * 0.3)}, 0, g.center.z), color={gold}, mat=\"metal\", segments=10, mirror=True)")
    else:
        a = gw / 2
        arc = [(a * math.cos(t), gh * 2.0 * math.sin(t) - gh * 0.2) for t in [math.pi * i / 8 for i in range(9)]]
        inner = [(x * 0.7, y * 0.5 + gh * 0.1) for x, y in reversed(arc)]
        lst = "[" + ", ".join(T(x, y) for x, y in arc + inner) + "]"
        p.add("guard", "b = get(\"blade\")",
              f"extrude({lst}, 0.18, at=(0, 0, b.bottom + 0.03), axis=\"y\", color={gold}, mat=\"metal\")")
    p.add("grip", "g = get(\"guard\")",
          f"cylinder({T(gd, gd, gl)}, at=(0, 0, g.bottom - {F(gl / 2 - 0.06)}), "
          f"color={C(r.choice(['dark brown', 'brown', 'black', 'dark red', 'navy']))}, sides=10)")
    pk = r.choice(["sphere", "box", "gem"])
    if pk == "sphere":
        p.add("pommel", "gr = get(\"grip\")",
              f"sphere({F(ps)}, at=(0, 0, gr.bottom - {F(ps / 2 - 0.06)}), color={gold}, mat=\"metal\", segments=12)")
    elif pk == "box":
        p.add("pommel", "gr = get(\"grip\")",
              f"box({T(ps, ps, ps)}, at=(0, 0, gr.bottom - {F(ps / 2 - 0.06)}), color={gold}, mat=\"metal\", bevel=0.03)")
    else:
        p.add("pommel", "gr = get(\"grip\")",
              f"extrude(ngon(6, {F(ps / 2)}), 0.16, at=(0, 0, gr.bottom - {F(ps / 2 - 0.06)}), axis=\"y\", color={gold}, mat=\"metal\")")
    if r.random() < 0.45:
        p.add("gem", "g = get(\"guard\")",
              f"sphere(0.16, at=(0, g.min.y + 0.02, g.center.z), color={C(r.choice(['red', 'bright blue', 'lime', 'violet']))}, "
              f"mat=\"neon\", segments=10)")
    return style, p


# ---------------------------------------------------------------------------------------------- ghế
def gen_chair(r):
    style = r.choice(["dining", "armchair", "stool", "throne"])
    W = u(r, 0.9, 1.35) if style in ("armchair", "throne") else u(r, 0.75, 1.05)
    D = u(r, 0.75, 1.05)
    sh = u(r, 0.65, 0.95)
    st = u(r, 0.12, 0.2)
    wc = C(r.choice(WOOD + ["dark grey", "black", "gold"]))
    fc = C(r.choice(FABRICS))
    p = Prog()
    if style == "stool":
        p.add("seat", f"cylinder({T(W, W, st)}, at={T(0, 0, sh)}, color={wc}, sides=12)")
    else:
        p.add("seat", f"box({T(W, D, st)}, at={T(0, 0, sh)}, color={wc}, bevel=0.03)")
    lw = u(r, 0.1, 0.16)
    lh = sh + 0.02
    if style == "stool" and r.random() < 0.5:
        p.add("legs", f"cylinder({T(lw * 1.4, lw * 1.4, lh)}, at=(0, 0), color={wc}, sides=10)",
              f"cylinder({T(W * 0.75, W * 0.75, 0.1)}, at=(0, 0), color={wc}, sides=12)")
    else:
        lx, ly = W * 0.4, D * 0.4
        p.add("legs", f"for y in {T(-ly, ly)}:",
              f"    box({T(lw, lw, lh)}, at=({F(lx)}, y, {F(lh / 2)}), color={wc}, bevel=0.02, mirror=True)")
    if style != "stool":
        bh = u(r, 1.1, 1.55) if style == "throne" else u(r, 0.75, 1.15)
        bt = u(r, 0.12, 0.18)
        p.add("backrest", f"box({T(W, bt, bh)}, on=\"seat\", at={T(0, D / 2 - bt / 2, -0.03)}, color={wc}, bevel=0.03)")
        if style in ("armchair", "throne"):
            ah = u(r, 0.28, 0.42)
            aw = u(r, 0.12, 0.18)
            p.add("armrests", f"box({T(aw, D * 0.88, ah)}, on=\"seat\", at={T(W / 2 - aw / 2, 0, -0.02)}, color={wc}, bevel=0.02, mirror=True)")
        if r.random() < 0.7:
            p.add("cushion", f"box({T(W * 0.84, D * 0.82, 0.12)}, on=\"seat\", at=(0, -0.03, -0.02), color={fc}, bevel=0.04)")
    else:
        p.add("cushion", f"cylinder({T(W * 0.85, W * 0.85, 0.1)}, on=\"seat\", at=(0, 0, -0.02), color={fc}, sides=12)")
    return style, p


# ---------------------------------------------------------------------------------------------- bàn
def gen_table(r):
    style = r.choice(["rect", "round", "desk", "picnic"])
    W = u(r, 1.8, 2.8) if style != "round" else u(r, 1.4, 2.2)
    D = W if style == "round" else u(r, 1.0, 1.6)
    H = u(r, 0.9, 1.25)
    tt = u(r, 0.12, 0.2)
    wc = C(r.choice(WOOD + ["white", "dark grey", "stone"]))
    p = Prog()
    if style == "round":
        p.add("top", f"cylinder({T(W, W, tt)}, at={T(0, 0, H)}, color={wc}, sides=16)")
    else:
        p.add("top", f"box({T(W, D, tt)}, at={T(0, 0, H)}, color={wc}, bevel=0.03)")
    lw = u(r, 0.12, 0.2)
    lh = H - tt / 2 + 0.04
    if style == "round":
        p.add("pedestal", f"cylinder({T(lw * 1.8, lw * 1.8, lh)}, at=(0, 0), color={wc}, sides=12)",
              f"cylinder({T(W * 0.55, W * 0.55, 0.14)}, at=(0, 0), color={wc}, sides=12)")
    elif style == "desk":
        pw = W * u(r, 0.24, 0.32)
        p.add("pedestal", f"box({T(pw, D * 0.9, lh)}, at={T(W / 2 - pw / 2 - 0.06, 0, lh / 2)}, color={wc}, bevel=0.02, mirror=True)")
    else:
        lx, ly = W * 0.42, D * 0.4
        p.add("legs", f"for y in {T(-ly, ly)}:",
              f"    box({T(lw, lw, lh)}, at=({F(lx)}, y, {F(lh / 2)}), color={wc}, bevel=0.02, mirror=True)")
    if style == "desk":
        dc = C(r.choice(METAL))
        p.add("drawers", f"for z in {T(lh * 0.35, lh * 0.7)}:",
              f"    box({T(W * 0.2, 0.08, 0.18)}, at=({F(W / 2 - W * 0.16 - 0.06)}, {F(-D * 0.45 - 0.02)}, z), color={dc}, mat=\"metal\", mirror=True)")
    elif style == "picnic":
        bw, bh = D * 0.28, H * 0.52
        p.add("benches", f"box({T(W * 0.95, bw, 0.12)}, at={T(0, D * 0.68, bh)}, color={wc}, bevel=0.02)",
              f"box({T(W * 0.95, bw, 0.12)}, at={T(0, -D * 0.68, bh)}, color={wc}, bevel=0.02)",
              f"box({T(0.14, D * 1.4, 0.12)}, at={T(W * 0.32, 0, bh - 0.06)}, color={wc}, mirror=True)",
              f"box({T(0.14, 0.14, bh)}, at={T(W * 0.32, D * 0.68, bh / 2)}, color={wc}, mirror=True)",
              f"box({T(0.14, 0.14, bh)}, at={T(W * 0.32, -D * 0.68, bh / 2)}, color={wc}, mirror=True)")
    else:
        p.add("apron", "t = get(\"top\")",
              f"box({T(W * 0.8, D * 0.78, 0.16)}, at=(0, 0, t.bottom - 0.06), color={wc})")
    return style, p


# ---------------------------------------------------------------------------------------------- đèn
def gen_lamp(r):
    style = r.choice(["street", "desk", "lantern", "torch"])
    mc = C(r.choice(METAL + ["black"]))
    bc = C(r.choice(["bright yellow", "bright orange", "cyan", "white"]))
    p = Prog()
    if style == "street":
        bw, bh = u(r, 0.45, 0.7), u(r, 0.2, 0.35)
        ph = u(r, 2.2, 3.2)
        p.add("base", f"cylinder({T(bw, bw, bh)}, at=(0, 0), color={mc}, mat=\"metal\", top=0.7, sides=10)")
        p.add("pole", f"cylinder({T(0.16, 0.16, ph)}, on=\"base\", at=(0, 0, -0.04), color={mc}, mat=\"metal\", sides=10)")
        p.add("head", f"box({T(0.45, 0.45, 0.42)}, on=\"pole\", at=(0, 0, -0.03), color={mc}, mat=\"metal\", bevel=0.04)")
        p.add("bulb", "hd = get(\"head\")",
              f"box({T(0.32, 0.5, 0.28)}, at=(0, 0, hd.center.z), color={bc}, mat=\"neon\")",
              f"box({T(0.5, 0.32, 0.28)}, at=(0, 0, hd.center.z), color={bc}, mat=\"neon\")")
        p.add("cap", f"cone({T(0.58, 0.58, 0.24)}, on=\"head\", at=(0, 0, -0.02), color={mc}, mat=\"metal\", sides=8)")
    elif style == "desk":
        bw, bh = u(r, 0.55, 0.8), u(r, 0.12, 0.18)
        ph = u(r, 0.85, 1.3)
        p.add("base", f"cylinder({T(bw, bw, bh)}, at=(0, 0), color={mc}, mat=\"metal\", sides=14)")
        p.add("pole", f"cylinder({T(0.12, 0.12, ph)}, on=\"base\", at=(0, 0, -0.03), color={mc}, mat=\"metal\", sides=10)")
        p.add("shade", f"cylinder({T(0.75, 0.75, 0.48)}, on=\"pole\", at=(0, 0, -0.05), top=0.55, color={C(r.choice(BODY))}, sides=14)")
        p.add("bulb", "sh = get(\"shade\")",
              f"sphere(0.28, at=(0, 0, sh.bottom + 0.04), color={bc}, mat=\"neon\", segments=10)")
    elif style == "lantern":
        bw = u(r, 0.6, 0.9)
        p.add("base", f"box({T(bw, bw, 0.18)}, at=(0, 0), color={mc}, mat=\"metal\", bevel=0.03)")
        p.add("core", f"box({T(bw * 0.72, bw * 0.72, u(r, 0.75, 1.1))}, on=\"base\", at=(0, 0, -0.02), color={bc}, mat=\"neon\")")
        p.add("frame", "cr = get(\"core\")",
              f"box((0.1, 0.1, cr.size.z + 0.04), at=({F(bw * 0.38)}, {F(bw * 0.38)}, cr.center.z), color={mc}, mat=\"metal\", mirror=True)",
              f"box((0.1, 0.1, cr.size.z + 0.04), at=({F(bw * 0.38)}, {F(-bw * 0.38)}, cr.center.z), color={mc}, mat=\"metal\", mirror=True)")
        p.add("cap", f"cone({T(bw * 1.15, bw * 1.15, 0.35)}, on=\"core\", at=(0, 0, -0.02), rot=(0, 0, 45), color={mc}, mat=\"metal\", sides=4)")
        p.add("ring", f"torus(0.16, 0.06, on=\"cap\", at=(0, 0, -0.03), axis=\"y\", color={mc}, mat=\"metal\")")
    else:
        ph = u(r, 1.3, 2.0)
        p.add("handle", f"cylinder({T(0.18, 0.18, ph)}, at=(0, 0), top=1.35, color={C(r.choice(WOOD))}, sides=8)")
        p.add("collar", f"cylinder({T(0.36, 0.36, 0.18)}, on=\"handle\", at=(0, 0, -0.04), color={mc}, mat=\"metal\", sides=8)")
        p.add("flame", f"cone({T(0.32, 0.32, 0.5)}, on=\"collar\", at=(0, 0, -0.04), color={bc}, mat=\"neon\", sides=8)")
    return style, p


# ---------------------------------------------------------------------------------------------- tháp
def gen_tower(r):
    style = r.choice(["castle", "lighthouse", "watchtower", "wizard"])
    W = u(r, 1.5, 2.2)
    H = u(r, 2.8, 4.2)
    sc = C(r.choice(["stone", "light grey", "tan", "sand", "white"]))
    rc = C(r.choice(ROOFS))
    p = Prog()
    if style == "lighthouse":
        p.add("base", f"cylinder({T(W * 1.25, W * 1.25, 0.45)}, at=(0, 0), color=\"dark grey\", sides=12)")
        p.add("shaft", f"cylinder({T(W, W, H)}, on=\"base\", at=(0, 0, -0.04), top=0.72, color=\"white\", sides=12)")
        p.add("gallery", f"cylinder({T(W * 0.9, W * 0.9, 0.22)}, on=\"shaft\", at=(0, 0, -0.02), color=\"red\", sides=12)")
        p.add("lantern", f"cylinder({T(W * 0.58, W * 0.58, 0.45)}, on=\"gallery\", at=(0, 0, -0.02), color=\"bright yellow\", mat=\"neon\", sides=10)")
        p.add("roof", f"cone({T(W * 0.78, W * 0.78, 0.45)}, on=\"lantern\", at=(0, 0, -0.02), color={rc}, sides=10)")
    elif style == "castle":
        p.add("base", f"box({T(W * 1.18, W * 1.18, 0.4)}, at=(0, 0), color=\"dark grey\", bevel=0.04)")
        p.add("shaft", f"box({T(W, W, H)}, on=\"base\", at=(0, 0, -0.04), color={sc}, bevel=0.03)")
        bw = W * 0.26
        off = W * 0.38
        p.add("battlements",
              f"for y in {T(-off, off)}:",
              f"    box({T(bw, bw, 0.32)}, on=\"shaft\", at=({F(off)}, y, -0.03), color={sc}, mirror=True)")
        p.add("door", f"box({T(0.55, 0.16, 0.9)}, at={T(0, -W / 2 - 0.03, 0.8)}, color={C(r.choice(DOORS))})")
    elif style == "watchtower":
        p.add("base", f"box({T(W * 1.15, W * 1.15, 0.35)}, at=(0, 0), color=\"stone\", bevel=0.03)")
        p.add("shaft", f"cylinder({T(W, W, H)}, on=\"base\", at=(0, 0, -0.04), top=0.88, color={C(r.choice(WOOD))}, sides=8)")
        p.add("deck", f"box({T(W * 1.25, W * 1.25, 0.24)}, on=\"shaft\", at=(0, 0, -0.03), color={C(r.choice(WOOD))}, bevel=0.02)")
        p.add("roof", f"cone({T(W * 1.45, W * 1.45, 0.85)}, on=\"deck\", at=(0, 0, -0.02), rot=(0, 0, 45), color={rc}, sides=4)")
    else:
        p.add("base", f"cylinder({T(W * 1.2, W * 1.2, 0.4)}, at=(0, 0), color=\"dark grey\", sides=10)")
        p.add("shaft", f"cylinder({T(W, W, H)}, on=\"base\", at=(0, 0, -0.04), top=0.82, color={sc}, sides=10)")
        p.add("roof", f"cone({T(W * 1.25, W * 1.25, u(r, 1.1, 1.6))}, on=\"shaft\", at=(0, 0, -0.03), color={rc}, sides=10)")
        p.add("windows", "sh = get(\"shaft\")",
              f"box({T(0.32, 0.16, 0.55)}, at=(0, {F(-W * 0.44)}, sh.center.z + 0.4), color=\"cyan\", mat=\"neon\")")
    return style, p


# ---------------------------------------------------------------------------------------------- thùng / rương hàng
def gen_barrel(r):
    style = r.choice(["wood", "crate", "keg", "drum"])
    W = u(r, 1.1, 1.7)
    H = u(r, 1.3, 2.0)
    wc = C(r.choice(WOOD))
    mc = C(r.choice(METAL + ["black"]))
    p = Prog()
    if style in ("wood", "keg"):
        rad = W / 2
        prof = [(rad * 0.82, 0.0), (rad * 0.98, H * 0.25), (rad, H * 0.5), (rad * 0.98, H * 0.75), (rad * 0.82, H)]
        lst = "[" + ", ".join(T(x, y) for x, y in prof) + "]"
        p.add("body", f"lathe({lst}, at=(0, 0), color={wc}, sides=14)")
        p.add("bands", f"for z in {T(H * 0.22, H * 0.78)}:",
              f"    cylinder({T(W * 1.01, W * 1.01, 0.12)}, at=(0, 0, z), color={mc}, mat=\"metal\", sides=14)")
        p.add("lid", f"cylinder({T(W * 0.82, W * 0.82, 0.1)}, on=\"body\", at=(0, 0, -0.04), color={wc}, sides=14)")
        if style == "keg":
            p.add("tap", f"cylinder({T(0.14, 0.26, 0.14)}, at={T(0, -W * 0.48, H * 0.28)}, axis=\"y\", color={mc}, mat=\"metal\", sides=8)")
    elif style == "crate":
        p.add("body", f"box({T(W, W, H)}, at=(0, 0), color={wc}, bevel=0.03)")
        fw = u(r, 0.14, 0.2)
        p.add("frame", f"for z in {T(fw / 2, H - fw / 2)}:",
              f"    box({T(W + 0.06, W + 0.06, fw)}, at=(0, 0, z), color={C(r.choice(WOOD))})",
              f"for y in {T(-W / 2 + fw / 2 - 0.02, W / 2 - fw / 2 + 0.02)}:",
              f"    box({T(fw, fw, H)}, at=({F(W / 2 - fw / 2 + 0.02)}, y, {F(H / 2)}), color={C(r.choice(WOOD))}, mirror=True)")
        p.add("lid", f"box({T(W * 0.96, W * 0.96, 0.1)}, on=\"body\", at=(0, 0, -0.02), color={wc}, bevel=0.02)")
    else:
        dc = C(r.choice(["red", "bright blue", "yellow", "dark green", "orange"]))
        p.add("body", f"cylinder({T(W, W, H)}, at=(0, 0), color={dc}, mat=\"metal\", sides=16)")
        p.add("ribs", f"for z in {T(H * 0.3, H * 0.7)}:",
              f"    torus({F(W * 0.49)}, 0.1, at=(0, 0, z), color={dc}, mat=\"metal\", sides=16)")
        p.add("cap", f"cylinder({T(0.22, 0.22, 0.12)}, on=\"body\", at=({F(W * 0.25)}, 0, -0.02), color={mc}, mat=\"metal\", sides=10)")
    return style, p


GENERATORS = {
    "car": gen_car,
    "house": gen_house,
    "tree": gen_tree,
    "chest": gen_chest,
    "sword": gen_sword,
    "chair": gen_chair,
    "table": gen_table,
    "lamp": gen_lamp,
    "tower": gen_tower,
    "barrel": gen_barrel,
}


def generate(cat: str, seed: int) -> dict:
    r = random.Random(f"{cat}:{seed}")
    style, p = GENERATORS[cat](r)
    return {"id": f"{cat}_{seed:05d}", "category": cat, "style": style, "seed": seed, "code": p.code(),
            "parts": [n for n, _ in p.parts], "license": "CC0-1.0", "source": "gen_assets_v2"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-cat", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cats", default=",".join(GENERATORS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    n = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for cat in a.cats.split(","):
            for i in range(a.n_per_cat):
                f.write(json.dumps(generate(cat, a.seed + i), ensure_ascii=False) + "\n")
                n += 1
    print(f"{n} chương trình → {a.out}")


if __name__ == "__main__":
    main()
