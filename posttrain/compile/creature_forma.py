"""creature_lib → Forma: cùng API với lib/creature_lib.py (khung xương khớp + ống thon + phụ kiện) nhưng sinh Forma.

build(): mỗi khớp → ellipsoid (sphere | scale), mỗi đoạn cha→con → nón cụt elip, blob → ellipsoid; sừng/gai/vuốt/răng
→ chuỗi nón cụt; màng cánh → lăng trụ mỏng theo từng tam giác. Hợp (add) thay cho voxel remesh.
Bỏ qua (Forma không có): detail() (displace bằng texture), hoa văn shader của paint() (chỉ giữ màu nền base),
decimate của finalize(). finalize(ground=True) → | align_z0(0) cho cả mô hình.
"""
from __future__ import annotations

import math
import random

import numpy as np

from compile.emit import CompileError, Context, F, T, compact_union, is_zero, matrix_euler

__all__ = ["Creature", "quadruped", "biped", "serpent", "tapered_tube", "material"]

FWD, UP, LEFT = np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
SEGS = 12
CTX: Context | None = None


def _ctx() -> Context:
    if CTX is None:
        raise CompileError("creature_forma: chưa có Context")
    return CTX


def V(p):
    return np.asarray(p, dtype=float).reshape(3)


def _norm(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _orthogonal(t):
    # như mathutils.Vector.orthogonal(): vuông góc, ổn định
    ax = np.argmin(np.abs(t))
    e = np.zeros(3)
    e[ax] = 1.0
    return _norm(np.cross(t, e))


def _rot_axis(axis, ang):
    """Ma trận quay Rodrigues quanh axis (đơn vị) góc ang (rad)."""
    a = _norm(V(axis))
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def _basis_rot(x, y, z):
    """rot (độ) đưa trục local x, y, z về các hướng cho trước (y được lật nếu cần để det = +1)."""
    M = np.stack([x, y, z], 1)
    if np.linalg.det(M) < 0:
        M[:, 1] = -M[:, 1]
    return tuple(0.0 if abs(a) < 1e-7 else a for a in matrix_euler(M))


def _place(e, kw, rot, at):
    if kw and " | " not in e:
        if not is_zero(rot, 1e-6):
            e = e[:-1] + f", rot={T(rot)})"
        return e[:-1] + f", at={T(at)})"
    if not is_zero(rot, 1e-6):
        e += f" | rot{T(rot)}"
    return e + f" | move{T(at)}"


def ellipsoid_expr(c, rx, ry, rz, segs=None):
    segs = segs or SEGS
    if max(rx, ry, rz) - min(rx, ry, rz) < 1e-6:
        return f"sphere({F(rx)}, segs={segs}, at={T(c)})"
    return f"sphere(1, segs={segs}) | scale{T((rx, ry, rz))} | move{T(c)}"


def frustum_expr(p0, r0, p1, r1, segs=None, ref_up=True, trim=0.0):
    """Nón cụt elip từ p0 (bán trục r0 = (ra, rb)) tới p1; trục b hướng lên như segment() của creature_lib."""
    segs = segs or SEGS
    p0, p1 = V(p0), V(p1)
    d = p1 - p0
    L = float(np.linalg.norm(d))
    if L < 1e-6:
        return None
    t = d / L
    if trim > 0:   # đầu nón chìm vào khối cầu ở khớp (tránh mặt cắt trùng xích đạo → boolean suy biến)
        u0, u1 = min(0.45, trim * max(r0) / L), min(0.45, trim * max(r1) / L)
        q0, q1 = p0 + d * u0, p1 - d * u1
        r0, r1 = (tuple(a + (b - a) * u0 for a, b in zip(r0, r1)), tuple(b + (a - b) * u1 for a, b in zip(r0, r1)))
        p0, p1 = q0, q1
        d = p1 - p0
        L = float(np.linalg.norm(d))
        if L < 0.5 * min(min(r0), min(r1)):   # đoạn ngắn hơn bán kính: hai khối cầu đã phủ → bỏ
            return None
    if ref_up:
        a = np.cross(t, UP)
        a = _norm(a) if np.linalg.norm(a) > 0.2 else LEFT.copy()
    else:
        a = _orthogonal(t)
    b = _norm(np.cross(a, t))
    if b[2] < 0:
        b = -b
    ra0, rb0 = r0
    ra1, rb1 = r1
    ra0, ra1 = max(ra0, 1e-3), max(ra1, 1e-3)
    k = ((rb0 / ra0) + (rb1 / ra1)) / 2
    base = f"cyl({F(ra0)}, {F(L)}, segs={segs})" if abs(ra0 - ra1) < 1e-6 else f"cone({F(ra0)}, {F(ra1)}, {F(L)}, segs={segs})"
    kw = abs(k - 1) < 1e-3
    if not kw:
        base += f" | scale(1, {F(k)}, 1)"
    return _place(base, kw, _basis_rot(a, b, t), (p0 + p1) / 2)


def tube_exprs(points, radii, segs=8):
    """Ống thon theo polyline: chuỗi nón cụt tròn (bán kính 0 = mũi nhọn, kẹp 1e-3)."""
    pts = [V(p) for p in points]
    out = []
    for i in range(len(pts) - 1):
        r0, r1 = max(radii[i], 1e-3), max(radii[i + 1], 1e-3)
        e = frustum_expr(pts[i], (r0, r0), pts[i + 1], (r1, r1), segs, ref_up=False)
        if e:
            out.append(e)
    return out


def _curve_points(start, direction, length, curl_deg, curl_axis, n=10):
    d = _norm(V(direction))
    ca = V(curl_axis)
    ax = _norm(ca) if np.linalg.norm(ca) > 1e-6 else _orthogonal(d)
    pts, p = [V(start)], V(start)
    step = length / (n - 1)
    for i in range(1, n):
        R = _rot_axis(ax, math.radians(curl_deg) * i / (n - 1))
        p = p + (R @ d) * step
        pts.append(p.copy())
    return pts


def _union(exprs):
    return compact_union(exprs) or None


def tapered_tube(points, radii, sides=12, name="tube", cap=True):
    return _Handle(tube_exprs(points, radii, min(int(sides), 12)), name)


def material(name, base=(0.5, 0.5, 0.5), belly=None, pattern=None, pattern_color=(0.1, 0.1, 0.1),
             pattern_scale=6.0, roughness=0.6, metallic=0.0, z_range=(0.0, 1.0), seed=0):
    return {"name": name, "base": tuple(float(x) for x in base[:3])}


class _Handle:
    """Thay cho bpy object: danh sách biểu thức + nhãn bộ phận."""

    def __init__(self, exprs, part):
        self.exprs = list(exprs)
        self._part = part

    def __setitem__(self, k, v):
        if k == "t2a_part":
            self._part = v

    def __getitem__(self, k):
        return self._part


class Creature:
    def __init__(self, name="creature", seed=0):
        self.name = name
        self.joints = {}
        self.order = []
        self.chains = {}
        self.blobs = []
        self.extras = []        # (bộ phận, [biểu thức])
        self.attachments = []   # (bộ phận, biểu thức, màu)
        self.body = None
        self.color = (0.5, 0.5, 0.5)
        self.rng = random.Random(seed)
        self.seed = seed
        self.ground = False

    # ---------------- khung xương
    def joint(self, name, pos, radius, parent=None):
        r = radius if isinstance(radius, (tuple, list)) else (radius, radius)
        self.joints[name] = (V(pos), (float(r[0]), float(r[1])), parent)
        self.order.append(name)
        return name

    def chain(self, name, points, radii, parent=None):
        names, prev = [], parent
        for i, (p, r) in enumerate(zip(points, radii)):
            prev = self.joint(f"{name}.{i}", p, r, prev)
            names.append(prev)
        self.chains[name] = names
        return names

    def limb(self, name, root, offsets, radii, mirror=True):
        base = self.joints[root][0]
        out = []
        for s, suffix in ((1, ".L"), (-1, ".R")) if mirror else ((1, ""),):
            pts = [base + LEFT * (o[0] * s) + FWD * o[1] + UP * o[2] for o in offsets]
            self.chain(name + suffix, pts, radii, parent=root)
            out.append(name + suffix)
        return out

    def pos(self, joint):
        return self.joints[joint][0].copy()

    def radius(self, joint):
        return max(self.joints[joint][1])

    def at(self, joint, forward=0.0, up=0.0, side=0.0):
        return self.pos(joint) + FWD * forward + UP * up + LEFT * side

    def end(self, chain):
        return self.chains[chain][-1]

    def blob(self, center, size):
        self.blobs.append((V(center), tuple(size) if isinstance(size, (tuple, list)) else (size,) * 3))

    # ---------------- phụ kiện
    def horn(self, joint, forward=0.0, up=0.0, side=0.0, length=0.4, radius=None, direction=(0, 0.3, 1),
             curl=30.0, mirror=False, segments=10):
        r0 = radius or self.radius(joint) * 0.35
        segments = min(int(segments), 6)          # Forma: ít đoạn hơn cho gọn
        for s in ((1, -1) if mirror else (1,)):
            start = self.at(joint, forward, up, side * s)
            d = np.array([direction[0] * s, direction[1], direction[2]], float)
            pts = _curve_points(start, d, length, curl, LEFT * s if abs(_norm(d)[0]) < 0.9 else FWD, segments)
            radii = [r0 * (1 - i / (segments - 1)) ** 1.2 for i in range(segments)]
            self.extras.append(("horn", tube_exprs(pts, radii, 8)))

    def spikes(self, chain, count=8, length=0.15, radius=None, direction=(0, 0.4, 1), start=0.1, stop=0.95,
               taper=0.5):
        names = self.chains[chain]
        pts = [self.joints[n][0] for n in names]
        rads = [max(self.joints[n][1]) for n in names]
        for i in range(count):
            t = start + (stop - start) * i / max(count - 1, 1)
            f = t * (len(pts) - 1)
            k = min(int(f), len(pts) - 2)
            u = f - k
            p = pts[k] * (1 - u) + pts[k + 1] * u
            r = rads[k] * (1 - u) + rads[k + 1] * u
            h = length * (1 - taper * abs(2 * t - 1))
            base = p + UP * (r * 0.85)
            tip = base + _norm(V(direction)) * h
            rb = radius or h * 0.35
            e = frustum_expr(base - UP * r * 0.3, (rb, rb), tip, (1e-3, 1e-3), 8, ref_up=False)
            self.extras.append(("spikes", [e]))

    def claws(self, chain, count=3, length=0.08, spread=0.05, mirror_chains=True):
        names = [c for c in self.chains if c == chain or (mirror_chains and c in (chain + ".L", chain + ".R"))]
        for cn in names:
            tipj = self.chains[cn][-1]
            p, r = self.pos(tipj), self.radius(tipj)
            s = 1 if cn.endswith(".L") or not cn.endswith(".R") else -1
            for i in range(count):
                off = (i - (count - 1) / 2) * spread
                base = p + LEFT * (off * s) + FWD * r * 0.7 - UP * r * 0.6
                pts = _curve_points(base, FWD + UP * 0.2, length, -50, LEFT, 4)
                self.extras.append(("claws", tube_exprs(pts, [r * 0.3 * (1 - j / 3) for j in range(4)], 6)))

    def teeth(self, joint, forward=0.0, up=0.0, width=0.15, count=8, length=0.05, down=True):
        for i in range(count):
            a = math.pi * (i + 0.5) / count
            base = self.at(joint, forward + math.sin(a) * width * 0.6, up, math.cos(a) * width)
            tip = base + (-UP if down else UP) * length
            top = base + UP * length * 0.3 * (1 if down else -1)
            e = frustum_expr(top, (length * 0.3, length * 0.3), tip, (1e-3, 1e-3), 6, ref_up=False)
            self.extras.append(("teeth", [e]))

    def wing(self, joint, side=1, span=1.5, chord=0.8, fingers=4, thickness=0.04, sweep=20.0, mirror=True):
        for s in ((1, -1) if mirror else (side,)):
            root = self.pos(joint)
            tips = []
            for f in range(fingers):
                ang = math.radians(10 + 55 * f / max(fingers - 1, 1))
                d = _norm(LEFT * s * math.cos(ang) + UP * 0.35 + (-FWD) * math.sin(ang))
                d = _rot_axis(UP, math.radians(sweep) * s) @ d
                L = span * (1 - 0.15 * f)
                pts = _curve_points(root, d, L, 15, FWD, 4)
                self.extras.append(("wings", tube_exprs(
                    pts, [thickness * 2 * (1 - j / 4) + thickness * 0.3 for j in range(4)], 6)))
                tips.append(pts[-1])
            back = root - FWD * chord + LEFT * s * span * 0.2
            vs = [root] + tips + [back]
            tris = []
            for i in range(1, len(vs) - 1):
                tris.append(_prism(root, vs[i], vs[i + 1], thickness))
            self.extras.append(("wings", [t for t in tris if t]))

    # ---------------- dựng thân
    def build(self, voxel=0.015, smooth=0.5, fuse=True, sides=20):
        """Mỗi chuỗi xương → một bộ phận (chi .L/.R → chỉ bên trái + mirror(x)); khớp lẻ (head, snout) → 'head'."""
        groups = {}             # bộ phận → [biểu thức], mirror
        owner = {}
        for cn, names in self.chains.items():
            if cn.endswith(".R"):
                continue
            g = cn[:-2] + "s" if cn.endswith(".L") else cn
            for n in names:
                owner[n] = (g, cn.endswith(".L"))
        for n in self.order:
            if n in owner or any(n in v for k, v in self.chains.items() if k.endswith(".R")):
                continue
            owner[n] = ("head", False)
        for n in self.order:
            if n not in owner:
                continue
            g, mir = owner[n]
            p, (rx, rz), par = self.joints[n]
            ex = groups.setdefault(g, ([], mir))[0]
            ex.append(ellipsoid_expr(p, rx, rx, rz))
            if par is not None:
                ex.append(frustum_expr(self.joints[par][0], self.joints[par][1], p, (rx, rz), trim=0.5))
        for c, size in self.blobs:
            groups.setdefault("blobs", ([], False))[0].append(ellipsoid_expr(c, *size))
        self.groups = {g: ([e for e in ex if e], mir) for g, (ex, mir) in groups.items()}
        self.body = _Handle([], "body")
        return self.body

    def detail(self, obj, kind="bumps", strength=0.01, scale=0.1, region="all", seed=None):
        return obj          # displace bằng texture: Forma không có → bỏ

    def eyes(self, joint, forward=0.0, up=0.0, side=0.1, radius=0.04, color=(0.9, 0.7, 0.1), pupil=(0.02, 0.02, 0.02)):
        for s in (1,):      # một bên + mirror(x) (khớp đối xứng qua x = 0)
            p = self.at(joint, forward, up, side * s)
            self.attachments.append(("eyes", f"sphere({F(radius)}, segs=12, at={T(p)})", tuple(color)))
            q = p + FWD * radius * 0.6
            self.attachments.append(("eyes", f"sphere(1, segs=8) | scale{T((radius * 0.55 * 0.35, radius * 0.55 * 0.6, radius * 0.55))}"
                                             f" | move{T(q)}", tuple(pupil)))

    def paint(self, obj, base=(0.4, 0.4, 0.4), belly=None, pattern=None, pattern_color=(0.1, 0.1, 0.1),
              pattern_scale=6.0, roughness=0.55, metallic=0.0):
        self.color = tuple(float(x) for x in base[:3])
        return material(self.name + "_skin", base)

    def finalize(self, max_tris=20000, ground=True):
        ctx = _ctx()
        if self.body is None or not hasattr(self, "groups"):
            self.build()
        for g, (exprs, mir) in self.groups.items():
            ctx.set_block(g)
            ctx.add(_union(exprs), self.color).mirror_x = mir
        for part in ("horn", "spikes", "claws", "teeth", "wings"):
            exprs = [e for p, es in self.extras if p == part for e in es]
            if exprs:
                ctx.set_block(part)
                ctx.add(_union(exprs), self.color)
        if self.attachments:
            ctx.set_block("eyes")
            for _, e, col in self.attachments:
                ctx.add(e, col).mirror_x = True
        if ground:
            ctx.final_ops.append("align_z0(0)")
        return self.body


def _prism(a, b, c, th):
    """Tam giác abc dày th (lăng trụ) — màng cánh."""
    a, b, c = V(a), V(b), V(c)
    g = (a + b + c) / 3            # nở 4% quanh trọng tâm: hai lăng trụ kề nhau chồng lấn thay vì chung mặt (boolean suy biến)
    a, b, c = g + (a - g) * 1.04, g + (b - g) * 1.04, g + (c - g) * 1.04
    u = b - a
    n = np.cross(u, c - a)
    if np.linalg.norm(n) < 1e-9 or np.linalg.norm(u) < 1e-9:
        return None
    x, z = _norm(u), _norm(n)
    y = np.cross(z, x)
    pts2 = [(0.0, 0.0), (float(np.dot(b - a, x)), 0.0), (float(np.dot(c - a, x)), float(np.dot(c - a, y)))]
    M = np.stack([x, y, z], 1)
    rot = tuple(0.0 if abs(t) < 1e-7 else t for t in matrix_euler(M))
    e = f"extrude2d([{', '.join(T(p) for p in pts2)}], z0={F(-th / 2)}, z1={F(th / 2)})"
    if not is_zero(rot, 1e-6):
        e += f" | rot{T(rot)}"
    return e + f" | move{T(a)}"


# ---------------------------------------------------------------------------------------------- template
def quadruped(body_length=2.0, girth=0.35, leg_length=0.7, leg_thickness=0.12, neck_length=0.5,
              tail_length=1.2, head_size=0.3, snout=0.25, name="quadruped", seed=0, spine_n=7):
    c = Creature(name, seed)
    h = leg_length + girth * 0.6
    L = body_length
    sp = [V((0, L / 2 - L * i / (spine_n - 1), h + 0.05 * math.sin(math.pi * i / (spine_n - 1)))) for i in range(spine_n)]
    rad = [(girth * (0.8 + 0.25 * math.sin(math.pi * i / (spine_n - 1))), girth * 0.95) for i in range(spine_n)]
    spine = c.chain("spine", sp, rad)
    hip, shoulder = spine[1], spine[-2]
    nk = [sp[-1] + V((0, -neck_length * (i + 1) / 3, neck_length * 0.8 * (i + 1) / 3)) for i in range(3)]
    neck = c.chain("neck", nk, [girth * (0.7 - 0.12 * i) for i in range(3)], parent=spine[-1])
    hp = nk[-1] + V((0, -head_size * 0.6, head_size * 0.2))
    c.joint("head", hp, (head_size * 0.75, head_size * 0.7), neck[-1])
    c.joint("snout", hp + V((0, -head_size * 0.5 - snout, -head_size * 0.15)), (head_size * 0.42, head_size * 0.38), "head")
    tl = [sp[0] + V((0, tail_length * (i + 1) / 6, -0.1 * (i + 1) / 6 * tail_length)) for i in range(6)]
    c.chain("tail", tl, [girth * 0.55 * (1 - i / 6) + 0.02 for i in range(6)], parent=spine[0])
    for nm, root in (("foreleg", shoulder), ("hindleg", hip)):
        w = girth * 0.75
        c.limb(nm, root, [(w, 0.0, -girth * 0.3), (w, -0.05 if nm == "foreleg" else 0.08, -leg_length * 0.5 - girth * 0.3),
                          (w, 0.0, -h + leg_thickness * 0.8), (w, 0.1, -h + leg_thickness * 0.5)],
               [leg_thickness * 1.6, leg_thickness, leg_thickness * 0.8, leg_thickness * 0.7])
    return c


def biped(height=1.8, girth=0.25, leg_length=0.85, arm_length=0.7, head_size=0.22, name="biped", seed=0):
    c = Creature(name, seed)
    hip_z = leg_length + 0.05
    torso = max(0.3, height - hip_z - girth * 0.8 - head_size * 2.1)
    sp = [V((0, 0, hip_z + torso * i / 4)) for i in range(5)]
    spine = c.chain("spine", sp, [(girth * (1.0 + 0.2 * math.sin(math.pi * i / 4)), girth * 0.8) for i in range(5)])
    top = sp[-1][2] + girth * 0.8
    nk = c.chain("neck", [V((0, 0, top - girth * 0.2)), V((0, -0.01, top + head_size * 0.2))],
                 [girth * 0.5, girth * 0.4], parent=spine[-1])
    c.joint("head", V((0, -0.03, top + head_size * 1.05)), (head_size * 0.85, head_size), nk[-1])
    c.limb("arm", spine[-1], [(girth * 1.25, 0, -0.02), (girth * 1.55, 0.03, -arm_length * 0.5),
                              (girth * 1.7, -0.06, -arm_length)], [girth * 0.42, girth * 0.32, girth * 0.27])
    c.limb("leg", spine[0], [(girth * 0.5, 0, -0.05), (girth * 0.55, 0, -leg_length * 0.5),
                             (girth * 0.55, 0, -hip_z + 0.06), (girth * 0.55, 0.12, -hip_z + 0.04)],
           [girth * 0.5, girth * 0.38, girth * 0.3, girth * 0.25])
    return c


def serpent(length=4.0, girth=0.2, coils=1.5, amplitude=0.5, head_size=0.22, name="serpent", seed=0, n=18):
    c = Creature(name, seed)
    pts = [V((amplitude * math.sin(2 * math.pi * coils * i / (n - 1)), length / 2 - length * i / (n - 1), girth))
           for i in range(n)]
    rad = [girth * (0.25 + 0.75 * math.sin(math.pi * min(1.0, 0.15 + 0.85 * i / (n - 1)))) for i in range(n)]
    body = c.chain("body", pts, rad)
    c.joint("head", pts[-1] + V((0, -head_size * 0.9, girth * 0.4)), (head_size * 0.8, head_size * 0.6), body[-1])
    c.joint("snout", pts[-1] + V((0, -head_size * 1.6, girth * 0.3)), (head_size * 0.45, head_size * 0.35), "head")
    return c
