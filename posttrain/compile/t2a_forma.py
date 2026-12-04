"""t2a_lib → Forma: cùng API với lib/t2a_lib.py nhưng mỗi lời gọi sinh một biểu thức Forma (không cần Blender).

Chạy chương trình t2a_lib gốc (Python thật: vòng lặp, biến, hàm vẫn chạy) với module `t2a_lib` này; các lệnh tạo hình
được ghi lại thành Shape (emit.py), hộp bao (cho on=, get().top, .center ...) đo bằng chính lõi Forma.
Ngữ nghĩa bám t2a_lib: size = kích thước hộp bao, at = tâm hộp bao (at=(x, y) → đặt trên mặt đất), rot quanh tâm,
mirror=True → thêm bản đối xứng qua x = 0, màu là màu hiển thị (sRGB 0..1).

Chưa dịch được (CompileError): mesh(), hull(), taper với hai hệ số khác nhau, biến dạng bộ phận nhiều màu, sweep với scale thay đổi theo điểm.
"""
from __future__ import annotations

import difflib
import functools
import math

import numpy as np

from compile.emit import PL, CompileError, Context, F, T, align_z, euler_matrix, is_zero, matrix_euler

COLORS = {
    "white": "#f2f2f2", "light grey": "#c8c8c8", "grey": "#9b9b9b", "dark grey": "#555555", "black": "#1f1f1f",
    "red": "#c4281c", "bright red": "#e8352b", "dark red": "#7b2422", "pink": "#ff94c2", "hot pink": "#e8458b",
    "orange": "#e07a2e", "bright orange": "#ff9a1f", "yellow": "#f5cd30", "bright yellow": "#ffe23d",
    "gold": "#d4a72c", "lime": "#a4d13a", "green": "#4b974b", "bright green": "#3fcf4f", "dark green": "#2a5a32",
    "olive": "#7a7f3a", "teal": "#13a39c", "cyan": "#4fd5e0", "light blue": "#9cd0f0", "sky blue": "#6aa8e0",
    "blue": "#1f63b8", "bright blue": "#2f7cf6", "navy": "#1f2a5c", "purple": "#6b327c", "violet": "#a274e0",
    "magenta": "#c440b5", "brown": "#7c5133", "dark brown": "#4a3022", "wood": "#a8763e", "light wood": "#d1a46a",
    "tan": "#d7c08f", "sand": "#e3cf9a", "skin": "#f2c9a0", "stone": "#8a8a80", "slate": "#5d6670",
    "silver": "#bcc0c6", "bronze": "#a0682d", "copper": "#b8653a", "ice": "#d4f0ff", "grass": "#5a9e3a",
}
MATS = ("plastic", "smooth", "metal", "neon", "glass")
_ALIASES = {"position": ["at"], "pos": ["at"], "location": ["at"], "loc": ["at"], "center": ["at"],
            "rotation": ["rot"], "rotate": ["rot"], "angle": ["rot"], "dims": ["size"], "dimensions": ["size"],
            "colour": ["color"], "col": ["color"], "material": ["mat"], "segments": ["sides"], "sides": ["segments"],
            "resolution": ["sides", "segments"], "height": ["depth"],
            "thick": ["thickness", "depth"], "radii": ["radius"], "r": ["radius"], "parent": ["on"],
            "direction": ["toward"], "dir": ["toward"], "towards": ["toward"], "cuts": ["segments"],
            "vertices": ["sides", "segments", "verts"], "path": ["points"]}

CTX: Context | None = None      # đặt bởi compile_t2a trước khi chạy chương trình


def _ctx() -> Context:
    if CTX is None:
        raise CompileError("t2a_forma: chưa có Context")
    return CTX


def _lenient(fn):
    code = fn.__code__
    params = list(code.co_varnames[:code.co_argcount])

    @functools.wraps(fn)
    def wrapper(*args, **kw):
        for k in list(kw):
            if k in params:
                continue
            cands = [c for c in _ALIASES.get(k, []) if c in params] or difflib.get_close_matches(k, params, 1, 0.75)
            alt = cands[0] if cands else None
            if alt is None or alt in kw or params.index(alt) < len(args):
                raise TypeError(f"{fn.__name__}() has no parameter {k!r}")
            kw[alt] = kw.pop(k)
        return fn(*args, **kw)
    return wrapper


def _unsupported(name):
    def f(*a, **k):
        raise CompileError(f"t2a_lib.{name}() chưa dịch được sang Forma")
    f.__name__ = name
    return f


# ---------------------------------------------------------------------------------------------- Vec / Part
class Vec(tuple):
    def __new__(cls, xs):
        return super().__new__(cls, (float(x) for x in xs))

    x = property(lambda s: s[0])
    y = property(lambda s: s[1])
    z = property(lambda s: s[2])

    def __add__(self, o):
        return Vec(a + b for a, b in zip(self, o))

    def __radd__(self, o):
        return self.__add__(o)

    def __sub__(self, o):
        return Vec(a - b for a, b in zip(self, o))

    def __rsub__(self, o):
        return Vec(b - a for a, b in zip(self, o))

    def __mul__(self, k):
        return Vec(a * k for a in self)

    __rmul__ = __mul__

    def __truediv__(self, k):
        return Vec(a / k for a in self)

    def __neg__(self):
        return Vec(-a for a in self)

    @property
    def length(self):
        return math.sqrt(sum(a * a for a in self))

    def copy(self):
        return Vec(self)


class Part:
    """Một hoặc nhiều Shape. .center .size .min .max .top .bottom như t2a_lib."""

    def __init__(self, shapes, name=""):
        self.shapes = [s for s in shapes if s is not None]
        self.name = name

    def _bb(self):
        live = [s for s in self.shapes if not s.dropped] or self.shapes
        if not live:
            raise ValueError(f"part {self.name!r} has no geometry")
        bbs = [s.bbox() for s in live]
        return np.min([b[0] for b in bbs], 0), np.max([b[1] for b in bbs], 0)

    min = property(lambda s: Vec(s._bb()[0]))
    max = property(lambda s: Vec(s._bb()[1]))
    center = property(lambda s: Vec((s._bb()[0] + s._bb()[1]) / 2))
    size = property(lambda s: Vec(s._bb()[1] - s._bb()[0]))
    top = property(lambda s: float(s._bb()[1][2]))
    bottom = property(lambda s: float(s._bb()[0][2]))

    def move(self, dx=0.0, dy=0.0, dz=0.0):
        if not is_zero((dx, dy, dz)):
            for s in self.shapes:
                s.pipe(f"move{T((dx, dy, dz))}")
        return self

    def rotate(self, rot, pivot=None):
        c = np.array(pivot if pivot is not None else self.center, float)
        r = _vec(rot, 3, "rot")
        if is_zero(r):
            return self
        for s in self.shapes:
            _around(s, c, f"rot{T(r)}")
        return self

    def scale(self, sc, pivot=None):
        c = np.array(pivot if pivot is not None else self.center, float)
        sv = (sc,) * 3 if isinstance(sc, (int, float)) else _vec(sc, 3, "scale")
        for s in self.shapes:
            _around(s, c, f"scale{T(sv)}")
        return self

    def copy(self, dx=0.0, dy=0.0, dz=0.0):
        ctx = _ctx()
        out = []
        for s in self.shapes:
            n = ctx.add(s.expr, s.color, s.mat)
            n.mirror_x = s.mirror_x
            out.append(n)
        return Part(out, self.name).move(dx, dy, dz)

    def __add__(self, other):
        return Part(self.shapes + _as_part(other).shapes, self.name)

    def __repr__(self):
        return f"Part({self.name!r}, {len(self.shapes)} shapes)"


def _around(s, c, op):
    if is_zero(c):
        s.pipe(op)
    else:
        s.pipe(f"move{T(-c)}").pipe(op).pipe(f"move{T(c)}")


_NAMES: dict = {}


def _as_part(p):
    if isinstance(p, Part):
        return p
    if isinstance(p, str):
        return get(p)
    if isinstance(p, (list, tuple)):
        out = Part([])
        for q in p:
            out = out + _as_part(q)
        return out
    raise TypeError(f"expected a part name or Part; got {type(p).__name__}")


def get(name):
    ctx = _ctx()
    if name in _NAMES:
        return Part([s for s in _NAMES[name] if not s.dropped], name)
    shs = [s for s in ctx.shapes if s.block == name and not s.dropped]
    if not shs:
        known = sorted(set(list(_NAMES) + [s.block for s in ctx.shapes]))
        raise NameError(f"get({name!r}): no such part. Existing parts: {known[:30]}")
    return Part(shs, name)


# ---------------------------------------------------------------------------------------------- tiện ích
def _vec(v, n, what):
    try:
        out = tuple(float(x) for x in v)
    except TypeError:
        raise ValueError(f"{what} must be {n} numbers; got {v!r}") from None
    if len(out) != n:
        raise ValueError(f"{what} must be {n} numbers; got {v!r}")
    return out


def _size(size):
    if isinstance(size, (int, float)):
        return (float(size),) * 3
    s = _vec(size, 3, "size")
    if min(s) <= 0:
        raise ValueError(f"size must be > 0 in every axis; got {size!r}")
    return s


def _rgb(color):
    if isinstance(color, str):
        s = color.strip().lower()
        s = COLORS.get(s, COLORS.get(s.replace("_", " "), s))
        if s.startswith("#") and len(s) == 7:
            try:
                return tuple(int(s[i:i + 2], 16) / 255.0 for i in (1, 3, 5))
            except ValueError:
                pass
        near = difflib.get_close_matches(s, list(COLORS), 1, 0.6) or [w for w in reversed(s.split()) if w in COLORS][:1]
        if near:
            return _rgb(near[0])
        raise ValueError(f"unknown color {color!r}")
    c = [float(x) for x in color]
    if len(c) not in (3, 4):
        raise ValueError(f"color needs 3 numbers; got {color!r}")
    if max(c[:3]) > 1.0:
        c = [x / 255.0 for x in c]
    return tuple(min(1.0, max(0.0, x)) for x in c[:3])


def _mat(mat):
    if mat not in MATS:
        raise ValueError(f"unknown mat {mat!r}; use one of {MATS}")
    return "metal" if mat == "metal" else ("smooth" if mat == "smooth" else "plastic")


_AXIS_ROT = {"z": (0.0, 0.0, 0.0), "x": (0.0, 90.0, 0.0), "y": (-90.0, 0.0, 0.0)}   # local Z → trục


def _axis(axis):
    a = str(axis).lower()
    if a not in _AXIS_ROT:
        raise ValueError(f"axis must be 'x', 'y' or 'z'; got {axis!r}")
    return a


def _local_size(size, axis):
    sx, sy, sz = size
    return {"z": (sx, sy, sz), "x": (sz, sy, sx), "y": (sx, sz, sy)}[axis]


def _place_expr(base: str, kw_ok: bool, pre_rot, rot, at, on, half=None):
    """base: biểu thức có tâm hộp bao ở gốc. pre_rot: xoay theo trục (độ), rot: xoay của người dùng.
    Trả về biểu thức đã xoay + dời theo luật _place của t2a_lib. half: nửa kích thước (khi biết trước, không xoay)."""
    R = euler_matrix(rot or (0, 0, 0)) @ euler_matrix(pre_rot or (0, 0, 0))
    r = matrix_euler(R)
    r = tuple(0.0 if abs(a) < 1e-7 else a for a in r)
    rotated = not is_zero(r, 1e-6)
    if rotated or half is None:
        e = base if not rotated else _with_rot(base, r, kw_ok)
        lo, hi = _ctx().bbox(e)
    else:
        e, lo, hi = base, -np.asarray(half), np.asarray(half)
    c = (lo + hi) / 2
    a = tuple(float(x) for x in at) if at is not None else (0.0, 0.0)
    if len(a) not in (2, 3):
        raise ValueError(f"at must be (x, y) or (x, y, z); got {at!r}")
    if on is not None:
        base_z = _as_part(on).top + (a[2] if len(a) == 3 else 0.0)
        t = (a[0] - c[0], a[1] - c[1], base_z - lo[2])
    elif len(a) == 2:
        t = (a[0] - c[0], a[1] - c[1], -lo[2])
    else:
        t = tuple(np.asarray(a) - c)
    return _with_move(e, t, kw_ok and not (rotated and " | " in e))


def _with_rot(e, r, kw_ok):
    if kw_ok and " | " not in e:
        return e[:-1] + f", rot={T(r)})"
    return f"{e} | rot{T(r)}"


def _with_move(e, t, kw_ok):
    t = tuple(0.0 if abs(x) < 5e-4 else x for x in t)
    if is_zero(t):
        return e
    if kw_ok and " | " not in e:
        return e[:-1] + f", at={T(t)})"
    return f"{e} | move{T(t)}"


def _emit(expr, color, mat, mirror, name):
    ctx = _ctx()
    s = ctx.add(expr, _rgb(color), _mat(mat))
    if mirror:
        lo, hi = s.bbox()
        if abs(lo[0] + hi[0]) > 1e-6:
            s.mirror_x = True
    if name:
        _NAMES.setdefault(name, []).append(s)
    return Part([s], name or "")


# ---------------------------------------------------------------------------------------------- hình cơ bản
@_lenient
def box(size, at=None, rot=(0, 0, 0), color="grey", mat="plastic", bevel=0.0, mirror=False, on=None, name=None,
        smooth=None):
    s = _size(size)
    e = f"box({F(s[0])}, {F(s[1])}, {F(s[2])})"
    w = min(float(bevel), 0.49 * min(s))
    if w > 1e-4:
        e += f" | bevel(sharp, {F(w)})"
    return _emit(_place_expr(e, True, None, rot, at, on, half=np.array(s) / 2), color, mat, mirror, name)


@_lenient
def wedge(size, at=None, rot=(0, 0, 0), color="grey", mat="plastic", mirror=False, on=None, name=None, smooth=None):
    sx, sy, sz = _size(size)
    prof = [(-sy / 2, -sz / 2), (sy / 2, -sz / 2), (sy / 2, sz / 2)]
    e = f"extrude2d({PL(prof)}, z0={F(-sx / 2)}, z1={F(sx / 2)})"
    return _emit(_place_expr(e, False, (90, 0, 90), rot, at, on), color, mat, mirror, name)


@_lenient
def cylinder(size, at=None, rot=(0, 0, 0), axis="z", color="grey", mat="plastic", top=1.0, sides=16, bevel=0.0,
             mirror=False, on=None, name=None, smooth=None):
    s = _size(size)
    a = _axis(axis)
    lx, ly, lz = _local_size(s, a)
    n = max(3, int(sides))
    top = max(0.0, float(top))
    if abs(top - 1.0) < 1e-9:
        e = f"cyl({F(lx / 2)}, {F(lz)}, segs={n})"
    else:
        e = f"cone({F(lx / 2)}, {F(lx / 2 * top)}, {F(lz)}, segs={n})"
    kw = True
    if abs(ly - lx) > 1e-9:
        e += f" | scale(1, {F(ly / lx, 4)}, 1)"
        kw = False
    w = min(float(bevel), 0.45 * min(lx, ly, lz))
    if w > 1e-4:
        e += f" | bevel(sharp, {F(w)})"
        kw = False
    half = np.array(s) / 2 if a == "z" else None
    return _emit(_place_expr(e, kw, _AXIS_ROT[a], rot, at, on, half=half), color, mat, mirror, name)


@_lenient
def cone(size, at=None, rot=(0, 0, 0), axis="z", color="grey", mat="plastic", sides=16, mirror=False, on=None,
         name=None, smooth=None):
    return cylinder(size, at, rot, axis, color, mat, 0.0, sides, 0.0, mirror, on, name, smooth)


@_lenient
def sphere(size, at=None, rot=(0, 0, 0), color="grey", mat="plastic", segments=16, mirror=False, on=None, name=None,
           smooth=None):
    s = _size(size)
    seg = max(4, int(segments))
    if max(s) - min(s) < 1e-9:
        e, kw = f"sphere({F(s[0] / 2)}, segs={seg})", True
    else:
        e, kw = f"sphere(0.5, segs={seg}) | scale{T(s)}", False
    return _emit(_place_expr(e, kw, None, rot, at, on, half=np.array(s) / 2), color, mat, mirror, name)


@_lenient
def torus(radius, thickness, at=None, rot=(0, 0, 0), axis="z", color="grey", mat="plastic", sides=20, ring_sides=8,
          mirror=False, on=None, name=None, smooth=None):
    R, r = float(radius), float(thickness) / 2
    a = _axis(axis)
    e = f"torus({F(R)}, {F(r)}, segs={max(3, int(sides))})"
    half = np.array([R + r, R + r, r]) if a == "z" else None
    return _emit(_place_expr(e, True, _AXIS_ROT[a], rot, at, on, half=half), color, mat, mirror, name)


@_lenient
def lathe(profile, at=None, rot=(0, 0, 0), axis="z", color="grey", mat="plastic", sides=16, mirror=False, on=None,
          name=None, smooth=None):
    pr = [_vec(p, 2, "profile point (radius, height)") for p in profile]
    if len(pr) < 2:
        raise ValueError("lathe needs at least 2 profile points (radius, height)")
    zs = [z for _, z in pr]
    zc = (min(zs) + max(zs)) / 2
    pts = [(max(0.0, r), z - zc) for r, z in pr]
    e = f"revolve({PL(pts)}, segs={max(3, int(sides))})"
    a = _axis(axis)
    return _emit(_place_expr(e, False, _AXIS_ROT[a], rot, at, on), color, mat, mirror, name)


def _seg_expr(p, q, r0, r1, n):
    """Đoạn nón/trụ từ p tới q (bán kính r0 → r1)."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = q - p
    L = float(np.linalg.norm(d))
    if L < 1e-9:
        return None
    base = (f"cyl({F(r0)}, {F(L)}, segs={n})" if abs(r0 - r1) < 1e-9
            else f"cone({F(r0)}, {F(r1)}, {F(L)}, segs={n})")
    rot = align_z(d)
    mid = (p + q) / 2
    e = base[:-1]
    if not is_zero(rot, 1e-6):
        e += f", rot={T(rot)}"
    return e + f", at={T(mid)})"


@_lenient
def capsule(a, b, radius, color="grey", mat="plastic", sides=12, mirror=False, name=None, smooth=None):
    a, b = _vec(a, 3, "a"), _vec(b, 3, "b")
    if math.dist(a, b) < 1e-6:
        raise ValueError("capsule: a and b must differ")
    r0, r1 = (float(radius),) * 2 if isinstance(radius, (int, float)) else _vec(radius, 2, "radius")
    n = max(3, int(sides))
    if abs(r0 - r1) < 1e-9:
        e = f"tube({PL([a, b])}, r={F(r0)}, segs={n})"
    else:
        e = _seg_expr(a, b, r0, r1, n)
    e += f" | add(sphere({F(r0)}, segs={n}, at={T(a)})) | add(sphere({F(r1)}, segs={n}, at={T(b)}))"
    return _emit(e, color, mat, mirror, name)


@_lenient
def tube(points, radius, color="grey", mat="plastic", sides=8, cap=True, mirror=False, name=None, smooth=None):
    pts = [_vec(p, 3, "point") for p in points]
    if len(pts) < 2:
        raise ValueError("tube needs at least 2 points")
    radii = [float(radius)] * len(pts) if isinstance(radius, (int, float)) else [float(r) for r in radius]
    if len(radii) != len(pts):
        raise ValueError(f"tube: {len(pts)} points but {len(radii)} radii")
    n = max(3, int(sides))
    if max(radii) - min(radii) < 1e-9:
        if radii[0] <= 1e-6:
            raise ValueError("tube radius must be > 0")
        return _emit(f"tube({PL(pts)}, r={F(radii[0])}, segs={n})", color, mat, mirror, name)
    segs = [e for e in (_seg_expr(pts[i], pts[i + 1], max(radii[i], 1e-3), max(radii[i + 1], 1e-3), n)
                        for i in range(len(pts) - 1)) if e]
    joints = [f"sphere({F(radii[i])}, segs={n}, at={T(pts[i])})" for i in range(1, len(pts) - 1) if radii[i] > 1e-3]
    if not segs:
        raise ValueError("tube: points must differ")
    e = segs[0] + "".join(f" | add({x})" for x in segs[1:] + joints)
    return _emit(e, color, mat, mirror, name)


@_lenient
def extrude(shape, depth, at=None, rot=(0, 0, 0), axis="y", color="grey", mat="plastic", bevel=0.0, mirror=False,
            on=None, name=None, smooth=None):
    pts = [_vec(p, 2, "shape point (u, v)") for p in shape]
    if len(pts) < 3:
        raise ValueError("extrude needs at least 3 shape points")
    area = sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]))
    if area < 0:
        pts = pts[::-1]
    us, vs = [p[0] for p in pts], [p[1] for p in pts]
    cu, cv = (min(us) + max(us)) / 2, (min(vs) + max(vs)) / 2
    pts = [(u - cu, v - cv) for u, v in pts]
    d = float(depth)
    e = f"extrude2d({PL(pts)}, z0={F(-d / 2)}, z1={F(d / 2)})"
    if float(bevel) > 1e-4:
        e += f" | bevel(sharp, {F(bevel)})"
    a = str(axis).lower()
    pre = {"z": (0, 0, 0), "y": (90, 0, 0), "x": (90, 0, 90)}.get(a)
    if pre is None:
        raise ValueError(f"axis must be 'x', 'y' or 'z'; got {axis!r}")
    return _emit(_place_expr(e, False, pre, rot, at, on), color, mat, mirror, name)


def _section(shape, n):
    if isinstance(shape, str):
        s = shape.lower()
        if s in ("round", "circle", "ellipse"):
            return [(0.5 * math.cos(2 * math.pi * k / n), 0.5 * math.sin(2 * math.pi * k / n)) for k in range(n)]
        if s in ("square", "box", "rect"):
            return [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]
        raise ValueError(f"loft shape must be 'round', 'square' or a list of (u, v) points; got {shape!r}")
    pts = [_vec(p, 2, "shape point (u, v)") for p in shape]
    if len(pts) < 3:
        raise ValueError("loft shape needs at least 3 points")
    us, vs = [p[0] for p in pts], [p[1] for p in pts]
    cu, cv = (min(us) + max(us)) / 2, (min(vs) + max(vs)) / 2
    su, sv = max(max(us) - min(us), 1e-9), max(max(vs) - min(vs), 1e-9)
    return [((u - cu) / su, (v - cv) / sv) for u, v in pts]


@_lenient
def loft(sections, at=None, rot=(0, 0, 0), axis="z", shape="round", color="grey", mat="plastic", sides=12,
         mirror=False, on=None, name=None, smooth=None):
    secs = []
    for s in sections:
        t = _vec(s, len(s) if len(s) in (3, 5) else 3, "loft section (h, w, d) or (h, w, d, dx, dy)")
        secs.append(t if len(t) == 5 else t + (0.0, 0.0))
    if len(secs) < 2:
        raise ValueError("loft needs at least 2 sections (h, w, d)")
    base = _section(shape, max(3, int(sides)))
    hs = [s[0] for s in secs]
    hc = (min(hs) + max(hs)) / 2
    rings = []
    for h, w, d, dx, dy in secs:
        w, d = max(w, 2e-3), max(d, 2e-3)
        rings.append(f"({F(h - hc)}, {PL([(dx + u * w, dy + v * d) for u, v in base])})")
    segs = max(8, min(128, len(base)))
    e = f"loft([{', '.join(rings)}], segs={segs})"
    lo, hi = _ctx().bbox(e)
    c = (lo + hi) / 2
    if not is_zero(c[:2], 5e-4):
        e += f" | move({F(-c[0])}, {F(-c[1])}, 0)"
    a = _axis(axis)
    return _emit(_place_expr(e, False, _AXIS_ROT[a], rot, at, on), color, mat, mirror, name)


@_lenient
def sweep(shape, points, scale=1.0, color="grey", mat="plastic", cap=True, mirror=False, name=None, smooth=None):
    prof = [_vec(p, 2, "shape point (u, v)") for p in shape]
    pts = [_vec(p, 3, "point") for p in points]
    if len(prof) < 3 or len(pts) < 2:
        raise ValueError("sweep needs >= 3 shape points and >= 2 path points")
    if not isinstance(scale, (int, float)):
        sc = [float(s) for s in scale]
        if max(sc) - min(sc) > 1e-9:
            raise CompileError("t2a_lib.sweep(scale=[...]) thay đổi theo điểm chưa dịch được")
        scale = sc[0]
    prof = [(u * float(scale), v * float(scale)) for u, v in prof]
    return _emit(f"sweep({PL(prof)}, {PL(pts)})", color, mat, mirror, name)


# ---------------------------------------------------------------------------------------------- 2D outlines
def circle(r, n=16):
    return [(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n)) for k in range(n)]


def ngon(n, r):
    return [(r * math.cos(math.pi / 2 + 2 * math.pi * k / n), r * math.sin(math.pi / 2 + 2 * math.pi * k / n))
            for k in range(n)]


def star(n, r_out, r_in):
    out = []
    for k in range(2 * n):
        r = r_out if k % 2 == 0 else r_in
        a = math.pi / 2 + math.pi * k / n
        out.append((r * math.cos(a), r * math.sin(a)))
    return out


def rect(w, h, r=0.0, seg=3):
    if r <= 0:
        return [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]
    r = min(r, w / 2, h / 2)
    out = []
    for cx, cy, a0 in ((w / 2 - r, -h / 2 + r, -90), (w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90),
                       (-w / 2 + r, -h / 2 + r, 180)):
        for i in range(seg + 1):
            a = math.radians(a0 + 90 * i / seg)
            out.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return out


# ---------------------------------------------------------------------------------------------- thao tác
@_lenient
def array(part, count, step):
    p = _as_part(part)
    st = _vec(step, 3, "step")
    n = int(count)
    if n > 1:
        for s in p.shapes:
            if s.mirror_x:   # array sau mirror: giữ đúng thứ tự (mirror rồi nhân bản)
                s.expr, s.mirror_x = s.expr + " | mirror(x)", False
            s.pipe(f"array({n}, {T(st)})")
    return p


@_lenient
def ring(part, count, axis="z", center=(0, 0, 0)):
    p = _as_part(part)
    a = str(axis).lower()
    if a not in ("x", "y", "z"):
        raise ValueError(f"axis must be 'x', 'y' or 'z'; got {axis!r}")
    n = int(count)
    if n > 1:
        op = f"radial({n})" if a == "z" else f"radial({n}, axis={a})"
        for s in p.shapes:
            if s.mirror_x:
                s.expr, s.mirror_x = s.expr + " | mirror(x)", False
            _around(s, np.asarray(_vec(center, 3, "center")), op)
    return p


@_lenient
def mirror(part, axis="x"):
    p = _as_part(part)
    a = str(axis).lower()
    k = {"x": 0, "y": 1, "z": 2}[a]
    ctx = _ctx()
    out = []
    for s in p.shapes:
        if a == "x" and s.block == ctx.block and not s.mirror_x and len(p.shapes) == 1:
            s.mirror_x = True       # bản sao cùng bộ phận → gộp thành | mirror(x)
            out.append(s)
            continue
        sv = [1, 1, 1]
        sv[k] = -1
        n = ctx.add(s.expr, s.color, s.mat)
        n.mirror_x = s.mirror_x
        n.pipe(f"scale{T(sv)}")
        out.append(n)
    return Part(out, p.name)


@_lenient
def cut(part, cutter):
    p, c = _as_part(part), _as_part(cutter)
    cs = [s for s in c.shapes if not s.dropped]
    for s in cs:
        s.dropped = True
    if not cs:
        return p
    cexpr = cs[0].full(False) + "".join(f" | add({s.full(False)})" for s in cs[1:])
    clo = np.min([s.bbox()[0] for s in cs], 0)
    chi = np.max([s.bbox()[1] for s in cs], 0)
    for s in p.shapes:
        if s.dropped or s in cs:
            continue
        lo, hi = s.bbox()
        if np.all(lo <= chi) and np.all(clo <= hi):
            if s.mirror_x:
                s.expr, s.mirror_x = s.expr + " | mirror(x)", False
            s.pipe(f"cut({cexpr})")
    return p


@_lenient
def paint(part, color, mat="plastic"):
    p = _as_part(part)
    for s in p.shapes:
        s.color, s.mat = _rgb(color), _mat(mat)
    return p


mesh = _unsupported("mesh")
hull = _unsupported("hull")


# ---------------------------------------------------------------------------------------------- biến dạng
# Forma: `deform("taper"|"twist"|"bend", ...)` (chưa có trong spec 0.4.2, đã đo): biến dạng quanh tâm hộp bao theo
# trục z cục bộ — taper: đầu thấp giữ, đầu cao ×(1+factor); twist: xoắn từ −angle/2 (đầu thấp) tới +angle/2 (đầu cao)
# quanh trục qua tâm; bend: cung angle độ cong về +x, giữ tâm (hai đầu cùng cong), trục trung hoà qua tâm.
# t2a_lib giữ ĐẦU THẤP cố định → căn trục về z, biến dạng, rồi xoay/dời bù cho khớp công thức của t2a_lib.
def _align(k: int, toward=None):
    """Ma trận quay M (hàng = cơ sở mới) đưa trục k → +z và hướng `toward` (vector) → +x."""
    z = np.eye(3)[k]
    x = np.asarray(toward, float) if toward is not None else np.eye(3)[(k + 1) % 3]
    y = np.cross(z, x)
    return np.array([x, y, z])


def _deform_part(part, k: int, core: list, toward=None):
    """Áp chuỗi op `core` (trong hệ đã căn: tâm ở gốc, trục k → z) lên cả bộ phận như một khối."""
    p = _as_part(part)
    live = [s for s in p.shapes if not s.dropped]
    if not live:
        return p
    if len({(s.color, s.mat) for s in live}) > 1:
        raise CompileError("biến dạng một bộ phận nhiều màu chưa dịch được")
    c = np.array(p.center, float)
    M = _align(k, toward)
    pre, post = [], []
    if not is_zero(c, 1e-9):
        pre.append(f"move{T(-c)}")
        post.insert(0, f"move{T(c)}")
    if not np.allclose(M, np.eye(3)):
        pre.append(f"rot{T(matrix_euler(M))}")
        post.insert(0, f"rot{T(matrix_euler(M.T))}")
    base = live[0]
    exprs = [s.full(False) for s in live]
    base.expr = exprs[0] + "".join(f" | add({e})" for e in exprs[1:])
    base.mirror_x = False
    for s in live[1:]:
        s.dropped = True
    for op in pre + core + post:
        base.pipe(op)          # move đầu tiên gộp vào at= của hình cơ bản
    return Part([base], p.name)


def _axis_k(axis):
    a = str(axis).lower().lstrip("+")
    if a not in ("x", "y", "z"):
        raise ValueError(f"axis must be 'x', 'y' or 'z'; got {axis!r}")
    return "xyz".index(a)


def _subdivs(segments):
    n = int(segments)
    return "" if n == 8 else f", subdivs={max(1, min(n, 32))}"


@_lenient
def taper(part, scale, axis="z"):
    """Đầu thấp giữ nguyên, đầu cao ×scale (chỉ hỗ trợ scale đều hai chiều)."""
    k = _axis_k(axis)
    if isinstance(scale, (int, float)):
        s1 = s2 = float(scale)
    else:
        s1, s2 = _vec(scale, 2, "scale")
    if abs(s1 - s2) > 1e-9:
        raise CompileError("taper với hai hệ số khác nhau chưa dịch được")
    if abs(s1 - 1) < 1e-9:
        return _as_part(part)
    return _deform_part(part, k, [f'deform("taper", factor={F(s1 - 1, 4)})'])


@_lenient
def twist(part, angle, axis="z", segments=8):
    """Đầu thấp giữ, đầu cao xoay angle độ quanh trục qua tâm."""
    k = _axis_k(axis)
    a = float(angle)
    if abs(a) < 1e-9:
        return _as_part(part)
    return _deform_part(part, k, [f'deform("twist", angle={F(a)}{_subdivs(segments)})', f"rot(0, 0, {F(a / 2)})"])


@_lenient
def bend(part, angle, axis="z", toward="-y", segments=8):
    """Uốn thành cung angle độ về phía `toward`, đầu thấp giữ nguyên."""
    k = _axis_k(axis)
    t = str(toward).lower()
    sign = -1.0 if t.startswith("-") else 1.0
    j = _axis_k(t.lstrip("+-"))
    if j == k:
        raise ValueError(f"bend: toward ({toward!r}) must be a different axis than axis ({axis!r})")
    th = float(angle) * sign
    if abs(th) < 1e-6:
        return _as_part(part)
    tvec = np.eye(3)[j] * (1.0 if th > 0 else -1.0)      # góc âm = cong về phía ngược lại
    th = abs(th)
    p = _as_part(part)
    L = float(p.size[k])
    R = L / math.radians(th)
    core = [f'deform("bend", angle={F(th)}{_subdivs(segments)})', f"move({F(-R, 4)}, 0, 0)",
            f"rot(0, {F(th / 2)}, 0)", f"move({F(R, 4)}, 0, {F(-L / 2, 4)})"]
    return _deform_part(p, k, core, toward=tvec)

__all__ = ["box", "wedge", "cylinder", "cone", "sphere", "torus", "capsule", "tube", "lathe", "extrude",
           "loft", "sweep", "hull", "mesh", "get", "array", "ring", "mirror", "cut", "paint", "bend", "taper",
           "twist", "circle", "ngon", "star", "rect", "COLORS", "Part"]
