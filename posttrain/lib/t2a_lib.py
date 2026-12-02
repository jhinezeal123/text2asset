"""Low-poly, game-style (Roblox-like) modeling with short pure-bpy programs.

Axes: +Z up, the object's FRONT faces -Y, +X is the object's left. The object stands on the ground (z = 0).
Units are free (think 1 = 1 stud). Shapes take size=(x, y, z) = their bounding-box dimensions and at=(x, y, z) = the
CENTER of that box, so numbers can be read straight off the reference. at=(x, y) without z puts the shape on the ground.
on='name' stacks a shape on top of an earlier part instead (at=(x, y) = horizontal position, a 3rd number = gap).
rot=(rx, ry, rz) in degrees about the shape's center. mirror=True also builds the copy mirrored across x = 0.
color: a name (see COLORS), '#rrggbb' or (r, g, b) in 0..1, as displayed. mat: 'plastic', 'smooth', 'metal', 'neon', 'glass'.
bevel = chamfer width on sharp edges. smooth: None = smooth curved surfaces, keep hard edges; False = faceted.
Split the program into parts with lines '# @part <name>'; get('<name>') returns an earlier part (.top .bottom .center .size).
Any shape: loft (changing cross-section), sweep (outline along a path), hull (convex around points), mesh (verts +
faces); bend / taper / twist deform a finished part. Plain bpy/bmesh also works for anything else.

Example:
    from t2a_lib import *
    # @part body
    box((2.0, 3.6, 0.8), at=(0, 0, 0.75), color="bright red", bevel=0.1)
    # @part cabin
    box((1.7, 1.6, 0.7), on="body", at=(0, 0.4), color="white", bevel=0.1)
    wedge((1.7, 0.6, 0.7), on="body", at=(0, -0.7), color="light blue")
    # @part wheels
    for y in (-1.15, 1.15):
        cylinder((0.35, 0.8, 0.8), at=(0.95, y, 0.4), axis="x", color="black", mirror=True)
"""
import difflib as _difflib
import functools as _functools
import math

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

__all__ = ["box", "wedge", "cylinder", "cone", "sphere", "torus", "capsule", "tube", "lathe", "extrude",
           "loft", "sweep", "hull", "mesh", "get", "array", "ring", "mirror", "cut", "paint", "bend", "taper",
           "twist", "circle", "ngon", "star", "rect", "COLORS", "Part"]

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
_AUTO_SMOOTH = math.radians(35)
_SHARP = math.radians(30)


# ---------------------------------------------------------------------------------------------- dễ dãi có cảnh báo
_ALIASES = {"position": ["at"], "pos": ["at"], "location": ["at"], "loc": ["at"], "center": ["at"],
            "rotation": ["rot"], "rotate": ["rot"], "angle": ["rot"], "dims": ["size"], "dimensions": ["size"],
            "colour": ["color"], "col": ["color"], "material": ["mat"], "segments": ["sides"], "sides": ["segments"],
            "resolution": ["sides", "segments"], "height": ["depth"],
            "thick": ["thickness", "depth"], "radii": ["radius"], "r": ["radius"], "parent": ["on"],
            "direction": ["toward"], "dir": ["toward"], "towards": ["toward"], "cuts": ["segments"],
            "vertices": ["sides", "segments", "verts"], "path": ["points"]}


def _warn(msg):
    print(f"t2a_lib: {msg}")


def _lenient(fn):
    """Tên tham số sai/đồng nghĩa → tự đổi sang tên đúng (in cảnh báo); không đoán được thì báo lỗi rõ ràng."""
    code = fn.__code__
    params = list(code.co_varnames[:code.co_argcount])

    @_functools.wraps(fn)
    def wrapper(*args, **kw):
        for k in list(kw):
            if k in params:
                continue
            cands = [c for c in _ALIASES.get(k, []) if c in params] or _difflib.get_close_matches(k, params, 1, 0.75)
            alt = cands[0] if cands else None
            if alt is None or alt in kw or params.index(alt) < len(args):
                raise TypeError(f"{fn.__name__}() has no parameter {k!r}; parameters: {', '.join(params)}")
            _warn(f"{fn.__name__}(): read {k}= as {alt}=")
            kw[alt] = kw.pop(k)
        return fn(*args, **kw)
    return wrapper


# ---------------------------------------------------------------------------------------------- màu & vật liệu
def _srgb_to_lin(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _rgb(color):
    """Màu hiển thị (sRGB 0..1) từ tên, '#rrggbb' hoặc bộ (r, g, b)."""
    if isinstance(color, str):
        s = color.strip().lower()
        s = COLORS.get(s, COLORS.get(s.replace("_", " "), s))
        if s.startswith("#") and len(s) == 7:
            try:
                return tuple(int(s[i:i + 2], 16) / 255.0 for i in (1, 3, 5))
            except ValueError:
                pass
        near = _difflib.get_close_matches(s, list(COLORS), 1, 0.6) or [w for w in reversed(s.split()) if w in COLORS][:1]
        if near:
            _warn(f"unknown color {color!r}, used {near[0]!r}")
            return _rgb(near[0])
        raise ValueError(f"unknown color {color!r}: use '#rrggbb', (r, g, b) in 0..1 or one of {sorted(COLORS)}")
    try:
        c = [float(x) for x in color]
    except TypeError:
        raise ValueError(f"color must be a name, '#rrggbb' or (r, g, b); got {color!r}") from None
    if len(c) not in (3, 4):
        raise ValueError(f"color needs 3 numbers (r, g, b); got {color!r}")
    if max(c[:3]) > 1.0:  # chấp nhận 0..255
        c = [x / 255.0 for x in c]
    return tuple(min(1.0, max(0.0, x)) for x in c[:3])


def _set_input(node, names, value):
    for n in names if isinstance(names, (list, tuple)) else (names,):
        if n in node.inputs:
            node.inputs[n].default_value = value
            return


def _material(color, mat):
    if mat not in MATS:
        raise ValueError(f"unknown mat {mat!r}; use one of {MATS}")
    rgb = _rgb(color)
    name = "t2a_%02x%02x%02x_%s" % (round(rgb[0] * 255), round(rgb[1] * 255), round(rgb[2] * 255), mat)
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    lin = tuple(_srgb_to_lin(x) for x in rgb)
    m.diffuse_color = (*lin, 1.0)
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        _set_input(bsdf, "Base Color", (*lin, 1.0))
        rough = {"plastic": 0.55, "smooth": 0.25, "metal": 0.3, "neon": 0.5, "glass": 0.05}[mat]
        _set_input(bsdf, "Roughness", rough)
        _set_input(bsdf, "Metallic", 1.0 if mat == "metal" else 0.0)
        if mat == "neon":
            _set_input(bsdf, ["Emission Color", "Emission"], (*lin, 1.0))
            _set_input(bsdf, "Emission Strength", 2.0)
        if mat == "glass":
            _set_input(bsdf, ["Coat Weight"], 1.0)
    return m


# ---------------------------------------------------------------------------------------------- Part
def _scene():
    return bpy.context.scene


class Part:
    """Handle to one or more objects; box(...), get(...) etc. return it. Has .center .size .min .max .top .bottom."""

    def __init__(self, objs, name=""):
        self.objs = [o for o in objs if o is not None]
        self.name = name

    def _points(self):
        pts = []
        for o in self.objs:
            if o.type == "MESH" and len(o.data.vertices):
                mw = o.matrix_world
                pts += [mw @ v.co for v in o.data.vertices]
            else:
                pts += [o.matrix_world @ Vector(c) for c in o.bound_box]
        if not pts:
            raise ValueError(f"part {self.name!r} has no geometry")
        return pts

    @property
    def min(self):
        """Lowest corner (x, y, z) of the bounding box."""
        p = self._points()
        return Vector((min(v.x for v in p), min(v.y for v in p), min(v.z for v in p)))

    @property
    def max(self):
        """Highest corner (x, y, z) of the bounding box."""
        p = self._points()
        return Vector((max(v.x for v in p), max(v.y for v in p), max(v.z for v in p)))

    @property
    def center(self):
        """Center of the bounding box."""
        return (self.min + self.max) / 2

    @property
    def size(self):
        """Bounding-box dimensions (x, y, z)."""
        return self.max - self.min

    @property
    def top(self):
        """Highest z."""
        return self.max.z

    @property
    def bottom(self):
        """Lowest z."""
        return self.min.z

    def _apply(self, M):
        for o in self.objs:
            o.matrix_world = M @ o.matrix_world
        return self

    def move(self, dx=0.0, dy=0.0, dz=0.0):
        """Translate by (dx, dy, dz)."""
        return self._apply(Matrix.Translation((dx, dy, dz)))

    def rotate(self, rot, pivot=None):
        """Rotate by rot=(rx, ry, rz) degrees about pivot (default: own center)."""
        c = Vector(pivot) if pivot is not None else self.center
        R = _euler(rot).to_matrix().to_4x4()
        return self._apply(Matrix.Translation(c) @ R @ Matrix.Translation(-c))

    def scale(self, s, pivot=None):
        """Scale by s (number or (sx, sy, sz)) about pivot (default: own center)."""
        c = Vector(pivot) if pivot is not None else self.center
        sv = (s, s, s) if isinstance(s, (int, float)) else _vec(s, 3, "scale")
        S = Matrix.Diagonal((*sv, 1.0))
        return self._apply(Matrix.Translation(c) @ S @ Matrix.Translation(-c))

    def copy(self, dx=0.0, dy=0.0, dz=0.0):
        """Independent copy, moved by (dx, dy, dz)."""
        out = []
        for o in self.objs:
            n = o.copy()
            if o.data is not None:
                n.data = o.data.copy()
            for k in ("t2a_block",):
                if k in n:
                    del n[k]
            _scene().collection.objects.link(n)
            out.append(n)
        return Part(out, self.name).move(dx, dy, dz)

    def __add__(self, other):
        return Part(self.objs + _as_part(other).objs, self.name)

    def __repr__(self):
        return f"Part({self.name!r}, {len(self.objs)} objects)"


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
    if isinstance(p, bpy.types.Object):
        return Part([p], p.name)
    raise TypeError(f"expected a part name, Part or object; got {type(p).__name__}")


def get(name):
    """Part made earlier, by its name= or by its '# @part' block name."""
    sc = _scene()
    objs = [o for o in sc.objects if o.get("t2a_name") == name]
    if not objs:
        objs = [o for o in sc.objects if o.get("t2a_block") == name]
    if not objs and name in sc.objects:
        objs = [sc.objects[name]]
    if not objs:
        known = sorted({str(o.get("t2a_block") or o.get("t2a_name") or o.name) for o in sc.objects
                        if o.type not in ("CAMERA", "LIGHT")})
        raise NameError(f"get({name!r}): no such part. Existing parts: {known[:30]}")
    return Part(objs, name)


# ---------------------------------------------------------------------------------------------- dựng mesh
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


def _euler(rot):
    r = _vec(rot, 3, "rot")
    return Euler(tuple(math.radians(x) for x in r), "XYZ")


_AXIS = {  # trục dài của hình (local Z) → trục thế giới; cột = ảnh của local X, Y, Z
    "z": Matrix(((1, 0, 0), (0, 1, 0), (0, 0, 1))),
    "x": Matrix(((0, 0, 1), (0, 1, 0), (-1, 0, 0))),  # local Z → +X, local X → -Z
    "y": Matrix(((1, 0, 0), (0, 0, 1), (0, -1, 0))),  # local Z → +Y, local Y → -Z
}


def _axis(axis):
    a = str(axis).lower()
    if a not in _AXIS:
        raise ValueError(f"axis must be 'x', 'y' or 'z'; got {axis!r}")
    return _AXIS[a]


def _local_size(size, axis):
    """Kích thước hộp bao thế giới → kích thước local trước khi xoay trục."""
    sx, sy, sz = size
    return {"z": (sx, sy, sz), "x": (sz, sy, sx), "y": (sx, sz, sy)}[axis]


def _bevel(bm, width, segments=1):
    if width <= 0:
        return
    edges = [e for e in bm.edges if len(e.link_faces) == 2 and e.calc_face_angle(0.0) > _SHARP]
    if edges:
        bmesh.ops.bevel(bm, geom=edges, offset=width, offset_type="OFFSET", segments=segments, profile=0.5,
                        affect="EDGES", clamp_overlap=True)


def _shade(bm, smooth):
    for f in bm.faces:
        f.smooth = smooth is not False
    if smooth is None:
        for e in bm.edges:
            if len(e.link_faces) == 2 and e.calc_face_angle(0.0) > _AUTO_SMOOTH:
                e.smooth = False


def _bbox_bm(bm):
    xs = [v.co for v in bm.verts]
    lo = Vector((min(p.x for p in xs), min(p.y for p in xs), min(p.z for p in xs)))
    hi = Vector((max(p.x for p in xs), max(p.y for p in xs), max(p.z for p in xs)))
    return lo, hi


def _place(bm, at, rot, on):
    """bm đang có tâm hộp bao ở gốc: xoay quanh tâm rồi đặt tâm tại at (hoặc lên trên `on` / mặt đất)."""
    if rot is not None and any(rot):
        bmesh.ops.rotate(bm, cent=(0, 0, 0), matrix=_euler(rot).to_matrix(), verts=bm.verts)
    lo, hi = _bbox_bm(bm)
    c = (lo + hi) / 2
    a = tuple(float(x) for x in at) if at is not None else (0.0, 0.0)
    if len(a) not in (2, 3):
        raise ValueError(f"at must be (x, y) or (x, y, z); got {at!r}")
    if on is not None:
        base = _as_part(on).top + (a[2] if len(a) == 3 else 0.0)
        t = Vector((a[0], a[1], base - lo.z))
        t.x -= c.x
        t.y -= c.y
    elif len(a) == 2:
        t = Vector((a[0] - c.x, a[1] - c.y, -lo.z))
    else:
        t = Vector(a) - c
    bmesh.ops.translate(bm, vec=t, verts=bm.verts)


def _emit(bm, name, color, mat, smooth, mirror):
    """bm (toạ độ thế giới) → object(s). Trả về Part."""
    _shade(bm, smooth)
    bms = [(bm, "")]
    if mirror:
        lo, hi = _bbox_bm(bm)
        if abs(lo.x + hi.x) > 1e-6:  # hình nằm giữa x = 0 thì bản soi gương trùng chính nó
            m = bm.copy()
            bmesh.ops.scale(m, vec=(-1, 1, 1), verts=m.verts)
            bmesh.ops.reverse_faces(m, faces=m.faces)
            bms.append((m, "_mirror"))
    material = _material(color, mat)
    objs = []
    for b, suf in bms:
        me = bpy.data.meshes.new((name or "part") + suf)
        b.normal_update()
        b.to_mesh(me)
        b.free()
        me.materials.append(material)
        o = bpy.data.objects.new((name or "part") + suf, me)
        _scene().collection.objects.link(o)
        if name:
            o["t2a_name"] = name
        objs.append(o)
    return Part(objs, name or "")


# ---------------------------------------------------------------------------------------------- hình cơ bản
@_lenient
def box(size, at=None, rot=(0, 0, 0), color="grey", mat="plastic", bevel=0.0, mirror=False, on=None, name=None,
        smooth=None):
    """Box (Roblox Block) with bounding box size=(x, y, z) centered at at; bevel = chamfer width."""
    s = _size(size)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=s, verts=bm.verts)
    _bevel(bm, min(bevel, 0.49 * min(s)))
    _place(bm, at, rot, on)
    return _emit(bm, name, color, mat, smooth, mirror)


@_lenient
def wedge(size, at=None, rot=(0, 0, 0), color="grey", mat="plastic", mirror=False, on=None, name=None, smooth=None):
    """Wedge (ramp): full height at the back (+Y), sloping down to the front (-Y); rotate it for other directions."""
    sx, sy, sz = _size(size)
    bm = bmesh.new()
    x0, x1, y0, y1, z0, z1 = -sx / 2, sx / 2, -sy / 2, sy / 2, -sz / 2, sz / 2
    v = [bm.verts.new(p) for p in ((x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1))]
    for f in ((v[0], v[3], v[2], v[1]), (v[3], v[4], v[5], v[2]), (v[0], v[1], v[5], v[4]), (v[0], v[4], v[3]),
              (v[1], v[2], v[5])):
        bm.faces.new(f)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    _place(bm, at, rot, on)
    return _emit(bm, name, color, mat, smooth, mirror)


@_lenient
def cylinder(size, at=None, rot=(0, 0, 0), axis="z", color="grey", mat="plastic", top=1.0, sides=16, bevel=0.0,
             mirror=False, on=None, name=None, smooth=None):
    """Cylinder along axis ('x' for wheels); size = bounding box (x, y, z); top = top/bottom radius ratio (0 = cone)."""
    s = _size(size)
    a = str(axis).lower()
    lx, ly, lz = _local_size(s, a) if a in _AXIS else s
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=max(3, int(sides)), radius1=0.5,
                          radius2=max(0.0, 0.5 * float(top)), depth=1.0)
    bmesh.ops.scale(bm, vec=(lx, ly, lz), verts=bm.verts)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    _bevel(bm, min(bevel, 0.45 * min(lx, ly, lz)))
    bmesh.ops.transform(bm, matrix=_axis(a).to_4x4(), verts=bm.verts)
    _place(bm, at, rot, on)
    return _emit(bm, name, color, mat, smooth, mirror)


@_lenient
def cone(size, at=None, rot=(0, 0, 0), axis="z", color="grey", mat="plastic", sides=16, mirror=False, on=None,
         name=None, smooth=None):
    """Cone pointing toward +axis (roofs of towers, spikes, tree tops)."""
    return cylinder(size, at, rot, axis, color, mat, 0.0, sides, 0.0, mirror, on, name, smooth)


@_lenient
def sphere(size, at=None, rot=(0, 0, 0), color="grey", mat="plastic", segments=16, mirror=False, on=None, name=None,
           smooth=None):
    """Sphere/ellipsoid (Roblox Ball) filling the bounding box size (a number = diameter)."""
    s = _size(size)
    seg = max(4, int(segments))
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=seg, v_segments=max(3, seg // 2), radius=0.5)
    bmesh.ops.scale(bm, vec=s, verts=bm.verts)
    _place(bm, at, rot, on)
    return _emit(bm, name, color, mat, smooth if smooth is not None else True, mirror)


@_lenient
def torus(radius, thickness, at=None, rot=(0, 0, 0), axis="z", color="grey", mat="plastic", sides=20, ring_sides=8,
          mirror=False, on=None, name=None, smooth=None):
    """Ring/donut: radius of the center line, thickness = tube diameter; axis = the hole's direction."""
    R, r = float(radius), float(thickness) / 2
    n, m = max(3, int(sides)), max(3, int(ring_sides))
    bm = bmesh.new()
    rings = []
    for i in range(n):
        a = 2 * math.pi * i / n
        rings.append([bm.verts.new(((R + r * math.cos(2 * math.pi * j / m)) * math.cos(a),
                                    (R + r * math.cos(2 * math.pi * j / m)) * math.sin(a),
                                    r * math.sin(2 * math.pi * j / m))) for j in range(m)])
    for i in range(n):
        q0, q1 = rings[i], rings[(i + 1) % n]
        for j in range(m):
            bm.faces.new((q0[j], q1[j], q1[(j + 1) % m], q0[(j + 1) % m]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bmesh.ops.transform(bm, matrix=_axis(axis).to_4x4(), verts=bm.verts)
    _place(bm, at, rot, on)
    return _emit(bm, name, color, mat, smooth if smooth is not None else True, mirror)


def _revolve(bm, profile, sides):
    """Xoay profile [(r, z), ...] quanh trục Z (r = 0 → một đỉnh), đóng nắp hai đầu."""
    rings = []
    for r, z in profile:
        if r <= 1e-6:
            rings.append([bm.verts.new((0, 0, z))])
        else:
            rings.append([bm.verts.new((r * math.cos(2 * math.pi * k / sides), r * math.sin(2 * math.pi * k / sides), z))
                          for k in range(sides)])
    _bridge(bm, rings, sides)


def _bridge(bm, rings, sides, cap=True):
    for r0, r1 in zip(rings[:-1], rings[1:]):
        if len(r0) == 1 and len(r1) == 1:
            continue
        if len(r1) == 1:
            for k in range(sides):
                bm.faces.new((r0[k], r0[(k + 1) % sides], r1[0]))
        elif len(r0) == 1:
            for k in range(sides):
                bm.faces.new((r0[0], r1[(k + 1) % sides], r1[k]))
        else:
            for k in range(sides):
                bm.faces.new((r0[k], r0[(k + 1) % sides], r1[(k + 1) % sides], r1[k]))
    if cap and len(rings[0]) > 1:
        bm.faces.new(list(reversed(rings[0])))
    if cap and len(rings[-1]) > 1:
        bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)


@_lenient
def lathe(profile, at=None, rot=(0, 0, 0), axis="z", color="grey", mat="plastic", sides=16, mirror=False, on=None,
          name=None, smooth=None):
    """Surface of revolution (vase, bottle, mushroom, trunk): profile = [(radius, height), ...] from bottom to top."""
    pr = [_vec(p, 2, "profile point (radius, height)") for p in profile]
    if len(pr) < 2:
        raise ValueError("lathe needs at least 2 profile points (radius, height)")
    bm = bmesh.new()
    _revolve(bm, [(max(0.0, r), z) for r, z in pr], max(3, int(sides)))
    lo, hi = _bbox_bm(bm)
    bmesh.ops.translate(bm, vec=-(lo + hi) / 2, verts=bm.verts)
    bmesh.ops.transform(bm, matrix=_axis(axis).to_4x4(), verts=bm.verts)
    _place(bm, at, rot, on)
    return _emit(bm, name, color, mat, smooth, mirror)


def _orient(bm, a, b):
    """Đưa hình dựng dọc trục Z (từ z=0 tới z=L) về đoạn a → b."""
    a, b = Vector(a), Vector(b)
    d = b - a
    q = Vector((0, 0, 1)).rotation_difference(d.normalized())
    bmesh.ops.rotate(bm, cent=(0, 0, 0), matrix=q.to_matrix(), verts=bm.verts)
    bmesh.ops.translate(bm, vec=a, verts=bm.verts)


@_lenient
def capsule(a, b, radius, color="grey", mat="plastic", sides=12, mirror=False, name=None, smooth=None):
    """Rounded rod from point a to point b (limbs, handles, branches); radius = r or (r_at_a, r_at_b)."""
    a, b = Vector(_vec(a, 3, "a")), Vector(_vec(b, 3, "b"))
    L = (b - a).length
    if L < 1e-6:
        raise ValueError("capsule: a and b must differ")
    r0, r1 = (float(radius),) * 2 if isinstance(radius, (int, float)) else _vec(radius, 2, "radius")
    n = 4
    prof = [(r0 * math.sin(math.pi / 2 * i / n), r0 - r0 * math.cos(math.pi / 2 * i / n)) for i in range(n + 1)]
    prof = [(r, z - r0) for r, z in prof]  # bán cầu dưới, tâm ở z=0
    prof += [(r1 * math.cos(math.pi / 2 * i / n), L + r1 * math.sin(math.pi / 2 * i / n)) for i in range(n + 1)]
    bm = bmesh.new()
    _revolve(bm, prof, max(3, int(sides)))
    _orient(bm, a, b)
    return _emit(bm, name, color, mat, smooth if smooth is not None else True, mirror)


@_lenient
def tube(points, radius, color="grey", mat="plastic", sides=8, cap=True, mirror=False, name=None, smooth=None):
    """Tube along a polyline of world points (tails, horns, pipes, vines); radius = r or one r per point (0 = tip)."""
    pts = [Vector(_vec(p, 3, "point")) for p in points]
    if len(pts) < 2:
        raise ValueError("tube needs at least 2 points")
    radii = [float(radius)] * len(pts) if isinstance(radius, (int, float)) else [float(r) for r in radius]
    if len(radii) != len(pts):
        raise ValueError(f"tube: {len(pts)} points but {len(radii)} radii")
    n = max(3, int(sides))
    bm = bmesh.new()
    rings = []
    for (p, u, w), r in zip(_frames(pts), radii):
        if r <= 1e-6:
            rings.append([bm.verts.new(p)])
        else:
            rings.append([bm.verts.new(p + r * (math.cos(2 * math.pi * k / n) * u + math.sin(2 * math.pi * k / n) * w))
                          for k in range(n)])
    _bridge(bm, rings, n, cap)
    return _emit(bm, name, color, mat, smooth if smooth is not None else True, mirror)


def _frames(pts):
    """Khung (p, u, v) dọc đường gấp khúc: v gần hướng lên (+Z; đường thẳng đứng thì -Y), u = v × tiếp tuyến;
    truyền song song giữa các điểm để mặt cắt không bị xoắn."""
    t0 = (pts[1] - pts[0]).normalized()
    ref = Vector((0, 0, 1)) if abs(t0.z) < 0.99 else Vector((0, -1, 0))
    v = (ref - t0 * ref.dot(t0)).normalized()
    out = []
    for i, p in enumerate(pts):
        t = (pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]).normalized()
        vv = v - t * v.dot(t)
        v = vv.normalized() if vv.length > 1e-6 else t.orthogonal().normalized()
        out.append((p, v.cross(t).normalized(), v))
    return out


@_lenient
def extrude(shape, depth, at=None, rot=(0, 0, 0), axis="y", color="grey", mat="plastic", bevel=0.0, mirror=False,
            on=None, name=None, smooth=None):
    """Flat 2D outline given thickness (blades, signs, leaves, gears, letters). shape = [(u, v), ...] outline points;
    axis='y': drawn in the front plane as (x, z), thickness along y; 'x': side plane (y, z); 'z': ground plane (x, y)."""
    pts = [_vec(p, 2, "shape point (u, v)") for p in shape]
    if len(pts) < 3:
        raise ValueError("extrude needs at least 3 shape points")
    area = sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]))
    if area < 0:
        pts = pts[::-1]
    d = float(depth)
    bm = bmesh.new()
    bot = [bm.verts.new((x, y, -d / 2)) for x, y in pts]
    topv = [bm.verts.new((x, y, d / 2)) for x, y in pts]
    n = len(pts)
    bm.faces.new(list(reversed(bot)))
    bm.faces.new(topv)
    for k in range(n):
        bm.faces.new((bot[k], bot[(k + 1) % n], topv[(k + 1) % n], topv[k]))
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
    a = str(axis).lower()
    plane = {"z": Matrix(((1, 0, 0), (0, 1, 0), (0, 0, 1))),
             "y": Matrix(((1, 0, 0), (0, 0, -1), (0, 1, 0))),   # (u, v, depth) → (x, depth→-y, z)
             "x": Matrix(((0, 0, 1), (1, 0, 0), (0, 1, 0)))}    # (u, v, depth) → (y, z, x)
    if a not in plane:
        raise ValueError(f"axis must be 'x', 'y' or 'z'; got {axis!r}")
    _bevel(bm, bevel)
    bmesh.ops.transform(bm, matrix=plane[a].to_4x4(), verts=bm.verts)
    lo, hi = _bbox_bm(bm)
    bmesh.ops.translate(bm, vec=-(lo + hi) / 2, verts=bm.verts)
    _place(bm, at, rot, on)
    return _emit(bm, name, color, mat, smooth if smooth is not None else False, mirror)


# ---------------------------------------------------------------------------------------------- hình tự do
def _free_place(bm, at, rot, on):
    """Hình cho bằng toạ độ (mesh, hull): không có at/on → giữ nguyên toạ độ đã viết (rot xoay quanh tâm hộp bao)."""
    lo, hi = _bbox_bm(bm)
    c = (lo + hi) / 2
    bmesh.ops.translate(bm, vec=-c, verts=bm.verts)
    if at is None and on is None:
        if rot is not None and any(rot):
            bmesh.ops.rotate(bm, cent=(0, 0, 0), matrix=_euler(rot).to_matrix(), verts=bm.verts)
        bmesh.ops.translate(bm, vec=c, verts=bm.verts)
    else:
        _place(bm, at, rot, on)


@_lenient
def mesh(verts, faces, at=None, rot=(0, 0, 0), color="grey", mat="plastic", mirror=False, on=None, name=None,
         smooth=False):
    """Any shape from corners: verts [(x, y, z), ...], faces [(i, j, k, ...), ...] (0-based). No at/on = as written."""
    vs = [_vec(v, 3, "vertex (x, y, z)") for v in verts]
    fs = [tuple(int(i) for i in f) for f in faces]
    if len(vs) < 3 or not fs:
        raise ValueError("mesh needs at least 3 verts and 1 face")
    idx = [i for f in fs for i in f]
    if min(idx) >= 1 and max(idx) == len(vs):
        _warn("mesh(): face indices look 1-based (OBJ style), shifted to 0-based")
        fs = [tuple(i - 1 for i in f) for f in fs]
        idx = [i - 1 for i in idx]
    if min(idx) < 0 or max(idx) >= len(vs):
        raise ValueError(f"mesh: face index out of range 0..{len(vs) - 1}")
    bm = bmesh.new()
    bv = [bm.verts.new(v) for v in vs]
    for k, f in enumerate(fs):
        if len(f) < 3 or len(set(f)) != len(f):
            bm.free()
            raise ValueError(f"mesh: face {k} {f} needs 3 or more different vertex indices")
        try:
            bm.faces.new([bv[i] for i in f])
        except ValueError:
            _warn(f"mesh(): face {k} {f} repeats another face, skipped")
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    _free_place(bm, at, rot, on)
    return _emit(bm, name, color, mat, smooth, mirror)


@_lenient
def hull(points, at=None, rot=(0, 0, 0), color="grey", mat="plastic", bevel=0.0, mirror=False, on=None, name=None,
         smooth=False):
    """Convex shape around points [(x, y, z), ...] (rocks, crystals, gems, shards). No at/on = points as written."""
    pts = [_vec(p, 3, "point (x, y, z)") for p in points]
    if len(pts) < 4:
        raise ValueError("hull needs at least 4 points")
    if min(max(p[i] for p in pts) - min(p[i] for p in pts) for i in range(3)) < 1e-6:
        raise ValueError("hull: the points are flat in one axis; spread them in 3D (or use extrude)")
    bm = bmesh.new()
    for p in pts:
        bm.verts.new(p)
    res = bmesh.ops.convex_hull(bm, input=bm.verts[:], use_existing_faces=False)
    bm.verts.index_update()
    # một đỉnh có thể nằm ở cả geom_interior lẫn geom_unused → bỏ trùng, nếu không delete báo "used multiple times"
    junk = list({g.index: g for g in res["geom_interior"] + res["geom_unused"]
                 if isinstance(g, bmesh.types.BMVert)}.values())
    if junk:
        bmesh.ops.delete(bm, geom=junk, context="VERTS")
    if not bm.faces:
        bm.free()
        raise ValueError("hull: the points are all in one plane; spread them in 3D (or use extrude)")
    bmesh.ops.dissolve_limit(bm, angle_limit=math.radians(1.0), verts=bm.verts[:], edges=bm.edges[:])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    lo, hi = _bbox_bm(bm)
    _bevel(bm, min(float(bevel), 0.3 * min(hi - lo)))
    _free_place(bm, at, rot, on)
    return _emit(bm, name, color, mat, smooth, mirror)


def _section(shape, n):
    """Mặt cắt chuẩn hoá trong hộp [-0.5, 0.5]²: 'round' (n cạnh), 'square', hoặc đường viền [(u, v), ...]."""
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
    """Cross-section changing along axis (hulls, fuselages, bottles, noses): sections [(h, w, d), ...] = a w x d
    section at height h; (h, w, d, dx, dy) shifts it; w = d = 0 is a tip. shape 'round', 'square' or [(u, v), ...]."""
    secs = []
    for s in sections:
        t = _vec(s, len(s) if len(s) in (3, 5) else 3, "loft section (h, w, d) or (h, w, d, dx, dy)")
        secs.append(t if len(t) == 5 else t + (0.0, 0.0))
    if len(secs) < 2:
        raise ValueError("loft needs at least 2 sections (h, w, d)")
    base = _section(shape, max(3, int(sides)))
    bm = bmesh.new()
    rings = []
    for h, w, d, dx, dy in secs:
        if w <= 1e-6 and d <= 1e-6:
            rings.append([bm.verts.new((dx, dy, h))])
        else:
            rings.append([bm.verts.new((dx + u * max(w, 1e-4), dy + v * max(d, 1e-4), h)) for u, v in base])
    _bridge(bm, rings, len(base))
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
    lo, hi = _bbox_bm(bm)
    bmesh.ops.translate(bm, vec=-(lo + hi) / 2, verts=bm.verts)
    bmesh.ops.transform(bm, matrix=_axis(axis).to_4x4(), verts=bm.verts)
    _place(bm, at, rot, on)
    return _emit(bm, name, color, mat, smooth, mirror)


@_lenient
def sweep(shape, points, scale=1.0, color="grey", mat="plastic", cap=True, mirror=False, name=None, smooth=None):
    """2D outline [(u, v), ...] dragged along world points (rails, arches, frames, handles); u sideways, v up;
    scale = number or one per point."""
    prof = [_vec(p, 2, "shape point (u, v)") for p in shape]
    if len(prof) < 3:
        raise ValueError("sweep shape needs at least 3 points")
    pts = [Vector(_vec(p, 3, "point")) for p in points]
    if len(pts) < 2:
        raise ValueError("sweep needs at least 2 points")
    sc = [float(scale)] * len(pts) if isinstance(scale, (int, float)) else [float(s) for s in scale]
    if len(sc) != len(pts):
        raise ValueError(f"sweep: {len(pts)} points but {len(sc)} scales")
    bm = bmesh.new()
    rings = []
    for (p, u, v), s in zip(_frames(pts), sc):
        if s <= 1e-6:
            rings.append([bm.verts.new(p)])
        else:
            rings.append([bm.verts.new(p + s * (a * u + b * v)) for a, b in prof])
    _bridge(bm, rings, len(prof), cap)
    return _emit(bm, name, color, mat, smooth, mirror)


# ---------------------------------------------------------------------------------------------- 2D outlines
def circle(r, n=16):
    """Circle outline points for extrude()."""
    return [(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n)) for k in range(n)]


def ngon(n, r):
    """Regular polygon outline (n corners, circumradius r), one corner pointing up."""
    return [(r * math.cos(math.pi / 2 + 2 * math.pi * k / n), r * math.sin(math.pi / 2 + 2 * math.pi * k / n))
            for k in range(n)]


def star(n, r_out, r_in):
    """Star outline with n points."""
    out = []
    for k in range(2 * n):
        r = r_out if k % 2 == 0 else r_in
        a = math.pi / 2 + math.pi * k / n
        out.append((r * math.cos(a), r * math.sin(a)))
    return out


def rect(w, h, r=0.0, seg=3):
    """Rectangle outline w x h, optional corner radius r."""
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
    """count copies in a row, each moved by step=(dx, dy, dz) from the previous; returns all (original included)."""
    p = _as_part(part)
    st = _vec(step, 3, "step")
    out = Part(list(p.objs), p.name)
    for i in range(1, int(count)):
        out = out + p.copy(st[0] * i, st[1] * i, st[2] * i)
    return out


@_lenient
def ring(part, count, axis="z", center=(0, 0, 0)):
    """count copies rotated evenly around an axis through center (petals, spokes, fence posts); original included."""
    p = _as_part(part)
    ax = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}[str(axis).lower()]
    out = Part(list(p.objs), p.name)
    for i in range(1, int(count)):
        ang = 360.0 * i / int(count)
        out = out + p.copy().rotate(tuple(ang * a for a in ax), pivot=center)
    return out


@_lenient
def mirror(part, axis="x"):
    """Mirror copy of an existing part across the plane axis = 0; returns the new copy."""
    p = _as_part(part)
    k = {"x": 0, "y": 1, "z": 2}[str(axis).lower()]
    sv = [1.0, 1.0, 1.0]
    sv[k] = -1.0
    c = p.copy()
    for o in c.objs:
        o.matrix_world = Matrix.Diagonal((*sv, 1.0)) @ o.matrix_world
        if o.type == "MESH":  # áp dụng phép lật vào mesh rồi đảo mặt để pháp tuyến đúng chiều
            o.data.transform(o.matrix_world)
            o.matrix_world = Matrix.Identity(4)
            bm = bmesh.new()
            bm.from_mesh(o.data)
            bmesh.ops.reverse_faces(bm, faces=bm.faces)
            bm.to_mesh(o.data)
            bm.free()
    return c


@_lenient
def cut(part, cutter):
    """Boolean difference: carve cutter (a part, then deleted) out of part (windows, doors, holes, notches)."""
    p, c = _as_part(part), _as_part(cutter)
    cobjs = list(c.objs)
    for o in p.objs:
        if o.type != "MESH" or o in cobjs:
            continue
        for co in cobjs:
            mod = o.modifiers.new("t2a_cut", "BOOLEAN")
            mod.operation = "DIFFERENCE"
            mod.object = co
            try:
                mod.solver = "EXACT"
            except TypeError:
                pass
        dg = bpy.context.evaluated_depsgraph_get()
        me = bpy.data.meshes.new_from_object(o.evaluated_get(dg))
        o.modifiers.clear()
        old = o.data
        mw = o.matrix_world.copy()
        o.data = me
        o.matrix_world = mw
        if old.users == 0:
            bpy.data.meshes.remove(old)
    for co in cobjs:
        bpy.data.objects.remove(co, do_unlink=True)
    return p


@_lenient
def paint(part, color, mat="plastic"):
    """Recolor a part."""
    p = _as_part(part)
    m = _material(color, mat)
    for o in p.objs:
        if hasattr(o.data, "materials"):
            o.data.materials.clear()
            o.data.materials.append(m)
    return p


# ---------------------------------------------------------------------------------------------- biến dạng
def _ax(a, what="axis"):
    """'x' | 'y' | 'z' (có thể '+y', '-y') → (chỉ số trục, dấu)."""
    s = str(a).lower().strip()
    sign = -1 if s.startswith("-") else 1
    s = s.lstrip("+-")
    if s not in ("x", "y", "z"):
        raise ValueError(f"{what} must be 'x', 'y' or 'z' (or '-x', '-y', '-z'); got {a!r}")
    return "xyz".index(s), sign


def _deform(p, k, fn, cuts=0):
    """Áp fn(co, s) lên mọi đỉnh (toạ độ thế giới) của part; s = vị trí 0..1 dọc trục k trên hộp bao cả part.
    cuts > 1: cắt thêm cuts - 1 lát vuông góc trục k để hình ít đỉnh vẫn uốn/xoắn mượt."""
    lo, hi = p.min, p.max
    L = hi[k] - lo[k]
    if L < 1e-9:
        return p
    no = Vector((0, 0, 0))
    no[k] = 1.0
    for o in p.objs:
        if o.type != "MESH":
            continue
        mw = o.matrix_world.copy()
        bm = bmesh.new()
        bm.from_mesh(o.data)
        bmesh.ops.transform(bm, matrix=mw, verts=bm.verts)
        for i in range(1, int(cuts)):
            co = lo.copy()
            co[k] = lo[k] + L * i / int(cuts)
            bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], dist=1e-6, plane_co=co,
                                   plane_no=no)
        for v in bm.verts:
            v.co = fn(v.co.copy(), (v.co[k] - lo[k]) / L)
        bmesh.ops.transform(bm, matrix=mw.inverted(), verts=bm.verts)
        bm.normal_update()
        bm.to_mesh(o.data)
        bm.free()
        o.data.update()
    return p


@_lenient
def taper(part, scale, axis="z"):
    """Gradually scale a part's cross-section along axis: low end unchanged, high end x scale (or (s1, s2))."""
    p = _as_part(part)
    k, _ = _ax(axis)
    s1, s2 = (float(scale),) * 2 if isinstance(scale, (int, float)) else _vec(scale, 2, "scale")
    o1, o2 = [i for i in range(3) if i != k]
    c = p.center

    def fn(co, s):
        co[o1] = c[o1] + (co[o1] - c[o1]) * (1 + (s1 - 1) * s)
        co[o2] = c[o2] + (co[o2] - c[o2]) * (1 + (s2 - 1) * s)
        return co
    return _deform(p, k, fn)


@_lenient
def twist(part, angle, axis="z", segments=8):
    """Twist a part around its center line: the low end stays, the high end is turned by angle degrees."""
    p = _as_part(part)
    k, _ = _ax(axis)
    o1, o2 = (k + 1) % 3, (k + 2) % 3
    c, a0 = p.center, math.radians(float(angle))

    def fn(co, s):
        a = a0 * s
        d1, d2 = co[o1] - c[o1], co[o2] - c[o2]
        co[o1] = c[o1] + d1 * math.cos(a) - d2 * math.sin(a)
        co[o2] = c[o2] + d1 * math.sin(a) + d2 * math.cos(a)
        return co
    return _deform(p, k, fn, cuts=segments)


@_lenient
def bend(part, angle, axis="z", toward="-y", segments=8):
    """Bend a part along axis into an arc of angle degrees toward '-y' (front), 'y', 'x', ...; the low end stays
    (posts, necks, tails, horns)."""
    p = _as_part(part)
    k, _ = _ax(axis)
    j, sign = _ax(toward, "toward")
    if j == k:
        raise ValueError(f"bend: toward ({toward!r}) must be a different axis than axis ({axis!r})")
    th = math.radians(float(angle)) * sign
    if abs(th) < 1e-6:
        return p
    lo, hi, c = p.min, p.max, p.center
    R = (hi[k] - lo[k]) / th

    def fn(co, s):
        d, phi = co[j] - c[j], th * s
        co[j] = c[j] + R - (R - d) * math.cos(phi)
        co[k] = lo[k] + (R - d) * math.sin(phi)
        return co
    return _deform(p, k, fn, cuts=segments)
