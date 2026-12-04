"""bpy (tập con) → Forma: module `bpy` / `mathutils` giả ghi lại object, transform, modifier, vật liệu rồi sinh Forma.

Hỗ trợ:
  bpy.ops.mesh.primitive_{cube,uv_sphere,ico_sphere,cylinder,cone,torus,plane,grid}_add (location/rotation/scale/...)
  object: name, location, rotation_euler (XYZ), scale, dimensions, data.materials, active_material, hide_render,
          hide_viewport, display_type, select_set, modifiers.new / modifiers[...] / modifiers.remove
  modifier: SUBSURF, BEVEL, BOOLEAN (DIFFERENCE/UNION/INTERSECT), MIRROR, ARRAY (relative/constant), SOLIDIFY
            (tấm phẳng → hộp dày; khối kín → bỏ qua), các modifier không đổi hình (WELD, TRIANGULATE, DECIMATE,
            EDGE_SPLIT, WEIGHTED_NORMAL, SMOOTH ...) → bỏ qua
  bpy.ops.object: select_all, delete, join, duplicate(_move), transform_apply, modifier_apply, modifier_add,
          shade_smooth/flat, origin_set(type="ORIGIN_GEOMETRY" khi tâm đã ở gốc), mode_set(OBJECT)
  bpy.data: objects (remove/iter/get/[...]), meshes/materials/textures remove, materials.new (Principled Base
          Color / Metallic / Roughness, diffuse_color — màu tuyến tính → sRGB hiển thị)
  bpy.context: active_object, object, selected_objects, view_layer.objects.active, scene.collection.objects.link,
          scene.cursor.location (đọc)
Còn lại (bmesh, edit mode bpy.ops.mesh.*, from_pydata, curve, geometry nodes, text, texture...) → CompileError.
"""
from __future__ import annotations

import math
import re
import types

import numpy as np

from compile.emit import CompileError, Context, F, T, euler_matrix, is_zero, matrix_euler

CTX: Context | None = None


def _ctx() -> Context:
    if CTX is None:
        raise CompileError("bpy_forma: chưa có Context")
    return CTX


class _Unsupported:
    """Mọi truy cập vào phần chưa hỗ trợ → CompileError có đường dẫn API."""

    def __init__(self, path):
        object.__setattr__(self, "_p", path)

    def __getattr__(self, k):
        if k.startswith("__"):
            raise AttributeError(k)
        return _Unsupported(f"{self._p}.{k}")

    def __call__(self, *a, **k):
        raise CompileError(f"{self._p}() chưa dịch được")

    def __setattr__(self, k, v):
        raise CompileError(f"{self._p}.{k} = ... chưa dịch được")

    def __getitem__(self, k):
        raise CompileError(f"{self._p}[...] chưa dịch được")

    def __iter__(self):
        raise CompileError(f"duyệt {self._p} chưa dịch được")


# ---------------------------------------------------------------------------------------------- mathutils
class Vector:
    def __init__(self, v=(0.0, 0.0, 0.0)):
        object.__setattr__(self, "_v", [float(x) for x in v])

    x = property(lambda s: s._v[0], lambda s, a: s._v.__setitem__(0, float(a)))
    y = property(lambda s: s._v[1], lambda s, a: s._v.__setitem__(1, float(a)))
    z = property(lambda s: s._v[2], lambda s, a: s._v.__setitem__(2, float(a)))

    def __len__(self):
        return len(self._v)

    def __iter__(self):
        return iter(self._v)

    def __getitem__(self, i):
        return self._v[i]

    def __setitem__(self, i, a):
        if isinstance(i, slice):
            vals = list(a)
            idx = range(*i.indices(len(self._v)))
            for j, v in zip(idx, vals):
                self._v[j] = float(v)
        else:
            self._v[i] = float(a)

    def _o(self, o):
        return list(o) if not isinstance(o, (int, float)) else [o] * len(self._v)

    def __add__(self, o):
        return Vector(a + b for a, b in zip(self._v, self._o(o)))

    __radd__ = __add__

    def __sub__(self, o):
        return Vector(a - b for a, b in zip(self._v, self._o(o)))

    def __rsub__(self, o):
        return Vector(b - a for a, b in zip(self._v, self._o(o)))

    def __mul__(self, o):
        if isinstance(o, (int, float)):
            return Vector(a * o for a in self._v)
        return Vector(a * b for a, b in zip(self._v, o))

    __rmul__ = __mul__

    def __truediv__(self, o):
        return Vector(a / o for a in self._v)

    def __neg__(self):
        return Vector(-a for a in self._v)

    def __eq__(self, o):
        try:
            return list(o) == self._v
        except TypeError:
            return False

    def __repr__(self):
        return f"Vector({tuple(self._v)})"

    @property
    def length(self):
        return math.sqrt(sum(a * a for a in self._v))

    def normalized(self):
        n = self.length
        return Vector(a / n for a in self._v) if n > 1e-12 else Vector(self._v)

    def dot(self, o):
        return sum(a * b for a, b in zip(self._v, o))

    def cross(self, o):
        a, b = self._v, list(o)
        return Vector((a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]))

    def copy(self):
        return Vector(self._v)

    def to_tuple(self, nd=None):
        return tuple(self._v if nd is None else (round(a, nd) for a in self._v))

    def lerp(self, o, t):
        return Vector(a + (b - a) * t for a, b in zip(self._v, o))


class Euler(Vector):
    def __init__(self, v=(0.0, 0.0, 0.0), order="XYZ"):
        if order != "XYZ":
            raise CompileError(f"Euler order {order} chưa dịch được")
        super().__init__(v)


mathutils = types.ModuleType("mathutils")
mathutils.Vector, mathutils.Euler = Vector, Euler
mathutils.Matrix = _Unsupported("mathutils.Matrix")
mathutils.Quaternion = _Unsupported("mathutils.Quaternion")
mathutils.noise = _Unsupported("mathutils.noise")
mathutils.__all__ = ["Vector", "Euler", "Matrix", "Quaternion"]


def _vec3(v, n=3):
    try:
        out = [float(x) for x in v]
    except TypeError:
        out = [float(v)] * n
    if len(out) != n:
        raise CompileError(f"cần {n} số, nhận {v!r}")
    return out


# ---------------------------------------------------------------------------------------------- vật liệu
def _lin_to_srgb(c):
    c = max(0.0, min(1.0, float(c)))
    return c * 12.92 if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


class _Any:
    """Nhận mọi thuộc tính / lời gọi / chỉ số (phần đồ thị shader không ảnh hưởng hình)."""

    def __init__(self, *a, **k):
        object.__setattr__(self, "_d", {})

    def __getattr__(self, k):
        if k.startswith("__"):
            raise AttributeError(k)
        return self._d.setdefault(k, _Any())

    def __setattr__(self, k, v):
        self._d[k] = v

    def __call__(self, *a, **k):
        return _Any()

    def __getitem__(self, k):
        return self._d.setdefault(("i", k), _Any())

    def __setitem__(self, k, v):
        self._d[("i", k)] = v

    def __iter__(self):
        return iter([])

    def __len__(self):
        return 0

    def __bool__(self):
        return True

    def __float__(self):
        return 0.0

    def __int__(self):
        return 0


class _Socket:
    def __init__(self, name, v=0.0):
        self.name = name
        self.default_value = v
        self.is_linked = False
        self.links = []
        self.node = None


class _Sockets:
    def __init__(self, node, defaults):
        self.node = node
        self.items = [_Socket(k, v) for k, v in defaults.items()]

    def _get(self, k):
        if isinstance(k, int):
            while len(self.items) <= k:
                self.items.append(_Socket(str(len(self.items))))
            return self.items[k]
        for x in self.items:
            if x.name == k:
                return x
        x = _Socket(k, 0.0)
        self.items.append(x)
        return x

    def __getitem__(self, k):
        s = self._get(k)
        s.node = self.node
        return s

    def get(self, k, d=None):
        return self[k]

    def __iter__(self):
        return iter(self.items)

    def __len__(self):
        return len(self.items)


PRINCIPLED = {"Base Color": [0.8, 0.8, 0.8, 1.0], "Metallic": 0.0, "Roughness": 0.5, "Alpha": 1.0,
              "Emission Strength": 0.0, "Emission Color": [0, 0, 0, 1]}


class _Node:
    def __init__(self, kind):
        object.__setattr__(self, "_extra", {})
        self.bl_idname = kind
        self.type = {"ShaderNodeBsdfPrincipled": "BSDF_PRINCIPLED", "ShaderNodeValToRGB": "VALTORGB",
                     "ShaderNodeRGB": "RGB"}.get(kind, kind)
        self.name = kind
        self.inputs = _Sockets(self, PRINCIPLED if self.type == "BSDF_PRINCIPLED" else {})
        self.outputs = _Sockets(self, {"Color": [0.8, 0.8, 0.8, 1.0]} if self.type == "RGB" else {})
        if self.type == "VALTORGB":
            self.color_ramp = types.SimpleNamespace(
                elements=_RampElems(), interpolation="LINEAR", color_mode="RGB")

    def __getattr__(self, k):
        if k.startswith("__"):
            raise AttributeError(k)
        return self._extra.setdefault(k, _Any())


class _RampElems(list):
    def __init__(self):
        super().__init__([types.SimpleNamespace(position=0.0, color=[0, 0, 0, 1]),
                          types.SimpleNamespace(position=1.0, color=[1, 1, 1, 1])])

    def new(self, position):
        e = types.SimpleNamespace(position=position, color=[0, 0, 0, 1])
        self.append(e)
        return e

    def remove(self, e):
        list.remove(self, e)


class _Nodes(list):
    def new(self, type="", **k):
        n = _Node(type)
        self.append(n)
        return n

    def get(self, name, d=None):
        return next((n for n in self if n.name == name), d)

    def __getitem__(self, k):
        if isinstance(k, str):
            n = self.get(k)
            if n is None:
                raise KeyError(k)
            return n
        return list.__getitem__(self, k)

    def remove(self, n):
        list.remove(self, n)

    def clear(self):
        del self[:]


class _Links(list):
    def new(self, a, b, *x):
        b.is_linked = True
        b.links.append(a)
        a.is_linked = True
        ln = types.SimpleNamespace(from_socket=a, to_socket=b)
        self.append(ln)
        return ln

    def remove(self, ln):
        list.remove(self, ln)


class _NodeTree:
    def __init__(self):
        p = _Node("ShaderNodeBsdfPrincipled")
        p.name = "Principled BSDF"
        o = _Node("ShaderNodeOutputMaterial")
        o.name = "Material Output"
        self.nodes = _Nodes([p, o])
        self.links = _Links()


def _socket_rgb(sock, depth=0):
    """Màu tuyến tính ước lượng của một socket: giá trị mặc định, hoặc theo liên kết (RGB / ColorRamp: trung bình)."""
    if not sock.is_linked or not sock.links or depth > 4:
        v = sock.default_value
        try:
            v = [float(x) for x in v][:3]
            return v if len(v) == 3 else None
        except TypeError:
            return None
    src = sock.links[-1]
    n = src.node
    if n is None:
        return None
    if n.type == "RGB":
        return _socket_rgb(n.outputs[0], depth + 1)
    if n.type == "VALTORGB":
        cs = [list(e.color)[:3] for e in n.color_ramp.elements]
        return list(np.mean(cs, 0)) if cs else None
    for i in n.inputs:                          # Mix / HueSat / Bright...: trung bình các đầu vào màu
        c = _socket_rgb(i, depth + 1) if isinstance(i.default_value, (list, tuple)) or i.is_linked else None
        if c is not None:
            return c
    return None


class Material:
    def __init__(self, name):
        self.name = name
        self.use_nodes = False
        self.node_tree = _NodeTree()
        self.diffuse_color = [0.8, 0.8, 0.8, 1.0]
        self.metallic = 0.0
        self.roughness = 0.4
        self.blend_method = "OPAQUE"

    def _bsdf(self):
        if not self.use_nodes:
            return None
        return next((n for n in self.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)

    def rgb(self):
        b = self._bsdf()
        lin = _socket_rgb(b.inputs["Base Color"]) if b is not None else None
        if lin is None:
            lin = list(self.diffuse_color)[:3]
        return tuple(_lin_to_srgb(x) for x in lin)

    def kind(self):
        b = self._bsdf()
        try:
            met = float(b.inputs["Metallic"].default_value) if b is not None else float(self.metallic)
        except TypeError:
            met = 0.0
        return "metal" if met >= 0.5 else "plastic"


# ---------------------------------------------------------------------------------------------- object
class _Mod:
    DEFAULTS = {
        "SUBSURF": {"levels": 1, "render_levels": 2},
        "BEVEL": {"width": 0.1, "segments": 1, "limit_method": "ANGLE", "affect": "EDGES"},
        "BOOLEAN": {"operation": "DIFFERENCE", "object": None, "solver": "EXACT", "operand_type": "OBJECT"},
        "MIRROR": {"use_axis": [True, False, False], "mirror_object": None, "use_bisect_axis": [False] * 3},
        "ARRAY": {"count": 2, "use_relative_offset": True, "relative_offset_displace": [1.0, 0.0, 0.0],
                  "use_constant_offset": False, "constant_offset_displace": [1.0, 0.0, 0.0], "fit_type": "FIXED_COUNT",
                  "use_object_offset": False},
        "SOLIDIFY": {"thickness": 0.01, "offset": -1.0, "use_even_offset": False},
    }
    IGNORE = {"WELD", "TRIANGULATE", "DECIMATE", "EDGE_SPLIT", "WEIGHTED_NORMAL", "SMOOTH", "CORRECTIVE_SMOOTH",
              "LAPLACIANSMOOTH", "NORMAL_EDIT", "REMESH", "DATA_TRANSFER"}

    def __init__(self, name, kind):
        kind = str(kind).upper()
        if kind not in self.DEFAULTS and kind not in self.IGNORE:
            raise CompileError(f"modifier {kind} chưa dịch được")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "type", kind)
        object.__setattr__(self, "show_viewport", True)
        for k, v in self.DEFAULTS.get(kind, {}).items():
            object.__setattr__(self, k, list(v) if isinstance(v, list) else v)

    def __setattr__(self, k, v):
        object.__setattr__(self, k, v)

    def __getattr__(self, k):
        if k.startswith("__"):
            raise AttributeError(k)
        return None             # thuộc tính lạ (vd. use_clamp_overlap): đọc ra None, ghi được


class _Mods(list):
    def __init__(self, ob):
        super().__init__()
        self.ob = ob

    def new(self, name="", type="SUBSURF"):
        m = _Mod(name, type)
        self.append(m)
        return m

    def get(self, name, default=None):
        return next((m for m in self if m.name == name), default)

    def __getitem__(self, k):
        if isinstance(k, str):
            m = self.get(k)
            if m is None:
                raise KeyError(k)
            return m
        return list.__getitem__(self, k)

    def remove(self, m):
        list.remove(self, m)

    def clear(self):
        del self[:]


class _MeshData:
    def __init__(self, ob):
        self.ob = ob
        self.materials = _MatList()
        self.name = ob.name

    def __getattr__(self, k):
        if k.startswith("__"):
            raise AttributeError(k)
        if k in ("vertices", "polygons", "edges", "loops", "from_pydata", "uv_layers", "update", "transform",
                 "vertex_colors", "attributes", "loop_triangles", "calc_loop_triangles", "shade_smooth"):
            if k in ("update", "calc_loop_triangles"):
                return lambda *a, **kw: None
            if k == "polygons":
                return _Polys()
            raise CompileError(f"mesh.{k} (sửa lưới trực tiếp) chưa dịch được")
        raise CompileError(f"mesh.{k} chưa dịch được")


class _Polys:
    def foreach_set(self, k, v):
        if k != "use_smooth":
            raise CompileError(f"polygons.foreach_set({k!r}) chưa dịch được")

    def __iter__(self):
        return iter([])

    def __len__(self):
        return 0


class _MatList(list):
    def clear(self):
        del self[:]


class Obj:
    def __init__(self, name, base, flat=None):
        self.name = name
        self.type = "MESH"
        self.base = base                  # biểu thức Forma, toạ độ local
        self.flat = flat                  # (sx, sy) nếu là tấm phẳng (plane/grid) — chờ SOLIDIFY
        self.location = Vector((0, 0, 0))
        self.rotation_euler = Euler((0, 0, 0))
        self.scale = Vector((1, 1, 1))
        self.rotation_mode = "XYZ"
        self.modifiers = _Mods(self)
        self.data = _MeshData(self)
        self.hide_render = False
        self.hide_viewport = False
        self.display_type = "TEXTURED"
        self.parent = None
        self.alive = True
        self._sel = False
        self.props = {}

    def __setattr__(self, k, v):
        if k in ("location", "scale") and not isinstance(v, Vector):
            v = Vector(_vec3(v))
        elif k == "rotation_euler" and not isinstance(v, Vector):
            v = Euler(_vec3(v))
        elif k == "rotation_mode" and v not in ("XYZ",):
            raise CompileError(f"rotation_mode {v} chưa dịch được")
        elif k == "parent" and v is not None:
            raise CompileError("object.parent chưa dịch được")
        elif k in ("matrix_world", "matrix_local", "matrix_basis", "rotation_quaternion", "delta_location",
                   "delta_rotation_euler", "delta_scale", "dimensions") and k != "dimensions":
            raise CompileError(f"object.{k} chưa dịch được")
        elif k == "dimensions":
            lo, hi = self._local_bb()
            size = hi - lo
            v = _vec3(v)
            object.__setattr__(self, "scale", Vector([v[i] / size[i] if size[i] > 1e-9 else 1.0 for i in range(3)]))
            return
        object.__setattr__(self, k, v)

    # khoá tuỳ ý ob["key"] = ...
    def __setitem__(self, k, v):
        self.props[k] = v

    def __getitem__(self, k):
        return self.props[k]

    def __contains__(self, k):
        return k in self.props

    def get(self, k, d=None):
        return self.props.get(k, d)

    def select_set(self, v):
        self._sel = bool(v)

    def select_get(self):
        return self._sel

    @property
    def active_material(self):
        return self.data.materials[0] if self.data.materials else None

    @active_material.setter
    def active_material(self, m):
        if self.data.materials:
            self.data.materials[0] = m
        else:
            self.data.materials.append(m)

    @property
    def material_slots(self):
        return [types.SimpleNamespace(material=m) for m in self.data.materials]

    @property
    def dimensions(self):
        lo, hi = self._local_bb()
        return Vector([(hi[i] - lo[i]) * abs(self.scale[i]) for i in range(3)])

    def _local_bb(self):
        return _ctx().bbox(self.local_expr())

    def copy(self):
        o = Obj(self.name + ".001", self.base, self.flat)
        o.location, o.rotation_euler, o.scale = self.location.copy(), Euler(list(self.rotation_euler)), self.scale.copy()
        for m in self.modifiers:
            n = o.modifiers.new(m.name, m.type)
            for k, v in m.__dict__.items():
                object.__setattr__(n, k, list(v) if isinstance(v, list) else v)
        for m in self.data.materials:
            o.data.materials.append(m)
        return o

    def evaluated_get(self, *a):
        return self

    def to_mesh(self, *a, **k):
        raise CompileError("object.to_mesh() chưa dịch được")

    # ---------------- sinh Forma
    def _xform_ops(self, loc=True, rot=True, sca=True):
        ops = []
        s = list(self.scale)
        if sca and not all(abs(a - 1) < 1e-9 for a in s):
            ops.append(f"scale{T(s, 4)}")
        r = [math.degrees(a) for a in self.rotation_euler]
        if rot and not is_zero(r, 1e-6):
            ops.append(f"rot{T(r)}")
        if loc and not is_zero(self.location, 1e-9):
            ops.append(f"move{T(self.location)}")
        return ops

    def local_expr(self) -> str:
        e = self.base
        flat = self.flat
        if flat is not None:
            th = 0.002
            for m in self.modifiers:
                if m.type == "SOLIDIFY" and m.show_viewport:
                    th = max(abs(float(m.thickness)), 1e-4)
                    off = float(m.offset if m.offset is not None else -1.0)
                    e = f"box({F(flat[0])}, {F(flat[1])}, {F(th)})"
                    dz = (off - 0) * th / 2   # offset −1 → phía dưới mặt phẳng
                    if abs(dz) > 1e-9:
                        e += f" | move(0, 0, {F(dz)})"
                    break
            else:
                e = f"box({F(flat[0])}, {F(flat[1])}, {F(th)})"
        for m in self.modifiers:
            if not m.show_viewport or m.type in _Mod.IGNORE or m.type == "SOLIDIFY":
                continue
            e = self._apply_mod(e, m)
        return e

    def _apply_mod(self, e, m):
        t = m.type
        if t == "SUBSURF":
            lv = int(m.levels if m.levels is not None else 1)
            return e if lv <= 0 else f"{e} | subsurf({min(lv, 3)})"
        if t == "BEVEL":
            w = float(m.width if m.width is not None else 0.1)
            seg = int(m.segments or 1)
            if w <= 1e-5:
                return e
            sel = "sharp" if m.limit_method in ("ANGLE", None) else "all"
            return f"{e} | bevel({sel}, {F(w)}" + (f", segs={seg})" if seg > 1 else ")")
        if t == "MIRROR":
            if m.mirror_object is not None:
                raise CompileError("MIRROR.mirror_object chưa dịch được")
            for ax, on in zip("xyz", m.use_axis):
                if on:
                    e = f"{e} | mirror({ax})"
            return e
        if t == "ARRAY":
            n = int(m.count or 1)
            if m.fit_type not in (None, "FIXED_COUNT") or m.use_object_offset:
                raise CompileError("ARRAY fit_type/object_offset chưa dịch được")
            step = np.zeros(3)
            if m.use_relative_offset:
                lo, hi = _ctx().bbox(e)
                step += np.asarray(_vec3(m.relative_offset_displace)) * (hi - lo)
            if m.use_constant_offset:
                step += np.asarray(_vec3(m.constant_offset_displace))
            return e if n <= 1 else f"{e} | array({n}, {T(step)})"
        if t == "BOOLEAN":
            o = m.object
            if m.operand_type not in (None, "OBJECT") or not isinstance(o, Obj):
                raise CompileError("BOOLEAN cần operand_type='OBJECT' và object")
            op = {"DIFFERENCE": "cut", "UNION": "add", "INTERSECT": "intersect"}.get(str(m.operation).upper())
            if op is None:
                raise CompileError(f"BOOLEAN {m.operation} chưa dịch được")
            o._used_as_operand = True
            return f"{e} | {op}({self._to_local(o.world_expr())})"
        raise CompileError(f"modifier {t} chưa dịch được")

    def _to_local(self, world: str) -> str:
        """Biểu thức thế giới → toạ độ local của object này (nghịch đảo T·R·S)."""
        ops = []
        if not is_zero(self.location, 1e-9):
            ops.append(f"move{T([-a for a in self.location])}")
        R = euler_matrix([math.degrees(a) for a in self.rotation_euler])
        if not np.allclose(R, np.eye(3)):
            ops.append(f"rot{T(matrix_euler(R.T))}")
        s = list(self.scale)
        if not all(abs(a - 1) < 1e-9 for a in s):
            if any(abs(a) < 1e-12 for a in s):
                raise CompileError("scale = 0")
            ops.append(f"scale{T([1 / a for a in s], 4)}")
        return world + "".join(f" | {o}" for o in ops)

    def world_expr(self) -> str:
        e = self.local_expr()
        return e + "".join(f" | {o}" for o in self._xform_ops())

    def bake(self, loc=True, rot=True, sca=True):
        """transform_apply / modifier_apply: chốt modifier + transform vào base (local mới)."""
        e = self.local_expr() + "".join(f" | {o}" for o in self._xform_ops(loc, rot, sca))
        object.__setattr__(self, "base", e)
        object.__setattr__(self, "flat", None)
        self.modifiers.clear()
        if loc:
            object.__setattr__(self, "location", Vector((0, 0, 0)))
        if rot:
            object.__setattr__(self, "rotation_euler", Euler((0, 0, 0)))
        if sca:
            object.__setattr__(self, "scale", Vector((1, 1, 1)))


# ---------------------------------------------------------------------------------------------- scene / context
class _Scene:
    def __init__(self):
        self.objects: list[Obj] = []
        self.active: Obj | None = None

    def live(self):
        return [o for o in self.objects if o.alive]


SCENE = _Scene()


class _ObjCollection:
    """bpy.data.objects / scene.objects / collection.objects."""

    def __iter__(self):
        return iter(SCENE.live())

    def __len__(self):
        return len(SCENE.live())

    def __getitem__(self, k):
        if isinstance(k, int):
            return SCENE.live()[k]
        for o in SCENE.live():
            if o.name == k:
                return o
        raise KeyError(k)

    def get(self, k, d=None):
        try:
            return self[k]
        except KeyError:
            return d

    def __contains__(self, k):
        return any(o.name == k for o in SCENE.live())

    def remove(self, o, do_unlink=True):
        o.alive = False
        if SCENE.active is o:
            SCENE.active = None

    def link(self, o):
        if isinstance(o, Obj) and o not in SCENE.objects:
            SCENE.objects.append(o)
            o.alive = True

    def unlink(self, o):
        o.alive = False

    def new(self, name, data):
        if isinstance(data, Obj):        # data = object khác (hiếm)
            raise CompileError("bpy.data.objects.new với dữ liệu không phải mesh chưa dịch được")
        raise CompileError("bpy.data.objects.new (mesh tự dựng) chưa dịch được")


class _DataColl:
    """bpy.data.meshes / materials / textures …: chỉ hỗ trợ remove/iter (dọn dẹp) và materials.new."""

    def __init__(self, kind):
        self.kind = kind
        self.items = []

    def __iter__(self):
        return iter(list(self.items))

    def __len__(self):
        return len(self.items)

    def remove(self, x, **k):
        if x in self.items:
            self.items.remove(x)

    def get(self, name, d=None):
        return next((x for x in self.items if getattr(x, "name", None) == name), d)

    def __getitem__(self, k):
        x = self.get(k)
        if x is None:
            raise KeyError(k)
        return x

    def new(self, name="", *a, **k):
        if self.kind == "materials":
            m = Material(name)
            self.items.append(m)
            return m
        raise CompileError(f"bpy.data.{self.kind}.new chưa dịch được")


def _select_only(o):
    for x in SCENE.live():
        x._sel = False
    o._sel = True
    SCENE.active = o


def _new(name, base, kw, flat=None):
    o = Obj(name, base, flat)
    for k in ("location", "rotation", "scale"):
        if k in kw and kw[k] is not None:
            setattr(o, "rotation_euler" if k == "rotation" else k, kw[k])
    if kw.get("align", "WORLD") not in ("WORLD", None):
        raise CompileError("align != 'WORLD' chưa dịch được")
    SCENE.objects.append(o)
    _select_only(o)
    return o


def _seg(n, lo=3, hi=64):
    return max(lo, min(hi, int(n)))


class _OpsMesh:
    def primitive_cube_add(self, size=2.0, **kw):
        s = float(size)
        return _new("Cube", f"box({F(s)}, {F(s)}, {F(s)})", kw)

    def primitive_uv_sphere_add(self, segments=32, ring_count=16, radius=1.0, **kw):
        return _new("Sphere", f"sphere({F(radius)}, segs={_seg(segments)})", kw)

    def primitive_ico_sphere_add(self, subdivisions=2, radius=1.0, **kw):
        return _new("Icosphere", f"sphere({F(radius)}, segs={_seg(6 * 2 ** int(subdivisions), 8, 48)})", kw)

    def primitive_cylinder_add(self, vertices=32, radius=1.0, depth=2.0, end_fill_type="NGON", **kw):
        if end_fill_type == "NOTHING":
            raise CompileError("cylinder end_fill_type='NOTHING' (ống hở) chưa dịch được")
        return _new("Cylinder", f"cyl({F(radius)}, {F(depth)}, segs={_seg(vertices)})", kw)

    def primitive_cone_add(self, vertices=32, radius1=1.0, radius2=0.0, depth=2.0, end_fill_type="NGON", **kw):
        if end_fill_type == "NOTHING":
            raise CompileError("cone end_fill_type='NOTHING' chưa dịch được")
        return _new("Cone", f"cone({F(radius1)}, {F(radius2)}, {F(depth)}, segs={_seg(vertices)})", kw)

    def primitive_torus_add(self, major_radius=1.0, minor_radius=0.25, major_segments=48, minor_segments=12,
                            mode="MAJOR_MINOR", abso_major_rad=1.25, abso_minor_rad=0.75, **kw):
        R, r = float(major_radius), float(minor_radius)
        if mode == "EXT_INT":
            R, r = (abso_major_rad + abso_minor_rad) / 2, (abso_major_rad - abso_minor_rad) / 2
        return _new("Torus", f"torus({F(R)}, {F(r)}, segs={_seg(major_segments)})", kw)

    def primitive_plane_add(self, size=2.0, **kw):
        s = float(size)
        return _new("Plane", "", kw, flat=(s, s))

    def primitive_grid_add(self, x_subdivisions=10, y_subdivisions=10, size=2.0, **kw):
        s = float(size)
        return _new("Grid", "", kw, flat=(s, s))

    def __getattr__(self, k):
        if k.startswith("__"):
            raise AttributeError(k)
        return _Unsupported(f"bpy.ops.mesh.{k}")


class _OpsObject:
    def select_all(self, action="TOGGLE"):
        live = SCENE.live()
        if action == "SELECT" or (action == "TOGGLE" and not any(o._sel for o in live)):
            for o in live:
                o._sel = True
        elif action in ("DESELECT", "TOGGLE"):
            for o in live:
                o._sel = False
        else:
            raise CompileError(f"select_all(action={action!r}) chưa dịch được")
        return {"FINISHED"}

    def select_by_type(self, extend=False, type="MESH"):
        for o in SCENE.live():
            if o.type == type:
                o._sel = True
            elif not extend:
                o._sel = False
        return {"FINISHED"}

    def delete(self, use_global=False, confirm=True):
        for o in SCENE.live():
            if o._sel:
                o.alive = False
                if SCENE.active is o:
                    SCENE.active = None
        return {"FINISHED"}

    def join(self):
        a = SCENE.active
        sel = [o for o in SCENE.live() if o._sel and o is not a]
        if a is None or not a.alive:
            raise CompileError("join() không có object active")
        parts = [a.local_expr()]
        for o in sel:
            parts.append(a._to_local(o.world_expr()))
            o.alive = False
        mats = list(a.data.materials) + [m for o in sel for m in o.data.materials]
        a.base = parts[0] + "".join(f" | add({p})" for p in parts[1:])
        a.flat = None
        a.modifiers.clear()
        a.data.materials.clear()
        for m in mats[:1]:
            a.data.materials.append(m)
        if len({id(m) for m in mats}) > 1:
            _ctx().warnings.append(f"join: {a.name} có nhiều vật liệu → dùng vật liệu đầu")
        return {"FINISHED"}

    def duplicate(self, linked=False, mode="TRANSLATION"):
        new = []
        for o in [o for o in SCENE.live() if o._sel]:
            c = o.copy()
            SCENE.objects.append(c)
            new.append((o, c))
        for o, c in new:
            o._sel = False
            c._sel = True
        if new:
            SCENE.active = new[-1][1]
        return {"FINISHED"}

    def duplicate_move(self, OBJECT_OT_duplicate=None, TRANSFORM_OT_translate=None, **kw):
        self.duplicate()
        v = (TRANSFORM_OT_translate or {}).get("value")
        if v is not None:
            for o in SCENE.live():
                if o._sel:
                    o.location = o.location + Vector(_vec3(v))
        return {"FINISHED"}

    def transform_apply(self, location=True, rotation=True, scale=True, **kw):
        for o in SCENE.live():
            if o._sel:
                o.bake(location, rotation, scale)
        return {"FINISHED"}

    def modifier_apply(self, modifier="", **kw):
        a = SCENE.active
        if a is None:
            raise CompileError("modifier_apply không có object active")
        # áp dụng modifier ở đầu danh sách = chốt vào base (giữ transform)
        idx = next((i for i, m in enumerate(a.modifiers) if m.name == modifier), None)
        if idx is None:
            return {"CANCELLED"}
        keep = list(a.modifiers[idx + 1:])
        head = list(a.modifiers[:idx + 1])
        a.modifiers.clear()
        a.modifiers.extend(head)
        a.base, a.flat = a.local_expr(), None
        a.modifiers.clear()
        a.modifiers.extend(keep)
        return {"FINISHED"}

    def modifier_add(self, type="SUBSURF"):
        a = SCENE.active
        if a is None:
            raise CompileError("modifier_add không có object active")
        a.modifiers.new(type.title(), type)
        return {"FINISHED"}

    def modifier_remove(self, modifier=""):
        a = SCENE.active
        m = a.modifiers.get(modifier) if a else None
        if m is not None:
            a.modifiers.remove(m)
        return {"FINISHED"}

    def shade_smooth(self, **kw):
        return {"FINISHED"}

    shade_flat = shade_smooth
    shade_auto_smooth = shade_smooth

    def mode_set(self, mode="OBJECT", **kw):
        if mode != "OBJECT":
            raise CompileError(f"mode_set({mode}) (sửa lưới trong edit mode) chưa dịch được")
        return {"FINISHED"}

    def origin_set(self, type="GEOMETRY_ORIGIN", center="MEDIAN"):
        for o in SCENE.live():
            if o._sel:
                lo, hi = _ctx().bbox(o.local_expr())
                if not is_zero((lo + hi) / 2, 1e-4):
                    raise CompileError("origin_set khi tâm hình lệch gốc chưa dịch được")
        return {"FINISHED"}

    def convert(self, target="MESH", **kw):
        if target != "MESH":
            raise CompileError(f"convert(target={target}) chưa dịch được")
        return {"FINISHED"}

    def __getattr__(self, k):
        if k.startswith("__"):
            raise AttributeError(k)
        return _Unsupported(f"bpy.ops.object.{k}")


class _OpsTransform:
    """bpy.ops.transform trên các object đang chọn (object mode, tâm xoay = trung bình gốc object, trục thế giới)."""
    ROT_SIGN = 1.0       # transform.rotate(value=a) quay +a quanh trục (đã đối chiếu ảnh Blender: IoU 0.99 vs 0.90 khi đảo dấu)

    @staticmethod
    def _sel():
        sel = [o for o in SCENE.live() if o._sel]
        piv = sum((o.location for o in sel), Vector((0, 0, 0))) * (1.0 / max(1, len(sel)))
        return sel, piv

    @staticmethod
    def _check(kw):
        if kw.get("orient_type", "GLOBAL") not in ("GLOBAL",):
            raise CompileError(f"transform orient_type={kw['orient_type']} chưa dịch được")

    def translate(self, value=(0, 0, 0), **kw):
        self._check(kw)
        for o in self._sel()[0]:
            o.location = o.location + Vector(_vec3(value))
        return {"FINISHED"}

    def resize(self, value=(1, 1, 1), **kw):
        self._check(kw)
        v = _vec3(value)
        sel, piv = self._sel()
        for o in sel:
            if not (abs(v[0] - v[1]) < 1e-9 and abs(v[1] - v[2]) < 1e-9) and not is_zero(list(o.rotation_euler), 1e-9):
                raise CompileError("transform.resize không đều trên object đã xoay chưa dịch được")
            d = o.location - piv
            o.location = piv + Vector([d[i] * v[i] for i in range(3)])
            o.scale = Vector([o.scale[i] * v[i] for i in range(3)])
        return {"FINISHED"}

    def rotate(self, value=0.0, orient_axis="Z", **kw):
        self._check(kw)
        ax = np.zeros(3)
        ax["XYZ".index(orient_axis)] = 1.0
        R = euler_matrix(list(np.degrees(self.ROT_SIGN * float(value)) * ax))
        sel, piv = self._sel()
        for o in sel:
            d = np.array(list(o.location - piv))
            o.location = piv + Vector(list(R @ d))
            Rn = R @ euler_matrix([math.degrees(a) for a in o.rotation_euler])
            o.rotation_euler = Euler([math.radians(a) for a in matrix_euler(Rn)])
        return {"FINISHED"}

    def __getattr__(self, k):
        if k.startswith("__"):
            raise AttributeError(k)
        return _Unsupported(f"bpy.ops.transform.{k}")


class _ViewLayerObjects:
    @property
    def active(self):
        return SCENE.active

    @active.setter
    def active(self, o):
        SCENE.active = o

    def __iter__(self):
        return iter(SCENE.live())


class _Context:
    def __init__(self):
        self.view_layer = types.SimpleNamespace(objects=_ViewLayerObjects(), update=lambda: None)
        coll = types.SimpleNamespace(objects=_ObjCollection())
        self.scene = types.SimpleNamespace(collection=coll, objects=_ObjCollection(),
                                           cursor=types.SimpleNamespace(location=Vector((0, 0, 0))),
                                           frame_set=_Unsupported("scene.frame_set"),
                                           render=_Unsupported("scene.render"))
        self.collection = coll

    @property
    def active_object(self):
        return SCENE.active

    object = active_object

    @property
    def selected_objects(self):
        return [o for o in SCENE.live() if o._sel]

    def evaluated_depsgraph_get(self):
        return types.SimpleNamespace(update=lambda: None)

    def __getattr__(self, k):
        if k.startswith("__"):
            raise AttributeError(k)
        return _Unsupported(f"bpy.context.{k}")


def make_bpy():
    """Module bpy giả mới (trạng thái scene sạch)."""
    global SCENE
    SCENE = _Scene()
    bpy = types.ModuleType("bpy")
    bpy.ops = types.SimpleNamespace(mesh=_OpsMesh(), object=_OpsObject(), curve=_Unsupported("bpy.ops.curve"),
                                    surface=_Unsupported("bpy.ops.surface"), wm=_Unsupported("bpy.ops.wm"),
                                    transform=_OpsTransform(),
                                    outliner=_Unsupported("bpy.ops.outliner"))
    data = types.SimpleNamespace(objects=_ObjCollection(), meshes=_DataColl("meshes"),
                                 materials=_DataColl("materials"), textures=_DataColl("textures"),
                                 curves=_DataColl("curves"), node_groups=_DataColl("node_groups"),
                                 images=_DataColl("images"), collections=_Unsupported("bpy.data.collections"),
                                 lights=_DataColl("lights"), cameras=_DataColl("cameras"))
    bpy.data = data
    bpy.context = _Context()
    bpy.types = _Unsupported("bpy.types")
    bpy.props = _Unsupported("bpy.props")
    bpy.app = types.SimpleNamespace(version=(5, 0, 0), version_string="5.0.0", handlers=_Unsupported("bpy.app.handlers"))
    return bpy


# ---------------------------------------------------------------------------------------------- ghép chương trình
_STEM = re.compile(r"(\.\d{3}|_\d+)$")


def emit(ctx: Context, max_parts: int = 24):
    """Object hiển thị → khối Forma (mỗi object một bộ phận; quá nhiều thì gộp theo tên gốc)."""
    objs = [o for o in SCENE.live() if not o.hide_render and o.display_type not in ("WIRE", "BOUNDS")]
    if not objs:
        raise CompileError("không có object hiển thị")
    names = [o.name for o in objs]
    if len(set(names)) > max_parts:
        names = [_STEM.sub("", n) for n in names]
    for o, n in zip(objs, names):
        ctx.set_block(n)
        m = o.data.materials[0] if o.data.materials else None
        col = m.rgb() if isinstance(m, Material) else (0.91, 0.91, 0.91)   # xám mặc định 0.8 tuyến tính
        ctx.add(o.world_expr(), col, m.kind() if isinstance(m, Material) else "plastic")


def compile_bpy(src: str) -> dict:
    global CTX
    from compile.driver import _run
    ctx = Context()
    CTX = ctx
    bpy = make_bpy()
    try:
        _run(src, ctx, {"bpy": bpy, "mathutils": mathutils, "bmesh": _Unsupported("bmesh")})  # import bmesh suông thì được
        emit(ctx)
        code, parts = ctx.program()
        return {"ok": True, "code": code, "parts": parts, "source": "bpy", "error": None,
                "warnings": ctx.warnings}
    except CompileError as e:
        return {"ok": False, "code": None, "error": f"UNSUPPORTED: {e}", "source": "bpy"}
    except Exception as e:
        return {"ok": False, "code": None, "error": f"{type(e).__name__}: {str(e)[:300]}", "source": "bpy"}
    finally:
        CTX = None
