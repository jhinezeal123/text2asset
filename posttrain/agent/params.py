"""Thao tác xác định trên mã nguồn (thuần Python, không cần Blender):

  find_literals   : các hằng số trong một khối + ngữ cảnh (hàm, tên tham số, vị trí) → biết số nào tinh chỉnh được
  rewrite         : ghi giá trị mới vào đúng chỗ (giữ nguyên phần còn lại của code)
  reduce_sides    : giảm số cạnh/phân đoạn khi vượt ngân sách tam giác (sửa tham số có sẵn hoặc thêm sides=)
  color_sites     : các chỗ khai báo màu + màu RGB 8-bit (sRGB) mà vật liệu sẽ có
  repair_block    : sửa lỗi cú pháp kiểu máy móc (dòng văn xuôi, dấu ```, đuôi bị cắt cụt)
  ensure_import   : thêm import còn thiếu (t2a_lib, bpy, math, bmesh, mathutils, random)

Hỗ trợ NGANG NHAU t2a_lib và bpy thuần (để harness không thiên vị thư viện — RL sẽ đẩy model về phía được giúp nhiều):
  - số trong lời gọi (location=, scale=, radius=, …) và trong phép gán (`ob.location = (…)`, `ob.scale.z = …`,
    `mod.width = …`); số đếm/độ mịn/cờ bị khoá;
  - góc: `rot=` của t2a_lib và mọi số trong radians()/math.radians() tính bằng độ; rotation/rotation_euler/Euler của
    bpy tính bằng RADIAN (Lit.rad) → bước dò đổi theo đơn vị;
  - màu bpy: tuple (r, g, b[, a]) TUYẾN TÍNH ở Base Color/diffuse_color/…default_value, đối số của hàm tên
    material/color/rgb/mat…, hoặc 4-tuple trong [0, 1] kết thúc bằng 1 → khoá khi khớp hình, khớp màu thì ghi lại
    đúng dạng tuple tuyến tính; màu t2a_lib (color="red"/"#hex"/tuple sRGB) giữ như cũ;
  - độ mịn bpy: vertices/segments/ring_count/major_segments/minor_segments (×0.5), subdivisions (−1), phép gán
    .levels/.render_levels (−1), .segments của bevel (×0.5), primitive_*_add dùng mặc định thì thêm tham số.
"""
from __future__ import annotations

import ast
import math
import os
import re
from dataclasses import dataclass

LIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib", "t2a_lib.py")

# tham số không bao giờ tinh chỉnh liên tục (số đếm, độ mịn, màu, cờ)
FROZEN_KW = {"sides", "segments", "ring_sides", "vertices", "u_segments", "v_segments", "ring_count", "resolution",
             "count", "n", "seg", "subdivisions", "levels", "render_levels", "iterations", "cuts", "number_cuts",
             "steps", "seed", "color", "pattern_color", "base", "belly", "mat", "name", "mirror", "smooth", "axis",
             "cap", "fingers", "index", "size_px", "major_segments", "minor_segments", "resolution_u",
             "bevel_resolution", "render_resolution_u", "align", "fill_type", "type", "mode", "operation",
             "use_auto_smooth", "end_fill_type", "count", "offset_u"}
FROZEN_CALLS = {"range", "enumerate", "int", "len", "round", "zip", "print", "chr", "ord", "str", "hex"}
COUNT_ARGS = {"array": {1}, "ring": {1}, "star": {0}, "ngon": {0}, "circle": {1}, "rect": {3}}
GEOM_KW = {"size", "at", "radius", "thickness", "depth", "location", "scale", "dimensions", "pos", "position",
           "offset", "step", "center", "radius1", "radius2", "length", "height", "width", "major_radius",
           "minor_radius", "extrude", "co", "value", "factor", "strength", "relative_offset_displace",
           "constant_offset_displace"}
# đối số theo vị trí mang kích thước/toạ độ của các hàm t2a_lib (số nguyên ở đây vẫn được khớp)
GEOM_ARGS = {"box": {0, 1}, "wedge": {0, 1}, "cylinder": {0, 1}, "cone": {0, 1}, "sphere": {0, 1}, "torus": {0, 1, 2},
             "lathe": {0, 1}, "extrude": {0, 1, 2}, "capsule": {0, 1, 2}, "tube": {0, 1}, "move": {0, 1, 2},
             "copy": {0, 1, 2}, "scale": {0}, "rect": {0, 1, 2}, "circle": {0}, "star": {1, 2}, "ngon": {1},
             "loft": {0}, "sweep": {0, 1}, "hull": {0}, "taper": {1}}
# đối số vị trí là góc (độ) của các hàm biến dạng
ANGLE_ARGS = {"bend": {1}, "twist": {1}}
# đối số vị trí không bao giờ tinh chỉnh: đỉnh/mặt của mesh() (thường rất nhiều số; chỉ khớp at=/rot=)
FROZEN_ARGS = {"mesh": {0, 1}}
ANGLE_KW = {"rot", "rotation", "rotation_euler", "angle", "curl", "sweep"}
SIDES_KW = {"sides": 6, "segments": 6, "vertices": 6, "u_segments": 6, "ring_sides": 4, "v_segments": 4,
            "ring_count": 4, "resolution": 4, "major_segments": 8, "minor_segments": 4}
SIDES_DEFAULT = {"cylinder": [("sides", 16)], "cone": [("sides", 16)], "sphere": [("segments", 16)],
                 "torus": [("sides", 20)], "lathe": [("sides", 16)], "capsule": [("sides", 12)], "tube": [("sides", 8)],
                 "loft": [("sides", 12)],
                 # bpy: mặc định của primitive (32 cạnh…) → thêm tham số đã giảm
                 "primitive_uv_sphere_add": [("segments", 32), ("ring_count", 16)],
                 "primitive_cylinder_add": [("vertices", 32)], "primitive_cone_add": [("vertices", 32)],
                 "primitive_circle_add": [("vertices", 32)],
                 "primitive_torus_add": [("major_segments", 48), ("minor_segments", 12)]}
# bpy: số nguyên giảm bằng phép trừ (mức chia nhỏ), (sàn)
STEP_DOWN = {"subdivisions": 1, "levels": 0, "render_levels": 0}
# bpy: thuộc tính gán trực tiếp → (cách giảm, sàn): "half" nhân 0.5, "dec" trừ 1
ASSIGN_SIDES = {"levels": ("dec", 0), "render_levels": ("dec", 0), "segments": ("half", 1), "resolution_u": ("half", 2),
                "bevel_resolution": ("half", 0), "render_resolution_u": ("half", 2), "vertices": ("half", 6)}
# bpy: thuộc tính/khoá mang màu hoặc thông số vật liệu → khoá khi khớp hình
COLOR_ATTRS = {"default_value", "diffuse_color", "color", "base_color", "emission_color", "specular_color"}
COLOR_FUNC = re.compile(r"(?i)(material|colou?r|rgba?|^mat$|^mat_|_mat$|^make_mat|^new_mat|paint|shader)")
# bpy: góc tính bằng radian (trừ khi nằm trong radians())
RAD_KW = {"rotation", "rotation_euler", "angle"}
RAD_FUNCS = {"Euler"}
XYZ = {"x", "y", "z", "w"}
_T2A_FUNCS = None


def t2a_funcs() -> set:
    """Tên hàm công khai của t2a_lib (để biết lời gọi nào theo quy ước của thư viện: rot= theo độ, màu sRGB)."""
    global _T2A_FUNCS
    if _T2A_FUNCS is None:
        try:
            tree = ast.parse(open(LIB, encoding="utf-8").read())
            _T2A_FUNCS = {n.name for n in tree.body if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")}
        except OSError:
            _T2A_FUNCS = set(GEOM_ARGS) | {"paint", "get", "array", "ring", "mirror", "cut", "bend", "twist", "mesh"}
    return _T2A_FUNCS


def _assign_attr(node) -> str | None:
    """Tên thuộc tính đích của phép gán: ob.scale → scale, ob.location.z → location, ob.location[2] → location,
    p.inputs["Roughness"].default_value → default_value; biến thường → None."""
    t = node
    if isinstance(t, ast.Subscript):
        t = t.value
    if isinstance(t, ast.Attribute):
        if t.attr in XYZ and isinstance(t.value, ast.Attribute):
            return t.value.attr
        return t.attr
    return None


def _is_color_tuple(n) -> bool:
    if not isinstance(n, (ast.Tuple, ast.List)) or len(n.elts) not in (3, 4):
        return False
    vals = [_num(e) for e in n.elts]
    return all(v is not None and 0 <= v <= 1 for v in vals)


@dataclass(eq=False)
class Lit:
    line: int          # 1-based
    col: int           # vị trí ký tự (không phải byte)
    end_line: int
    end_col: int
    value: float
    is_int: bool
    func: str | None   # hàm gần nhất bao quanh
    kw: str | None     # tên tham số keyword gần nhất bao quanh
    argpos: int | None
    angle: bool
    frozen: bool
    rad: bool = False  # góc tính bằng radian (bpy) — bước dò phải đổi đơn vị

    @property
    def key(self):
        return (self.line, self.col)


def _func_name(call: ast.Call) -> str | None:
    f = call.func
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        return f.attr
    return None


def _char_col(lines_b: list, line: int, col: int) -> int:
    return len(lines_b[line - 1][:col].decode("utf-8", "replace"))


def _num(node):
    """Giá trị số của Constant hoặc -Constant (không tính bool)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if (isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd))
            and isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float))
            and not isinstance(node.operand.value, bool)):
        return -node.operand.value if isinstance(node.op, ast.USub) else node.operand.value
    return None


def _parents(tree):
    par = {}
    for n in ast.walk(tree):
        for c in ast.iter_child_nodes(n):
            par[c] = n
    return par


def find_literals(code: str) -> list:
    """Mọi hằng số (kể cả số âm) trong code, kèm ngữ cảnh và cờ frozen (không nên tinh chỉnh)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    par = _parents(tree)
    lines_b = [l.encode("utf-8") for l in code.splitlines(keepends=True)] or [b""]
    out, seen = [], set()
    for node in ast.walk(tree):
        v = _num(node)
        if v is None or id(node) in seen:
            continue
        if isinstance(node, ast.UnaryOp):
            seen.add(id(node.operand))
        elif isinstance(par.get(node), ast.UnaryOp) and _num(par[node]) is not None:
            continue  # số dương bên trong -x: đã tính ở nút UnaryOp
        func = kw = argpos = top_arg = None
        in_frozen_call = in_subscript = in_radians = in_color = False
        kw_func = None  # hàm sở hữu keyword kw
        child, p = node, par.get(node)
        while p is not None:
            if isinstance(p, ast.keyword) and kw is None and func is None:
                kw = p.arg
            if isinstance(p, ast.Subscript) and child is not p.value:
                in_subscript = True
            if isinstance(p, ast.Call):
                name = _func_name(p)
                if func is None:
                    func = name
                    if child in p.args:
                        argpos = top_arg = p.args.index(child)
                if kw is not None and kw_func is None:
                    kw_func = name
                if name in FROZEN_CALLS:
                    in_frozen_call = True
                if name == "radians":
                    in_radians = True
                if name and COLOR_FUNC.search(name):
                    in_color = True
            if _is_color_tuple(p) and len(p.elts) == 4 and _num(p.elts[3]) == 1:
                in_color = True  # (r, g, b, 1) của bpy
            if isinstance(p, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                tgt = p.targets[0] if isinstance(p, ast.Assign) else p.target
                at = _assign_attr(tgt)
                if at in COLOR_ATTRS:
                    in_color = True
                if kw is None and func is None and at is not None:
                    kw = at  # ob.scale = (…), mod.width = …: coi tên thuộc tính như tên tham số
                break
            child, p = p, par.get(p)
        is_int = isinstance(v, int)
        t2a_call = (kw_func or func) in t2a_funcs()
        angle = kw in ANGLE_KW or func == "radians" or in_radians or func in RAD_FUNCS or (
            kw is None and top_arg in ANGLE_ARGS.get(func, ()))
        rad = angle and not in_radians and func != "radians" and not t2a_call and (kw in RAD_KW or func in RAD_FUNCS)
        frozen = (v == 0 or in_frozen_call or in_subscript or in_color or kw in FROZEN_KW
                  or (kw is None and top_arg in FROZEN_ARGS.get(func, ()))
                  or (func in COUNT_ARGS and argpos in COUNT_ARGS[func] and kw is None)
                  or (is_int and kw not in GEOM_KW and not angle
                      and not (kw is None and func in GEOM_ARGS and top_arg in GEOM_ARGS[func])))
        out.append(Lit(node.lineno, _char_col(lines_b, node.lineno, node.col_offset), node.end_lineno,
                       _char_col(lines_b, node.end_lineno, node.end_col_offset), float(v), is_int, func, kw, argpos,
                       angle, frozen, rad))
    out.sort(key=lambda l: (l.line, l.col))
    return out


def fmt(v: float, was_int: bool = False) -> str:
    s = f"{v:.3f}".rstrip("0").rstrip(".")
    if s in ("-0", ""):
        s = "0"
    if "." not in s and not was_int:
        s += ".0"
    return s


def _splice(code: str, edits: list) -> str:
    """edits: [(line, col, end_line, end_col, text)] (1-based dòng, cột ký tự). Áp từ cuối lên."""
    lines = code.splitlines(keepends=True)
    for line, col, eline, ecol, text in sorted(edits, key=lambda e: (e[0], e[1]), reverse=True):
        if line == eline:
            s = lines[line - 1]
            lines[line - 1] = s[:col] + text + s[ecol:]
        else:
            head, tail = lines[line - 1][:col], lines[eline - 1][ecol:]
            lines[line - 1:eline] = [head + text + tail]
    return "".join(lines)


def rewrite(code: str, values: dict) -> str:
    """values: {Lit: giá trị mới}."""
    return _splice(code, [(l.line, l.col, l.end_line, l.end_col, fmt(v, l.is_int and float(v).is_integer()))
                          for l, v in values.items()])


# ---------------------------------------------------------------------------------------------- ngân sách tam giác
def reduce_sides(code: str, factor: float = 0.5) -> tuple:
    """Giảm độ mịn: tham số sides/segments… có sẵn nhân factor (có sàn), lời gọi t2a_lib dùng mặc định thì thêm tham số.
    Trả về (code mới, số chỗ đã sửa)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code, 0
    lines_b = [l.encode("utf-8") for l in code.splitlines(keepends=True)]
    lines = code.splitlines(keepends=True)
    edits = []

    def put(vnode, nv):
        c0 = _char_col(lines_b, vnode.lineno, vnode.col_offset)
        c1 = _char_col(lines_b, vnode.end_lineno, vnode.end_col_offset)
        edits.append((vnode.lineno, c0, vnode.end_lineno, c1, str(nv)))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            at = _assign_attr(node.targets[0])
            v = _num(node.value)
            if at in ASSIGN_SIDES and isinstance(v, int):  # mod.levels = 3, bev.segments = 4, …
                how, floor = ASSIGN_SIDES[at]
                nv = max(floor, v - 1 if how == "dec" else int(round(v * factor)))
                if nv < v:
                    put(node.value, nv)
            continue
        if not isinstance(node, ast.Call):
            continue
        name = _func_name(node)
        has = set()
        for k in node.keywords:
            v = _num(k.value)
            if k.arg in SIDES_KW:
                has.add(k.arg)
                if isinstance(v, int):
                    nv = max(SIDES_KW[k.arg], int(round(v * factor)))
                    if nv < v:
                        put(k.value, nv)
            elif k.arg in STEP_DOWN and isinstance(v, int) and v - 1 >= STEP_DOWN[k.arg]:
                put(k.value, v - 1)
        if name in SIDES_DEFAULT and not any(k.arg is None for k in node.keywords):
            add = [(kwn, max(SIDES_KW[kwn], int(round(dv * factor)))) for kwn, dv in SIDES_DEFAULT[name]
                   if kwn not in has]
            if add:
                el = node.end_lineno
                ec = _char_col(lines_b, el, node.end_col_offset) - 1  # vị trí dấu ')'
                before = "".join(lines[:el - 1]) + lines[el - 1][:ec]
                sep = "" if before.rstrip().endswith("(") else " " if before.rstrip().endswith(",") else ", "
                edits.append((el, ec, el, ec, sep + ", ".join(f"{k}={v}" for k, v in add)))
    return (_splice(code, edits), len(edits)) if edits else (code, 0)


# ---------------------------------------------------------------------------------------------- màu
_COLORS = None


def lib_colors() -> dict:
    global _COLORS
    if _COLORS is None:
        tree = ast.parse(open(LIB, encoding="utf-8").read())
        _COLORS = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                       and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "COLORS")
    return _COLORS


def resolve_color(v) -> tuple | None:
    """Như t2a_lib._rgb nhưng trả về RGB 8-bit (khớp tên vật liệu t2a_rrggbb_mat); None nếu không hiểu."""
    if isinstance(v, str):
        s = v.strip().lower()
        s = lib_colors().get(s, lib_colors().get(s.replace("_", " "), s))
        if re.fullmatch(r"#[0-9a-f]{6}", s):
            return tuple(int(s[i:i + 2], 16) for i in (1, 3, 5))
        return None
    try:
        c = [float(x) for x in v][:3]
    except (TypeError, ValueError):
        return None
    if len(c) != 3:
        return None
    if max(c) > 1.0:
        c = [x / 255.0 for x in c]
    return tuple(int(round(min(1.0, max(0.0, x)) * 255)) for x in c)


def lin_to_srgb8(c) -> tuple:
    """Màu tuyến tính (Blender) → sRGB 8-bit, giống harness._lin_to_hex (OETF của view transform Standard)."""
    out = []
    for x in list(c)[:3]:
        x = min(1.0, max(0.0, float(x)))
        x = x * 12.92 if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055
        out.append(int(round(max(0.0, min(1.0, x)) * 255)))
    return tuple(out)


def srgb8_to_lin(rgb) -> tuple:
    out = []
    for v in rgb:
        c = v / 255.0
        out.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    return tuple(out)


def color_sites(code: str) -> list:
    """[(line, col, end_line, end_col, rgb8 sRGB, kind)] — kind "t2a": tham số color=… / paint(part, color) của
    t2a_lib (tên, "#hex" hoặc tuple sRGB); kind "lin": tuple màu TUYẾN TÍNH của bpy (Base Color, diffuse_color,
    đối số của hàm material/color…, hoặc (r, g, b, 1))."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    lines_b = [l.encode("utf-8") for l in code.splitlines(keepends=True)]
    t2a = t2a_funcs()
    roots, lin = [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _func_name(node)
            lib_call = name in t2a
            for k in node.keywords:
                if k.arg == "color" and lib_call:
                    roots.append(k.value)
                elif k.arg in COLOR_ATTRS or (name and COLOR_FUNC.search(name)):
                    lin.append(k.value)
            if name == "paint" and len(node.args) >= 2:
                roots.append(node.args[1])
            elif name and COLOR_FUNC.search(name) and not lib_call:
                lin += list(node.args)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            tgt = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if _assign_attr(tgt) in COLOR_ATTRS and node.value is not None:
                lin.append(node.value)
        if _is_color_tuple(node) and len(node.elts) == 4 and _num(node.elts[3]) == 1:
            lin.append(node)
    out, seen = [], set()

    def add(n, rgb, kind):
        if rgb is None or id(n) in seen:
            return
        seen.add(id(n))
        out.append((n.lineno, _char_col(lines_b, n.lineno, n.col_offset), n.end_lineno,
                    _char_col(lines_b, n.end_lineno, n.end_col_offset), rgb, kind))
    for r in roots:
        for n in ast.walk(r):
            if isinstance(n, ast.Constant) and isinstance(n.value, str):
                add(n, resolve_color(n.value), "t2a")
            elif isinstance(n, (ast.Tuple, ast.List)):
                vals = [_num(e) for e in n.elts]
                if len(vals) in (3, 4) and all(x is not None for x in vals):
                    add(n, resolve_color(vals), "t2a")
    for r in lin:
        for n in ast.walk(r):
            if _is_color_tuple(n):
                add(n, lin_to_srgb8([_num(e) for e in n.elts]), "lin")
    out.sort(key=lambda x: (x[0], x[1]))
    return out


def _match(rgb, mapping, tol=1):
    for k, v in mapping.items():
        if max(abs(a - b) for a, b in zip(rgb, k)) <= tol:
            return v
    return None


def recolor(code: str, mapping: dict) -> tuple:
    """mapping: {rgb8 cũ (sRGB): '#rrggbb' mới} → (code mới, số chỗ đã đổi). Màu t2a_lib ghi thành "#hex"; tuple
    tuyến tính của bpy ghi lại thành tuple tuyến tính (giữ phần tử alpha nếu có). Khớp màu cũ sai lệch ≤ 1."""
    edits = []
    for l, c, el, ec, rgb, kind in color_sites(code):
        new = _match(rgb, mapping)
        if new is None:
            continue
        if kind == "t2a":
            edits.append((l, c, el, ec, f'"{new}"'))
            continue
        lin = srgb8_to_lin(tuple(int(new[i:i + 2], 16) for i in (1, 3, 5)))
        old = code.splitlines()[l - 1][c:ec] if l == el else ""
        alpha = ""
        try:
            node = ast.parse(old, mode="eval").body if old else None
            if isinstance(node, (ast.Tuple, ast.List)) and len(node.elts) == 4:
                alpha = ", " + ast.unparse(node.elts[3])
        except SyntaxError:
            pass
        open_, close = ("[", "]") if old.startswith("[") else ("(", ")")
        edits.append((l, c, el, ec, open_ + ", ".join(fmt(x) for x in lin) + alpha + close))
    return (_splice(code, edits), len(edits)) if edits else (code, 0)


# ---------------------------------------------------------------------------------------------- sửa lỗi cú pháp
_PROSE = re.compile(r"^\s*[A-Za-z][A-Za-z0-9 ,;'’\"\-]*[.!?:]?\s*$")


def _prose(line: str) -> bool:
    s = line.strip()
    return bool(s) and (s.startswith("```") or (_PROSE.match(s) is not None and len(s.split()) >= 3
                                                 and not re.match(r"^(import|from|return|pass|del|global)\b", s)))


def repair_block(text: str) -> tuple:
    """Sửa máy móc một khối: chú thích hoá dòng văn xuôi / dấu ```, cắt đuôi bị cụt (≤ 8 dòng cuối).
    Trả về (mã, ghi chú) — không sửa được thì trả nguyên văn."""
    try:
        ast.parse(text)
        return text, []
    except SyntaxError:
        pass
    lines = text.splitlines()
    notes = []
    for _ in range(12):
        try:
            ast.parse("\n".join(lines))
            return "\n".join(lines), notes
        except SyntaxError as e:
            L = (e.lineno or len(lines))
            if 1 <= L <= len(lines) and _prose(lines[L - 1]):
                notes.append(f"commented out a non-code line: {lines[L - 1].strip()[:60]!r}")
                lines[L - 1] = "# " + lines[L - 1].strip()
                continue
            break
    for k in range(1, min(8, len(lines)) + 1):  # đuôi bị cắt cụt (thiếu ngoặc đóng, dòng dở dang)
        try:
            ast.parse("\n".join(lines[:-k]))
            notes.append(f"dropped {k} unfinished line(s) at the end")
            return "\n".join(lines[:-k]), notes
        except SyntaxError:
            continue
    return text, []


PLAIN_IMPORTS = [  # (mẫu dùng, mẫu đã import, dòng import)
    (re.compile(r"\bbpy\."), re.compile(r"^\s*import\s+bpy\b|^\s*import\s+.*\bbpy\b", re.M), "import bpy"),
    (re.compile(r"\bmath\."), re.compile(r"^\s*import\s+.*\bmath\b", re.M), "import math"),
    (re.compile(r"\bbmesh\."), re.compile(r"^\s*import\s+.*\bbmesh\b", re.M), "import bmesh"),
    (re.compile(r"\brandom\."), re.compile(r"^\s*import\s+.*\brandom\b", re.M), "import random"),
    (re.compile(r"\b(Vector|Matrix|Euler|Quaternion)\s*\("),
     re.compile(r"^\s*(from\s+mathutils\s+import|import\s+mathutils)", re.M),
     "from mathutils import Vector, Matrix, Euler, Quaternion"),
]


def ensure_import(setup: str, bodies: list) -> tuple:
    """Thêm import còn thiếu vào phần mở đầu: `from t2a_lib import *` khi gọi hàm t2a_lib; `import bpy/math/bmesh/
    random` và mathutils khi dùng mà chưa import ở đâu. Trả về (setup, [dòng đã thêm])."""
    added = []
    allc = "\n".join([setup] + list(bodies))
    if "t2a_lib" not in allc:
        names = ("box", "wedge", "cylinder", "cone", "sphere", "torus", "capsule", "tube", "lathe", "extrude", "get",
                 "array", "ring", "mirror", "cut", "paint")
        pat = re.compile(r"(?<![.\w])(" + "|".join(names) + r")\s*\(")
        defined = set(re.findall(r"^\s*def\s+(\w+)", allc, re.M))
        if any(m.group(1) not in defined for b in bodies for m in pat.finditer(b)):
            added.append("from t2a_lib import *")
    for use, imp, line in PLAIN_IMPORTS:
        if use.search(allc) and not imp.search(allc):
            added.append(line)
    if not added:
        return setup, []
    return ("\n".join(added) + "\n" + setup).rstrip("\n"), added
