"""Khối dựng chung cho trình biên dịch → Forma-Pipe: định dạng số, hình (Shape) dưới dạng biểu thức Forma, truy vấn
hộp bao bằng chính lõi Forma, ghép chương trình cuối.

Một Shape = một biểu thức Forma đặt ở toạ độ thế giới (đã xoay/dời), màu giữ riêng để luôn gắn ở cuối chuỗi pipe
(mặt cắt do cut() tạo ra mang màu của hình bị cắt). Chương trình:
    <bộ phận> = <hình 1> | add(<hình 2>) ...      (một dòng mỗi bộ phận, theo thứ tự xuất hiện)
    model = <bộ phận 1> | add(<bộ phận 2>) ...    (phần gán cuối = thứ được xuất/render)
"""
from __future__ import annotations

import math
import re

import numpy as np


class CompileError(Exception):
    """Không dịch được (API chưa hỗ trợ / tham số sai). msg ngắn, có tên API."""


def F(x, nd: int = 3) -> str:
    x = float(x)
    if not math.isfinite(x):
        raise CompileError(f"số không hữu hạn: {x}")
    s = f"{x:.{nd}f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def T(xs, nd: int = 3) -> str:
    return "(" + ", ".join(F(x, nd) for x in xs) + ")"


def PL(pts, nd: int = 3) -> str:
    return "[" + ", ".join(T(p, nd) for p in pts) + "]"


def ident(name: str, used: set) -> str:
    s = re.sub(r"[^A-Za-z0-9_]", "_", str(name or "part")).strip("_").lower() or "part"
    if s[0].isdigit():
        s = "p_" + s
    if s in RESERVED:
        s += "_part"
    base, k = s, 2
    while s in used:
        s = f"{base}_{k}"
        k += 1
    used.add(s)
    return s


RESERVED = {"box", "cyl", "cylinder", "cone", "sphere", "torus", "revolve", "tube", "loft", "sweep", "pipe", "add", "cut",
            "intersect", "move", "rot", "scale", "mirror", "array", "radial", "color", "mat", "x", "y", "z", "all", "top",
            "bottom", "sides", "side", "min", "max", "center", "pi", "true", "false", "on", "align", "shell",
            "bevel", "subsurf", "extrude", "inset", "text", "thread", "helix", "union", "sub", "diff", "rim", "sharp",
            "front", "back", "left", "right", "mid", "boundary", "vertical", "horizontal", "frustum", "prism", "deg",
            "rad", "sin", "cos", "sqrt", "abs", "asin", "acos", "del", "section", "clearance", "checkpoint", "rollback",
            "undo", "material", "translate", "rotate", "place_on", "align_z0", "pattern_linear", "pattern_radial",
            "subdiv", "hollow_cyl", "arc_tube", "extrude2d", "text3d"}


# ---------------------------------------------------------------------------------------------- xoay
def euler_matrix(rot_deg) -> np.ndarray:
    """Euler XYZ (độ) kiểu Blender/Forma: R = Rz · Ry · Rx."""
    rx, ry, rz = (math.radians(float(a)) for a in rot_deg)
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def matrix_euler(R: np.ndarray):
    """Ngược của euler_matrix (độ)."""
    sy = -R[2, 0]
    if abs(sy) < 1 - 1e-9:
        ry = math.asin(max(-1.0, min(1.0, sy)))
        rx = math.atan2(R[2, 1], R[2, 2])
        rz = math.atan2(R[1, 0], R[0, 0])
    else:  # gimbal lock
        ry = math.copysign(math.pi / 2, sy)
        rx = math.atan2(-R[1, 2], R[1, 1])
        rz = 0.0
    return tuple(math.degrees(a) for a in (rx, ry, rz))


def align_z(d):
    """rot (độ) đưa trục +Z về hướng d."""
    d = np.asarray(d, float)
    L = np.linalg.norm(d)
    if L < 1e-12:
        return (0.0, 0.0, 0.0)
    d = d / L
    ry = math.degrees(math.atan2(math.hypot(d[0], d[1]), d[2]))
    rz = math.degrees(math.atan2(d[1], d[0])) if math.hypot(d[0], d[1]) > 1e-9 else 0.0
    return (0.0, ry, rz)


def is_zero(v, eps=1e-9):
    return all(abs(float(a)) < eps for a in v)


# ---------------------------------------------------------------------------------------------- rút gọn
_AT_TAIL = re.compile(r"^(.*), at=\(([^()]*)\)\)$", re.S)
_MOVE_TAIL = re.compile(r"^(.*) \| move\(([^()]*)\)$", re.S)


def _split_pos(e: str):
    """Tách vị trí cuối biểu thức: (chữ ký không vị trí, (x, y, z)) hoặc (e, None)."""
    if " | " not in e:
        m = _AT_TAIL.match(e)
        if m:
            return m.group(1) + ")", tuple(float(x) for x in m.group(2).split(","))
        return e, None
    m = _MOVE_TAIL.match(e)
    if m and " | add(" not in m.group(1):
        return m.group(1), tuple(float(x) for x in m.group(2).split(","))
    return e, None


def compact_union(exprs, min_rep: int = 3) -> str:
    """Hợp các biểu thức; hình giống hệt nhau chỉ khác vị trí (>= min_rep lần) → add(hình, at=[...])."""
    exprs = [e for e in exprs if e]
    if not exprs:
        return ""
    items = [_split_pos(e) for e in exprs]
    count: dict = {}
    for sig, pos in items:
        if pos is not None:
            count[sig] = count.get(sig, 0) + 1
    out, done = [], set()
    for (sig, pos), e in zip(items, exprs):
        if pos is not None and count.get(sig, 0) >= min_rep:
            if sig in done:
                continue
            done.add(sig)
            ps = [p for s2, p in items if s2 == sig]
            if not out:
                out.append(_with_pos(sig, ps[0]))
                ps = ps[1:]
            out.append(f"add({sig}, at={PL(ps)})")
        else:
            out.append(e if not out else f"add({e})")
    return out[0] + "".join(f" | {x}" for x in out[1:])


def _with_pos(sig, p):
    if " | " not in sig and sig.endswith(")"):
        return sig[:-1] + f", at={T(p)})"
    return f"{sig} | move{T(p)}"


# ---------------------------------------------------------------------------------------------- hình
KW_PRIMS = ("box(", "cyl(", "cone(", "sphere(", "torus(")   # nhận kwargs rot=/at=
_PRIM_CALL = re.compile(r"(box|cyl|cone|sphere)\((.*)\)", re.S)


def _split_args(s: str) -> list:
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def _fold_scale(expr: str, op: str):
    """`box(a, b, c, at=p) | scale(x, y, z)` → `box(a·x, b·y, c·z, at=p·s)` (scale quanh gốc nên at cũng nhân);
    cyl/cone khi x = y, sphere khi đều. None nếu không gộp được (giữ `| scale(...)`)."""
    ms = re.fullmatch(r"scale\(([^()]*)\)", op)
    if not ms or " | " in expr:
        return None
    m = _PRIM_CALL.fullmatch(expr)
    if not m:
        return None
    try:
        s = [float(x) for x in ms.group(1).split(",")]
    except ValueError:
        return None
    s = s * 3 if len(s) == 1 else s
    if len(s) != 3 or min(s) <= 0:
        return None
    kind, args = m.group(1), _split_args(m.group(2))
    pos = [a for a in args if "=" not in a]
    kws = [a for a in args if "=" in a]
    if any(not re.match(r"(segs|at)\s*=", k) for k in kws):
        return None                       # rot=/axis=/z0=... đổi trục → không gộp
    try:
        v = [float(x) for x in pos]
    except ValueError:
        return None
    x, y, z = s
    if kind == "box" and len(v) == 3:
        v = [v[0] * x, v[1] * y, v[2] * z]
    elif kind == "cyl" and len(v) == 2 and abs(x - y) < 1e-9:
        v = [v[0] * x, v[1] * z]
    elif kind == "cone" and len(v) == 3 and abs(x - y) < 1e-9:
        v = [v[0] * x, v[1] * x, v[2] * z]
    elif kind == "sphere" and len(v) == 1 and abs(x - y) < 1e-9 and abs(y - z) < 1e-9:
        v = [v[0] * x]
    else:
        return None
    new_kws = []
    for k in kws:
        a = re.fullmatch(r"at\s*=\s*\(([^()]*)\)", k)
        if a:
            p = [float(t) * f for t, f in zip(a.group(1).split(","), s)]
            if not is_zero(p, 5e-4):
                new_kws.append(f"at={T(p)}")
        else:
            new_kws.append(k)
    return f"{kind}(" + ", ".join([F(t) for t in v] + new_kws) + ")"


def _split_pipes(e: str) -> list:
    out, depth, cur, i = [], 0, "", 0
    while i < len(e):
        ch = e[i]
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if depth == 0 and e.startswith(" | ", i):
            out.append(cur)
            cur, i = "", i + 3
            continue
        cur += ch
        i += 1
    out.append(cur)
    return out


def _fold_move(prim: str, op: str):
    m = re.fullmatch(r"move\(([^()]*)\)", op)
    pm = _PRIM_CALL.fullmatch(prim)
    if not m or not pm:
        return None
    d = [float(x) for x in m.group(1).split(",")]
    a = re.search(r", at=\(([^()]*)\)\)$", prim)
    if a:
        at = [float(x) + y for x, y in zip(a.group(1).split(","), d)]
        return prim[:a.start()] + (f", at={T(at)})" if not is_zero(at, 5e-4) else ")")
    if re.search(r"\bat\s*=", prim):
        return None
    return prim[:-1] + f", at={T(d)})"


def simplify_expr(e: str) -> str:
    """Rút gọn kiểu người viết: `box(2, 2, 2) | scale(1.5, 1, 0.1) | move(0, 1, 0)` → `box(3, 2, 0.2, at=(0, 1, 0))`;
    áp đệ quy vào `add(...)`. Chỉ gộp các op liền sau hình cơ bản; gặp op khác (rot, bevel...) thì dừng."""
    parts = _split_pipes(e)
    head, rest = parts[0], parts[1:]
    if _PRIM_CALL.fullmatch(head):
        while rest:
            new = _fold_scale(head, rest[0]) if rest[0].startswith("scale(") else _fold_move(head, rest[0])
            if new is None:
                break
            head, rest = new, rest[1:]
    out = []
    for op in rest:
        m = re.fullmatch(r"add\((.*)\)", op, re.S)
        if m and len(_split_args(m.group(1))) == 1:
            op = f"add({simplify_expr(m.group(1))})"
        out.append(op)
    return " | ".join([head] + out)


class Shape:
    """expr: biểu thức Forma (toạ độ thế giới, chưa màu). color: (r, g, b) hiển thị 0..1. block: bộ phận."""

    def __init__(self, expr: str, color, mat: str, block: str, ctx: "Context"):
        self.expr, self.color, self.mat, self.block, self.ctx = expr, tuple(color), mat, block, ctx
        self.dropped = False          # bị xoá (dao cắt, bản sao đã gộp vào mirror(x)...)
        self.mirror_x = False         # gộp bản sao đối xứng qua x = 0 → | mirror(x)

    def pipe(self, op: str):
        folded = _fold_scale(self.expr, op)
        if folded is not None:
            self.expr = folded
            return self
        m = re.fullmatch(r"move\(([^()]*)\)", op)
        if m and " | " not in self.expr and self.expr.endswith(")"):   # gộp move vào at= của hình cơ bản
            d = [float(x) for x in m.group(1).split(",")]
            a = re.search(r", at=\(([^()]*)\)\)$", self.expr)
            if a:
                at = [float(x) + y for x, y in zip(a.group(1).split(","), d)]
                self.expr = self.expr[:a.start()] + (f", at={T(at)})" if not is_zero(at, 5e-4) else ")")
            elif self.expr.startswith(KW_PRIMS):
                self.expr = self.expr[:-1] + f", at={T(d)})"
            else:
                self.expr = f"{self.expr} | {op}"
            return self
        # hai move / hai rot liền nhau → gộp (move(a) | move(b) = move(a+b); rot(a) | rot(b) = rot của Rb·Ra)
        last = re.search(r" \| (move|rot)\(([^()]*)\)$", self.expr)
        m2 = re.fullmatch(r"(move|rot)\(([^()]*)\)", op)
        if last and m2 and last.group(1) == m2.group(1):
            a = [float(x) for x in last.group(2).split(",")]
            b = [float(x) for x in m2.group(2).split(",")]
            head = self.expr[:last.start()]
            if m2.group(1) == "move":
                v = [x + y for x, y in zip(a, b)]
                self.expr = head if is_zero(v, 5e-5) else f"{head} | move{T(v, 4)}"
            else:
                R = euler_matrix(b) @ euler_matrix(a)
                self.expr = head if np.allclose(R, np.eye(3), atol=1e-9) else f"{head} | rot{T(matrix_euler(R))}"
            return self
        self.expr = f"{self.expr} | {op}"
        return self

    def full(self, with_color=True) -> str:
        e = self.expr + (" | mirror(x)" if self.mirror_x else "")
        if with_color:
            e += " | " + color_op(self.color, self.mat)
        return e

    def bbox(self):
        return self.ctx.bbox(self.full(False))


def color_op(rgb, mat: str = "plastic") -> str:
    c = T(rgb, 2)
    if mat == "metal":
        return f'mat("metal", color={c}, metallic=0.9, roughness=0.3)'
    if mat == "smooth":
        return f'mat("smooth", color={c}, metallic=0, roughness=0.25)'
    return f"color{c}"


def _split_union_terms(expr: str) -> list[str] | None:
    """Split pure top-level `a | add(b) | add(c)` chains so bbox() avoids evaluating multi-part CSGs."""
    stages, buf, depth, quote, esc = [], [], 0, "", False
    for ch in expr:
        if esc:
            esc = False
        elif quote:
            if ch == "\\":
                esc = True
            elif ch == quote:
                quote = ""
        elif ch in ("'", '"'):
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth < 0:
                return None
        elif ch == "|" and depth == 0:
            stages.append("".join(buf).strip())
            buf = []
            continue
        buf.append(ch)
    if quote or depth != 0:
        return None
    stages.append("".join(buf).strip())
    if len(stages) <= 1 or not stages[0]:
        return None
    inners = []
    for st in stages[1:]:
        if not (st.startswith("add(") and st.endswith(")")):
            return None
        inner = st[4:-1].strip()
        if not inner:
            return None
        d, q, e = 0, "", False
        for c in inner:
            if e:
                e = False
            elif q:
                if c == "\\":
                    e = True
                elif c == q:
                    q = ""
            elif c in ("'", '"'):
                q = c
            elif c in "([{":
                d += 1
            elif c in ")]}":
                d -= 1
                if d < 0:
                    return None
            elif c == "," and d == 0:
                return None
        if q or d != 0:
            return None
        inners.append(inner)
    return [stages[0], *inners]


class Context:
    """Trạng thái một lần biên dịch: danh sách hình theo thứ tự, bộ phận hiện tại, phiên Forma để đo hộp bao."""

    def __init__(self):
        self.shapes: list[Shape] = []
        self.block = "body"
        self.blocks: list[str] = []
        self._bb_cache: dict[str, tuple] = {}
        self._sess = None
        self._nq = 0
        self.warnings: list[str] = []
        self.final_ops: list[str] = []     # op áp cho cả mô hình (vd align_z0(0))

    def set_block(self, name: str):
        self.block = name
        if name not in self.blocks:
            self.blocks.append(name)

    def add(self, expr: str, color, mat="plastic") -> Shape:
        if self.block not in self.blocks:
            self.blocks.append(self.block)
        s = Shape(simplify_expr(expr), color, mat, self.block, self)
        self.shapes.append(s)
        return s

    def session(self):
        from env.forma import FormaSession
        if self._sess is None or self._nq > 200:
            self._sess, self._nq = FormaSession(fuel=40_000_000_000), 0
        return self._sess

    def bbox(self, expr: str):
        """(lo, hi) np.array của biểu thức, đo bằng lõi Forma (không strict: chỉ cần hình)."""
        if expr in self._bb_cache:
            return self._bb_cache[expr]
        if terms := _split_union_terms(expr):
            bbs = [self.bbox(t) for t in terms]
            r = (np.min([b[0] for b in bbs], axis=0), np.max([b[1] for b in bbs], axis=0))
            self._bb_cache[expr] = r
            return r
        from env.forma import FormaError, FormaTrap
        s = self.session()
        self._nq += 1
        try:
            o = s.eval(f"t2a_q = {expr}", strict=False)
            inv = o["parts"].get("t2a_q") or {}
        except (FormaError, FormaTrap) as e:
            self._sess = None
            raise CompileError(f"Forma không dựng được hình: {str(e)[:200]}") from None
        if "bbox_min" not in inv or not inv.get("tris", 1):
            raise CompileError(f"hình rỗng: {expr[:120]}")
        r = (np.array(inv["bbox_min"], float), np.array(inv["bbox_max"], float))
        self._bb_cache[expr] = r
        return r

    def program(self, final: str = "model", style: str = "parts") -> tuple[str, list[str]]:
        """Ghép chương trình Forma. Trả về (code, tên các bộ phận).

        style "parts" (định dạng của agent/SFT): mỗi bộ phận một khối `# @part <tên>` + một dòng gán; harness tự hợp
        các khối thành mô hình (op toàn cục như align_z0 được tính trước rồi ghi vào từng khối).
        style "single": các dòng gán + dòng cuối `model = a | add(b) ...` (Forma chuẩn, biến gán cuối được xuất)."""
        used: set = set()
        blocks = []
        for b in self.blocks:
            shs = [s for s in self.shapes if s.block == b and not s.dropped]
            if not shs:
                continue
            v = ident(b, used)
            groups = []      # hình liền nhau cùng màu + cùng mirror → một nhóm: E1 | add(E2) | mirror(x) | color
            for s in shs:
                key = (s.color, s.mat, s.mirror_x)
                if groups and groups[-1][0] == key:
                    groups[-1][1].append(s)
                else:
                    groups.append((key, [s]))
            parts = []
            for (col, mat, mir), g in groups:
                e = compact_union([x.expr for x in g])
                parts.append(e + (" | mirror(x)" if mir else "") + " | " + color_op(col, mat))
            blocks.append((v, parts[0] + "".join(f" | add({e})" for e in parts[1:])))
        if not blocks:
            raise CompileError("chương trình không tạo hình nào")
        names = [v for v, _ in blocks]
        union = names[0] + "".join(f" | add({n})" for n in names[1:])
        if style == "single":
            lines = [f"{v} = {e}" for v, e in blocks]
            fin = ident(final, used)
            lines.append(f"{fin} = {union}" + "".join(f" | {op}" for op in self.final_ops))
            return "\n".join(lines) + "\n", names
        tail = ""
        for op in self.final_ops:
            m = re.fullmatch(r"align_z0\(([-\d.e]+)\)", op)
            if not m:
                raise CompileError(f"op toàn cục {op} chưa ghi được theo bộ phận")
            lo = min(self.bbox(s.expr)[0][2] for s in self.shapes if not s.dropped)     # hộp bao của hợp = hợp các hộp bao
            dz = float(m.group(1)) - lo
            if abs(dz) > 1e-4:
                tail += f" | move(0, 0, {F(dz, 4)})"
        return "".join(f"# @part {v}\n{v} = {e}{tail}\n" for v, e in blocks), names
