"""Thao tác xác định trên mã Forma-Pipe (thuần Python, không cần dựng hình):

  find_literals   : các hằng số trong một khối + ngữ cảnh (hàm, tên tham số, vị trí) → biết số nào tinh chỉnh được
  rewrite         : ghi giá trị mới vào đúng chỗ (giữ nguyên phần còn lại của code)
  reduce_sides    : giảm độ mịn khi vượt ngân sách tam giác (segs= có sẵn ×0.5 hoặc thêm segs=, subsurf(n) → n−1)
  color_sites     : các chỗ khai báo màu (color(r, g, b), mat(..., color=(r, g, b))) + màu RGB 8-bit
  recolor         : ghi màu mới vào các chỗ đó
  repair_block    : sửa lỗi cú pháp kiểu máy móc (dòng văn xuôi, dấu ```, đuôi bị cắt cụt)
  ensure_import   : Forma không có import → giữ nguyên (giữ tên hàm cho các chỗ gọi cũ)

Quy ước của Forma: màu là sRGB hiển thị 0..1; góc tính bằng độ (rot=, rot(...), start=/end= của arc_tube);
số đếm/độ mịn (segs=, levels, array/radial n, subsurf n, turns) bị khoá; số 0 bị khoá; số nguyên ở phép gán
trần (`n = 4`) bị khoá, số nguyên trong lời gọi là kích thước (box(1, 2, 1)) nên được khớp.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

FROZEN_KW = {"segs", "subdivs", "mode", "levels", "n", "turns", "crease", "open_top", "closed", "faces", "edges", "axis", "metallic",
             "roughness", "color", "holes", "name", "size_px"}
COUNT_ARG0 = {"array", "pattern_linear", "radial", "pattern_radial", "subsurf", "gear", "range"}
COLOR_CALLS = {"color", "mat"}
ANGLE_KW = {"rot", "start", "end", "angle"}
ANGLE_CALLS = {"rot"}
# lời gọi + độ mịn mặc định của Forma → thêm segs= đã giảm khi vượt ngân sách
SEGS_DEFAULT = {"cyl": 32, "cone": 32, "sphere": 32, "torus": 32, "revolve": 32, "pipe": 32, "loft": 24,
                "thread": 28}
SEGS_FLOOR = {"sphere": 8, "torus": 8, "loft": 8, "thread": 12}
SYNTAX_ERR = re.compile(r"unexpected|expected .*, got|unterminated|invalid (number|token|character)", re.I)


@dataclass(eq=False)
class Lit:
    line: int          # 1-based
    col: int           # vị trí ký tự
    end_line: int
    end_col: int
    value: float
    is_int: bool
    func: str | None   # lời gọi gần nhất bao quanh
    kw: str | None     # tên tham số keyword của lời gọi đó (đối số hiện tại)
    argpos: int | None # chỉ số đối số (vị trí) của lời gọi đó
    angle: bool
    frozen: bool
    rad: bool = False  # Forma luôn dùng độ (giữ trường cho các chỗ gọi cũ)

    @property
    def key(self):
        return (self.line, self.col)


# ---------------------------------------------------------------------------------------------- tách token
_TOK = re.compile(r"""
    (?P<comment>\#[^\n]*)
  | (?P<str>"(?:[^"\\\n]|\\.)*"?|'(?:[^'\\\n]|\\.)*'?)
  | (?P<num>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)
  | (?P<id>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<nl>\n)
  | (?P<op>==|[-+*/=(),\[\]|:<>%^.])
  | (?P<ws>[ \t\r]+)
  | (?P<other>.)
""", re.X)


def tokens(code: str):
    """[(kind, text, line, col, end_line, end_col)] (dòng 1-based, cột ký tự), bỏ khoảng trắng."""
    out, line, lstart = [], 1, 0
    for m in _TOK.finditer(code):
        k = m.lastgroup
        if k == "nl":
            out.append(("nl", "\n", line, m.start() - lstart, line, m.start() - lstart + 1))
            line, lstart = line + 1, m.end()
            continue
        if k == "ws":
            continue
        out.append((k, m.group(), line, m.start() - lstart, line, m.end() - lstart))
    return out


class _Frame:
    __slots__ = ("func", "kind", "argpos", "kw", "at_start")

    def __init__(self, func, kind):
        self.func, self.kind, self.argpos, self.kw, self.at_start = func, kind, 0, None, True


def _walk(code: str):
    """Duyệt token kèm ngăn xếp ngoặc. Sinh (token, stack, unary_minus_token | None)."""
    toks = [t for t in tokens(code) if t[0] != "comment"]
    stack: list[_Frame] = []
    prev = None
    for i, t in enumerate(toks):
        k, s = t[0], t[1]
        if k == "op" and s in "([":
            func = prev[1] if (s == "(" and prev is not None and prev[0] == "id") else None
            stack.append(_Frame(func, "call" if func else ("tuple" if s == "(" else "list")))
        elif k == "op" and s in ")]":
            if stack:
                stack.pop()
            if stack:
                stack[-1].at_start = False
        elif k == "op" and s == ",":
            if stack:
                stack[-1].argpos += 1
                stack[-1].kw, stack[-1].at_start = None, True
        elif k == "id" and stack and stack[-1].at_start and i + 1 < len(toks) and toks[i + 1][1] == "=" \
                and stack[-1].kind == "call":
            stack[-1].kw = s
        elif k == "nl" and not stack:
            pass
        else:
            if k == "num":
                neg = None
                if prev is not None and prev[1] == "-":
                    pp = toks[i - 2] if i >= 2 else None
                    if pp is None or (pp[0] in ("op", "nl") and pp[1] not in (")", "]")):
                        neg = prev
                yield t, stack, neg
            if stack and not (k == "op" and s == "="):
                stack[-1].at_start = False
        prev = t


def find_literals(code: str) -> list:
    """Mọi hằng số (kể cả số âm) trong code, kèm ngữ cảnh và cờ frozen (không nên tinh chỉnh)."""
    out = []
    for t, stack, neg in _walk(code):
        txt = t[1]
        v = float(txt)
        is_int = re.fullmatch(r"\d+", txt) is not None
        if neg is not None:
            v = -v
        call = next((f for f in reversed(stack) if f.kind == "call"), None)
        func = call.func if call else None
        kw = call.kw if call else None
        argpos = call.argpos if call else None
        calls = [f for f in stack if f.kind == "call"]
        in_color = any(f.func in COLOR_CALLS and (f.func == "color" or f.kw == "color") for f in calls)
        angle = kw in ANGLE_KW or func in ANGLE_CALLS
        frozen = (v == 0 or in_color or kw in FROZEN_KW
                  or (func in COUNT_ARG0 and argpos == 0 and kw is None)
                  or (func == "thread" and argpos == 3 and kw is None)
                  or (func in ("text3d", "inspect", "section", "clearance") and kw is None)
                  or (is_int and not stack))
        s0 = neg if neg is not None else t
        out.append(Lit(s0[2], s0[3], t[4], t[5], v, is_int, func, kw, argpos, angle, frozen))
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
def _calls(code: str):
    """[(tên, tok '(' , tok ')' , {kw: token số}, [token số đối số vị trí 0])] của mọi lời gọi."""
    toks = [t for t in tokens(code) if t[0] not in ("comment",)]
    out, stack = [], []
    for i, t in enumerate(toks):
        if t[1] == "(":
            name = toks[i - 1][1] if i and toks[i - 1][0] == "id" else None
            stack.append({"name": name, "open": t, "kw": {}, "arg0": None, "argpos": 0, "cur_kw": None, "i": i})
        elif t[1] in ("[",):
            stack.append(None)
        elif t[1] == "]":
            if stack:
                stack.pop()
        elif t[1] == ")":
            if stack:
                f = stack.pop()
                if f is not None and f["name"]:
                    f["close"] = t
                    f["prev"] = toks[i - 1]
                    out.append(f)
        elif stack and stack[-1] is not None:
            f = stack[-1]
            if t[1] == ",":
                f["argpos"] += 1
                f["cur_kw"] = None
            elif t[0] == "id" and i + 1 < len(toks) and toks[i + 1][1] == "=":
                f["cur_kw"] = t[1]
                f["kw"][t[1]] = None
            elif t[0] == "num" and toks[i - 1][1] in ("(", ",", "="):
                if f["cur_kw"] and f["kw"].get(f["cur_kw"]) is None:
                    f["kw"][f["cur_kw"]] = t
                elif f["argpos"] == 0 and f["cur_kw"] is None:
                    f["arg0"] = t
    return out


def reduce_sides(code: str, factor: float = 0.5) -> tuple:
    """Giảm độ mịn: segs= có sẵn nhân factor (có sàn), lời gọi dùng mặc định thì thêm segs=, subsurf(n) → n−1.
    Trả về (code mới, số chỗ đã sửa)."""
    edits = []
    for f in _calls(code):
        name = f["name"]
        t = f["kw"].get("segs")
        if name in SEGS_DEFAULT:
            floor = SEGS_FLOOR.get(name, 6)
            if t is not None:
                v = int(float(t[1]))
                nv = max(floor, int(round(v * factor)))
                if nv < v:
                    edits.append((t[2], t[3], t[4], t[5], str(nv)))
            elif "segs" not in f["kw"]:
                nv = max(floor, int(round(SEGS_DEFAULT[name] * factor)))
                c = f["close"]
                sep = "" if f["prev"][1] == "(" else " " if f["prev"][1] == "," else ", "
                edits.append((c[2], c[3], c[2], c[3], f"{sep}segs={nv}"))
        elif name == "subsurf":
            t = f["kw"].get("levels") or f["arg0"]
            if t is not None and int(float(t[1])) > 1:
                edits.append((t[2], t[3], t[4], t[5], str(int(float(t[1])) - 1)))
        elif name == "deform":            # biến dạng chia nhỏ lưới (mặc định 8–16 mỗi cạnh) → giảm độ chia
            t = f["kw"].get("subdivs")
            if t is not None:
                v = int(float(t[1]))
                if v > 2:
                    edits.append((t[2], t[3], t[4], t[5], str(max(2, int(round(v * factor))))))
            elif "subdivs" not in f["kw"]:
                c = f["close"]
                edits.append((c[2], c[3], c[2], c[3], ", subdivs=4"))
        elif name == "bevel":
            t = f["kw"].get("segs")
            if t is not None and int(float(t[1])) > 1:
                v = int(float(t[1]))
                edits.append((t[2], t[3], t[4], t[5], str(max(1, int(round(v * factor))))))
    return (_splice(code, edits), len(edits)) if edits else (code, 0)


# ---------------------------------------------------------------------------------------------- màu
PALETTE = {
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


def lib_colors() -> dict:
    """Bảng tên màu cơ bản (sRGB hex) dùng cho nhiễu màu / giải tên màu."""
    return PALETTE


def resolve_color(v) -> tuple | None:
    """Tên / "#hex" / tuple 0..1 hoặc 0..255 → RGB 8-bit; None nếu không hiểu."""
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


def _num_tok(toks, i):
    """Số (có thể âm) bắt đầu ở token i → (giá trị, token đầu, token cuối, i kế tiếp) hoặc None."""
    sign = 1.0
    j = i
    if j < len(toks) and toks[j][1] in "-+" and toks[j][0] == "op":
        sign = -1.0 if toks[j][1] == "-" else 1.0
        j += 1
    if j < len(toks) and toks[j][0] == "num":
        return sign * float(toks[j][1]), toks[i], toks[j], j + 1
    return None


def _triple(toks, i, close):
    """Ba số cách nhau bởi dấu phẩy bắt đầu ở i, kết thúc bằng `close` → (rgb, tok đầu, tok cuối) hoặc None."""
    vals, first, last = [], None, None
    j = i
    for k in range(3):
        r = _num_tok(toks, j)
        if r is None:
            return None
        v, a, b, j = r
        first = first or a
        last = b
        vals.append(v)
        if k < 2:
            if j >= len(toks) or toks[j][1] != ",":
                return None
            j += 1
    if j < len(toks) and toks[j][1] == ",":
        j += 1   # dấu phẩy thừa
    if j >= len(toks) or toks[j][1] != close:
        return None
    return vals, first, last


def color_sites(code: str) -> list:
    """[(line, col, end_line, end_col, rgb8, kind)] — kind "args": ba đối số của color(r, g, b);
    kind "tuple": (r, g, b) sau color= (mat(...)). Màu là sRGB hiển thị 0..1."""
    toks = [t for t in tokens(code) if t[0] not in ("comment", "nl")]
    out = []
    for i, t in enumerate(toks):
        if t[0] == "id" and t[1] == "color" and i + 1 < len(toks):
            nxt = toks[i + 1][1]
            if nxt == "(" and not (i and toks[i - 1][1] == "="):
                r = _triple(toks, i + 2, ")")
                kind = "args"
            elif nxt == "=" and i + 2 < len(toks) and toks[i + 2][1] in "([":
                r = _triple(toks, i + 3, ")" if toks[i + 2][1] == "(" else "]")
                kind = "tuple"
                if r is not None:
                    a = toks[i + 2]
                    vals, _, b = r
                    close = next(x for x in toks[toks.index(b) + 1:] if x[1] in ")]")
                    r = (vals, a, close)
            else:
                continue
            if r is None:
                continue
            vals, a, b = r
            if not all(0 <= v <= 1 for v in vals):
                continue
            out.append((a[2], a[3], b[4], b[5], tuple(int(round(v * 255)) for v in vals), kind))
    return out


def _match(rgb, mapping, tol=1):
    for k, v in mapping.items():
        if max(abs(a - b) for a, b in zip(rgb, k)) <= tol:
            return v
    return None


def recolor(code: str, mapping: dict) -> tuple:
    """mapping: {rgb8 cũ: '#rrggbb' mới} → (code mới, số chỗ đã đổi). Khớp màu cũ sai lệch ≤ 1."""
    edits = []
    for l, c, el, ec, rgb, kind in color_sites(code):
        new = _match(rgb, mapping)
        if new is None:
            continue
        vals = ", ".join(fmt(int(new[i:i + 2], 16) / 255, True) for i in (1, 3, 5))
        edits.append((l, c, el, ec, vals if kind == "args" else f"({vals})"))
    return (_splice(code, edits), len(edits)) if edits else (code, 0)


# ---------------------------------------------------------------------------------------------- sửa lỗi cú pháp
_PROSE = re.compile(r"^\s*[A-Za-z][A-Za-z0-9 ,;'’\"\-]*[.!?:]?\s*$")


def _prose(line: str) -> bool:
    s = line.strip()
    return bool(s) and (s.startswith("```") or (_PROSE.match(s) is not None and len(s.split()) >= 3
                                                 and "=" not in s and "|" not in s))


def syntax_error(code: str):
    """Lỗi cú pháp Forma (chỉ phân tích, không dựng hình) → (dòng, thông báo) hoặc None. Biến chưa định nghĩa (khối
    tham chiếu khối khác) không tính là lỗi cú pháp."""
    from env.forma import FormaError, FormaSession, FormaTrap
    global _SYN
    try:
        _SYN
    except NameError:
        _SYN = None
    if _SYN is None:
        _SYN = FormaSession(mem_mb=256, fuel=30_000_000)
    try:
        _SYN.eval(code, strict=False)
    except FormaTrap:
        return None                  # hết fuel khi dựng hình: đã qua bước phân tích
    except FormaError as e:
        msg = str(e)
        if SYNTAX_ERR.search(msg):
            m = re.search(r"line (\d+)", msg)
            return (int(m.group(1)) if m else len(code.splitlines())), msg
    return None


def repair_block(text: str) -> tuple:
    """Sửa máy móc một khối: chú thích hoá dòng văn xuôi / dấu ```, cắt đuôi bị cụt (≤ 8 dòng cuối).
    Trả về (mã, ghi chú) — không sửa được thì trả nguyên văn."""
    if syntax_error(text) is None:
        return text, []
    lines = text.splitlines()
    notes = []
    for _ in range(12):
        err = syntax_error("\n".join(lines))
        if err is None:
            return "\n".join(lines), notes
        L = err[0]
        if 1 <= L <= len(lines) and _prose(lines[L - 1]):
            notes.append(f"commented out a non-code line: {lines[L - 1].strip()[:60]!r}")
            lines[L - 1] = "# " + lines[L - 1].strip()
            continue
        break
    for k in range(1, min(8, len(lines)) + 1):  # đuôi bị cắt cụt (thiếu ngoặc đóng, dòng dở dang)
        if syntax_error("\n".join(lines[:-k])) is None:
            notes.append(f"dropped {k} unfinished line(s) at the end")
            return "\n".join(lines[:-k]), notes
    return text, []


def ensure_import(setup: str, bodies: list) -> tuple:
    """Forma không có import: giữ nguyên."""
    return setup, []
