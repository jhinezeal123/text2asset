"""Chương trình chia bộ phận và lệnh sửa của model (thuần Python, không cần Blender).

Chương trình:
    w = 0.3                        ← phần mở đầu = bộ phận "setup" (biến phụ dùng chung)
    # @part body
    body = box(...) | color(...)   ← kết quả của bộ phận = biến gán cuối trong khối
    # @part wheels
    ...

Đầu ra của model ở lượt sửa (có hoặc không có ``` bao quanh):
    # @part wheels                  ← viết lại TOÀN BỘ khối wheels (chưa có thì thêm vào cuối)
    ...
    # @delete antenna               ← xoá bộ phận
    # @revert                       ← quay về chương trình tốt nhất
    # @done                         ← kết thúc
Đầu ra không có dấu khối nào được coi là viết lại cả chương trình.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# Harness (env/harness.py) chỉ nhận dấu khối dạng chuẩn ở cột 0; phía này nhận lỏng hơn rồi ghi lại dạng chuẩn.
MARK = re.compile(r"^\s*#\s*@part\s+(.+?)\s*:?\s*$")
DELETE = re.compile(r"^\s*#\s*@delete\s+(.+?)\s*$")
DIRECTIVE = re.compile(r"^\s*#\s*@(done|revert)\b", re.I)
SETUP = "setup"


def norm_name(s: str) -> str:
    s = re.sub(r"\s+", "_", s.strip().strip("'\"`"))
    s = re.sub(r"[^A-Za-z0-9_.\-]", "", s)
    return s[:48] or "part"


def strip_fences(text: str) -> str:
    """Bỏ phần suy nghĩ và ```; nhiều khối code thì nối lại theo thứ tự (lượt sửa có thể chia nhiều khối)."""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    fence = r"```(?:python|py|forma)?[ \t]*\n(.*?)```"
    blocks = re.findall(fence, text, flags=re.S)
    if blocks:
        # lệnh điều khiển viết ngoài khối code (vd "# @delete x" sau ```) vẫn được giữ
        outside = [ln for ln in re.sub(fence, "", text, flags=re.S).splitlines()
                   if DELETE.match(ln) or DIRECTIVE.match(ln)]
        return "\n".join([b.rstrip() for b in blocks] + outside) + "\n"
    text = re.sub(r"^\s*```(?:python|py|forma)?[ \t]*\n", "", text)
    text = re.sub(r"\n```\s*$", "", text)
    if "```" in text:  # bị cắt cụt giữa khối: lấy phần sau dấu mở
        text = re.split(r"```(?:python|py|forma)?[ \t]*\n", text)[-1]
    return text.strip("\n") + "\n"


@dataclass
class Program:
    setup: str = ""
    parts: list = field(default_factory=list)   # [(tên, mã)]

    @classmethod
    def parse(cls, code: str) -> "Program":
        p, name, buf = cls(), None, []
        for ln in code.splitlines():
            m = MARK.match(ln)
            if m:
                p._put(name, buf)
                name, buf = norm_name(m.group(1)), []
            else:
                buf.append(ln)
        p._put(name, buf)
        return p

    def _put(self, name, buf):
        body = "\n".join(buf).strip("\n")
        if name is None or name == SETUP:
            self.setup = (self.setup + "\n" + body).strip("\n") if self.setup and name == SETUP else body
            return
        for i, (n, _) in enumerate(self.parts):
            if n == name:  # trùng tên trong cùng chương trình: gộp lại
                self.parts[i] = (n, (self.parts[i][1] + "\n" + body).strip("\n"))
                return
        self.parts.append((name, body))

    @property
    def names(self) -> list:
        return [n for n, _ in self.parts]

    def get(self, name: str):
        if name == SETUP:
            return self.setup
        return next((b for n, b in self.parts if n == name), None)

    def to_code(self) -> str:
        out = [self.setup.rstrip() + "\n"] if self.setup.strip() else []
        for n, b in self.parts:
            out.append(f"# @part {n}\n{b.rstrip()}\n")
        return "\n".join(out)

    def copy(self) -> "Program":
        return Program(self.setup, list(self.parts))

    def __len__(self):
        return len(self.parts)


@dataclass
class Action:
    edits: list = field(default_factory=list)     # [(tên, mã)] — "setup" = phần mở đầu
    deletes: list = field(default_factory=list)
    full: Program | None = None                   # viết lại cả chương trình
    done: bool = False
    revert: bool = False
    warnings: list = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not (self.edits or self.deletes or self.full or self.done or self.revert)


def parse_action(text: str, first_turn: bool = False) -> Action:
    """Đọc đầu ra của model. Lượt đầu (hoặc không có dấu khối nào) = cả chương trình."""
    code = strip_fences(text)
    lines = code.splitlines()
    a = Action()
    has_mark = any(MARK.match(ln) or DELETE.match(ln) or DIRECTIVE.match(ln) for ln in lines)
    if first_turn or not has_mark:
        body = "\n".join(ln for ln in lines if not DIRECTIVE.match(ln))
        if body.strip():
            a.full = Program.parse(body)
            if not first_turn:
                a.warnings.append("no '# @part' lines: treated as a rewrite of the whole program")
        a.done = any(DIRECTIVE.match(ln) and DIRECTIVE.match(ln).group(1).lower() == "done" for ln in lines)
        return a
    name, buf, pre = None, [], []
    for ln in lines:
        m, d, r = MARK.match(ln), DELETE.match(ln), DIRECTIVE.match(ln)
        if m or d or r:
            if name is not None:
                a.edits.append((name, "\n".join(buf).strip("\n")))
            name, buf = None, []
            if m:
                name = norm_name(m.group(1))
            elif d:
                a.deletes.append(norm_name(d.group(1)))
            elif r.group(1).lower() == "done":
                a.done = True
            else:
                a.revert = True
        elif name is None:
            pre.append(ln)
        else:
            buf.append(ln)
    if name is not None:
        a.edits.append((name, "\n".join(buf).strip("\n")))
    stray = [ln for ln in pre if ln.strip() and not ln.strip().startswith("#")
             and not re.match(r"^\s*(from\s+\S+\s+import|import)\s", ln)]
    if stray:
        a.warnings.append(f"ignored {len(stray)} line(s) before the first '# @part' line "
                          "(to change the setup code, write '# @part setup')")
    return a


def apply_action(prog: Program, a: Action) -> tuple[Program, list]:
    """Áp lệnh sửa → (chương trình mới, danh sách thay đổi [('edit'|'add'|'delete', tên)])."""
    if a.full is not None:
        return a.full.copy(), [("rewrite", "*")]
    p = prog.copy()
    changes = []
    for name, body in a.edits:
        if name == SETUP:
            p.setup = body
            changes.append(("edit", SETUP))
            continue
        if not body.strip():  # khối rỗng = xoá
            a.deletes.append(name)
            continue
        idx = next((i for i, (n, _) in enumerate(p.parts) if n == name), None)
        if idx is None:
            p.parts.append((name, body))
            changes.append(("add", name))
        else:
            p.parts[idx] = (name, body)
            changes.append(("edit", name))
    for name in a.deletes:
        idx = next((i for i, (n, _) in enumerate(p.parts) if n == name), None)
        if idx is None:
            a.warnings.append(f"'# @delete {name}': no such part")
        else:
            p.parts.pop(idx)
            changes.append(("delete", name))
    return p, changes


def describe(changes: list) -> str:
    if not changes:
        return "no change"
    if changes == [("rewrite", "*")]:
        return "rewrote the program"
    words = {"edit": "edited", "add": "added", "delete": "deleted"}
    groups = {}
    for kind, n in changes:
        groups.setdefault(words.get(kind, kind), []).append(n)
    return "; ".join(f"{k} {', '.join(v)}" for k, v in groups.items())
