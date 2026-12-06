"""Chạy chương trình nguồn với module giả (t2a_lib → compile/t2a_forma.py, bpy → compile/bpy_forma.py) rồi ghép Forma.

    python -m compile.driver prog.py            # in mã Forma
    python -m compile.driver --jsonl in.jsonl --out out.jsonl [--check]   # dịch hàng loạt (khoá "code")

--check: chạy lại mã Forma ở chế độ strict và ghi số đo (tris, watertight) — mẫu không qua bị đánh dấu ok=False.
Dữ liệu nguồn là dữ liệu tin cậy (bộ sinh của dự án, 3DCodeData) nhưng vẫn chặn import ngoài danh sách cho phép.
"""
from __future__ import annotations

import argparse
import builtins
import json
import math
import os
import re
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from compile import creature_forma, t2a_forma  # noqa: E402
from compile.emit import CompileError, Context  # noqa: E402

PART_MARK = re.compile(r"^#\s*@part\s+([A-Za-z0-9_.\-]+)\s*$")
SAFE_IMPORTS = {"math", "random", "itertools", "functools", "collections", "colorsys", "typing", "dataclasses",
                "enum", "copy", "string", "statistics", "operator", "heapq", "bisect", "fractions", "decimal", "re",
                "numpy", "time"}


def split_blocks(src: str):
    """[(tên khối | None, dòng bắt đầu, mã)] theo dòng '# @part <tên>' (giống env/harness.py)."""
    lines = src.splitlines(keepends=True)
    blocks, name, start, buf = [], None, 0, []
    for i, ln in enumerate(lines):
        m = PART_MARK.match(ln.rstrip("\r\n"))
        if m:
            blocks.append((name, start, "".join(buf)))
            name, start, buf = m.group(1), i + 1, []
        else:
            buf.append(ln)
    blocks.append((name, start, "".join(buf)))
    return [b for b in blocks if b[0] is not None or b[2].strip()]


def _importer(mods: dict):
    real = builtins.__import__

    def imp(name, globals=None, locals=None, fromlist=(), level=0):
        root = name.split(".")[0]
        if root in mods:
            return mods[root] if not fromlist or "." not in name else mods[name]
        if level or root not in SAFE_IMPORTS:
            raise CompileError(f"import '{name}' không được phép / chưa hỗ trợ")
        return real(name, globals, locals, fromlist, level)
    return imp


def _module(name, src_mod):
    m = types.ModuleType(name)
    for k in src_mod.__all__:
        setattr(m, k, getattr(src_mod, k))
    m.__all__ = list(src_mod.__all__)
    return m


def _run(src: str, ctx: Context, mods: dict, default_block: str = "body"):
    blocks = split_blocks(src)
    g = {"__name__": "__main__", "__builtins__": {**{k: getattr(builtins, k) for k in dir(builtins)
                                                      if k not in ("open", "eval", "exec", "compile", "input")},
                                                   "__import__": _importer(mods)}}
    codes = []
    try:
        codes = [(n, compile("\n" * start + text, "program.py", "exec")) for n, start, text in blocks]
    except SyntaxError:
        codes = [(None, compile(src, "program.py", "exec"))]
    for n, code in codes:
        ctx.set_block(n or default_block)
        exec(code, g)


def compile_t2a(src: str) -> dict:
    ctx = Context()
    t2a_forma.CTX = ctx
    t2a_forma._NAMES.clear()
    try:
        _run(src, ctx, {"t2a_lib": _module("t2a_lib", t2a_forma)})
        code, parts = ctx.program()
        return {"ok": True, "code": code, "parts": parts, "source": "t2a", "error": None}
    except CompileError as e:
        return {"ok": False, "code": None, "error": f"UNSUPPORTED: {e}", "source": "t2a"}
    except Exception as e:  # lỗi của chính chương trình nguồn
        return {"ok": False, "code": None, "error": f"{type(e).__name__}: {str(e)[:300]}", "source": "t2a"}
    finally:
        t2a_forma.CTX = None


def compile_creature(src: str) -> dict:
    ctx = Context()
    creature_forma.CTX = ctx
    try:
        _run(src, ctx, {"creature_lib": _module("creature_lib", creature_forma)})
        code, parts = ctx.program()
        return {"ok": True, "code": code, "parts": parts, "source": "creature", "error": None}
    except CompileError as e:
        return {"ok": False, "code": None, "error": f"UNSUPPORTED: {e}", "source": "creature"}
    except Exception as e:
        return {"ok": False, "code": None, "error": f"{type(e).__name__}: {str(e)[:300]}", "source": "creature"}
    finally:
        creature_forma.CTX = None


def compile_program(src: str) -> dict:
    if re.search(r"^\s*import\s+creature_lib|^\s*from\s+creature_lib\s+import", src, re.M):
        return compile_creature(src)
    if re.search(r"^\s*from\s+t2a_lib\s+import|^\s*import\s+t2a_lib", src, re.M):
        if re.search(r"^\s*import\s+bpy|^\s*from\s+bpy|bmesh", src, re.M):
            return {"ok": False, "code": None, "error": "UNSUPPORTED: trộn t2a_lib với bpy", "source": "mixed"}
        return compile_t2a(src)
    from compile.bpy_forma import compile_bpy
    return compile_bpy(src)


def check(code: str, strict: bool = True) -> dict:
    """Chạy lại mã Forma (strict mặc định) → số đo cho dữ liệu."""
    from env.forma import FormaError, FormaSession, FormaTrap
    from env.harness import FINAL, part_blocks
    blocks = part_blocks(code)
    if blocks:            # định dạng bộ phận: hợp kết quả các khối như harness
        outs = list(dict.fromkeys(v for _, v, _ in blocks if v))
        code = code.rstrip("\n") + f"\n{FINAL} = {outs[0]}" + "".join(f" | add({v})" for v in outs[1:]) + "\n"
    try:
        o = FormaSession(fuel=40_000_000_000).eval(code, strict=strict)
    except (FormaError, FormaTrap) as e:
        return {"ok": False, "error": str(e)[:300]}
    last = code.strip().splitlines()[-1].split("=")[0].strip()
    p = o["parts"].get(last, {})
    ok = bool(p.get("tris")) if not strict else (bool(o.get("ok")) and bool(p.get("tris")))
    return {"ok": ok, "tris": p.get("tris"), "watertight": p.get("watertight"),
            "ms": o.get("elapsed_ms"), "warnings": o.get("warnings")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="?")
    ap.add_argument("--jsonl")
    ap.add_argument("--out")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.src:
        r = compile_program(open(a.src, encoding="utf-8").read())
        if r["ok"]:
            print(r["code"], end="")
            if a.check:
                print("#", json.dumps(check(r["code"])))
        else:
            print("ERROR:", r["error"], file=sys.stderr)
            sys.exit(1)
        return
    n = ok = 0
    errs: dict = {}
    with open(a.out, "w", encoding="utf-8") as fo:
        for line in open(a.jsonl, encoding="utf-8"):
            row = json.loads(line)
            r = compile_program(row["code"])
            n += 1
            if r["ok"] and a.check:
                c = check(r["code"])
                r.update(check=c, ok=c["ok"])
                if not c["ok"]:
                    r["error"] = "FORMA: " + str(c.get("error"))
            if r["ok"]:
                ok += 1
            else:
                k = re.sub(r"[\d.]+", "#", str(r["error"]))[:80]
                errs[k] = errs.get(k, 0) + 1
            fo.write(json.dumps({**{k: v for k, v in row.items() if k != "code"}, "src_code": row["code"],
                                 "forma": r.get("code"), "ok": r["ok"], "error": r.get("error"),
                                 "parts": r.get("parts"), "check": r.get("check")}, ensure_ascii=False) + "\n")
    print(f"{ok}/{n} dịch được")
    for k, v in sorted(errs.items(), key=lambda kv: -kv[1])[:20]:
        print(f"  {v:5d}  {k}")


if __name__ == "__main__":
    main()
