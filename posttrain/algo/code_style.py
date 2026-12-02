"""Kiểu code của một chương trình: dùng t2a_lib hay bpy thuần (thuần Python, không cần Blender).

Dùng làm "lưới an toàn" chống thiên vị thư viện: theo dõi qua các checkpoint
  - lib_rate   : tỉ lệ chương trình gọi hàm t2a_lib
  - plain_rate : tỉ lệ chương trình tự dựng hình bằng bpy thuần (bpy.ops.mesh.*, bpy.data.meshes/curves, bmesh,
                 from_pydata, modifiers.new, geometry nodes)
Nếu sau SFT/RL plain_rate về gần 0 trong khi eval bpy thuần (3DCodeData holdout, with_lib=False) tụt → model đã bị
khoá vào thư viện / quên năng lực bpy tổng quát.

    from algo.code_style import style_stats, summarize_styles
"""
from __future__ import annotations

import ast
import os
import re

LIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib", "t2a_lib.py")
_FUNCS = None

PLAIN_PAT = re.compile(r"bpy\.ops\.(mesh|curve|surface|object\.modifier_add|object\.text_add)\b|"
                       r"bpy\.data\.(meshes|curves|node_groups)\.new|\bbmesh\.|\.from_pydata\(|"
                       r"\.modifiers\.new\(|\bbpy\.ops\.object\.(convert|join)\b")


def lib_funcs() -> set:
    global _FUNCS
    if _FUNCS is None:
        try:
            tree = ast.parse(open(LIB, encoding="utf-8").read())
            _FUNCS = {n.name for n in tree.body if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")}
        except OSError:
            _FUNCS = set()
    return _FUNCS


def style_stats(code: str | None) -> dict:
    """{'lib_calls', 'plain_calls', 'uses_lib', 'uses_plain', 'style': 'lib' | 'plain' | 'mixed' | 'none'}."""
    code = code or ""
    lib_calls = 0
    imports_lib = "t2a_lib" in code
    try:
        tree = ast.parse(code)
        defined = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        funcs = lib_funcs() - defined
        for n in ast.walk(tree):
            if isinstance(n, ast.Call):
                f = n.func
                name = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute)
                                                              and isinstance(f.value, ast.Name)
                                                              and f.value.id in ("t2a_lib", "t2a") else None)
                if name in funcs and (imports_lib or isinstance(f, ast.Attribute)):
                    lib_calls += 1
    except SyntaxError:
        pass
    plain = len(PLAIN_PAT.findall(code))
    ul, up = lib_calls > 0, plain > 0
    style = "mixed" if ul and up else "lib" if ul else "plain" if up else "none"
    return {"lib_calls": lib_calls, "plain_calls": plain, "uses_lib": ul, "uses_plain": up, "style": style}


def summarize_styles(codes: list) -> dict:
    """Tỉ lệ trên một tập chương trình: lib_rate, plain_rate, mixed_rate, n."""
    st = [style_stats(c) for c in codes]
    n = max(len(st), 1)
    return {"n": len(st), "lib_rate": sum(s["uses_lib"] for s in st) / n,
            "plain_rate": sum(s["uses_plain"] for s in st) / n,
            "mixed_rate": sum(s["style"] == "mixed" for s in st) / n}
