"""Sinh tài liệu API rút gọn của creature_lib (để chèn vào system prompt) — đọc bằng ast, không cần bpy.

python lib/api_doc.py  → in ra văn bản
"""
import ast
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def _sig(fn: ast.FunctionDef, drop_self=False) -> str:
    a = fn.args
    args = a.args[1:] if drop_self else a.args
    defaults = [None] * (len(args) - len(a.defaults)) + list(a.defaults)
    parts = []
    for x, d in zip(args, defaults):
        parts.append(x.arg if d is None else f"{x.arg}={ast.unparse(d)}")
    return f"{fn.name}({', '.join(parts)})"


def _doc(node) -> str:
    d = ast.get_docstring(node) or ""
    return " ".join(d.strip().split("\n\n")[0].split())


def api_doc(path: str = os.path.join(HERE, "creature_lib.py")) -> str:
    tree = ast.parse(open(path, encoding="utf-8").read())
    head = _doc(tree)
    lines = [f"# creature_lib (import creature_lib as cl). {head}",
             "# Axes: +Z up, creature faces -Y, X = left(+)/right(-), feet on z=0. Units: Blender meters."]
    example = (ast.get_docstring(tree) or "").split("Example:")[-1].strip("\n")
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_") and node.name != "material":
            lines.append(f"cl.{_sig(node)}  # {_doc(node)}")
        elif isinstance(node, ast.ClassDef) and node.name == "Creature":
            lines.append(f"class cl.Creature(name='creature', seed=0)  # {_doc(node)}")
            for m in node.body:
                if isinstance(m, ast.FunctionDef) and not m.name.startswith("_"):
                    lines.append(f"  c.{_sig(m, True)}  # {_doc(m)}")
    lines.append("# Example:")
    lines += ["  " + l.strip() for l in example.splitlines() if l.strip()]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(api_doc())
