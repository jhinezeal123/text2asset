"""Harness tự động (khớp số, giảm cạnh, khớp màu, sửa import) phải giúp bpy thuần ngang t2a_lib — chống thiên vị thư viện.
Cộng thêm code_style (lib_rate / plain_rate) dùng làm lưới an toàn khi eval."""
import os
import sys

import numpy as np
from PIL import Image

PT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PT)

from agent.auto import fit_colors  # noqa: E402
from agent.params import color_sites, ensure_import, find_literals, recolor, reduce_sides  # noqa: E402
from algo.code_style import style_stats, summarize_styles  # noqa: E402

BPY = '''import bpy, math
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.8, location=(0, 0, 1.2))
ob = bpy.context.active_object
ob.scale = (1.0, 1.4, 0.9)
ob.rotation_euler = (0, 0, 0.5)
ob.rotation_euler[2] = math.radians(30)
mat = bpy.data.materials.new("skin")
mat.use_nodes = True
mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.8, 0.2, 0.1, 1.0)
bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.2, depth=1.0)
mod = ob.modifiers.new("s", "SUBSURF")
mod.levels = 2
'''


def _lits(code):
    lines = code.splitlines()
    return {(lines[l.line - 1][l.col:l.end_col], l.line): l for l in find_literals(code)}


def test_bpy_literals_fit_and_freeze():
    L = _lits(BPY)
    fit = {k for k, l in L.items() if not l.frozen}
    assert {("0.8", 2), ("1.2", 2), ("1.4", 4), ("0.9", 4), ("0.5", 5), ("0.2", 10), ("30", 6)} <= fit
    for k in (("0.8", 9), ("0.2", 9), ("0.1", 9), ("24", 10), ("2", 12)):   # màu Base Color, số cạnh, levels
        assert k not in fit
    assert L[("0.5", 5)].angle and L[("0.5", 5)].rad      # rotation_euler theo radian → bước góc đổi sang radian
    assert L[("30", 6)].angle and not L[("30", 6)].rad    # trong math.radians(...) → bước theo độ


def test_bpy_reduce_sides():
    out, n = reduce_sides(BPY)
    assert n == 3
    assert "segments=16, ring_count=8" in out            # uv_sphere mặc định 32/16 → thêm kwarg giảm nửa
    assert "vertices=12" in out and "mod.levels = 1" in out


def test_bpy_color_sites_and_recolor():
    sites = color_sites(BPY)
    assert len(sites) == 1 and sites[0][5] == "lin"
    assert sites[0][4] == (231, 124, 89)                  # tuyến tính (0.8, 0.2, 0.1) → sRGB 8-bit
    out, n = recolor(BPY, {(231, 124, 89): "#00ff00"})
    assert n == 1 and "default_value = (0.0, 1.0, 0.0, 1.0)" in out   # vẫn là tuple tuyến tính, giữ alpha


def test_ensure_import_plain_and_lib():
    setup, added = ensure_import("", ["bpy.ops.mesh.primitive_cube_add()\nx = math.pi\n"])
    assert added == ["import bpy", "import math"] and "t2a_lib" not in setup
    setup, added = ensure_import("", ["box(1)\n"])
    assert added == ["from t2a_lib import *"]
    setup, added = ensure_import("def box(s):\n    pass\n", ["box(1)\n"])   # hàm tự định nghĩa → không import lib
    assert "t2a_lib" not in setup


def test_fit_colors_generic_material(tmp_path):
    """Vật liệu bpy tên tự do ("skin"): màu cũ lấy từ bảng vật liệu của harness, vật liệu phát sáng bị bỏ qua."""
    H = W = 32
    tdir, cdir = tmp_path / "t", tmp_path / "c"
    tdir.mkdir()
    cdir.mkdir()
    m = np.zeros((H, W), bool)
    m[8:24, 8:24] = True
    for az in (45, 135, 225, 315):
        for d, rgb in ((tdir, (40, 160, 40)), (cdir, (120, 120, 120))):
            im = np.zeros((H, W, 4), np.uint8)
            im[m] = list(rgb) + [255]
            Image.fromarray(im).save(d / f"color_{az:03d}.png")
        mid = np.zeros((H, W, 4), np.uint8)
        mid[m] = [85, 0, 0, 255]
        mid[8:12, 8:24] = [0, 85, 0, 255]                 # dải trên dùng vật liệu phát sáng
        Image.fromarray(mid).save(cdir / f"matid_{az:03d}.png")
        pid = np.zeros((H, W, 4), np.uint8)
        pid[m] = [0, 0, 85, 255]
        Image.fromarray(pid).save(cdir / f"partid_{az:03d}.png")
    res = {"mat_ids": {"names": ["skin", "glow"], "palette": [[85, 0, 0], [0, 85, 0]],
                       "colors": ["#e77c59", "#ffffff"], "emissive": [False, True]},
           "part_names": ["body"], "part_ids": {"palette": [[0, 0, 85]]}}
    out = fit_colors(str(tdir), str(cdir), res, {})
    assert list(out) == ["body"] and list(out["body"]) == [(231, 124, 89)]
    new = out["body"][(231, 124, 89)]
    r, g, b = (int(new[i:i + 2], 16) for i in (1, 3, 5))
    assert g > r + 60 and g > b + 60


def test_code_style():
    assert style_stats(BPY)["style"] == "plain"
    lib = "from t2a_lib import *\nbox((1, 1, 1))\ncylinder((1, 1, 2), sides=16)\n"
    st = style_stats(lib)
    assert st["style"] == "lib" and st["lib_calls"] == 2
    assert style_stats(lib + "bpy.ops.mesh.primitive_cube_add()\n")["style"] == "mixed"
    assert style_stats("def box(s):\n    pass\nbox(1)\n")["style"] == "none"   # không import lib → không tính
    assert style_stats("not python (")["style"] == "none"
    s = summarize_styles([BPY, lib, lib + "bmesh.new()\n", ""])
    assert s["n"] == 4 and s["lib_rate"] == 0.5 and s["plain_rate"] == 0.5 and s["mixed_rate"] == 0.25
