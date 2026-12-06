"""Lõi Forma (wasmtime), raster numpy, harness mới và trình biên dịch t2a_lib / creature_lib → Forma."""
import glob
import os
import random
import sys

import numpy as np
import pytest
from PIL import Image

PT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PT)

from compile.driver import check, compile_program  # noqa: E402
from env.forma import FormaError, FormaSession, FormaTrap  # noqa: E402
from env.harness import assigned_names, error_part, run_job  # noqa: E402


# ---------------------------------------------------------------------------------------------- runtime
def test_eval_export_axes():
    s = FormaSession()
    o = s.eval("a = box(1, 2, 3, at=(0, 0, 5))\nb = sphere(0.5)\n")
    assert o["ok"] and set(o["parts"]) == {"a", "b"}
    m = s.mesh("a")
    P = m.tri.reshape(-1, 3)
    assert np.allclose(P.min(0), [-0.5, -1, 3.5], atol=1e-5) and np.allclose(P.max(0), [0.5, 1, 6.5], atol=1e-5)
    assert len(s.mesh().tri) > 12            # part="" = biến gán cuối (sphere)


def test_errors_and_timeout():
    with pytest.raises(FormaError, match="line 1"):
        FormaSession().eval("x = nope(1)\n")
    s = FormaSession(fuel=20_000_000)
    with pytest.raises(FormaTrap, match="TIMEOUT"):
        s.eval("x = sphere(1, segs=64) | subsurf(2)\n")
    assert s.eval("y = box(1, 1, 1)\n")["ok"]          # instance được dựng lại sau bẫy


def test_materials_survive_union():
    s = FormaSession()
    s.eval("m = box(1, 1, 1) | color(1, 0, 0) | add(sphere(0.4, at=(0.6, 0, 0)) | color(0, 0, 1))\n")
    m = s.mesh()
    cols = {tuple(round(c, 2) for c in mt["color"]) for mt in m.materials}
    assert {(1.0, 0.0, 0.0), (0.0, 0.0, 1.0)} <= cols and len(set(m.mat.tolist())) == 2


# ---------------------------------------------------------------------------------------------- harness
CODE = ("body = box(1, 1, 1, at=(0, 0, 0.5)) | color(0.9, 0.2, 0.2)\n"
        "head = sphere(0.35, at=(0, 0, 1.25)) | color(0.2, 0.2, 0.9)\n"
        "model = body | add(head)\n")


def test_harness_outputs(tmp_path):
    r = run_job({"key": "t", "code": CODE, "out_dir": str(tmp_path), "render": True, "shading": "both",
                 "maps": True, "mat_ids": True, "part_ids": True, "res": 64})
    assert r["ok"] and r["part_names"] == ["body", "head"] and r["watertight"]
    for pre in ("view", "color", "normal", "depth", "matid", "partid"):
        for a in (45, 135, 225, 315):
            assert (tmp_path / f"{pre}_{a:03d}.png").exists()
    # partid: hai màu bộ phận; matid: hai màu vật liệu, bảng màu khớp màu Forma (sRGB)
    pid = np.asarray(Image.open(tmp_path / "partid_045.png"))
    cols = {tuple(c) for c in pid[pid[..., 3] > 0][:, :3]}
    assert cols == {tuple(c) for c in r["part_ids"]["palette"]}
    assert sorted(r["mat_ids"]["colors"]) == ["#3333e6", "#e63333"]
    # depth 16-bit: tâm vật ~ 0.5
    d = np.asarray(Image.open(tmp_path / "depth_045.png")).astype(float) / 65535
    assert 0.3 < np.median(d[d > 0]) < 0.6
    P = np.load(tmp_path / "points.npy")
    assert np.abs(P).max() <= 1.0 + 1e-4 and set(np.unique(np.load(tmp_path / "points_part.npy"))) == {0, 1}


def test_harness_errors(tmp_path):
    r = run_job({"key": "e", "code": "a = box(1, 1, 1)\nb = a\n  | cut(nope(1))\n", "out_dir": str(tmp_path)})
    assert not r["ok"] and "FormaError" in r["error"] and r["error_part"] == "b"
    r = run_job({"key": "l", "code": 'x = load("a.glb")\n', "out_dir": str(tmp_path)})
    assert r["error"].startswith("SANDBOX")
    r = run_job({"key": "t", "code": "x = sphere(1, segs=64) | subsurf(2)\n", "out_dir": str(tmp_path),
                 "timeout": 0.005})
    assert r["error"] == "TIMEOUT"


def test_hullyeah_floating(tmp_path):
    """Hullyeah audit: đầu tách khỏi thân → 1 mảnh lơ lửng lớn (bị phạt); đầu lún vào thân → liền khối."""
    from env.reward import RewardConfig
    far = CODE.replace("at=(0, 0, 1.25)", "at=(0, 0, 1.6)")
    r = run_job({"key": "f", "code": far, "out_dir": str(tmp_path / "f")})
    assert r["ok"] and r["n_islands"] == 2 and r["floating_parts"] == 1 and r["floating_macro"] == 1
    assert r["watertight"] and r["self_intersections"] == 0 and "audit_error" not in r
    r = run_job({"key": "j", "code": CODE, "out_dir": str(tmp_path / "j")})
    assert r["n_components"] == 1 and r["floating_parts"] == 0


def test_floating_penalty_relative_to_target(tmp_path):
    """Chỉ phạt mảnh lơ lửng vượt số của mục tiêu: mục tiêu có 1 mảnh rời → dựng đúng như vậy không bị phạt."""
    from env.reward import RewardConfig, Scorer
    one = CODE.replace("at=(0, 0, 1.25)", "at=(0, 0, 1.6)")
    two = one.replace("model = body | add(head)", "ear = sphere(0.2, at=(1.0, 0, 1.6))\nmodel = body | add(head) | add(ear)")
    job = {"render": True, "res": 64, "points": 512}
    tgt = run_job({"key": "t", "code": one, "out_dir": str(tmp_path / "t"), **job})
    sc = Scorer(RewardConfig(use_sem=False, use_maps=False))
    for key, code, macro, pen in (("same", one, 1, 0.0), ("joined", CODE, 0, 0.0), ("extra", two, 2, 0.1)):
        r = run_job({"key": key, "code": code, "out_dir": str(tmp_path / key), **job})
        assert r["floating_macro"] == macro, (key, r.get("floating_macro"))
        s = sc.score(r, str(tmp_path / key), str(tmp_path / "t"))
        assert s["pen_islands"] == pytest.approx(pen), key
    assert tgt["floating_macro"] == 1


def test_hullyeah_summary_parse():
    from env.hullyeah import parse_summary
    d = parse_summary("ROLLBACK [0.00ms] asset=m V=2916 F=972 (+0) WT=open B=2916 NM=0 WC=0 C=972\n"
                      "topo: val_irr=1.000 sl_1k=1000.00 small_loops=972 zf=0.00%\n"
                      "audit: islands=2 float=960 (macro=0,micro=960) si_in=0 si_cross=3 panel_rms=1.50deg sym=0.0000\n"
                      "error: assert watertight failed: B=2916\n")
    assert d["status"] == "ROLLBACK" and d["WT"] == "open" and d["C"] == 972 and d["topo.zf"] == 0.0
    assert d["audit.micro"] == 960 and d["audit.si_cross"] == 3 and d["audit.panel_rms"] == 1.5
    assert d["errors"] == ["assert watertight failed: B=2916"]


def test_mesh_targets(tmp_path):
    """Mục tiêu dạng mesh đọc qua Hullyeah: .obj/.stl giữ nguyên toạ độ; .glb áp transform của node."""
    import json
    import struct
    from env.harness import load_mesh
    obj = "v 0 0 0\nv 1 0 0\nv 0 2 0\nv 0 0 3\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n"
    (tmp_path / "t.obj").write_text(obj)
    m, _ = load_mesh(str(tmp_path / "t.obj"))
    P = m.tri.reshape(-1, 3)
    assert len(m.tri) == 4 and np.allclose(P.min(0), 0) and np.allclose(P.max(0), [1, 2, 3])
    r = run_job({"key": "o", "kind": "mesh", "mesh_path": str(tmp_path / "t.obj"), "out_dir": str(tmp_path / "o")})
    assert r["ok"] and r["watertight"] and r["n_components"] == 1
    # STL nhị phân của chính tứ diện đó
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3]], np.float32)
    F = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]
    stl = b"\0" * 80 + struct.pack("<I", 4) + b"".join(struct.pack("<3f", 0, 0, 0) + V[list(f)].tobytes() + b"\0\0"
                                                     for f in F)
    (tmp_path / "t.stl").write_bytes(stl)
    m2, _ = load_mesh(str(tmp_path / "t.stl"))
    assert np.allclose(m2.tri.reshape(-1, 3).max(0), [1, 2, 3])
    # GLB của Forma + phép dịch ở node (glTF Y-up: +y_gltf = +z Forma)
    s = FormaSession()
    s.eval("a = box(1, 1, 1)\n")
    b = s.export("glb", "a")
    n = struct.unpack("<I", b[12:16])[0]
    j = json.loads(b[20:20 + n])
    for node in j["nodes"]:
        node["translation"] = [0, 5, 0]
    js = json.dumps(j).encode()
    js += b" " * (-len(js) % 4)
    rest = b[20 + n:]
    glb = b[:8] + struct.pack("<I", 20 + len(js) + len(rest)) + struct.pack("<I", len(js)) + b"JSON" + js + rest
    (tmp_path / "t.glb").write_bytes(glb)
    m3, _ = load_mesh(str(tmp_path / "t.glb"))
    assert np.allclose(m3.tri.reshape(-1, 3).mean(0), [0, 0, 5], atol=1e-4)


def test_assigned_names():
    assert assigned_names(CODE) == (["body", "head", "model"], "model")
    assert error_part(CODE, "line 2: bad") == "head"


# ---------------------------------------------------------------------------------------------- trình biên dịch
def test_compile_t2a_examples():
    ok, unsupported = 0, []
    for f in sorted(glob.glob(os.path.join(PT, "lib", "examples", "*.py"))):
        r = compile_program(open(f, encoding="utf-8").read())
        if r["ok"]:
            c = check(r["code"])
            assert c["ok"] and c["watertight"], (f, c)
            ok += 1
        else:
            assert r["error"].startswith("UNSUPPORTED"), (f, r["error"])
            unsupported.append(os.path.basename(f))
    assert ok >= 9 and set(unsupported) <= {"garden_lamp.py"}          # garden_lamp dùng hull()


def test_compile_t2a_semantics():
    src = ("from t2a_lib import *\n# @part base\nbox((2, 2, 1), color='red')\n"
           "# @part top\nsphere(1, on='base', at=(0, 0), color='#00ff00')\n"
           "# @part pegs\ncylinder((0.2, 0.2, 0.5), at=(0.8, 0.8, 0.25), mirror=True)\n")
    r = compile_program(src)
    assert r["ok"] and r["parts"] == ["base", "top_part", "pegs"], r     # "top" là từ khoá selector của Forma
    s = FormaSession()
    s.eval(r["code"])
    top = s.mesh("top_part").tri.reshape(-1, 3)
    assert abs(top[:, 2].min() - 1.0) < 1e-3 and abs(top[:, 2].max() - 2.0) < 1e-3     # on="base": đặt lên mặt trên
    pegs = s.mesh("pegs").tri.reshape(-1, 3)
    assert pegs[:, 0].min() < -0.7 and pegs[:, 0].max() > 0.7                        # mirror=True → hai bên
    assert "color(0.91, 0.16, 0.11)" in r["code"] or "color(0.77, 0.16, 0.11)" in r["code"]


def _t2a_deform_ref(V, kind, k, arg, toward="-y"):
    """Công thức biến dạng của lib/t2a_lib.py (đầu thấp giữ nguyên) trên toạ độ đỉnh V."""
    import math
    V = V.copy()
    lo, hi = V.min(0), V.max(0)
    c, L = (lo + hi) / 2, hi[k] - lo[k]
    s = (V[:, k] - lo[k]) / L
    if kind == "twist":
        o1, o2 = (k + 1) % 3, (k + 2) % 3
        a = math.radians(arg) * s
        d1, d2 = V[:, o1] - c[o1], V[:, o2] - c[o2]
        V[:, o1], V[:, o2] = c[o1] + d1 * np.cos(a) - d2 * np.sin(a), c[o2] + d1 * np.sin(a) + d2 * np.cos(a)
    else:
        j = "xyz".index(toward.lstrip("+-"))
        th = math.radians(arg) * (-1 if toward.startswith("-") else 1)
        R, d, phi = L / th, V[:, j] - c[j], th * s
        V[:, j], V[:, k] = c[j] + R - (R - d) * np.cos(phi), lo[k] + (R - d) * np.sin(phi)
    return V


def test_compile_t2a_deform_matches_lib():
    """twist/bend (Forma deform quanh tâm) + bù xoay/dời = đúng công thức t2a_lib (đầu thấp giữ nguyên).
    So bề mặt: điểm dày đặc trên khối gốc (chưa biến dạng) → công thức t2a_lib, với điểm lấy trên lưới Forma."""
    from scipy.spatial import cKDTree
    from env.harness import _sample
    rng = np.random.default_rng(0)
    for kind, ax, arg, tw, prim in (("twist", "y", -120, None, "box((0.6, 3, 0.4), at=(0, 0, 2))"),
                                   ("bend", "z", 90, "-y", "box((0.3, 0.3, 3), at=(0.4, 0.2, 0))"),
                                   ("bend", "x", 120, "z", "box((3, 0.3, 0.3), at=(0, 0, 1))")):
        extra = f", toward='{tw}'" if tw else ""
        src = f"from t2a_lib import *\n# @part a\np = {prim}\n"
        r0 = compile_program(src)
        r = compile_program(src + f"{kind}(p, {arg}, axis='{ax}'{extra}, segments=16)\n")
        assert r["ok"] and r0["ok"], r
        s = FormaSession()
        s.eval(r0["code"])
        base = s.mesh("a").tri
        s.eval(r["code"])
        got = s.mesh("a").tri
        ref = _t2a_deform_ref(_sample(base, 40000, rng), kind, "xyz".index(ax), arg, tw or "-y")
        P = _sample(got, 40000, rng)
        d = max(cKDTree(P).query(ref)[0].max(), cKDTree(ref).query(P)[0].max())
        assert d < 0.03, (kind, ax, d)          # sai số do lưới Forma là xấp xỉ tuyến tính từng đoạn


def test_deform_curve_lattice_semantics():
    """Ngữ nghĩa deform("curve"/"lattice") đúng như system prompt mô tả (chức năng chưa có trong spec của Forma)."""
    from agent.params import find_literals
    s = FormaSession()

    def bb(code):
        s.eval("x = " + code + "\n", strict=True)
        P = s.mesh("x").tri.reshape(-1, 3)
        return P.min(0), P.max(0)
    lo, hi = bb('box(1, 0.2, 4, at=(3, 3, 3)) | deform("curve", path=[(0, 0, 0), (2, 0, 0)])')
    assert np.allclose(lo, [0, -0.5, -0.1], atol=1e-3) and np.allclose(hi, [2, 0.5, 0.1], atol=1e-3)
    lo, hi = bb('box(0.05, 0.05, 4) | deform("curve", path=[(0, 0, 0), (2, 0, 2), (0, 0, 4)])')
    assert abs(hi[0] - 2.0) < 0.05 and abs(lo[2]) < 0.05 and abs(hi[2] - 4.0) < 0.05     # qua điểm giữa
    B = np.array([[x, y, z] for z in (-2, 2) for y in (-0.5, 0.5) for x in (-0.5, 0.5)])
    for i in (0, 3, 6):                    # thứ tự góc: x nhanh nhất, rồi y, rồi z
        C = B.copy()
        C[i] = C[i] * [3, 3, 1.5]
        lo, hi = bb('box(1, 1, 4) | deform("lattice", corners=[' + ", ".join("(%g, %g, %g)" % tuple(v) for v in C) + "])")
        far = np.where(C[i] < 0, lo, hi)
        assert np.allclose(far, C[i], atol=1e-3), (i, lo, hi)
    lits = find_literals('x = box(1, 1, 1) | deform("curve", path=[(0, 0, 0), (1.5, 0, 2)], subdivs=16)\n')
    assert {l.value for l in lits if not l.frozen} == {1.0, 1.5, 2.0} and all(l.frozen for l in lits if l.kw == "subdivs")


def test_compile_unsupported_and_source_errors():
    assert compile_program("from t2a_lib import *\nhull([(0,0,0),(1,0,0),(0,1,0),(0,0,1)])\n")["error"].startswith(
        "UNSUPPORTED")
    r = compile_program("from t2a_lib import *\nbox((1, 1))\n")
    assert not r["ok"] and "ValueError" in r["error"]
    assert not compile_program("from t2a_lib import *\nimport os\n")["ok"]


def test_compile_generators():
    sys.path.insert(0, os.path.join(PT, "data"))
    import gen_assets
    import random_creatures
    for cat in gen_assets.GENERATORS:
        row = gen_assets.generate(cat, 7)
        r = compile_program(row["code"])
        assert r["ok"] and check(r["code"])["ok"], (cat, r.get("error"))
        assert len(r["parts"]) >= len(row["parts"]) - 1
    rng = random.Random(3)
    for _ in range(2):
        code, _meta = random_creatures.gen_program(rng)
        r = compile_program(code)
        assert r["ok"], r["error"]
        assert "# @part eyes" in r["code"] and "eyes" in r["parts"] and "__model" not in r["code"]


BPY = """import bpy, math
bpy.ops.object.select_all(action='SELECT'); bpy.ops.object.delete()
bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0.5))
body = bpy.context.active_object; body.name = "body"; body.scale = (2, 1, 0.5)
mat = bpy.data.materials.new("red"); mat.use_nodes = True
mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.8, 0.05, 0.05, 1)
body.data.materials.append(mat)
body.modifiers.new("b", "BEVEL").width = 0.05
bpy.ops.mesh.primitive_cylinder_add(radius=0.2, depth=0.2, location=(0.7, 0.55, 0.2), rotation=(math.radians(90), 0, 0))
w = bpy.context.active_object; w.name = "wheel"
bpy.ops.mesh.primitive_cylinder_add(radius=0.15, depth=3, location=(0, 0, 0.5))
hole = bpy.context.active_object
b = body.modifiers.new("cut", "BOOLEAN"); b.object = hole; b.operation = 'DIFFERENCE'
hole.hide_render = True
"""


def test_compile_bpy():
    r = compile_program(BPY)
    assert r["ok"] and r["parts"] == ["body", "wheel"], r
    s = FormaSession()
    s.eval(r["code"])
    P = s.mesh("body").tri.reshape(-1, 3)
    assert np.allclose(P.min(0), [-1, -0.5, 0.25], atol=1e-3) and np.allclose(P.max(0), [1, 0.5, 0.75], atol=1e-3)
    assert not (np.linalg.norm(P[:, :2], axis=1) < 0.14).any()              # lỗ khoan bởi BOOLEAN
    W = s.mesh("wheel").tri.reshape(-1, 3)
    assert np.allclose(W.min(0), [0.5, 0.45, 0.0], atol=1e-3)               # xoay 90° quanh x: trục bánh theo y
    assert "color(0.91, 0.25, 0.25)" in r["code"]                            # 0.8 tuyến tính → sRGB
    assert compile_program("import bpy, bmesh\nbm = bmesh.new()\n")["error"].startswith("UNSUPPORTED")
    assert compile_program(BPY.replace("import bpy", "import bpy, bmesh", 1))["ok"]      # import suông thì được
    assert compile_program("import bpy\nbpy.ops.mesh.primitive_monkey_add()\n")["error"].startswith("UNSUPPORTED")


def test_simplify_expr_folds_scale_move():
    """box(2,2,2) | scale | move (kiểu bpy) → box(kích thước thật, at=...), hình học không đổi."""
    from compile.emit import simplify_expr
    cases = {"box(2, 2, 2) | scale(1.5, 1, 0.1) | move(0, 0.6, 0.1)": "box(3, 2, 0.2, at=(0, 0.6, 0.1))",
             "box(1, 1, 1, at=(1, 0, 0)) | scale(2)": "box(2, 2, 2, at=(2, 0, 0))",
             "cyl(0.5, 1, segs=8) | scale(2, 2, 3) | rot(0, 0, 30)": "cyl(1, 3, segs=8) | rot(0, 0, 30)",
             "cyl(1, 2) | scale(0.5, 0.25, 1)": "cyl(1, 2) | scale(0.5, 0.25, 1)",              # elip: giữ scale
             "cyl(0.3, 1, rot=(90, 0, 0)) | scale(2, 1, 1)": "cyl(0.3, 1, rot=(90, 0, 0)) | scale(2, 1, 1)",
             "box(1, 1, 1) | add(sphere(1) | scale(0.5) | move(0, 0, 0.9))": "box(1, 1, 1) | add(sphere(0.5, at=(0, 0, 0.9)))"}
    s = FormaSession()
    for src, want in cases.items():
        got = simplify_expr(src)
        assert got == want, (src, got)
        s.eval(f"a = {src}\nb = {got}\n")
        A, B = s.mesh("a").tri.reshape(-1, 3), s.mesh("b").tri.reshape(-1, 3)
        assert np.allclose(A.min(0), B.min(0), atol=1e-6) and np.allclose(A.max(0), B.max(0), atol=1e-6), src


def test_forma_task_text():
    """Đề bài bpy (QA chữ) → đề bài Forma, không còn nhắc Blender/bpy."""
    sys.path.insert(0, os.path.join(PT, "data"))
    from export_forma import forma_task_text
    src = ("Write a clean Blender 5.0 Python script to solve the following task:" + chr(10) + chr(10) +
           "Create the 3D object described below using Python Blender code: a chair. Write a Blender Python (bpy) "
           "script, or a bpy script, in Blender using Python; with Forma-Pipe Python.")
    out = forma_task_text(src)
    assert out.startswith("Write a Forma-Pipe program that builds the object described in the following task:")
    assert "Blender" not in out and "bpy" not in out and "a a Forma" not in out, out
    assert "using a Forma-Pipe program: a chair" in out


def test_compile_bpy_select_transform():
    """select_by_type (đoạn 'xoá cảnh' mẫu) + bpy.ops.transform.translate/rotate/resize trên object đang chọn."""
    src = "\n".join([
        "import bpy, math",
        "bpy.ops.object.select_all(action='DESELECT')",
        "bpy.ops.object.select_by_type(type='MESH')",
        "bpy.ops.object.delete()",
        "bpy.ops.mesh.primitive_cube_add(size=1, location=(1, 0, 0))",
        "bar = bpy.context.object",
        "bar.name = 'bar'",
        "bar.scale = (2, 0.2, 0.2)",
        "bpy.ops.transform.rotate(value=math.radians(90), orient_axis='Z')",
        "bpy.ops.transform.translate(value=(0, 0, 1))",
        "bpy.ops.transform.resize(value=(2, 2, 2))", ""])
    r = compile_program(src)
    assert r["ok"], r
    s = FormaSession()
    s.eval(r["code"])
    P = s.mesh("bar").tri.reshape(-1, 3)
    # quay +90° quanh Z (chiều dài theo Y), tâm (1, 0, 1), rồi phóng 2 quanh chính gốc object
    assert np.allclose(P.min(0), [0.8, -2, 0.8], atol=1e-3) and np.allclose(P.max(0), [1.2, 2, 1.2], atol=1e-3), (P.min(0), P.max(0))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
