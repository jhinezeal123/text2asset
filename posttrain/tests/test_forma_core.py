"""Lõi Forma (wasmtime), raster numpy và harness mới (Hullyeah audit + bbox)."""
import os
import sys

import numpy as np
import pytest
from PIL import Image

PT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PT)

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


# ---------------------------------------------------------------------------------------------- deform
def test_deform_curve_lattice_semantics():
    """Ngữ nghĩa deform("curve"/"lattice") đúng như system prompt mô tả."""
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


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
