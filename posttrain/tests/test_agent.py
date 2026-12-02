"""Test local (không Blender) cho vòng sửa theo bộ phận: python -m pytest -q posttrain/tests/test_agent.py"""
import glob
import os
import sys
import types

import numpy as np
import pytest
from PIL import Image

PT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, PT)
sys.path.insert(0, os.path.join(PT, "lib"))
from agent.feedback import analyze, decode_ids, dir_words, format_report  # noqa: E402
from agent.program import Program, apply_action, describe, parse_action  # noqa: E402
from agent.session import Session, SessionConfig  # noqa: E402


def _harness():
    """Nạp env/harness.py với bpy/mathutils giả (chỉ dùng phần thuần Python: check_code, split_blocks)."""
    if "harness_stub" in sys.modules:
        return sys.modules["harness_stub"]
    fake_bpy = types.ModuleType("bpy")
    fake_mu = types.ModuleType("mathutils")
    fake_mu.Vector = lambda *a: None
    old = {k: sys.modules.get(k) for k in ("bpy", "mathutils")}
    sys.modules.update(bpy=fake_bpy, mathutils=fake_mu)
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("harness_stub", os.path.join(PT, "env", "harness.py"))
        mod = importlib.util.module_from_spec(spec)
        argv = sys.argv
        sys.argv = ["x"]
        spec.loader.exec_module(mod)
        sys.argv = argv
    finally:
        for k, v in old.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    sys.modules["harness_stub"] = mod
    return mod


PROG = """from t2a_lib import *
# @part body
box((2, 3, 1), at=(0, 0))
# @part wheels
for y in (-1, 1):
    cylinder((0.3, 0.8, 0.8), at=(1, y, 0.4), axis="x", mirror=True)
"""


# ------------------------------------------------------------------------------------------------ program
def test_parse_roundtrip():
    p = Program.parse(PROG)
    assert p.setup.strip() == "from t2a_lib import *"
    assert p.names == ["body", "wheels"]
    assert Program.parse(p.to_code()).to_code() == p.to_code()


def test_parse_action_edit_add_delete():
    p = Program.parse(PROG)
    out = "```python\n# @part wheels\ncylinder((0.3, 1, 1), at=(1, 0))\n# @part roof\nbox((1, 1, 1), on='body')\n```\n# @delete body"
    a = parse_action(out)
    new, ch = apply_action(p, a)
    assert new.names == ["wheels", "roof"]
    assert ("edit", "wheels") in ch and ("add", "roof") in ch and ("delete", "body") in ch
    assert "edited wheels" in describe(ch)


def test_parse_action_variants():
    a = parse_action("<think>hmm</think>\n# @part Front Wheels:\nbox(1)\n")
    assert a.edits[0][0] == "Front_Wheels"
    a = parse_action("from t2a_lib import *\nx = 1\n# @part a\nbox(1)\n")
    assert a.warnings and a.edits == [("a", "box(1)")]          # dòng lạc trước khối đầu bị bỏ, có cảnh báo
    a = parse_action("# @revert")
    assert a.revert and not a.edits
    a = parse_action("# @done")
    assert a.done
    a = parse_action("import bpy\nbpy.ops.mesh.primitive_cube_add()\n")  # không có dấu khối → viết lại cả bài
    assert a.full is not None and a.warnings
    a = parse_action(PROG, first_turn=True)
    assert a.full.names == ["body", "wheels"]
    a = parse_action("# @part setup\nfrom t2a_lib import *\nS = 2\n")
    new, ch = apply_action(Program.parse(PROG), a)
    assert "S = 2" in new.setup and ("edit", "setup") in ch


def test_empty_body_deletes():
    new, ch = apply_action(Program.parse(PROG), parse_action("# @part wheels\n\n"))
    assert new.names == ["body"] and ("delete", "wheels") in ch


def test_harness_blocks_match_program():
    h = _harness()
    code = Program.parse(PROG).to_code()
    blocks = h.split_blocks(code)
    assert [b[0] for b in blocks] == [None, "body", "wheels"]
    # số dòng: khối bắt đầu ngay sau dòng dấu
    lines = code.splitlines()
    for name, start, text in blocks[1:]:
        assert lines[start - 1] == f"# @part {name}"
    assert h.split_blocks("import bpy\nx=1\n") is None


@pytest.mark.parametrize("path", sorted(glob.glob(os.path.join(PT, "lib", "examples", "*.py"))))
def test_examples_pass_sandbox(path):
    h = _harness()
    src = open(path, encoding="utf-8").read()
    assert h.check_code(src) == []
    p = Program.parse(src)
    assert len(p) >= 3 and all(b.strip() for _, b in p.parts)


def test_t2a_doc_covers_api():
    from api_doc import t2a_doc
    import ast
    doc = t2a_doc()
    tree = ast.parse(open(os.path.join(PT, "lib", "t2a_lib.py"), encoding="utf-8").read())
    names = next(ast.literal_eval(n.value) for n in tree.body
                 if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "__all__")
    for n in names:
        if n not in ("COLORS", "Part"):
            assert f"\n{n}(" in doc, n
    assert len(doc) < 8000


# ------------------------------------------------------------------------------------------------ feedback
def _save_rgba(path, mask, rgb=(180, 180, 180)):
    a = np.zeros(mask.shape + (4,), np.uint8)
    a[mask, :3] = rgb
    a[mask, 3] = 255
    Image.fromarray(a).save(path)


def _scene(tmp_path, shift=10):
    """Mục tiêu: hình vuông giữa ảnh. Ứng viên: cùng hình vuông nhưng dịch lên `shift` px, chia 2 bộ phận
    'top' (nửa trên) và 'bottom' (nửa dưới). → 'top' thò lên trên (+Z), thiếu một dải ở dưới gần 'bottom'."""
    H = W = 64
    tdir, cdir = tmp_path / "t", tmp_path / "c"
    tdir.mkdir()
    cdir.mkdir()
    T = np.zeros((H, W), bool)
    T[16:48, 16:48] = True
    C = np.zeros((H, W), bool)
    C[16 - shift:48 - shift, 16:48] = True
    pal = [[255, 0, 0], [0, 0, 255]]
    for az in (45, 135, 225, 315):
        _save_rgba(tdir / f"view_{az:03d}.png", T)
        _save_rgba(tdir / f"color_{az:03d}.png", T, (200, 40, 40))
        _save_rgba(cdir / f"view_{az:03d}.png", C)
        _save_rgba(cdir / f"color_{az:03d}.png", C, (120, 120, 120))
        idimg = np.zeros((H, W, 4), np.uint8)
        top = C.copy()
        top[32 - shift:, :] = False
        bot = C & ~top
        idimg[top] = pal[0] + [255]
        idimg[bot] = pal[1] + [255]
        Image.fromarray(idimg).save(cdir / f"partid_{az:03d}.png")
    res = {"part_names": ["top", "bottom"], "part_ids": {"palette": pal},
           "parts": {"top": {"bbox": [[0, 0, 1], [1, 1, 2]], "tris": 12}, "bottom": {"bbox": [[0, 0, 0], [1, 1, 1]], "tris": 12}}}
    return str(tdir), str(cdir), res


def test_decode_ids_nearest():
    pal = [[0, 0, 0], [85, 170, 255]]
    img = np.zeros((2, 2, 4), np.uint8)
    img[0, 0] = [3, 1, 0, 255]
    img[0, 1] = [80, 168, 250, 255]
    ids = decode_ids(img, pal)
    assert ids.tolist() == [[1, 2], [0, 0]]


def test_analyze_directions(tmp_path):
    tdir, cdir, res = _scene(tmp_path)
    rep = analyze(tdir, cdir, res, {"rot_k": 0, "mirror": False})
    parts = {p["name"]: p for p in rep["parts"]}
    assert parts["top"]["out"] > 0.25 and "+Z" in parts["top"]["dir"]
    assert parts["bottom"]["out"] == 0
    assert rep["missing"] and rep["missing"][0]["near"] == "bottom" and "-Z" in rep["missing"][0]["dir"]
    assert os.path.exists(rep["overlay"])
    assert rep["colors"] and rep["colors"][0]["diff"] > 0.12
    txt = format_report(rep, "color")
    assert "top" in txt and "sticks out" in txt and "Colors" in txt
    assert "Colors" not in format_report(rep, "shape")


def test_analyze_perfect_match(tmp_path):
    tdir, cdir, res = _scene(tmp_path, shift=0)
    rep = analyze(tdir, cdir, res, {})
    assert all(v["iou"] == 1.0 for v in rep["views"])
    assert not rep["missing"] and all(p["out"] == 0 for p in rep["parts"])


def test_dir_words():
    assert dir_words(0, 0, 1) == "+Z (up)"
    assert dir_words(0, -1, 0) == "-Y (front)"
    assert "+X" in dir_words(1, 0, 0.9) and "+Z (up)" in dir_words(1, 0, 0.9)


# ------------------------------------------------------------------------------------------------ session
def _ev(total, ok=True, error=None, part=None):
    return {"score": {"total": total, "ok": ok, "error": error, "error_part": part, "iou": total, "tris": 100},
            "res": {}, "report": None, "out_dir": "/nonexistent", "code": ""}


def test_session_flow():
    task = {"id": "t", "images": ["a.png", "b.png", "c.png", "d.png"], "target_dir": "x"}
    s = Session(task, SessionConfig(max_turns=8, stages=(("shape", 4), ("color", 2)), plateau=5))
    assert "COMPLETE program" in s.observe()["text"]
    code = s.prepare(PROG)
    assert "# @part body" in code
    s.commit(_ev(0.3))
    assert s.cur.names == ["body", "wheels"] and s.turn == 1
    # sửa lỗi → không nhận, báo tên bộ phận
    code = s.prepare("# @part wheels\nboom()\n")
    s.commit(_ev(-1, ok=False, error="NameError: boom", part="wheels"))
    assert "boom" not in s.cur.to_code()
    o = s.observe()
    assert "FAILED in part 'wheels'" in o["text"] and "NOT applied" in o["text"]
    # cải thiện
    s.prepare("# @part roof\nbox(1, on='body')\n")
    s.commit(_ev(0.5))
    assert s.best_ev["score"]["total"] == 0.5 and s.cur.names[-1] == "roof"
    # tệ đi rồi revert
    s.prepare("# @delete body")
    s.commit(_ev(0.1))
    assert s.cur.names == ["wheels", "roof"]
    assert s.prepare("# @revert") is None
    s.commit(None)
    assert s.cur.names == ["body", "wheels", "roof"]
    assert s.stage == "color"  # hết 4 lượt giai đoạn hình
    s.prepare("# @done")
    s.commit(None)
    assert s.done
    r = s.result()
    assert r["reward"] == 0.5 and "roof" in r["code"]
    assert len(s.log) == 6 and s.log[1]["accepted"] is False


def test_session_first_turn_error_keeps_program():
    s = Session({"id": "t", "images": ["a.png"], "target_dir": "x"}, SessionConfig())
    s.prepare(PROG)
    s.commit(_ev(-1, ok=False, error="SyntaxError", part="body"))
    o = s.observe()
    assert s.cur is not None and "does not run yet" in o["text"] and o["images"] == ["a.png"]


def test_session_improve_mode_rolls_back():
    s = Session({"id": "t", "images": ["a.png"], "target_dir": "x"}, SessionConfig(accept="improve"))
    s.prepare(PROG)
    s.commit(_ev(0.5))
    s.prepare("# @delete wheels")
    s.commit(_ev(0.4))
    assert s.cur.names == ["body", "wheels"]
    assert "rolled back" in s.observe()["text"]


# ------------------------------------------------------------------------------------------------ tự động hoá
from agent.auto import AutoConfig, AutoResult, drive, fit_colors, fit_part, repair  # noqa: E402
from agent.params import color_sites, find_literals, recolor, reduce_sides, repair_block, rewrite  # noqa: E402


def test_literal_rules():
    code = ('for i in range(3):\n    box((1.2, 0.5, 2), at=(0, 1.5), color=(0.8, 0.1, 0.1), sides=12, rot=(0, 0, 30))\n'
            'array(get("a"), 4, (0.6, 0, 0))\nx = v[1] * 0.5\nmirror=True\n')
    L = {(code.splitlines()[l.line - 1][l.col:l.end_col], l.line): l for l in find_literals(code)}
    fit = {k[0] for k, l in L.items() if not l.frozen}
    assert {"1.2", "0.5", "1.5", "30", "0.6"} <= fit
    assert "2" in fit                             # số nguyên trong kích thước theo vị trí vẫn được khớp
    for frozen in ("3", "12", "0.8", "4"):        # range, sides, màu, số bản sao
        assert frozen not in fit
    assert L[("30", 2)].angle


def test_rewrite_keeps_rest():
    code = "box((1.0, -2.0, 3), at=(0, 0.5))\n"
    lits = [l for l in find_literals(code) if not l.frozen]
    out = rewrite(code, {lits[0]: 1.25, lits[1]: -2.5})
    assert out == "box((1.25, -2.5, 3), at=(0, 0.5))\n"


def test_reduce_sides_and_colors():
    code = 'cylinder((1, 1, 2), sides=32)\nsphere(1, at=(0, 0))\ncone((1, 1, 1),)\n'
    out, n = reduce_sides(code)
    assert n == 3 and "sides=16" in out and "segments=8" in out and "cone((1, 1, 1), sides=8)" in out
    code = 'box(1, color="red")\nbox(1, color="#00ff00" if a else (0.0, 0.0, 1.0))\npaint(get("x"), "white")\n'
    sites = {s[4] for s in color_sites(code)}
    assert (0, 255, 0) in sites and (0, 0, 255) in sites and (242, 242, 242) in sites
    out, n = recolor(code, {(0, 0, 255): "#123456"})
    assert n == 1 and '"#123456"' in out


def test_repair_and_import():
    txt, notes = repair_block("box(1)\nSure, here is the updated part:\nbox(2, at=(1,\n")
    assert txt.startswith("box(1)") and notes
    p, notes = repair(Program.parse("# @part a\nbox(1)\n"), ["a"])
    assert "t2a_lib" in p.setup and notes


def test_fit_part_converges():
    prog = Program.parse("from t2a_lib import *\n# @part a\nbox((1.0, 2.0, 0.5), at=(0, 0, 0.8))\n")
    target = [1.4, 1.5, 0.65, 0.6]

    def score(code):
        body = Program.parse(code).get("a")
        vals = [l.value for l in find_literals(body) if not l.frozen]
        return {"total": 1 - sum((v - t) ** 2 for v, t in zip(vals, target))}
    f0 = score(prog.to_code())["total"]
    g = fit_part(prog, "a", f0, 2.0, AutoConfig(fit_evals=80))
    res = drive({0: (g, {})}, {"fit": lambda items, tag: [score(c) for _, c in items]})[0]
    p2, f1, nl, ne = res
    assert nl == 4 and ne <= 81 and f1 > f0 and f1 > 0.97


def test_fit_colors_synthetic(tmp_path):
    H = W = 32
    tdir, cdir = tmp_path / "t", tmp_path / "c"
    tdir.mkdir()
    cdir.mkdir()
    m = np.zeros((H, W), bool)
    m[8:24, 8:24] = True
    for az in (45, 135, 225, 315):
        _save_rgba(tdir / f"color_{az:03d}.png", m, (200, 40, 40))
        _save_rgba(cdir / f"color_{az:03d}.png", m, (120, 120, 120))
        idimg = np.zeros((H, W, 4), np.uint8)
        idimg[m] = [85, 0, 0, 255]
        Image.fromarray(idimg).save(cdir / f"matid_{az:03d}.png")
        pimg = np.zeros((H, W, 4), np.uint8)
        pimg[m] = [0, 85, 0, 255]
        pimg[16:24, 8:24] = [0, 0, 85, 255]      # nửa dưới là bộ phận khác, cùng màu xám
        Image.fromarray(pimg).save(cdir / f"partid_{az:03d}.png")
    res = {"mat_ids": {"names": ["t2a_9b9b9b_plastic"], "palette": [[85, 0, 0]]},
           "part_names": ["top", "bot"], "part_ids": {"palette": [[0, 85, 0], [0, 0, 85]]}}
    out = fit_colors(str(tdir), str(cdir), res, {})
    assert set(out) == {"top", "bot"} and list(out["top"]) == [(155, 155, 155)]
    new = out["top"][(155, 155, 155)]
    r, g_, b = (int(new[i:i + 2], 16) for i in (1, 3, 5))
    assert r > 220 and g_ < 80 and b < 80        # đỏ hơn tham chiếu đã render (bù hệ số chiếu sáng < 1)


def test_adopt_auto():
    s = Session({"id": "t", "images": ["a.png"], "target_dir": "x"}, SessionConfig())
    s.prepare(PROG)
    s.commit(_ev(0.4), finish=False)
    assert s.auto_job(AutoConfig()) is not None
    better = Program.parse(PROG.replace("(2, 3, 1)", "(2.2, 3, 1)"))
    s.adopt_auto(AutoResult(better, _ev(0.55), ["tuned numbers of body"]))
    s.finish_turn()
    assert "2.2" in s.cur.to_code() and s.total(s.best_ev) == 0.55 and s.turn == 1
    o = s.observe()["text"]
    assert "auto-tuning" in o and "auto -> 0.550" in o
    s.prepare("# @part body\nbox(1)\n")
    s.commit(_ev(0.5), finish=False)
    s.adopt_auto(AutoResult(s.cur, _ev(0.45), ["tuned numbers of body"]))   # tệ hơn → không nhận
    s.finish_turn()
    assert s.total(s.cur_ev) == 0.5 and s.log[-1]["auto"]["accepted"] is False


def test_order_parts_rotates():
    from agent.auto import _order_parts
    prog = Program.parse(PROG + "# @part roof\nbox(1)\n")
    ev = {"report": {"parts": [{"name": "body", "share": 0.6, "out": 0.3}, {"name": "roof", "share": 0.2, "out": 0.3}],
                     "missing": [{"near": "wheels", "frac": 0.1}]}}
    assert _order_parts(prog, ev, [], 2) == ["body", "wheels"]
    assert _order_parts(prog, ev, [], 2, {"body": 3}) == ["wheels", "roof"]
    assert _order_parts(prog, ev, ["roof"], 2, {"body": 3})[0] == "roof"


def test_polish_adopts_only_gain():
    s = Session({"id": "t", "images": ["a.png"], "target_dir": "x"}, SessionConfig())
    s.prepare(PROG)
    s.commit(_ev(0.5))
    assert s.polish_job(AutoConfig()) is not None
    s.adopt_polish(AutoResult(s.best, _ev(0.49), ["tuned numbers of body"]))
    assert s.total(s.best_ev) == 0.5 and s.log[-1]["stage"] == "polish" and not s.log[-1]["accepted"]
    s.adopt_polish(AutoResult(s.best, _ev(0.6), ["tuned numbers of body"]))
    assert s.total(s.best_ev) == 0.6 and s.log[-1]["accepted"]


def test_fit_colors_robust_to_overlap(tmp_path):
    """30% pixel của bộ phận đè lên vùng đỏ của tham chiếu (bộ phận lệch chỗ): màu khớp vẫn phải trắng."""
    H = W = 40
    tdir, cdir = tmp_path / "t", tmp_path / "c"
    tdir.mkdir()
    cdir.mkdir()
    m = np.zeros((H, W), bool)
    m[5:35, 5:35] = True
    for az in (45, 135, 225, 315):
        ref = np.zeros((H, W, 4), np.uint8)
        ref[m] = [235, 235, 235, 255]
        ref[5:14, 5:35] = [200, 30, 30, 255]
        Image.fromarray(ref).save(tdir / f"color_{az:03d}.png")
        _save_rgba(cdir / f"color_{az:03d}.png", m, (150, 150, 150))
        for name, col in (("matid", [85, 0, 0]), ("partid", [0, 85, 0])):
            im = np.zeros((H, W, 4), np.uint8)
            im[m] = col + [255]
            Image.fromarray(im).save(cdir / f"{name}_{az:03d}.png")
    res = {"mat_ids": {"names": ["t2a_9b9b9b_plastic"], "palette": [[85, 0, 0]]},
           "part_names": ["tower"], "part_ids": {"palette": [[0, 85, 0]]}}
    new = fit_colors(str(tdir), str(cdir), res, {})["tower"][(155, 155, 155)]
    r, g_, b = (int(new[i:i + 2], 16) for i in (1, 3, 5))
    assert min(r, g_, b) > 200 and r - b < 15
