"""Test local cho vòng sửa theo bộ phận (chương trình Forma-Pipe): python -m pytest -q posttrain/tests/test_agent.py"""
import os
import sys

import numpy as np
from PIL import Image

PT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, PT)
from agent.feedback import analyze, decode_ids, dir_words, format_report  # noqa: E402
from agent.program import Program, apply_action, describe, parse_action  # noqa: E402
from agent.session import Session, SessionConfig  # noqa: E402

PROG = """w = 0.3
# @part body
body = box(2, 3, 1, at=(0, 0, 0.5)) | color(0.8, 0.1, 0.1)
# @part wheels
wheels = cyl(0.4, w, rot=(0, 90, 0), at=(1, 1, 0.4))
  | add(cyl(0.4, w, rot=(0, 90, 0), at=(1, -1, 0.4))) | mirror(x) | color(0.1, 0.1, 0.1)
"""


# ------------------------------------------------------------------------------------------------ program
def test_parse_roundtrip():
    p = Program.parse(PROG)
    assert p.setup.strip() == "w = 0.3"
    assert p.names == ["body", "wheels"]
    assert Program.parse(p.to_code()).to_code() == p.to_code()


def test_parse_action_edit_add_delete():
    p = Program.parse(PROG)
    out = ("```forma\n# @part wheels\nwheels = cyl(0.3, 1, at=(1, 0, 0.3))\n# @part roof\nroof = box(1, 1, 1, z0=1)\n```"
           "\n# @delete body")
    a = parse_action(out)
    new, ch = apply_action(p, a)
    assert new.names == ["wheels", "roof"]
    assert ("edit", "wheels") in ch and ("add", "roof") in ch and ("delete", "body") in ch
    assert "edited wheels" in describe(ch)


def test_parse_action_variants():
    a = parse_action("<think>hmm</think>\n# @part Front Wheels:\nf = box(1, 1, 1)\n")
    assert a.edits[0][0] == "Front_Wheels"
    a = parse_action("x = 1\n# @part a\na = box(1, 1, 1)\n")
    assert a.warnings and a.edits == [("a", "a = box(1, 1, 1)")]      # dòng lạc trước khối đầu bị bỏ, có cảnh báo
    a = parse_action("# @revert")
    assert a.revert and not a.edits
    a = parse_action("# @done")
    assert a.done
    a = parse_action("m = box(1, 1, 1)\n")                             # không có dấu khối → viết lại cả bài
    assert a.full is not None and a.warnings
    a = parse_action(PROG, first_turn=True)
    assert a.full.names == ["body", "wheels"]
    a = parse_action("# @part setup\nw = 0.5\nS = 2\n")
    new, ch = apply_action(Program.parse(PROG), a)
    assert "S = 2" in new.setup and ("edit", "setup") in ch


def test_empty_body_deletes():
    new, ch = apply_action(Program.parse(PROG), parse_action("# @part wheels\n\n"))
    assert new.names == ["body"] and ("delete", "wheels") in ch


def test_harness_blocks_match_program():
    from env.harness import error_part, part_blocks
    code = Program.parse(PROG).to_code()
    blocks = part_blocks(code)
    assert [(b, v) for b, v, _ in blocks] == [("body", "body"), ("wheels", "wheels")]
    lines = code.splitlines()
    for name, _, start in blocks:
        assert lines[start] == f"# @part {name}"
    assert part_blocks("m = box(1, 1, 1)\n") == []
    assert error_part(code, "line 7: bad") == "wheels" and error_part(code, "line 1: bad") == "setup"


def test_system_prompt_has_forma_spec():
    from agent.run import system_text
    t = system_text()
    assert "# @part" in t and "box(" in t and "Forma-Pipe reference" in t and "t2a_lib" not in t


def test_system_prompt_no_double_spec(tmp_path):
    from agent.run import system_text
    p = tmp_path / "sys.txt"
    p.write_text("custom\n# Forma-Pipe reference\nfoo\n", encoding="utf-8")
    t = system_text(str(p))
    assert t.count("# Forma-Pipe reference") == 1


def test_session_one_part_mode():
    s = Session({"id": "t", "images": ["a.png"], "target_dir": "x"}, SessionConfig(mode="one_part"))
    o0 = s.observe()
    assert "ONE PART PER TURN" in o0["text"]
    s.prepare("# @part body\nbody = box(1, 1, 1)\n")
    s.commit(_ev(0.4))
    o1 = s.observe()
    assert "Reply with exactly ONE of:" in o1["text"]


def test_session_clean_obs_mode_zero_gt_leakage(tmp_path):
    from agent.run import system_text

    sys_clean = system_text(os.path.join(PT, "agent", "prompts", "system_clean.txt"))
    assert "overlay" not in sys_clean.lower() and "auto-tuner" not in sys_clean.lower()
    assert "Forma-Pipe reference" in sys_clean

    od = tmp_path / "r0"
    od.mkdir()
    mask = np.ones((16, 16), dtype=bool)
    for az in (45, 135, 225, 315):
        _save_rgba(od / f"color_{az:03d}.png", mask)
    ev_clean = {
        "score": {"total": 0.654, "ok": True, "iou": 0.72, "f_5": 0.68, "tris": 420, "floating_parts": 1},
        "res": {
            "ok": True, "tris": 420, "watertight": True, "n_islands": 2,
            "floating_parts": 1, "floating_macro": 1, "floating_micro": 0, "self_intersections": 0,
            "parts": {
                "body": {"bbox": [[-0.5, -0.5, 0.0], [0.5, 0.5, 1.0]], "tris": 220},
                "top": {"bbox": [[-0.2, -0.2, 1.2], [0.2, 0.2, 1.5]], "tris": 200},
            },
            "forma": {"warnings": []},
        },
        "report": {"overlay": str(od / "overlay.png"), "parts": [], "missing": [], "views": []},
        "out_dir": str(od),
        "code": "",
    }

    for refs, prompt in (
        ([], "Build a stepped pedestal"),
        (["ref0.png"], ""),
        (["r0.png", "r1.png", "r2.png", "r3.png"], "Build a box"),
    ):
        s = Session(
            {"id": "t", "images": refs, "prompt": prompt, "target_dir": "x"},
            SessionConfig(mode="one_part", obs_mode="clean", max_turns=6),
        )
        o0 = s.observe()
        assert o0["n_ref"] == len(refs) and o0["images"] == refs
        s.prepare("# @part body\nbody = box(1, 1, 1)\n# @part top\ntop = box(0.4, 0.4, 0.3, at=(0, 0, 1.35))")
        s.commit(ev_clean)
        o1 = s.observe()
        assert o1["n_ref"] == len(refs)
        assert len(o1["images"]) == len(refs) + 4
        assert not any("overlay" in p for p in o1["images"])
        txt = o1["text"]
        assert "Geometry audit:" in txt and "watertight: yes" in txt
        assert "Floating pieces: 1 piece(s)" in txt
        assert "Parts (bbox in meters | tris):" in txt and "body: x[-0.500,0.500]" in txt
        for banned in ("overlay", "Score ", "silhouette IoU", "3D F-score", "0.654", "0.72", "0.68"):
            assert banned not in txt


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
    assert "COMPLETE Forma program" in s.observe()["text"]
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
    s.prepare("# @part roof\nroof = box(1, 1, 1) | on(body)\n")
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
    code = ("n = 4\nw = 0.35\nb = box(1.2, 2, 0.5, at=(0, 1.5, 0.25)) | bevel(sharp, 0.05, segs=3)"
            " | rot(0, 0, 30) | color(0.8, 0.1, 0.1)\n"
            "c = cyl(0.1, 1) | array(4, (0.6, 0, 0)) | radial(6, r=-1.5) | subsurf(2)"
            " | mat(\"metal\", color=(0.5, 0.5, 0.5), metallic=0.9)\n")
    L = {(code.splitlines()[l.line - 1][l.col:l.end_col], l.line): l for l in find_literals(code)}
    fit = {k[0] for k, l in L.items() if not l.frozen}
    assert {"0.35", "1.2", "2", "0.5", "1.5", "0.25", "0.05", "30", "0.1", "1", "0.6", "-1.5"} <= fit
    for frozen in ("4", "3", "0.8", "6", "0.9"):        # phép gán trần, segs, màu, số bản sao, metallic
        assert frozen not in fit
    assert L[("30", 3)].angle and not L[("1.2", 3)].angle
    assert ("2", 4) not in {k for k, l in L.items() if not l.frozen}   # subsurf(2)


def test_rewrite_keeps_rest():
    code = "a = box(1.0, -2.0, 3, at=(0, 0.5, 1))\n"
    lits = [l for l in find_literals(code) if not l.frozen]
    out = rewrite(code, {lits[0]: 1.25, lits[1]: -2.5})
    assert out == "a = box(1.25, -2.5, 3, at=(0, 0.5, 1))\n"


def test_reduce_sides_and_colors():
    code = "a = cyl(1, 2, segs=32)\nb = sphere(1, at=(0, 0, 1)) | subsurf(2)\nc = cone(1, 0, 1,)\n"
    out, n = reduce_sides(code)
    assert n == 4 and "segs=16)" in out and "sphere(1, at=(0, 0, 1), segs=16)" in out and "subsurf(1)" in out
    assert "cone(1, 0, 1, segs=16)" in out
    code = ("a = box(1, 1, 1) | color(1, 0, 0)\n"
            "b = box(1, 1, 1) | mat(\"metal\", color=(0.0, 0.0, 1.0), metallic=0.9) | add(c | color(0, 1, 0))\n")
    sites = {s[4] for s in color_sites(code)}
    assert sites == {(255, 0, 0), (0, 0, 255), (0, 255, 0)}
    out, n = recolor(code, {(0, 0, 255): "#336699", (255, 0, 0): "#000000"})
    assert n == 2 and "color=(0.2, 0.4, 0.6)" in out and "color(0, 0, 0)" in out


def test_repair_and_import():
    txt, notes = repair_block("a = box(1, 1, 1)\nSure, here is the updated part:\nb = box(2, at=(1,\n")
    assert txt.startswith("a = box(1, 1, 1)") and notes
    assert repair_block("a = box(1, 1, 1) | add(other)\n") == ("a = box(1, 1, 1) | add(other)\n", [])  # tham chiếu khối khác
    p, notes = repair(Program.parse("# @part a\na = box(1, 1, 1)\n"), ["a"])
    assert p.setup == "" and not notes


def test_fit_part_converges():
    prog = Program.parse("# @part a\na = box(1.0, 2.0, 0.5, at=(0, 0, 0.8))\n")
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
    res = {"mat_ids": {"names": ["m0"], "colors": ["#9b9b9b"], "palette": [[85, 0, 0]]},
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
    better = Program.parse(PROG.replace("box(2, 3, 1", "box(2.2, 3, 1"))
    s.adopt_auto(AutoResult(better, _ev(0.55), ["tuned numbers of body"]))
    s.finish_turn()
    assert "2.2" in s.cur.to_code() and s.total(s.best_ev) == 0.55 and s.turn == 1
    o = s.observe()["text"]
    assert "auto-tuning" in o and "auto -> 0.550" in o
    s.prepare("# @part body\nbody = box(1, 1, 1)\n")
    s.commit(_ev(0.5), finish=False)
    s.adopt_auto(AutoResult(s.cur, _ev(0.45), ["tuned numbers of body"]))   # tệ hơn → không nhận
    s.finish_turn()
    assert s.total(s.cur_ev) == 0.5 and s.log[-1]["auto"]["accepted"] is False


def test_order_parts_rotates():
    from agent.auto import _order_parts
    prog = Program.parse(PROG + "# @part roof\nroof = box(1, 1, 1)\n")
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
    res = {"mat_ids": {"names": ["m0"], "colors": ["#9b9b9b"], "palette": [[85, 0, 0]]},
           "part_names": ["tower"], "part_ids": {"palette": [[0, 85, 0]]}}
    new = fit_colors(str(tdir), str(cdir), res, {})["tower"][(155, 155, 155)]
    r, g_, b = (int(new[i:i + 2], 16) for i in (1, 3, 5))
    assert min(r, g_, b) > 200 and r - b < 15
