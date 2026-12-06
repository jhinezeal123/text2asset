"""Test local cho bộ sinh chương trình (gen_assets → Forma) và dữ liệu replay: python -m pytest -q posttrain/tests/test_replay.py"""
import json
import os
import random
import re
import sys

import pytest
from PIL import Image

PT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, PT)
sys.path.insert(0, os.path.join(PT, "data"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent.session as session_mod  # noqa: E402
from agent.program import Program  # noqa: E402
from agent.session import Session, SessionConfig  # noqa: E402
from compile.driver import check  # noqa: E402
from gen_assets import GENERATORS, generate  # noqa: E402
from replay import (ImageStore, ReplayPolicy, export, forma_program, heavy, programs_from_parquet, soften,  # noqa: E402
                    split_of, spurious)

CATS = list(GENERATORS)


def _valid(code: str, strict: bool = True) -> bool:
    return check(code, strict=strict)["ok"]


@pytest.mark.parametrize("cat", CATS)
def test_generator_programs_valid(cat):
    for seed in range(20):
        g = forma_program(cat, seed)
        assert g is not None and _valid(g["code"]), (cat, seed)
        p = Program.parse(g["code"])
        assert p.names == g["parts"] and len(p) >= 3, g["id"]
        assert "t2a_lib" not in g["code"] and "__model" not in g["code"] and "t2a_model" not in g["code"]
        assert g == forma_program(cat, seed)  # xác định theo seed


@pytest.mark.parametrize("cat", CATS)
def test_soften_and_heavy_stay_valid(cat):
    r = random.Random(0)
    changed = recolored = 0
    for seed in range(12):
        p = Program.parse(forma_program(cat, seed)["code"])
        for n, b in p.parts:
            s = soften(b, r, color_p=1.0)
            assert _valid(f"# @part {n}\n{s}", strict=False), (n, s)
            recolored += s.count("color(") > 0 and s != b
            hv = heavy(b, r, swap_p=1.0)
            if hv is not None:
                assert _valid(f"# @part {n}\n{hv}", strict=False), (n, hv)
                assert not re.search(r"(cyl|sphere)\(.*bevel\(|box\(.*segs=", hv)  # đổi hình: bỏ tham số riêng
                changed += hv.strip() != b.strip()
    assert changed > 0 and recolored > 0


def test_spurious_name_and_place():
    r = random.Random(1)
    bb = {"body": {"bbox": [[-1, -2, 0], [1, 2, 1]]}}
    for _ in range(20):
        name, code = spurious(["body", "extra"], bb, r)
        assert name not in ("body", "extra") and code.startswith(f"{name} = ")
        assert _valid(f"# @part {name}\n{code}"), code


def test_programs_from_parquet(tmp_path):
    """Pilot cũ (nhãn t2a_lib theo lượt) → đáp án Forma: lấy nhãn first/add theo thứ tự, bỏ fix/delete/done."""
    import pandas as pd
    g = generate("car", 3)
    p = Program.parse(g["code"])
    rows = [{"task": g["id"], "turn": 0, "kind": "first", "target": f"from t2a_lib import *\n# @part {p.parts[0][0]}\n{p.parts[0][1]}"}]
    for i, (n, b) in enumerate(p.parts[1:], 1):
        rows.append({"task": g["id"], "turn": i, "kind": "add", "target": f"# @part {n}\n{b}"})
    rows.insert(2, {"task": g["id"], "turn": 99, "kind": "delete", "target": "# @delete extra"})
    rows.append({"task": g["id"], "turn": 100, "kind": "done", "target": "# @done"})
    for r in rows:
        r.update(category="car", license="CC0-1.0")
    pd.DataFrame(rows).to_parquet(tmp_path / "pilot.parquet")
    progs, bad = programs_from_parquet([str(tmp_path / "pilot.parquet")])
    assert not bad and len(progs) == 1
    assert progs[0]["code"] == forma_program("car", 3)["code"]


def _fake_ev(tmp, tag, total, names):
    od = tmp / tag
    od.mkdir(exist_ok=True)
    for a in (45, 135, 225, 315):
        im = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
        im.paste((200, 0, 0, 255), (4, 4, 12, 12))
        im.save(od / f"color_{a:03d}.png")
    Image.new("RGB", (16, 16), (0, 0, 200)).save(od / "overlay.png")
    rep = {"parts": [{"name": n, "share": 1.0 / max(len(names), 1)} for n in names], "overlay": str(od / "overlay.png")}
    res = {"parts": {n: {"bbox": [[-1, -1, 0], [1, 1, 1]]} for n in names}}
    return {"score": {"total": total, "ok": True, "tris": 100}, "res": res, "report": rep, "out_dir": str(od), "code": ""}


def _run(tmp_path, monkeypatch, cat, seed, pol_seed=0, spurious_p=0.35):
    monkeypatch.setattr(session_mod, "format_report", lambda rep, stage: "REPORT")
    refs = []
    for a in (45, 135, 225, 315):
        f = tmp_path / f"ref_{a}.png"
        Image.new("RGBA", (16, 16), (0, 200, 0, 255)).save(f)
        refs.append(str(f))
    g = forma_program(cat, seed)
    gt = Program.parse(g["code"])
    n = len(gt) + 3
    s = Session({"id": g["id"], "images": refs, "target_dir": "x"},
                SessionConfig(max_turns=n, stages=(("shape", n),), plateau=99, mode="one_part"))
    pol = ReplayPolicy({g["id"]: g["code"]}, seed=pol_seed, spurious_p=spurious_p)
    step = 0
    while not s.done:
        obs = s.observe()
        text = pol.act(obs, s)
        code = s.prepare(text)
        s._pending["rec"].update(obs_text=obs["text"], obs_images=obs["images"])
        ev = None
        if code is not None:
            bad = pol.labels[(s.id, s.turn)].get("bad_emitted")
            ev = _fake_ev(tmp_path, f"s{step}", 0.4 if bad else 0.6, Program.parse(code).names)
        s.commit(ev)
        step += 1
    return g, gt, s, pol


@pytest.mark.parametrize("cat,seed", [(c, sd) for c in CATS for sd in range(4)])
def test_replay_session_sequence(tmp_path, monkeypatch, cat, seed):
    g, gt, s, pol = _run(tmp_path, monkeypatch, cat, seed)
    labs = [pol.labels[(s.id, t)] for t in range(s.turn)]
    kinds = [l["kind"] for l in labs]
    assert kinds[0] == "first" and kinds[-1] == "done"
    assert kinds.count("add") >= len(gt) - 1
    assert kinds.count("fix") + kinds.count("delete") == 1
    # nhãn thêm bộ phận đúng thứ tự đáp án, mỗi bộ phận đúng một lần
    adds = [l["part"] for l in labs if l["kind"] in ("first", "add") and not l.get("bad_emitted")]
    assert adds == gt.names
    # mẫu sửa/xoá đi ngay sau lượt hỏng, nhãn = mã đáp án của bộ phận đó / lệnh xoá
    i = next(i for i, l in enumerate(labs) if l["kind"] in ("fix", "delete"))
    assert labs[i - 1].get("bad_emitted")
    if labs[i]["kind"] == "fix":
        assert labs[i]["target"] == f"# @part {labs[i]['part']}\n{gt.get(labs[i]['part'])}"
        assert labs[i]["drop"] == pytest.approx(0.2)
    else:
        assert labs[i]["target"] == f"# @delete {labs[i]['part']}"
    # trạng thái cuối: đủ mọi bộ phận đáp án, không còn bộ phận thừa
    assert s.cur.names == gt.names
    assert "ONE PART PER TURN" in s.log[0]["obs_text"] and "exactly ONE of" in s.log[1]["obs_text"]


def test_export_rows(tmp_path, monkeypatch):
    g, gt, s, pol = _run(tmp_path, monkeypatch, "car", 3)
    out = tmp_path / "ds"
    store = ImageStore(str(out))
    rows = export([s], pol, {g["id"]: g}, str(out), store)
    assert len(rows) == s.turn
    assert rows[0]["kind"] == "first" and len(rows[0]["images"]) == 4
    assert all(len(r["images"]) == 9 for r in rows[1:])
    for r in rows:
        for im in r["images"]:
            assert os.path.exists(out / im) and im.endswith(".webp")
        assert r["split"] == split_of(g["id"]) and r["license"] == "CC0-1.0"
    assert Image.open(out / rows[1]["images"][4]).mode == "RGBA"  # giữ alpha để ghép nền lúc train
    assert len(store.map) == 4 + 5 * (s.turn - 1)
    bad = [r for r in rows if r.get("bad_emitted")]
    assert len(bad) == 1 and bad[0]["emitted"] != bad[0]["target"]
    json.dumps(rows)


def test_load_mix_rows(tmp_path):
    """Trộn dòng 3DCodeData (bpy thuần) chống thiên vị t2a_lib: chỉ mode=image, có ảnh, lọc est_len, tách train/eval."""
    import io

    import pandas as pd

    from sft.sft_replay import load_mix_rows

    def webp():
        b = io.BytesIO()
        Image.new("RGB", (16, 16), (90, 120, 200)).save(b, format="WEBP")
        return b.getvalue()

    rows = []
    for i in range(8):
        rows.append({"factory": f"chair/f{i}", "category": "chair", "split": "eval" if i >= 6 else "train",
                     "mode": "image", "code_clean": f"import bpy\nbpy.ops.mesh.primitive_cube_add(size={i + 1})\n",
                     "est_len": 100 if i != 3 else 99999, "img_bytes": [webp(), webp()]})
    rows.append({**rows[0], "factory": "x/text", "mode": "text"})
    rows.append({**rows[0], "factory": "x/noimg", "img_bytes": []})
    path = tmp_path / "mix.parquet"
    pd.DataFrame(rows).to_parquet(path)
    tr, va = load_mix_rows([str(path)], 10, 10, str(tmp_path / "work"), "SYS", max_est_len=1000, seed=0)
    assert len(tr) == 5 and len(va) == 2                      # 1 dòng quá dài, 1 text, 1 không ảnh bị bỏ
    assert {r["split"] for r in va} == {"val"} and all(r["task"].startswith("chair_f") for r in tr + va)
    for r in tr + va:
        assert r["kind"] == "plain_bpy" and r["raw_images"] and r["system"] == "SYS" and len(r["images"]) == 2
        assert all(os.path.exists(p) for p in r["images"]) and r["target"].startswith("import bpy")
        assert r["obs_text"].strip()
