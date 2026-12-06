"""Test local cho dữ liệu replay (autogen_forma → FormaSession): python -m pytest -q posttrain/tests/test_replay.py"""
import json
import os
import random
import re
import sys

import pytest
from PIL import Image

PT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, PT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent.session as session_mod  # noqa: E402
from agent.program import Program  # noqa: E402
from agent.session import Session, SessionConfig  # noqa: E402
from data.autogen_forma import FAMILIES, generate_one  # noqa: E402
from data.replay import ImageStore, ReplayPolicy, export, heavy, soften, split_of, spurious  # noqa: E402
from env.forma import FormaError, FormaSession, FormaTrap  # noqa: E402


def _valid(code: str, strict: bool = True) -> bool:
    try:
        FormaSession().eval(code, strict=strict)
        return True
    except (FormaError, FormaTrap):
        return False


@pytest.mark.parametrize("fam", FAMILIES)
def test_soften_and_heavy_stay_valid(fam):
    r = random.Random(0)
    changed = recolored = 0
    for seed in range(6):
        p = Program.parse(generate_one(fam, seed)["code"])
        for n, b in p.parts:
            s = soften(b, r, color_p=1.0)
            assert _valid(f"# @part {n}\n{s}", strict=False), (n, s)
            recolored += s.count("color") > 0 and s != b
            hv = heavy(b, r, swap_p=1.0)
            if hv is not None:
                assert _valid(f"# @part {n}\n{hv}", strict=False), (n, hv)
                assert not re.search(r"(cyl|sphere)\(.*bevel\(|box\(.*segs=", hv)
                changed += hv.strip() != b.strip()
    assert changed > 0 and recolored > 0


def test_spurious_name_and_place():
    r = random.Random(1)
    bb = {"body": {"bbox": [[-1, -2, 0], [1, 2, 1]]}}
    for _ in range(20):
        name, code = spurious(["body", "extra"], bb, r)
        assert name not in ("body", "extra") and code.startswith(f"{name} = ")
        assert _valid(f"# @part {name}\n{code}"), code


def _fake_ev(tmp, tag, total, names):
    od = tmp / tag
    od.mkdir(exist_ok=True)
    for a in (45, 135, 225, 315):
        im = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
        im.paste((200, 0, 0, 255), (4, 4, 12, 12))
        im.save(od / f"color_{a:03d}.png")
    Image.new("RGB", (16, 16), (0, 0, 200)).save(od / "overlay.png")
    rep = {"parts": [{"name": n, "share": 1.0 / max(len(names), 1)} for n in names], "overlay": str(od / "overlay.png")}
    res = {
        "parts": {n: {"bbox": [[-1, -1, 0], [1, 1, 1]]} for n in names},
        "tris": 240,
        "watertight": True,
        "n_islands": 1,
        "floating_parts": 0,
        "bbox": [[-1, -1, 0], [1, 1, 1]],
    }
    return {"score": {"total": total, "ok": True, "tris": 240}, "res": res, "report": rep, "out_dir": str(od), "code": ""}


def _run(tmp_path, monkeypatch, fam, seed, pol_seed=0, spurious_p=0.35, obs_mode="clean"):
    monkeypatch.setattr(session_mod, "format_report", lambda rep, stage: "REPORT")
    refs = []
    for a in (45, 135, 225, 315):
        f = tmp_path / f"ref_{a}.png"
        Image.new("RGBA", (16, 16), (0, 200, 0, 255)).save(f)
        refs.append(str(f))
    g = generate_one(fam, seed)
    g["category"] = g["family"]
    g["style"] = "forma"
    g["license"] = "CC0-1.0"
    gt = Program.parse(g["code"])
    n = len(gt) + 3
    s = Session(
        {"id": g["id"], "images": refs, "target_dir": "x"},
        SessionConfig(max_turns=n, stages=(("shape", n),), plateau=99, mode="one_part", obs_mode=obs_mode),
    )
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


@pytest.mark.parametrize("fam", FAMILIES)
def test_replay_session_sequence(tmp_path, monkeypatch, fam):
    g, gt, s, pol = _run(tmp_path, monkeypatch, fam, 0, obs_mode="clean")
    labs = [pol.labels[(s.id, t)] for t in range(s.turn)]
    kinds = [l["kind"] for l in labs]
    assert kinds[0] == "first" and kinds[-1] == "done"
    assert kinds.count("add") >= len(gt) - 1
    assert kinds.count("fix") + kinds.count("delete") == 1
    adds = [l["part"] for l in labs if l["kind"] in ("first", "add") and not l.get("bad_emitted")]
    assert adds == gt.names
    i = next(i for i, l in enumerate(labs) if l["kind"] in ("fix", "delete"))
    assert labs[i - 1].get("bad_emitted")
    if labs[i]["kind"] == "fix":
        assert labs[i]["target"] == f"# @part {labs[i]['part']}\n{gt.get(labs[i]['part'])}"
        assert labs[i]["drop"] == pytest.approx(0.2)
    else:
        assert labs[i]["target"] == f"# @delete {labs[i]['part']}"
    assert s.cur.names == gt.names
    assert "ONE PART PER TURN" in s.log[0]["obs_text"] and "Reply with ONE of:" in s.log[1]["obs_text"]
    assert "Score=" not in s.log[1]["obs_text"]


def test_export_rows(tmp_path, monkeypatch):
    g, gt, s, pol = _run(tmp_path, monkeypatch, "cad_assembly", 1, obs_mode="legacy")
    out = tmp_path / "ds"
    store = ImageStore(str(out))
    rows = export([s], pol, {g["id"]: g}, str(out), store)
    assert len(rows) == s.turn
    assert rows[0]["kind"] == "first" and len(rows[0]["images"]) == 4
    assert all(len(r["images"]) == 9 for r in rows[1:])
    assert all(r["n_ref"] == 4 for r in rows)
    for r in rows:
        for im in r["images"]:
            assert os.path.exists(out / im) and im.endswith(".webp")
        assert r["split"] == split_of(g["id"]) and r["license"] == "CC0-1.0"
    assert Image.open(out / rows[1]["images"][4]).mode == "RGBA"
    assert len(store.map) == 4 + 5 * (s.turn - 1)
    bad = [r for r in rows if r.get("bad_emitted")]
    assert len(bad) == 1 and bad[0]["emitted"] != bad[0]["target"]
    json.dumps(rows)
