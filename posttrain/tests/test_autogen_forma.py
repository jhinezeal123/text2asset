"""Tests for Structured Procedural Forma-Pipe 0.4.5 Auto-Generator and `sample_store`."""

import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, PT)

from agent.program import Program  # noqa: E402
from data.autogen_forma import (  # noqa: E402
    FAMILIES,
    FAMILY_SUBTYPES,
    generate_one,
    generate_to_sample_store,
    generate_verified_batch,
)
from data.replay import load_programs  # noqa: E402
from data.sample_store import (  # noqa: E402
    REF_VIEWS,
    ingest_jsonl,
    is_complete_sample,
    load_sample_dir,
    next_seed_offsets,
    summarize_dir,
    verify_and_save_candidates,
    verify_dir,
)


def test_autogen_all_families_parse_structure():
    assert len(FAMILIES) == 8
    assert sum(len(FAMILY_SUBTYPES[f]) for f in FAMILIES) == 40
    for fam in FAMILIES:
        sample = generate_one(fam, seed=0)
        prog = Program.parse(sample["code"])
        assert 4 <= len(prog.parts) <= 16
        assert prog.names == sample["parts"]
        assert all(body.strip() for _, body in prog.parts)


def test_autogen_all_40_subtypes_parse_and_verify(tmp_path):
    store_dir = tmp_path / "sample"
    cands = []
    for fam in FAMILIES:
        for idx, sub in enumerate(FAMILY_SUBTYPES[fam]):
            c = generate_one(fam, seed=idx, subtype=sub)
            c["id"] = f"st_{fam[:4]}_{sub}"
            cands.append(c)
    assert len(cands) == 40

    saved, st = verify_and_save_candidates(
        cands,
        store_dir,
        workers=4,
        res=128,
        check_prefixes=True,
        min_parts=4,
        max_parts=16,
    )
    assert st["dropped"] == {} and len(saved) == 40, (st, len(saved))
    for rec in saved:
        sdir = store_dir / rec["id"]
        assert is_complete_sample(sdir)
        au = rec["audit"]
        assert au["watertight"] is True and au["floating_parts"] == 0
        assert 120 <= au["tris"] <= 18000 and au["prefix_ok"] is True
        with Image.open(sdir / REF_VIEWS[0]) as im:
            assert im.mode == "RGBA" and int(np.asarray(im.getchannel("A")).min()) == 0


def test_autogen_all_families_forma_verified(tmp_path):
    verified, stats = generate_verified_batch(
        families=FAMILIES,
        count_per_family=1,
        workers=2,
        out_dir=str(tmp_path / "ag"),
        seed_offset=0,
        render=False,
        check_prefixes=True,
    )
    assert len(verified) == len(FAMILIES)
    for item in verified:
        au = item["audit"]
        assert au["watertight"] is True
        assert au["floating_parts"] == 0
        assert 120 <= au["tris"] <= 18000
    for fam in FAMILIES:
        assert stats["by_family"][fam]["verified"] == 1


def test_sample_store_append_ingest_verify_and_replay_load(tmp_path):
    store = tmp_path / "sample"

    # 1. Generate 1 sample per family (8 total), then append 1 more without overwriting
    st1 = generate_to_sample_store(store, families=FAMILIES[:2], count_per_family=1, workers=2, res=128)
    assert st1["total_added"] == 2
    offsets = next_seed_offsets(store, FAMILIES[:2])
    assert all(offsets[f] >= 1 for f in FAMILIES[:2])

    st2 = generate_to_sample_store(store, families=FAMILIES[:2], count_per_family=1, workers=2, res=128, append=True)
    assert st2["total_added"] == 2
    assert len(load_sample_dir(store)) == 4

    # 2. Ingest teacher JSONL (1 valid + 1 floating/invalid)
    jl = tmp_path / "teacher.jsonl"
    valid_prog = (
        "# @part base\nbase = box(0.8, 0.8, 0.2, z0=0) | color(0.4, 0.4, 0.45)\n"
        "# @part pillar\npillar = cyl(0.2, 0.6, segs=12, z0=0.16) | color(0.8, 0.5, 0.2)\n"
        "# @part cap\ncap = cone(0.26, 0.04, 0.22, segs=12, z0=0.72) | color(0.7, 0.2, 0.2)\n"
    )
    floating_prog = (
        "# @part base\nbase = box(0.5, 0.5, 0.2, z0=0) | color(0.4, 0.4, 0.4)\n"
        "# @part orb\norb = sphere(0.2, segs=10, at=(0, 0, 1.5)) | color(0.8, 0.2, 0.2)\n"
        "# @part cap\ncap = box(0.2, 0.2, 0.2, at=(2.0, 0, 0.1)) | color(0.2, 0.8, 0.2)\n"
    )
    jl.write_text(
        json.dumps({"id": "teacher_ok_01", "family": "arch_structure", "code": valid_prog, "prompt": "tower"}) + "\n"
        + json.dumps({"id": "teacher_bad_01", "family": "arch_structure", "code": floating_prog}) + "\n",
        encoding="utf-8",
    )
    ing_st = ingest_jsonl(jl, store, source="teacher_test", workers=2, res=128)
    assert ing_st["saved"] == 1 and sum(ing_st["dropped"].values()) == 1
    assert is_complete_sample(store / "teacher_ok_01")
    assert not (store / "teacher_bad_01").exists()

    # 3. Verify manual `<id>/program.forma` dropped into store
    manual_dir = Path(store / "manual_box_01")
    manual_dir.mkdir()
    (manual_dir / "program.forma").write_text(valid_prog, encoding="utf-8")
    ver_st = verify_dir(store, workers=2, res=128)
    assert ver_st["saved"] == 1 and is_complete_sample(manual_dir)

    # 4. Summary & replay loader read all 6 samples seamlessly
    sm = summarize_dir(store)
    assert sm["total_complete"] == 6 and sm["by_source"]["teacher_test"] == 1 and sm["by_source"]["manual"] == 1
    progs = load_programs([], 0, sample_dir=str(store))
    assert len(progs) == 6 and {p["source"] for p in progs} >= {"autogen_forma_v2", "teacher_test", "manual"}
