"""Pure-Python unit tests for external Blender corpus builder, upgraded 10-cat generators, and mixed SFT collation."""

from __future__ import annotations

import json
import os
import sys

import numpy as np
from PIL import Image

PT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(PT, "data")
TESTS = os.path.dirname(os.path.abspath(__file__))
for d in (PT, DATA, TESTS):
    if d not in sys.path:
        sys.path.insert(0, d)

import build_bpy_corpus as bc  # noqa: E402
from agent.program import Program  # noqa: E402
from gen_assets import GENERATORS, generate  # noqa: E402
from models.molmo3 import collect_special_ids, compute_response_marker  # noqa: E402
from replay import ReplayPolicy, export  # noqa: E402
from sft.sft_replay import ReplayCollator, load_replay_dataset  # noqa: E402
from test_molmo3 import _Molmo3ProcessorFake, _save_rgba  # noqa: E402


def test_bse_xml_parser_extracts_clean_bpy_and_skips_ui(tmp_path):
    xml = """<?xml version="1.0" encoding="utf-8"?>
<posts>
  <row Id="10" PostTypeId="1" AcceptedAnswerId="12" CreationDate="2023-05-01T00:00:00" Title="Create cube grid" Body="&lt;p&gt;How to build a grid?&lt;/p&gt;" Tags="&lt;python&gt;" />
  <row Id="11" PostTypeId="2" ParentId="10" Score="9" CreationDate="2023-05-02T00:00:00" Body="&lt;pre&gt;&lt;code&gt;import bpy&#xA;class VIEW3D_PT_ui(bpy.types.Panel):&#xA;    bl_label = &quot;UI&quot;&#xA;&lt;/code&gt;&lt;/pre&gt;" />
  <row Id="12" PostTypeId="2" ParentId="10" Score="5" CreationDate="2023-05-02T00:00:00" Body="&lt;pre&gt;&lt;code&gt;&amp;gt;&amp;gt;&amp;gt; import bpy&#xA;&amp;gt;&amp;gt;&amp;gt; for i in range(3):&#xA;...     bpy.ops.mesh.primitive_cube_add(location=(i * 2, 0, 0))&#xA;&amp;gt;&amp;gt;&amp;gt; ob = bpy.context.active_object&#xA;&amp;gt;&amp;gt;&amp;gt; ob.scale = (1, 1, 2)&#xA;&lt;/code&gt;&lt;/pre&gt;" />
  <row Id="20" PostTypeId="1" CreationDate="2022-01-01T00:00:00" Title="Unsafe os import" Body="&lt;p&gt;Bad&lt;/p&gt;" />
  <row Id="21" PostTypeId="2" ParentId="20" Score="10" CreationDate="2022-01-01T00:00:00" Body="&lt;pre&gt;&lt;code&gt;import bpy, os&#xA;os.system('echo hi')&#xA;bpy.ops.mesh.primitive_cube_add()&#xA;print(1)&#xA;&lt;/code&gt;&lt;/pre&gt;" />
</posts>
"""
    xp = tmp_path / "Posts.xml"
    xp.write_text(xml, encoding="utf-8")
    cands, stats = bc.parse_bse_posts_xml(str(xp), max_cands=50, min_score=2)
    assert len(cands) == 1
    assert cands[0]["id"] == "bse_10_12"
    assert "primitive_cube_add" in cands[0]["code"]
    assert ">>>" not in cands[0]["code"]
    assert stats["answers_ast_ok"] == 1


def test_normalize_and_dedup():
    c1 = "import bpy\n# comment\nbpy.ops.mesh.primitive_cube_add()\n"
    c2 = "import bpy\n\n  bpy.ops.mesh.primitive_cube_add()  \n# another\n"
    c3 = "import bpy\nbpy.ops.mesh.primitive_uv_sphere_add()\n"
    assert bc.normalize_code_for_dedup(c1) == bc.normalize_code_for_dedup(c2)
    assert bc.normalize_code_for_dedup(c1) != bc.normalize_code_for_dedup(c3)


def test_fg_frac_quality_gate(tmp_path):
    empty = str(tmp_path / "empty.png")
    Image.new("RGBA", (64, 64), (0, 0, 0, 0)).save(empty)
    ok, frac = bc.check_render_fg([empty])
    assert not ok and frac == 0.0

    full = str(tmp_path / "full.png")
    Image.new("RGBA", (64, 64), (255, 255, 255, 255)).save(full)
    ok, frac = bc.check_render_fg([full])
    assert not ok and frac == 1.0

    good = str(tmp_path / "good.png")
    _save_rgba(good, size=(64, 64))
    ok, frac = bc.check_render_fg([good])
    assert ok and 0.20 <= frac <= 0.30


def test_sft_replay_loads_text_and_rgba_bpy_corpus(tmp_path):
    ds = tmp_path / "corpus"
    img_dir = ds / "images" / "bse"
    img_dir.mkdir(parents=True)
    imgs = []
    for i in range(4):
        p = img_dir / f"v_{i}.webp"
        arr = np.zeros((128, 128, 4), dtype=np.uint8)
        arr[32:96, 32:96] = (180, 60, 40, 255)
        Image.fromarray(arr, "RGBA").save(p, "WEBP")
        imgs.append(f"images/bse/v_{i}.webp")

    rows = [
        {
            "id": "bse_1",
            "task": "bse_1",
            "category": "bse_qa",
            "kind": "bpy_qa",
            "split": "train",
            "system": "CUSTOM_BPY_SYS",
            "obs_text": "How to add a cube in Blender 5.0?",
            "images": [],
            "target": "import bpy\nbpy.ops.mesh.primitive_cube_add()",
        },
        {
            "id": "bse_2",
            "task": "bse_2",
            "category": "bse_qa",
            "kind": "bpy_mesh",
            "split": "train",
            "system": "CUSTOM_BPY_SYS",
            "obs_text": "Reconstruct object",
            "images": imgs,
            "target": "import bpy\nbpy.ops.mesh.primitive_uv_sphere_add()",
        },
    ]
    (ds / "dataset.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    tr, va, _ = load_replay_dataset([str(ds)], str(tmp_path / "work"))
    assert len(tr) == 2 and len(va) == 0
    assert tr[0]["system"] == "CUSTOM_BPY_SYS" and tr[0]["images"] == []

    proc = _Molmo3ProcessorFake()
    coll = ReplayCollator(
        proc,
        "DEFAULT_SYS",
        compute_response_marker(proc),
        collect_special_ids(proc),
        img_size=378,
        max_len=4096,
    )
    for r in tr:
        r["is_train"] = True
    batch = coll(tr)
    assert batch["labels"].shape == batch["input_ids"].shape
    assert len(proc.last_images) == 4


def test_gen_assets_10_cats_and_replay_quality_gate(tmp_path):
    assert len(GENERATORS) == 10
    for cat in GENERATORS:
        for sd in range(5):
            g = generate(cat, sd)
            assert bc._check_code(g["code"]) == []
            p = Program.parse(g["code"])
            assert len(p) >= 3
    # Verify house roof uses on="walls" (never floats) and sword starts with blade.
    for sd in range(10):
        hc = generate("house", sd)["code"]
        assert 'on="walls"' in hc
        sp = Program.parse(generate("sword", sd)["code"])
        assert sp.names[0] == "blade"

    # Verify replay.export filters floating/low-score # @done and noisy fix turns.
    class _FakeSess:
        id = "house_00000"
        log = [
            {"turn": 0, "stage": "shape", "obs_text": "t0", "obs_images": [], "total_before": None},
            {"turn": 1, "stage": "shape", "obs_text": "bad fix", "obs_images": [], "total_before": 0.6},
            {"turn": 2, "stage": "shape", "obs_text": "Floating pieces: 43%", "obs_images": [], "total_before": 0.48},
        ]

    class _FakePol:
        labels = {
            ("house_00000", 0): {"kind": "first", "target": "a", "emitted": "a"},
            ("house_00000", 1): {"kind": "fix", "target": "b", "emitted": "b", "drop": -0.02},
            ("house_00000", 2): {"kind": "done", "target": "# @done", "emitted": "# @done"},
        }

    stats = {}
    kept = export([_FakeSess()], _FakePol(), {"house_00000": {"category": "house", "style": "gable_x"}},
                  str(tmp_path), min_done_score=0.65, drop_floating_done=True, min_fix_drop=0.01, stats=stats)
    assert len(kept) == 1 and kept[0]["kind"] == "first"
    assert stats["dropped"] == {"fix_small_drop": 1, "done_low_score": 1}


def test_run_and_collect_keeps_mesh_and_clean_text_and_rejects_errors(tmp_path):
    class DummyPool:
        def run(self, jobs, label=""):
            out = {}
            for j in jobs:
                od = j["out_dir"]
                os.makedirs(od, exist_ok=True)
                if j["key"] == "m1":
                    for az in bc.STD_AZ:
                        _save_rgba(os.path.join(od, f"color_{az:03d}.png"), size=(64, 64))
                    out[j["key"]] = {"ok": True, "tris": 120, "exec_s": 0.1, "out_dir": od}
                elif j["key"] == "t1":
                    out[j["key"]] = {
                        "ok": False,
                        "error": "EMPTY_OR_DEGENERATE",
                        "exec_s": 0.05,
                        "tris": 0,
                        "out_dir": od,
                    }
                else:
                    out[j["key"]] = {
                        "ok": False,
                        "error": "NameError: x",
                        "exec_s": None,
                        "tris": 0,
                        "out_dir": od,
                    }
            return out

    cands = [
        {"id": "m1", "task": "tm1", "category": "bse_qa", "title": "Add cube", "body": "",
         "code": "import bpy\nbpy.ops.mesh.primitive_cube_add()\n", "license": "CC-BY-SA-4.0"},
        {"id": "t1", "task": "tt1", "category": "bse_qa", "title": "Set property", "body": "How?",
         "code": "import bpy\nbpy.context.scene.frame_end = 100\n", "license": "CC-BY-SA-4.0"},
        {"id": "e1", "task": "te1", "category": "bse_qa", "title": "Broken", "body": "",
         "code": "import bpy\nprint(x)\n", "license": "CC-BY-SA-4.0"},
    ]
    out_dir = tmp_path / "out"
    work_dir = tmp_path / "work"
    rows, prevs, fnl = bc.run_and_collect(
        DummyPool(), "bse", cands, str(out_dir), str(work_dir),
        plain_sys="SYS", creature_sys="CSYS", seen_hashes=set(),
        max_mesh=10, max_text=10, res=64, samples=1, points=0, keep_text_only=True,
    )
    by_id = {r["id"]: r for r in rows}
    assert set(by_id) == {"m1", "t1"}
    assert by_id["m1"]["kind"] == "bpy_mesh" and len(by_id["m1"]["images"]) == 4
    assert by_id["t1"]["kind"] == "bpy_qa" and by_id["t1"]["images"] == []
    assert len(prevs) == 1
    assert fnl["kept_mesh"] == 1 and fnl["kept_text"] == 1 and fnl["exec_fail"] == 1 and fnl["exec_ok"] == 2


def test_sanitize_code_strips_exports_and_rejects_external_deps():
    raw = (
        "```python\n"
        "import bpy\n"
        "bpy.ops.mesh.primitive_cube_add(size=2)\n"
        "ob = bpy.context.active_object\n"
        "ob.location = (0, 0, 1)\n"
        "bpy.ops.wm.stl_export(filepath='/tmp/out.stl')\n"
        "bpy.ops.render.render(write_still=True)\n"
        "```"
    )
    clean = bc.sanitize_code(raw, min_chars=60)
    assert clean is not None
    assert "stl_export" not in clean and "render.render" not in clean
    assert "primitive_cube_add" in clean

    assert bc.sanitize_code("from bpy_lib import *\ncreate_curve()\n" + "x = 1\n" * 10, min_chars=50) is None
    assert bc.sanitize_code("import bpy\nopen_file('/Users/me/scene.blend')\n" + "x = 1\n" * 10, min_chars=50) is None


def test_pack_parquet_and_sft_replay_loads_rgba_parquet_with_bg_aug(tmp_path):
    import io
    import pyarrow.parquet as pq
    from pack_parquet import convert_tar_or_dir, write_parquet_shards

    img_dir = tmp_path / "ds_dir" / "images" / "car"
    img_dir.mkdir(parents=True)
    webp_bytes = []
    for i in range(4):
        ip = img_dir / f"v_{i}.webp"
        arr = np.zeros((64, 64, 4), dtype=np.uint8)
        arr[16:48, 16:48] = (40 + i * 20, 160, 80, 255)
        Image.fromarray(arr, "RGBA").save(ip, "WEBP")
        webp_bytes.append(ip.read_bytes())

    ov_p = img_dir / "ov.png"
    Image.new("RGB", (64, 64), (200, 200, 200)).save(ov_p)

    # Test convert_tar_or_dir + write_parquet_shards (including empty img_bytes text row)
    ds_dir = tmp_path / "ds_dir"
    (ds_dir / "system.txt").write_text("REPLAY_SYS", encoding="utf-8")
    ds_rows = [
        {
            "id": "car_0",
            "task": "car_0",
            "source": "gen_assets_v2",
            "category": "car",
            "turn": 1,
            "kind": "add",
            "split": "train",
            "obs_text": "Turn 2 observation",
            "images": [f"images/car/v_{i}.webp" for i in range(4)] * 2 + ["images/car/ov.png"],
            "target": "# @part cabin\nbox((1,1,1))",
        },
        {
            "id": "bse_qa_0",
            "task": "bse_0",
            "source": "bse",
            "category": "bse_qa",
            "turn": 0,
            "kind": "bpy_qa",
            "split": "val",
            "system": "CUSTOM_BPY_SYS",
            "obs_text": "Write bpy script",
            "images": [],
            "target": "import bpy\nbpy.ops.mesh.primitive_cube_add()",
        },
    ]
    (ds_dir / "dataset.jsonl").write_text("\n".join(json.dumps(r) for r in ds_rows) + "\n", encoding="utf-8")

    pq_dir = tmp_path / "pq"
    res = convert_tar_or_dir(str(ds_dir), str(pq_dir), prefix="test_mix", shard_rows=1)
    assert res["rows"] == 2 and res["missing_images"] == 0 and len(res["shards"]) == 2

    # Ensure RGBA alpha is preserved inside parquet binary blobs
    t0 = pq.read_table(res["shards"][0]).to_pylist()[0]
    with Image.open(io.BytesIO(t0["img_bytes"][0])) as im:
        assert im.mode == "RGBA" and int(np.asarray(im.getchannel("A")).min()) == 0

    # Ensure write_parquet_shards also works directly for empty text-only lists
    extra = write_parquet_shards([
        {"id": "qa_direct", "obs_text": "Q", "target": "import bpy\nprint(1)", "img_bytes": [], "img_names": []}
    ], str(tmp_path / "pq_single"), prefix="single", shard_rows=10)
    assert pq.read_table(extra[0]).num_rows == 1

    # Load from parquet directory into sft_replay & collate with R-03 bg_aug enabled
    tr, va, sys_txt = load_replay_dataset([str(pq_dir)], str(tmp_path / "work"))
    assert len(tr) == 1 and len(va) == 1
    assert tr[0]["system"] == "REPLAY_SYS" and tr[0]["raw_images"] is False and len(tr[0]["images"]) == 9
    assert va[0]["system"] == "CUSTOM_BPY_SYS" and va[0]["images"] == []

    proc = _Molmo3ProcessorFake()
    coll = ReplayCollator(
        proc,
        sys_txt,
        compute_response_marker(proc),
        collect_special_ids(proc),
        img_size=378,
        max_len=4096,
        bg_aug_enabled=True,
    )
    for r in tr + va:
        r["is_train"] = (r["split"] == "train")
    batch = coll(tr + va)
    assert batch["labels"].shape == batch["input_ids"].shape
    assert len(proc.last_images) == 9


def test_run_and_collect_switches_render_off_after_mesh_quota(tmp_path):
    seen_render_flags = []

    class DummyPool:
        def run(self, jobs, label=""):
            out = {}
            for j in jobs:
                seen_render_flags.append((j["key"], j["render"]))
                od = j["out_dir"]
                os.makedirs(od, exist_ok=True)
                if j["render"]:
                    for az in bc.STD_AZ:
                        _save_rgba(os.path.join(od, f"color_{az:03d}.png"), size=(64, 64))
                out[j["key"]] = {"ok": True, "tris": 100, "exec_s": 0.05, "out_dir": od}
            return out

    # Use 125 candidates (> chunk_sz 120) so chunk 0 sets n_mesh=1 and chunk 1 skips rendering
    cands = [
        {"id": f"bn_{i:03d}", "task": f"t_{i:03d}", "category": "chair", "title": f"Make chair {i}",
         "body": "", "code": f"import bpy\n# v{i}\nbpy.ops.mesh.primitive_cube_add(size={1 + i * 0.01})\n",
         "license": "Apache-2.0"}
        for i in range(125)
    ]
    rows, _, fnl = bc.run_and_collect(
        DummyPool(), "blendnet", cands, str(tmp_path / "out"), str(tmp_path / "work"),
        plain_sys="SYS", creature_sys="CSYS", seen_hashes=set(),
        max_mesh=1, max_text=3, res=64, samples=1, points=0,
        keep_text_only=True, keep_text_on_mesh_overflow=True,
    )
    chunk0_flags = [fl for k, fl in seen_render_flags[:120]]
    chunk1_flags = [fl for k, fl in seen_render_flags[120:]]
    assert all(chunk0_flags)
    assert not any(chunk1_flags)
    assert fnl["kept_mesh"] == 1 and fnl["kept_text"] == 3
    assert sum(r["kind"] == "bpy_mesh" for r in rows) == 1
    assert sum(r["kind"] == "bpy_qa" for r in rows) == 3
