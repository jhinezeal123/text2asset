"""Phần không cần Blender/GPU của bộ eval độ bền theo nền.  python -m pytest -q posttrain/tests/test_eval_bg.py"""
import io
import json
import os
import sys
import tarfile
import base64

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from env.reward import STD_AZ  # noqa: E402
from sft import bg_aug, build_eval, eval_bg, kaggle_job  # noqa: E402
from algo.prompting import build_user_prompt  # noqa: E402


def _target(d, res=64):
    os.makedirs(d, exist_ok=True)
    for a in STD_AZ:
        arr = np.zeros((res, res, 4), np.uint8)
        arr[16:48, 16:48] = (120, 160, 200, 255)
        for pre in ("view", "color"):
            Image.fromarray(arr, "RGBA").save(os.path.join(d, f"{pre}_{a:03d}.png"))


def test_variants_tasks_and_sheet(tmp_path):
    root = str(tmp_path)
    tdir = os.path.join(root, "targets", "Can_044")
    _target(tdir)
    var = build_eval.save_variants(tdir, root, "Can_044")
    assert set(var) == set(bg_aug.EVAL_KINDS)
    assert var["black"][0].endswith(".webp")
    blk = Image.open(os.path.join(root, var["black"][0])).convert("RGB")
    wht = Image.open(os.path.join(root, var["white"][0])).convert("RGB")
    assert blk.size == (448, 448) and max(blk.getpixel((2, 2))) <= 3  # WEBP q88 có sai số nhỏ
    assert min(wht.getpixel((2, 2))) >= 230
    build_eval.contact_sheet([("Can_044", var)], root, os.path.join(root, "sheet.png"))
    rows = [{"id": f"Can_044__{k}", "base_id": "Can_044", "bg": k, "target_rel": "targets/Can_044",
             "images_rel": v} for k, v in var.items()]
    with open(os.path.join(root, "tasks_bg.jsonl"), "w") as f:
        f.write("\n".join(json.dumps(r) for r in rows))
    ts = eval_bg.load_tasks(root)
    assert len(ts) == 5 and all(os.path.exists(p) for t in ts for p in t["images"])
    assert os.path.isdir(ts[0]["target_dir"])


def test_variants_from_rendered_targets(tmp_path):
    """Lệnh `variants`: chọn ≤ per_cat/category từ target đã render, bỏ target lỗi."""
    root = str(tmp_path)
    cands = []
    for i, cat in enumerate(["Can", "Can", "Can", "Conch", "Urchin"]):
        tid = f"{cat}_{i:03d}"
        cands.append({"id": tid, "code": "pass", "category": cat})
        d = os.path.join(root, "targets", tid)
        if cat == "Urchin":
            continue  # render lỗi → không có target
        _target(d)
        json.dump({"ok": True, "tris": 100}, open(os.path.join(d, "result.json"), "w"))
    with open(os.path.join(root, "gt_candidates.jsonl"), "w") as f:
        f.write("\n".join(json.dumps(c) for c in cands))

    class A:
        pass
    a = A()
    a.root, a.n, a.per_cat = root, 10, 2
    build_eval.cmd_variants(a)
    ts = eval_bg.load_tasks(root)
    bases = sorted({t["base_id"] for t in ts})
    assert bases == ["Can_000", "Can_001", "Conch_003"]
    assert len(ts) == 3 * len(bg_aug.EVAL_KINDS)
    assert os.path.exists(os.path.join(root, "sheet_bg.png"))


def test_summary_paired_deltas():
    rows = []
    for b in ("A", "B", "C", "D"):
        rows.append({"base_id": b, "bg": "black", "ok_score": True, "iou": 0.6, "sem": 0.5, "total": 0.5,
                     "cd_sim": 0.3, "finish_reason": "stop", "out_tokens": 100})
        ok = b != "D"
        rows.append({"base_id": b, "bg": "white", "ok_score": ok, "iou": 0.4 if ok else None, "sem": 0.4,
                     "total": 0.3 if ok else -1.0, "cd_sim": 0.2, "finish_reason": "stop", "out_tokens": 100})
    s = eval_bg.summarize(rows)
    assert list(s)[0] == "black"
    w = s["white"]
    assert abs(w["exec_rate"] - 0.75) < 1e-9
    assert abs(w["d_exec_vs_black"] + 0.25) < 1e-9 and w["lost_exec"] == 1 and w["gained_exec"] == 0
    assert abs(w["d_iou_vs_black"] - ((-0.2 * 3 - 0.6) / 4)) < 1e-9  # thất bại tính IoU = 0
    md = eval_bg.to_markdown(s, "t")
    assert "| white | 4 |" in md and "mốc" in md


def test_prompt_uses_sft_view_names():
    p = build_user_prompt(["color_045.png", "color_135.png", "color_225.png", "color_315.png"])
    assert "Image_005.png, Image_015.png, Image_025.png, Image_035.png" in p


def test_kaggle_payload_contains_code():
    data = base64.b64decode(kaggle_job.payload({"gen.jsonl": b"{}\n"}))
    names = tarfile.open(fileobj=io.BytesIO(data)).getnames()
    for need in ("compile/driver.py", "env/forma.py", "env/hullyeah.py", "env/raster.py", "sft/build_eval.py", "sft/eval_bg.py",
                 "sft/bg_aug.py", "sft/heldout_v2.json", "sft/prompts/image_to_forma_system_prompt.txt",
                 "env/harness.py", "env/pool.py", "algo/rewarder.py", "lib/t2a_lib.py", "gen.jsonl"):
        assert need in names, need
    assert not any("__pycache__" in n or "/datasets/" in n or n.endswith(".wasm") for n in names)
