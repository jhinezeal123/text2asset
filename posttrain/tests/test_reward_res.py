"""Scorer phải chấm được khi render ứng viên khác độ phân giải với target (không cần Blender/DINO).

python -m pytest -q posttrain/tests/test_reward_res.py
"""
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from env.reward import STD_AZ, RewardConfig, Scorer  # noqa: E402


def _write_views(d, res, box=(0.25, 0.75)):
    os.makedirs(d, exist_ok=True)
    lo, hi = int(res * box[0]), int(res * box[1])
    for a in STD_AZ:
        arr = np.zeros((res, res, 4), np.uint8)
        arr[lo:hi, lo:hi] = (180, 90, 60, 255)
        arr[lo:hi, lo + (hi - lo) // 2] = (40, 40, 40, 255)  # một cạnh bên trong cho edge-F1
        for pre in ("view", "color"):
            Image.fromarray(arr, "RGBA").save(os.path.join(d, f"{pre}_{a:03d}.png"))


def test_mismatched_resolution(tmp_path):
    tgt, cand = str(tmp_path / "tgt"), str(tmp_path / "cand")
    _write_views(tgt, 96)
    _write_views(cand, 48)
    s = Scorer(RewardConfig(use_sem=False)).score({"ok": True, "tris": 1000}, cand, tgt)
    assert s.get("error") in (None, ""), s
    assert s["iou"] > 0.95, s
    assert s["total"] > 0.5, s


def test_same_resolution_disjoint(tmp_path):
    tgt, cand = str(tmp_path / "tgt"), str(tmp_path / "cand")
    _write_views(tgt, 64, (0.05, 0.3))
    _write_views(cand, 64, (0.6, 0.95))
    s = Scorer(RewardConfig(use_sem=False)).score({"ok": True, "tris": 1000}, cand, tgt)
    assert s["iou"] == 0.0
