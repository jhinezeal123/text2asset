"""Bất biến xoay/lật của reward, chạy thật qua harness Forma + raster numpy (không cần Blender).

python -m pytest tests/test_reward_invariance.py      (hoặc chạy trực tiếp)
Mục tiêu: vật bất đối xứng (khối L + chóp lệch). Ứng viên: xoay 90°/180°/270°, lật gương, lật+xoay, vật khác.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from env.pool import HarnessPool  # noqa: E402
from env.reward import RewardConfig, Scorer  # noqa: E402

BASE = ("base = box(2, 0.5, 0.5, at=(0, 0, 0.25)) | add(box(0.5, 1, 0.5, at=(0.75, 0.75, 0.25)))"
        " | add(cone(0.3, 0, 0.8, at=(-0.8, 0, 0.9)))\n")
XFORM = "model = base | scale(1, {sy}, 1) | rot(0, 0, {rot})\n"
OTHER = "model = torus(1, 0.3)\n"

CANDS = {
    "rot0": (BASE + XFORM.format(sy=1, rot=0), (0, False)),
    "rot90": (BASE + XFORM.format(sy=1, rot=90), (1, False)),
    "rot180": (BASE + XFORM.format(sy=1, rot=180), (2, False)),
    "rot270": (BASE + XFORM.format(sy=1, rot=270), (3, False)),
    "mirror": (BASE + XFORM.format(sy=-1, rot=0), (0, True)),
    "mirror_rot90": (BASE + XFORM.format(sy=-1, rot=90), (1, True)),
    "other": (OTHER, None),
}


def run(work_dir):
    jobs = [{"key": "target", "code": BASE + XFORM.format(sy=1, rot=0), "render": True, "res": 160}]
    jobs += [{"key": k, "code": c, "render": True, "res": 160} for k, (c, _) in CANDS.items()]
    res = HarnessPool(workers=1, work_dir=work_dir, log=lambda *a: None).run(jobs, label="inv")
    sc = Scorer(RewardConfig(rot_invariant=True, mirror_invariant=True, use_sem=False))
    out = {}
    for k, (_, want) in CANDS.items():
        r = sc.score(res[k], res[k]["out_dir"], res["target"]["out_dir"])
        if want is not None:
            # chamfer ~0.02 = nhiễu lấy mẫu giữa hai lần lấy điểm độc lập trên cùng bề mặt (4096 điểm)
            good = (r["rot_k"], r["mirror"]) == want and r["iou"] > 0.95 and r["chamfer"] < 0.03
        else:
            good = r["iou"] < 0.8
        out[k] = (good, r)
    return out


def test_reward_invariance(tmp_path):
    out = run(str(tmp_path))
    bad = {k: (r["rot_k"], r["mirror"], round(r["iou"], 3), round(r.get("chamfer", -1), 4))
           for k, (good, r) in out.items() if not good}
    assert not bad, bad


if __name__ == "__main__":
    o = run(os.path.abspath(os.path.join("out", "test_inv")))
    for k, (good, r) in o.items():
        print(("PASS " if good else "FAIL ") + f"{k:13s} total={r['total']:.3f} iou={r['iou']:.3f} "
              f"cd={r.get('chamfer', float('nan')):.4f} k={r['rot_k']} mirror={r['mirror']}")
    sys.exit(0 if all(g for g, _ in o.values()) else 1)
