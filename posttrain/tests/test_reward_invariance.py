"""Kiểm chứng bất biến xoay/lật của reward bằng Blender thật.

python tests/test_reward_invariance.py --blender <path>
Mục tiêu: vật bất đối xứng (khối L + chóp lệch). Ứng viên: xoay 90°/180°/270°, lật gương, lật+xoay, vật khác.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from env.pool import BlenderPool  # noqa: E402
from env.reward import RewardConfig, Scorer  # noqa: E402

BASE = """
import bpy, math
def box(loc, size):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    o = bpy.context.active_object; o.scale = size
box((0, 0, 0.25), (2.0, 0.5, 0.5))
box((0.75, 0.75, 0.25), (0.5, 1.0, 0.5))
bpy.ops.mesh.primitive_cone_add(radius1=0.3, depth=0.8, location=(-0.8, 0, 0.9))
root = [o for o in bpy.context.scene.objects]
"""
XFORM = """
for o in root:
    o.select_set(True)
bpy.context.view_layer.objects.active = root[0]
bpy.ops.object.join()
ob = bpy.context.active_object
ob.scale = (1, {sy}, 1)
ob.rotation_euler = (0, 0, math.radians({rot}))
"""
OTHER = "import bpy\nbpy.ops.mesh.primitive_torus_add(major_radius=1, minor_radius=0.3)\n"

CANDS = {
    "rot0": (BASE + XFORM.format(sy=1, rot=0), (0, False)),
    "rot90": (BASE + XFORM.format(sy=1, rot=90), (1, False)),
    "rot180": (BASE + XFORM.format(sy=1, rot=180), (2, False)),
    "rot270": (BASE + XFORM.format(sy=1, rot=270), (3, False)),
    "mirror": (BASE + XFORM.format(sy=-1, rot=0), (0, True)),
    "mirror_rot90": (BASE + XFORM.format(sy=-1, rot=90), (1, True)),
    "other": (OTHER, None),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blender", required=True)
    a = ap.parse_args()
    wd = os.path.abspath(os.path.join("out", "test_inv"))
    jobs = [{"key": "target", "code": BASE + XFORM.format(sy=1, rot=0), "render": True, "res": 160, "samples": 2}]
    jobs += [{"key": k, "code": c, "render": True, "res": 160, "samples": 2} for k, (c, _) in CANDS.items()]
    with BlenderPool(a.blender, workers=4, work_dir=wd) as pool:
        res = pool.run(jobs, label="inv")
    sc = Scorer(RewardConfig(rot_invariant=True, mirror_invariant=True, use_sem=False))
    fails = 0
    for k, (_, want) in CANDS.items():
        r = sc.score(res[k], res[k]["out_dir"], res["target"]["out_dir"])
        line = (f"{k:13s} total={r['total']:.3f} iou={r['iou']:.3f} edge={r['edge']:.3f} "
                f"cd={r.get('chamfer', float('nan')):.4f} k={r['rot_k']} mirror={r['mirror']}")
        if want is not None:
            good = (r["rot_k"], r["mirror"]) == want and r["iou"] > 0.95 and r["chamfer"] < 0.01
        else:
            good = r["iou"] < 0.8
        fails += not good
        print(("PASS " if good else "FAIL ") + line)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
