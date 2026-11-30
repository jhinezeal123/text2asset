"""Smoke test pool + harness: python tests/smoke_pool.py --blender <path> [--workers 3]"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from env.pool import BlenderPool  # noqa: E402

CASES = {
    "ok_sphere": ("import bpy\nbpy.ops.mesh.primitive_uv_sphere_add(radius=1)\n", True, None),
    "runtime_err": ("import bpy\nx = 1/0\n", False, "ZeroDivisionError"),
    "sb_import_os": ("import os\nos.listdir('.')\n", False, "SANDBOX"),
    "sb_open": ("import bpy\nopen('x.txt','w').write('hi')\n", False, "SANDBOX"),
    "sb_wm_quit": ("import bpy\nbpy.ops.wm.quit_blender()\n", False, "SANDBOX"),
    # các đường lách sandbox phải bị chặn (tĩnh hoặc lúc chạy)
    "sb_getattr_builtins": ("import bpy\nf = getattr(bpy, '__builtins__')\nf['open']('x','w')\n", False, "sandbox"),
    "sb_getattr_concat": ("import bpy\nn = '__built' + 'ins__'\nf = getattr(bpy, n)\n", False, "sandbox"),
    "sb_random_os": ("import random\nrandom._os.system('echo pwned')\n", False, "SANDBOX"),
    "sb_text_module": ("import bpy\nt = bpy.data.texts.new('a')\nt.write('import os')\nt.as_module()\n", False, "SANDBOX"),
    "sb_np_save": ("import numpy as np\nnp.save('x.npy', np.zeros(3))\n", False, "SANDBOX"),
    "sb_builtins_name": ("import bpy\nb = __builtins__\nb['open']\n", False, "KeyError"),
    "empty": ("import bpy\n", False, "EMPTY"),
    "infinite": ("import bpy\nwhile True:\n    pass\n", False, "TIMEOUT"),
    "ok_after": ("import bpy\nbpy.ops.mesh.primitive_cube_add(size=2)\n", True, None),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blender", required=True)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    jobs = [{"key": k, "code": c, "render": k.startswith("ok"), "res": 128, "samples": 2, "timeout": 8}
            for k, (c, _, _) in CASES.items()]
    t0 = time.time()
    with BlenderPool(a.blender, workers=a.workers, work_dir=os.path.join("out", "smoke_pool")) as pool:
        res = pool.run(jobs, label="smoke")
        res2 = pool.run([dict(jobs[0], key="again")], label="reuse")  # tiến trình được giữ sống giữa các lần run
    print(f"tổng {time.time() - t0:.1f}s")
    bad = 0
    for k, (_, want_ok, want_err) in CASES.items():
        r = res[k]
        good = bool(r.get("ok")) == want_ok and (want_err is None or want_err in str(r.get("error")))
        bad += not good
        print(f"{'PASS' if good else 'FAIL'} {k:18s} ok={r.get('ok')} err={str(r.get('error'))[:90]}")
    print("reuse ok:", res2["again"].get("ok"))
    sys.exit(1 if bad or not res2["again"].get("ok") else 0)


if __name__ == "__main__":
    main()
