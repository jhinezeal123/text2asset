"""Demo creature_lib: chạy vài chương trình creature QUA SANDBOX (như lúc RL), ghép ảnh thành contact sheet.

python -X utf8 tests/demo_creature.py --blender <path> [--res 256] [--samples 8]
"""
import argparse
import json
import os
import sys

from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from env.pool import BlenderPool  # noqa: E402
from env.reward import STD_AZ  # noqa: E402

PROGRAMS = {
    "dragon": """
import creature_lib as cl
c = cl.quadruped(body_length=2.2, girth=0.38, leg_length=0.65, neck_length=0.7, tail_length=1.8, head_size=0.32, seed=1)
c.horn("head", up=0.18, side=0.13, forward=-0.05, length=0.55, curl=45, mirror=True)
c.spikes("spine", count=9, length=0.22)
c.spikes("tail", count=7, length=0.14, stop=0.8)
c.wing("spine.5", span=1.8, chord=0.9, fingers=4)
c.claws("foreleg", count=3, length=0.09)
c.claws("hindleg", count=3, length=0.09)
body = c.build(voxel=0.014)
c.detail(body, "scales", strength=0.012, scale=0.05, region="back")
c.detail(body, "wrinkles", strength=0.006, scale=0.15, region="belly")
c.eyes("head", forward=0.2, up=0.1, side=0.15, radius=0.05)
c.paint(body, base=(0.18, 0.32, 0.12), belly=(0.75, 0.68, 0.45), pattern="spots", pattern_color=(0.06, 0.1, 0.04))
c.finalize(max_tris=20000)
""",
    "golem": """
import creature_lib as cl
c = cl.biped(height=2.2, girth=0.38, leg_length=0.8, arm_length=1.0, head_size=0.2, seed=2)
c.blob(c.at("spine.3", up=0.05), (0.55, 0.4, 0.35))
c.blob(c.at("arm.L.0", side=0.05, up=0.05), (0.25, 0.25, 0.22))
c.blob(c.at("arm.R.0", side=-0.05, up=0.05), (0.25, 0.25, 0.22))
c.spikes("spine", count=5, length=0.25, direction=(0, 0.6, 1))
body = c.build(voxel=0.016)
c.detail(body, "ridges", strength=0.025, scale=0.2)
c.detail(body, "bumps", strength=0.02, scale=0.12)
c.eyes("head", forward=0.15, up=0.03, side=0.07, radius=0.035, color=(0.2, 0.8, 1.0))
c.paint(body, base=(0.35, 0.33, 0.3), pattern="mottled", pattern_color=(0.2, 0.18, 0.15), pattern_scale=3)
c.finalize(max_tris=20000)
""",
    "serpent": """
import creature_lib as cl
c = cl.serpent(length=4.5, girth=0.22, coils=1.25, amplitude=0.6, head_size=0.25, seed=3)
c.horn("head", up=0.12, side=0.1, length=0.3, curl=60, direction=(0.3, 0.5, 1), mirror=True)
c.spikes("body", count=14, length=0.12, start=0.05, stop=0.9, taper=0.8)
c.teeth("snout", forward=0.05, up=-0.05, width=0.09, count=8, length=0.05)
body = c.build(voxel=0.012)
c.detail(body, "scales", strength=0.01, scale=0.04)
c.eyes("head", forward=0.12, up=0.08, side=0.12, radius=0.045)
c.paint(body, base=(0.5, 0.12, 0.08), belly=(0.85, 0.7, 0.4), pattern="stripes", pattern_color=(0.05, 0.05, 0.05), pattern_scale=4)
c.finalize(max_tris=20000)
""",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blender", required=True)
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    wd = os.path.abspath(os.path.join("out", "demo_creature"))
    progs = {k: v for k, v in PROGRAMS.items() if not a.only or k in a.only}
    jobs = [{"key": k, "code": c, "render": True, "shading": "both", "res": a.res, "samples": a.samples,
             "timeout": 180} for k, c in progs.items()]
    with BlenderPool(a.blender, workers=min(3, len(jobs)), work_dir=wd, default_timeout=180) as pool:
        res = pool.run(jobs, label="demo")
    rows = []
    for k in progs:
        r = res[k]
        info = {x: r.get(x) for x in ("ok", "error", "tris", "n_islands", "main_island_frac", "time_exec",
                                       "time_render")}
        print(k, json.dumps(info, ensure_ascii=False))
        if r.get("error"):
            print(str(r.get("traceback") or r.get("stderr") or "")[-1500:])
        if not r.get("ok"):
            continue
        ims = []
        for pref in ("color", "view"):
            for az in STD_AZ:
                p = os.path.join(r["out_dir"], f"{pref}_{az:03d}.png")
                if os.path.exists(p):
                    ims.append(Image.open(p).convert("RGB"))
        if ims:
            row = Image.new("RGB", (a.res * len(ims), a.res + 18), "white")
            for i, im in enumerate(ims):
                row.paste(im.resize((a.res, a.res)), (i * a.res, 18))
            ImageDraw.Draw(row).text((4, 3), f"{k} tris={r.get('tris')} islands={r.get('n_islands')}", fill="black")
            rows.append(row)
    if rows:
        sheet = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows)), "white")
        y = 0
        for r in rows:
            sheet.paste(r, (0, y))
            y += r.height
        p = os.path.join(wd, "sheet.png")
        sheet.save(p)
        print("sheet →", p)


if __name__ == "__main__":
    main()
