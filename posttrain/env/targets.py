"""Dựng mục tiêu (target) cho RL/tìm kiếm: ảnh tham chiếu đa góc + điểm bề mặt, render bằng CHÍNH harness.

  # từ code GT (tin cậy, chạy không sandbox), jsonl mỗi dòng {"id":..., "code":...}
  python env/targets.py --blender B --from-code gt.jsonl --out data/targets
  # từ mesh (.glb/.obj/...), mesh chỉ dùng làm đáp án khi chấm — không bao giờ là công cụ lúc suy luận
  python env/targets.py --blender B --from-mesh meshes/ --out data/targets [--license-json lic.json]

Kết quả: <out>/<id>/{view_*.png, color_*.png, normal_*.png, depth_*.png, points.npy, result.json} và <out>/tasks.jsonl
(normal/depth: bản đồ cho thành phần nrm của reward và phản hồi theo bộ phận — target cũ thiếu thì dựng lại):
  {"id", "target_dir", "images": [color_045..315 hoặc view_*], "source": "code|mesh", "meta": {...}}
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from env.pool import BlenderPool  # noqa: E402
from env.reward import STD_AZ  # noqa: E402

MESH_EXT = (".glb", ".gltf", ".obj", ".stl", ".ply", ".fbx")


def build(pool: BlenderPool, items: list[dict], out: str, res: int, samples: int, points: int,
          min_island_frac: float = 0.0) -> list[dict]:
    jobs = []
    for it in items:
        j = {"key": it["id"], "out_dir": os.path.join(out, it["id"]), "render": True, "shading": "both",
             "res": res, "samples": samples, "points": points, "timeout": it.get("timeout", 120), "maps": True}
        if "code" in it:
            j.update(kind="code", code=it["code"], sandbox=False)
        else:
            j.update(kind="mesh", mesh_path=os.path.abspath(it["mesh"]))
        jobs.append(j)
    results = pool.run(jobs, label="targets")
    tasks = []
    for it in items:
        r = results.get(it["id"], {})
        if not r.get("ok"):
            print(f"bỏ {it['id']}: {r.get('error')}")
            continue
        if r.get("main_island_frac", 1.0) < min_island_frac:
            print(f"bỏ {it['id']}: vỡ nhiều mảnh (main_island_frac={r.get('main_island_frac')})")
            continue
        d = r["out_dir"]
        color = [os.path.join(d, f"color_{a:03d}.png") for a in STD_AZ]
        imgs = color if all(os.path.exists(p) for p in color) else [os.path.join(d, f"view_{a:03d}.png") for a in STD_AZ]
        tasks.append({"id": it["id"], "target_dir": d, "images": imgs, "source": "code" if "code" in it else "mesh",
                      "meta": {k: it[k] for k in it if k not in ("code", "mesh")} | {
                          "tris": r.get("tris"), "n_islands": r.get("n_islands"),
                          "main_island_frac": r.get("main_island_frac"), "parts": len(r.get("part_names") or [])}})
        if "with_lib" in it:
            tasks[-1]["with_lib"] = bool(it["with_lib"])
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blender", required=True)
    ap.add_argument("--from-code")
    ap.add_argument("--from-mesh")
    ap.add_argument("--license-json", help="map id→license (ghi vào meta, bắt buộc khi phát hành dữ liệu)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--res", type=int, default=384)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--points", type=int, default=8192)
    ap.add_argument("--min-island-frac", type=float, default=0.0)
    a = ap.parse_args()
    items = []
    if a.from_code:
        for l in open(a.from_code, encoding="utf-8"):
            r = json.loads(l)
            items.append({"id": str(r["id"]), "code": r["code"], **{k: v for k, v in r.items() if k not in ("id", "code")}})
    if a.from_mesh:
        lic = json.load(open(a.license_json)) if a.license_json else {}
        paths = [a.from_mesh] if os.path.isfile(a.from_mesh) else sorted(
            p for p in glob.glob(os.path.join(a.from_mesh, "**", "*"), recursive=True) if p.lower().endswith(MESH_EXT))
        for p in paths:
            i = os.path.splitext(os.path.basename(p))[0]
            items.append({"id": i, "mesh": p, "license": lic.get(i, "unknown")})
    os.makedirs(a.out, exist_ok=True)
    with BlenderPool(a.blender, workers=a.workers, work_dir=a.out) as pool:
        tasks = build(pool, items, os.path.abspath(a.out), a.res, a.samples, a.points, a.min_island_frac)
    with open(os.path.join(a.out, "tasks.jsonl"), "a", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(f"{len(tasks)}/{len(items)} target → {a.out}/tasks.jsonl")


if __name__ == "__main__":
    main()
