"""Dựng mục tiêu (target) cho RL/tìm kiếm: ảnh tham chiếu đa góc + điểm bề mặt, render bằng CHÍNH harness (Forma).

  # từ code Forma GT, jsonl mỗi dòng {"id":..., "code":...} hoặc đầu ra compile/driver.py ({"id", "forma", ...})
  python env/targets.py --from-code gt.jsonl --out data/targets
  # từ mesh (.glb/.obj/.stl), mesh chỉ dùng làm đáp án khi chấm — không bao giờ là công cụ lúc suy luận
  python env/targets.py --from-mesh meshes/ --out data/targets [--license-json lic.json]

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
from env.pool import HarnessPool  # noqa: E402
from env.harness import MESH_EXT  # noqa: E402
from env.reward import STD_AZ  # noqa: E402


def build(pool: HarnessPool, items: list[dict], out: str, res: int, samples: int, points: int,
          max_floating: int | None = None) -> list[dict]:
    """max_floating: bỏ mục tiêu có hơn chừng này mảnh lơ lửng LỚN (Hullyeah floating_macro); None = không lọc."""
    jobs = []
    for it in items:
        j = {"key": it["id"], "out_dir": os.path.join(out, it["id"]), "render": True, "shading": "both",
             "res": res, "samples": samples, "points": points, "timeout": it.get("timeout", 120), "maps": True}
        if "code" in it:
            j.update(kind="code", code=it["code"], timeout=it.get("timeout", 60))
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
        if max_floating is not None and (r.get("floating_macro") or 0) > max_floating:
            print(f"bỏ {it['id']}: vỡ nhiều mảnh (floating_macro={r.get('floating_macro')})")
            continue
        d = r["out_dir"]
        color = [os.path.join(d, f"color_{a:03d}.png") for a in STD_AZ]
        imgs = color if all(os.path.exists(p) for p in color) else [os.path.join(d, f"view_{a:03d}.png") for a in STD_AZ]
        tasks.append({"id": it["id"], "target_dir": d, "images": imgs, "source": "code" if "code" in it else "mesh",
                      "meta": {k: it[k] for k in it if k not in ("code", "mesh")} | {
                          "tris": r.get("tris"), "n_islands": r.get("n_islands"),
                          "floating_parts": r.get("floating_parts"), "floating_macro": r.get("floating_macro"),
                          "parts": len(r.get("part_names") or [])}})
        if "with_lib" in it:
            tasks[-1]["with_lib"] = bool(it["with_lib"])
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blender", help="(bỏ qua — lõi Forma không cần Blender)")
    ap.add_argument("--from-code")
    ap.add_argument("--from-mesh")
    ap.add_argument("--license-json", help="map id→license (ghi vào meta, bắt buộc khi phát hành dữ liệu)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--res", type=int, default=384)
    ap.add_argument("--samples", type=int, default=16, help="(bỏ qua — raster numpy)")
    ap.add_argument("--points", type=int, default=8192)
    ap.add_argument("--max-floating", type=int, default=None, help="bỏ mục tiêu có hơn N mảnh lơ lửng lớn")
    a = ap.parse_args()
    items = []
    if a.from_code:
        for l in open(a.from_code, encoding="utf-8"):
            r = json.loads(l)
            if "forma" in r and not r.get("ok", True):
                continue                        # đầu ra compile/driver.py: bỏ mẫu không dịch được
            code = r.get("forma") or r["code"]
            items.append({"id": str(r["id"]), "code": code,
                          **{k: v for k, v in r.items() if k not in ("id", "code", "forma", "src_code", "check")}})
    if a.from_mesh:
        lic = json.load(open(a.license_json)) if a.license_json else {}
        paths = [a.from_mesh] if os.path.isfile(a.from_mesh) else sorted(
            p for p in glob.glob(os.path.join(a.from_mesh, "**", "*"), recursive=True) if p.lower().endswith(MESH_EXT))
        for p in paths:
            i = os.path.splitext(os.path.basename(p))[0]
            items.append({"id": i, "mesh": p, "license": lic.get(i, "unknown")})
    os.makedirs(a.out, exist_ok=True)
    with HarnessPool(workers=a.workers, work_dir=a.out) as pool:
        tasks = build(pool, items, os.path.abspath(a.out), a.res, a.samples, a.points, a.max_floating)
    with open(os.path.join(a.out, "tasks.jsonl"), "a", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(f"{len(tasks)}/{len(items)} target → {a.out}/tasks.jsonl")


if __name__ == "__main__":
    main()
