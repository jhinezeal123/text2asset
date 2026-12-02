"""Smoke test harness theo bộ phận + t2a_lib + vòng sửa (cần Blender → chạy trên Kaggle CPU):
  python -I -X utf8 posttrain/sft/kaggle_job.py push --stage harness --wait
hoặc trực tiếp trên runtime:  python tests/smoke_agent.py --blender B --out OUT [--workers 4] [--no-sem]

1. Mỗi chương trình mẫu lib/examples/*.py chạy trong sandbox: chạy được, ≤ 20K tris, tên bộ phận = tên khối,
   ảnh partid giải mã sạch (gần như mọi pixel khớp đúng một màu palette).
2. Các ca lỗi của thư viện/harness: lỗi báo đúng bộ phận, get() theo tên khối, thông báo lỗi dễ hiểu.
2b. Normal/depth map (render_maps) trên cầu và lập phương: trục, dấu, độ sâu, mặt thấy được, nrm.
2c. bpy thuần (chống thiên vị t2a_lib): bảng vật liệu đọc đúng Base Color / phát sáng, khớp màu trên render thật
    ghi lại tuple tuyến tính, giảm tam giác bằng kwarg của primitive bpy.
3. Vòng sửa + bước tự động: oracle lắp dần bộ phận với số bị lệch ±20% và màu xám; harness phải tự khớp số và màu
   (điểm sau tự động > trước), khối lỗi bị từ chối, phản hồi có nội dung.
4. Phiên vượt ngân sách tam giác, có dòng văn xuôi và thiếu import: harness tự sửa và tự giảm tam giác.
Ghi summary.md + sheet_*.png để xem bằng mắt.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
from PIL import Image

PT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, PT)
from agent.program import Program  # noqa: E402
from agent.auto import AutoConfig  # noqa: E402
from agent.run import BG, OraclePolicy, fit_config, run_sessions, system_text  # noqa: E402
from agent.session import Session, SessionConfig  # noqa: E402
from algo.prompting import load_images  # noqa: E402
from algo.rewarder import Rewarder  # noqa: E402
from env.pool import BlenderPool  # noqa: E402
from env.reward import RewardConfig  # noqa: E402
from env.targets import build as build_targets  # noqa: E402

ERROR_CASES = {
    # tên: (code, chuỗi phải có trong lỗi, error_part mong đợi)
    "bad_size": ("from t2a_lib import *\n# @part a\nbox((1, 2))\n", "size must be 3 numbers", "a"),
    "bad_color": ("from t2a_lib import *\n# @part a\nbox(1, color='qqqq zzzz')\n", "unknown color", "a"),
    "get_missing": ("from t2a_lib import *\n# @part a\nbox(1)\n# @part b\nbox(1, on='nope')\n", "Existing parts", "b"),
    "name_error": ("from t2a_lib import *\n# @part a\nbox(1)\n# @part b\nfoo()\n", "NameError", "b"),
}
OK_CASES = {
    # get() theo tên khối và on= xếp chồng; object tạo ở phần mở đầu thuộc bộ phận "setup"
    "on_block": ("from t2a_lib import *\nbox(0.2, at=(3, 0))\n# @part a\nbox((2, 2, 1), at=(0, 0))\n"
                 "# @part b\nb = box(1, on='a', at=(0, 0))\nassert abs(b.bottom - get('a').top) < 1e-6\n",
                 {"setup", "a", "b"}),
    # tên tham số sai/đồng nghĩa và tên màu sai: thư viện tự hiểu, in cảnh báo
    "lenient": ("from t2a_lib import *\n# @part a\nbox(1, position=(0, 0), colour='redd', rotation=(0, 0, 10))\n"
                "cylinder((1, 1, 1), segments=8, at=(2, 0))\n", {"a"}),
    # dấu khối trong khối lệnh thụt lề → chạy cả chương trình, không gắn nhãn khối
    "fallback": ("from t2a_lib import *\nfor i in range(2):\n# @part x\n    box(1, at=(i * 2, 0))\n", None),
}


FREE_CODE = """from t2a_lib import *
# @part h
h = hull([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0.2, 0.2, 0.2)])
assert len(h.objs[0].data.vertices) == 4, len(h.objs[0].data.vertices)
assert abs(h.size.x - 1) < 1e-4 and abs(h.min.z) < 1e-6, (h.size, h.min)
# @part m
m = mesh([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0.5, 0.5, 1)], [(1, 2, 3, 4), (1, 2, 5), (2, 3, 5), (3, 4, 5), (4, 1, 5)], at=(3, 0))
assert len(m.objs[0].data.polygons) == 5 and abs(m.bottom) < 1e-6 and abs(m.center.x - 3) < 1e-6, (m.bottom, m.center)
# @part l
l = loft([(0, 1, 1), (1, 1, 1), (2, 0, 0)], at=(-3, 0), sides=8)
assert abs(l.size.z - 2) < 1e-4 and abs(l.bottom) < 1e-6, (l.size, l.bottom)
q = loft([(0, 1, 0.5), (1, 0.5, 0.25)], shape="square", at=(-3, 3))
assert abs(q.size.x - 1) < 1e-4 and abs(q.size.y - 0.5) < 1e-4, q.size
# @part w
w = sweep(rect(0.2, 0.1), [(0, 3, 0.5), (1, 3, 0.5), (1.5, 3.5, 1)])
assert abs(w.min.x) < 0.11 and w.max.z > 1.0, (w.min, w.max)
# @part d
c = box((0.4, 0.4, 2), at=(6, 0))
bend(c, 90, toward="y")
assert c.max.y > 1.0 and c.top < 1.6, (c.max.y, c.top)
t = box((1, 1, 2), at=(8, 0))
taper(t, 0.5)
assert abs(t.size.x - 1) < 1e-4 and abs(t.bottom) < 1e-6, (t.size, t.bottom)
tw = box((1, 0.2, 2), at=(10, 0))
twist(tw, 90)
assert tw.size.y > 0.9, tw.size.y
"""
FREE_ERRORS = {
    "hull_flat": ("from t2a_lib import *\n# @part a\nhull([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)])\n", "flat"),
    "mesh_index": ("from t2a_lib import *\n# @part a\nmesh([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 5)])\n",
                   "out of range"),
    "bend_axis": ("from t2a_lib import *\n# @part a\nbend(box(1), 30, toward='z')\n", "different axis"),
}
# mẫu dùng hàm tự do: chỉ kiểm ở mục 1 (chạy, tris, ảnh ID), không đưa vào oracle để giữ mốc so sánh các vòng trước
ORACLE_SKIP = {"rocket", "garden_lamp"}


def check(cond, msg, fails):
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        fails.append(msg)


def id_purity(out_dir: str, res: dict) -> float:
    """Tỉ lệ pixel tiền cảnh của ảnh partid khớp đúng một màu palette (sai số ≤ 6/255 mỗi kênh)."""
    pal = np.asarray((res.get("part_ids") or {}).get("palette") or [], dtype=np.int32)
    if not len(pal):
        return 0.0
    good = tot = 0
    for f in (res.get("part_ids") or {}).get("files", []):
        a = np.asarray(Image.open(os.path.join(out_dir, f)).convert("RGBA")).astype(np.int32)
        fg = a[..., 3] > 127
        px = a[..., :3][fg]
        d = np.abs(px[:, None, :] - pal[None]).max(-1).min(1)
        good += int((d <= 6).sum())
        tot += int(fg.sum())
    return good / max(tot, 1)


def lib_gallery(rows, path, h=200):
    cells = []
    for name, od, res in rows:
        ims = []
        for f in ("color_045.png", "color_225.png", "partid_045.png"):
            p = os.path.join(od, f)
            ims.append(load_images([p], h, bg=BG)[0] if os.path.exists(p) else Image.new("RGB", (h, h), "white"))
        cells.append(ims)
    g = Image.new("RGB", (3 * h * 2 + 8, (len(cells) + 1) // 2 * (h + 4)), (255, 255, 255))
    for i, ims in enumerate(cells):
        x0, y0 = (i % 2) * (3 * h + 8), (i // 2) * (h + 4)
        for j, im in enumerate(ims):
            g.paste(im, (x0 + j * h, y0))
    g.save(path)


SPHERE = ("import bpy\nbpy.ops.mesh.primitive_uv_sphere_add(radius=1.0, segments=96, ring_count=48)\n"
          "bpy.ops.object.shade_smooth()\n")
CUBE = "import bpy\nbpy.ops.mesh.primitive_cube_add(size=2.0)\n"


def maps_checks(pool, out: str, fails: list) -> list:
    """Bản đồ pháp tuyến/độ sâu của harness (render_maps) trên hình đã biết đáp án:
    cầu bán kính 1 (extent 2): tâm ảnh pháp tuyến hướng camera, độ sâu −0.5 extent, n_x tăng sang phải, n_y tăng lên;
    lập phương nhìn từ 45°: chỉ thấy các mặt +X, +Y, +Z; chấm cầu với chính nó → nrm ≈ 1, với lập phương thấp hơn."""
    from env import maps as M
    from env.reward import Scorer
    tdir = os.path.join(out, "targets_maps")
    tasks = build_targets(pool, [{"id": "m_sphere", "code": SPHERE}, {"id": "m_cube", "code": CUBE}], tdir,
                          res=256, samples=4, points=4096)
    md = ["## 2b. Normal/depth map", ""]
    check(len(tasks) == 2, f"dựng target có maps: {len(tasks)}/2", fails)
    if len(tasks) < 2:
        return md
    sd, cd = tasks[0]["target_dir"], tasks[1]["target_dir"]
    meta = json.load(open(os.path.join(sd, "result.json"), encoding="utf-8")).get("maps") or {}
    check(len(meta.get("normal", [])) == 4 and len(meta.get("depth", [])) == 4 and M.has_maps(sd),
          f"result.json['maps'] có 4 normal + 4 depth ({meta.get('normal')})", fails)
    v = M.load_view(sd, 45)
    if v is None:
        check(False, "đọc được normal/depth của cầu", fails)
        return md
    H, W = v["mask"].shape
    frac = float(v["mask"].mean())
    c = (H // 2, W // 2)
    ys, xs = np.nonzero(v["mask"])
    cy, cx = ys.mean(), xs.mean()
    cx_corr = float(np.corrcoef(xs - cx, v["n"][ys, xs, 0])[0, 1])
    cy_corr = float(np.corrcoef(-(ys - cy), v["n"][ys, xs, 1])[0, 1])
    check(0.18 <= frac <= 0.28, f"cầu chiếm {frac:.3f} khung (lý thuyết ~0.23)", fails)
    check(v["n"][c][2] > 0.97, f"cầu: pháp tuyến ở tâm ảnh {np.round(v['n'][c], 3)} hướng camera", fails)
    check(abs(v["z"][c] + 0.5) < 0.03, f"cầu: độ sâu ở tâm {v['z'][c]:.3f} ≈ −0.5 extent", fails)
    check(cx_corr > 0.95 and cy_corr > 0.95, f"cầu: n_x theo phải ({cx_corr:.3f}), n_y theo lên ({cy_corr:.3f})", fails)
    q = M.load_view(cd, 45)
    nw = q["n"][q["mask"]] @ np.stack(M.cam_basis(45), 0)
    faces = {nm: float((np.abs(nw - np.array(ax)).max(1) < 0.05).mean())
             for nm, ax in (("+X", (1, 0, 0)), ("+Y", (0, 1, 0)), ("+Z", (0, 0, 1)))}
    check(all(f >= 0.1 for f in faces.values()) and sum(faces.values()) >= 0.95,
          f"lập phương từ 45°: mặt thấy được {faces} (đủ +X, +Y, +Z, không mặt nào khác)", fails)
    sc = Scorer(RewardConfig(use_sem=False))
    res_s = json.load(open(os.path.join(sd, "result.json"), encoding="utf-8"))
    res_c = json.load(open(os.path.join(cd, "result.json"), encoding="utf-8"))
    same, diff = sc.score(res_s, sd, sd), sc.score(res_c, cd, sd)
    check((same.get("nrm") or 0) > 0.98 and (diff.get("nrm") or 1) < (same.get("nrm") or 0) - 0.05,
          f"nrm cầu↔cầu {same.get('nrm')}, lập phương↔cầu {diff.get('nrm')}", fails)
    md += [f"- cầu: khung {frac:.3f}, tâm n={np.round(v['n'][c], 3).tolist()}, z={v['z'][c]:.3f}, "
           f"tương quan n_x {cx_corr:.3f} n_y {cy_corr:.3f}",
           f"- lập phương 45°: {faces}", f"- nrm cầu↔cầu {same.get('nrm')}, lập phương↔cầu {diff.get('nrm')} "
           f"(normal_med {diff.get('map_normal_med')})", f"- view transform: raw={meta.get('raw')}", ""]
    return md


PLAIN_T = """import bpy
# @part body
bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0, location=(0, 0, 1.0))
ob = bpy.context.active_object
mat = bpy.data.materials.new("skin")
mat.use_nodes = True
mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (BODY, 1.0)
ob.data.materials.append(mat)
# @part lamp
bpy.ops.mesh.primitive_cylinder_add(vertices=VERTS, radius=0.3, depth=0.6, location=(0, 0, 2.2))
lp = bpy.context.active_object
glow = bpy.data.materials.new("glow")
glow.use_nodes = True
bsdf = glow.node_tree.nodes["Principled BSDF"]
bsdf.inputs["Base Color"].default_value = (1.0, 0.9, 0.2, 1.0)
bsdf.inputs["Emission Color"].default_value = (1.0, 0.9, 0.2, 1.0)
bsdf.inputs["Emission Strength"].default_value = 3.0
lp.data.materials.append(glow)
"""


def plain_checks(pool, out: str, fails: list, use_sem: bool) -> list:
    """Chương trình bpy thuần (không t2a_lib): harness đọc bảng vật liệu, khớp màu xám → xanh theo tham chiếu thật,
    ghi lại thành tuple tuyến tính; giảm tam giác bằng kwarg primitive mà vẫn chạy."""
    from agent.auto import fit_colors
    from agent.params import color_sites, recolor, reduce_sides
    from agent.session import evaluate
    from algo.code_style import style_stats

    md = ["## 2c. bpy thuần", ""]
    tgt = PLAIN_T.replace("BODY", "0.05, 0.45, 0.08").replace("VERTS", "32")
    cand = PLAIN_T.replace("BODY", "0.3, 0.3, 0.3").replace("VERTS", "32")
    check(style_stats(cand)["style"] == "plain", f"code_style nhận bpy thuần: {style_stats(cand)}", fails)
    tasks = build_targets(pool, [{"id": "plain_t", "code": tgt}], os.path.join(out, "targets_plain"),
                          res=256, samples=8, points=4096)
    check(len(tasks) == 1, "dựng target bpy thuần", fails)
    if not tasks:
        return md
    wd = os.path.join(out, "_work", "plain")
    rw = Rewarder(pool, RewardConfig(use_sem=use_sem), wd, res=256, samples=8)
    ev = evaluate(rw, [(tasks[0], cand)], "plain")[0]
    mid = (ev["res"] or {}).get("mat_ids") or {}
    table = dict(zip(mid.get("names") or [], zip(mid.get("colors") or [], mid.get("emissive") or [])))
    check(bool(ev["score"].get("ok")), f"ứng viên bpy thuần chạy được ({ev['score'].get('error')})", fails)
    sk = table.get("skin") or (None, None)
    sk_ok = bool(sk[0]) and all(abs(int(sk[0][i:i + 2], 16) - 149) <= 1 for i in (1, 3, 5))
    check(sk_ok and sk[1] is False,
          f"bảng vật liệu: skin = {table.get('skin')} (mong #959595, không phát sáng)", fails)
    check(table.get("glow", (0, False))[1] is True, f"bảng vật liệu: glow phát sáng {table.get('glow')}", fails)
    mapping = fit_colors(tasks[0]["target_dir"], ev["out_dir"], ev["res"], ev["score"])
    old, body = next(iter((mapping.get("body") or {}).items()), (None, None))
    check(body is not None and "lamp" not in mapping, f"khớp màu: {mapping}", fails)
    new_code, n = cand, 0
    if body:
        r, g, b = (int(body[i:i + 2], 16) for i in (1, 3, 5))
        check(g > r + 40 and g > b + 40, f"màu khớp cho body {body} xanh lá (tham chiếu sRGB ~#3fb350)", fails)
        new_code, n = recolor(cand, {old: body})
        check(n == 1 and "(0.3, 0.3, 0.3" not in new_code, "recolor ghi lại tuple tuyến tính cho body", fails)
    heavy = cand.replace("vertices=32", "vertices=512")
    red, nr = reduce_sides(heavy)
    evs = evaluate(rw, [(tasks[0], new_code), (tasks[0], heavy), (tasks[0], red)], "plain2")
    t0, t1 = ev["score"].get("total") or 0, evs[0]["score"].get("total") or 0
    check(n == 0 or t1 > t0, f"điểm sau khớp màu {t1:.3f} > trước {t0:.3f}", fails)
    th, tr = evs[1]["score"].get("tris") or 0, evs[2]["score"].get("tris") or 0
    check(nr >= 2 and evs[2]["score"].get("ok") and tr < th * 0.7,
          f"giảm tam giác bpy: {nr} chỗ, tris {th} → {tr}", fails)
    md += [f"- bảng vật liệu: {table}", f"- khớp màu: {mapping}; điểm {t0:.3f} → {t1:.3f}",
           f"- giảm tam giác: {nr} chỗ, {th} → {tr}", ""]
    return md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blender", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-sem", action="store_true")
    ap.add_argument("--fit-evals", type=int, default=16)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fails, md = [], ["# Smoke test: harness theo bộ phận + t2a_lib + vòng sửa", ""]
    examples = {os.path.splitext(os.path.basename(p))[0]: open(p, encoding="utf-8").read()
                for p in sorted(glob.glob(os.path.join(PT, "lib", "examples", "*.py")))}
    use_sem = not a.no_sem
    if use_sem:
        try:
            import transformers  # noqa: F401
            import torch  # noqa: F401
        except ImportError:
            use_sem = False
            print("WARN không có torch/transformers → bỏ DINO", flush=True)

    with BlenderPool(a.blender, workers=a.workers, work_dir=os.path.join(a.out, "_work")) as pool:
        # 1. chương trình mẫu
        t0 = time.time()
        jobs = [{"key": f"ex_{k}", "code": v, "render": True, "shading": "both", "part_ids": True, "res": 256,
                 "samples": 8, "timeout": 120} for k, v in examples.items()]
        res = pool.run(jobs, label="examples")
        md += ["## 1. Chương trình mẫu (sandbox bật)", "",
               "| mẫu | ký tự | bộ phận | tris | ID sạch | exec s | render s | lỗi |", "|---|---|---|---|---|---|---|---|"]
        gallery = []
        for k, src in examples.items():
            r = res[f"ex_{k}"]
            od = r.get("out_dir", "")
            want = set(Program.parse(src).names)
            got = set(r.get("part_names") or [])
            pur = id_purity(od, r) if r.get("ok") else 0.0
            check(bool(r.get("ok")), f"example {k} chạy được ({r.get('error')})", fails)
            check((r.get("tris") or 0) <= 20000, f"example {k} tris {r.get('tris')} ≤ 20000", fails)
            check(got == want, f"example {k} bộ phận {sorted(got)} == khối {sorted(want)}", fails)
            check(pur >= 0.98, f"example {k} ảnh partid sạch {pur:.3f}", fails)
            check(all("bbox" in v for v in (r.get("parts") or {}).values()), f"example {k} có bbox từng bộ phận", fails)
            md.append(f"| {k} | {len(src)} | {len(want)} | {r.get('tris')} | {pur:.3f} | {r.get('exec_s')} | "
                      f"{r.get('render_s')} | {str(r.get('error') or '')[:60]} |")
            if r.get("ok"):
                gallery.append((k, od, r))
        md += ["", f"view transform ảnh ID: {(res[jobs[0]['key']].get('part_ids') or {}).get('view_transform')}; "
               f"{time.time() - t0:.0f}s", ""]
        if gallery:
            lib_gallery(gallery, os.path.join(a.out, "sheet_lib.png"))

        # 2. ca lỗi / ca đặc biệt
        jobs = [{"key": f"err_{k}", "code": c, "render": False, "timeout": 60} for k, (c, _, _) in ERROR_CASES.items()]
        jobs += [{"key": f"ok_{k}", "code": c, "render": True, "part_ids": True, "res": 128, "samples": 2,
                  "timeout": 60} for k, (c, _) in OK_CASES.items()]
        jobs += [{"key": "free_ok", "code": FREE_CODE, "render": True, "part_ids": True, "res": 128, "samples": 2,
                  "timeout": 60}]
        jobs += [{"key": f"free_{k}", "code": c, "render": False, "timeout": 60} for k, (c, _) in FREE_ERRORS.items()]
        res = pool.run(jobs, label="cases")
        r = res["free_ok"]
        check(bool(r.get("ok")), f"hàm tự do (hull/mesh/loft/sweep/bend/taper/twist) đúng hình học ({r.get('error')} "
                                 f"{str(r.get('traceback'))[-300:]})", fails)
        check(set(r.get("part_names") or []) == {"h", "m", "l", "w", "d"}, f"hàm tự do: bộ phận {r.get('part_names')}",
              fails)
        check("1-based" in str(r.get("stdout_tail")), f"mesh() báo chỉ số kiểu OBJ: {str(r.get('stdout_tail'))[-200:]}",
              fails)
        for k, (_, want) in FREE_ERRORS.items():
            r = res[f"free_{k}"]
            check(not r.get("ok") and want in str(r.get("error")) and r.get("error_part") == "a",
                  f"lỗi {k}: '{want}' trong {str(r.get('error'))[:120]} (part {r.get('error_part')})", fails)
        md += ["## 2. Ca lỗi", ""]
        for k, (_, want, part) in ERROR_CASES.items():
            r = res[f"err_{k}"]
            check(not r.get("ok") and want in str(r.get("error")) + str(r.get("traceback")),
                  f"lỗi {k}: '{want}' trong {str(r.get('error'))[:100]}", fails)
            check(r.get("error_part") == part, f"lỗi {k}: error_part {r.get('error_part')} == {part}", fails)
            md.append(f"- `{k}` → part `{r.get('error_part')}`: {str(r.get('error'))[:160]}")
        for k, (_, parts) in OK_CASES.items():
            r = res[f"ok_{k}"]
            check(bool(r.get("ok")), f"ca {k} chạy được ({r.get('error')})", fails)
            if parts is not None:
                check(set(r.get("part_names") or []) == parts, f"ca {k} bộ phận {r.get('part_names')}", fails)
            else:
                check("blocks" not in r, f"ca {k} chạy nguyên khối (không gắn nhãn)", fails)
            if k == "lenient":
                out = str(r.get("stdout_tail"))
                check("read position= as at=" in out and "used 'red'" in out, f"ca lenient cảnh báo: {out[-200:]}", fails)
        md.append("")

        # 2b. normal/depth map
        md += maps_checks(pool, a.out, fails)

        # 2c. bpy thuần
        md += plain_checks(pool, a.out, fails, use_sem)

        # 3. vòng sửa với oracle
        tdir = os.path.join(a.out, "targets")
        items = [{"id": k, "code": v} for k, v in examples.items() if k not in ORACLE_SKIP]
        tasks = build_targets(pool, items, tdir, res=256, samples=8, points=4096)
        check(len(tasks) == len(items), f"dựng {len(tasks)}/{len(items)} target", fails)
        cfg = SessionConfig(max_turns=12, stages=(("shape", 12),), plateau=99)
        sessions = [Session(t, cfg) for t in tasks]
        rc = RewardConfig(use_sem=use_sem)
        wd = os.path.join(a.out, "_work", "agent")
        rw = Rewarder(pool, rc, wd, res=256, samples=8)
        fit_rw = Rewarder(pool, fit_config(rc), wd, res=128, samples=1, shading="grey")
        auto = AutoConfig(fit_evals=a.fit_evals, fit_parts=2, fit_parts_first=2, polish_evals=24)
        t1 = time.time()
        run_sessions(sessions, OraclePolicy({k: v for k, v in examples.items() if k not in ORACLE_SKIP}, perturb=0.2), rw,
                     os.path.join(a.out, "agent"), auto_cfg=auto, fit_rewarder=fit_rw)
        md += ["## 3. Vòng sửa + tự động (oracle: số lệch ±20%, màu xám)", "",
               f"{time.time() - t1:.0f}s, DINO {'bật' if use_sem else 'tắt'}, fit_evals {a.fit_evals}", "",
               "| task | lượt | LLM → sau tự động (mỗi lượt) | best | lỗi bị từ chối | ghi chú tự động (lượt cuối) |",
               "|---|---|---|---|---|---|"]
        gains, firsts = [], []
        for s in sessions:
            err = [r for r in s.log if "broken" in [n for _, n in r.get("changes", [])]]
            rejected = bool(err) and not err[0]["accepted"] and "broken" not in s.cur.names
            best = s.total(s.best_ev) or -1
            cells, notes = [], ""
            firsts.append(next((r["total"] for r in s.log if isinstance(r.get("total"), (int, float))), -1))
            for r in s.log:
                t, au = r.get("total"), r.get("auto") or {}
                if not isinstance(t, (int, float)) or t <= -1:
                    cells.append("x")
                    continue
                if au.get("accepted"):
                    cells.append(f"{t:.2f}→{au['total']:.2f}")
                    gains.append(au["total"] - t)
                    notes = "; ".join(au.get("notes") or [])
                else:
                    cells.append(f"{t:.2f}")
            check(rejected, f"auto {s.id}: khối lỗi bị từ chối", fails)
            check(best > firsts[-1] + 0.1, f"auto {s.id}: best {best:.3f} > lượt đầu {firsts[-1]:.3f} + 0.1", fails)
            pol = [r for r in s.log if r.get("stage") == "polish"]
            if pol:
                cells.append(f"[polish {pol[0]['total']:.2f}→{pol[0]['auto']['total']:.2f}"
                             f"{'' if pol[0]['accepted'] else ' bỏ'}]")
            md.append(f"| {s.id} | {s.turn} | {' '.join(cells)} | {best:.3f} | {'có' if rejected else 'KHÔNG'} | "
                      f"{notes[:160]} |")
        bests = [s.total(s.best_ev) or -1 for s in sessions]
        check(float(np.mean(bests)) >= 0.85, f"best TB {float(np.mean(bests)):.3f} ≥ 0.85", fails)
        md.append(f"\nbest TB {float(np.mean(bests)):.3f}")
        check(len(gains) >= len(sessions) and float(np.mean(gains)) > 0.01,
              f"bước tự động được nhận {len(gains)} lần, tăng TB {float(np.mean(gains or [0])):+.3f}", fails)
        colored = [s for s in sessions if any("fitted colors" in n for r in s.log for n in (r.get("auto") or {}).get("notes", []))]
        check(len(colored) >= len(sessions) // 2, f"khớp màu chạy ở {len(colored)}/{len(sessions)} phiên", fails)
        for s in sessions:
            sp = os.path.join(a.out, "agent", "sheets", f"{s.id}.png")
            if os.path.exists(sp):
                Image.open(sp).save(os.path.join(a.out, f"sheet_{s.id}.png"))
        # mẫu quan sát gửi cho model (để đọc xem phản hồi có dễ hiểu không)
        traj = [json.loads(l) for l in open(os.path.join(a.out, "agent", "trajectories.jsonl"), encoding="utf-8")]
        pick = [r for r in traj if r["id"] == "car" and r["turn"] in (3,)]
        for r in pick:
            md += ["", f"### Quan sát mẫu: {r['id']} lượt {r['turn'] + 1} ({r['stage']})", "", "```text",
                   r["obs_text"], "```", f"Ảnh: {len(r['obs_images'])}", "", "Đầu ra (oracle):", "```python",
                   r["action"], "```"]
        # 4. phiên nặng: vượt ngân sách tam giác + dòng văn xuôi + thiếu import
        heavy_t = build_targets(pool, [{"id": "heavy", "code": "from t2a_lib import *\n# @part ball\n"
                                        "sphere(1.0, at=(0, 0), color='orange', segments=24)\n"}],
                                tdir, res=256, samples=8, points=4096)
        hs = Session(heavy_t[0], SessionConfig(max_turns=2, stages=(("shape", 2),)))

        class Done:
            def act(self, obs, s):
                return "# @done"
        init = {"heavy": "Here is the program for the ball:\n# @part ball\nsphere(1.0, at=(0, 0), color='grey', "
                         "segments=200)\n"}
        run_sessions([hs], Done(), rw, os.path.join(a.out, "heavy"), init_codes=init, auto_cfg=auto, fit_rewarder=fit_rw)
        r0 = hs.log[0]
        au = r0.get("auto") or {}
        check(r0.get("ok") and any("auto-fixed" in w for w in r0.get("warnings", [])),
              f"heavy: tự sửa văn xuôi/import ({r0.get('warnings')}, err {r0.get('error')})", fails)
        check(any("reduced smoothness" in n for n in au.get("notes", [])) and (hs.cur_ev["score"].get("tris") or 0) <= 20000,
              f"heavy: tự giảm tam giác ({au.get('notes')}, tris {hs.cur_ev['score'].get('tris') if hs.cur_ev else None})", fails)
        md += ["", "## 4. Phiên nặng", "", f"- cảnh báo: {r0.get('warnings')}", f"- tự động: {au.get('notes')}",
               f"- tris cuối: {hs.cur_ev['score'].get('tris') if hs.cur_ev else None}", "", "```python",
               hs.cur.to_code() if hs.cur else "", "```"]
        sys_txt = system_text()
        md += ["", f"System prompt: {len(sys_txt)} ký tự (~{len(sys_txt) // 4} token).", ""]
        check(any("sticks out" in r["obs_text"] or "Missing" in r["obs_text"] for r in traj),
              "phản hồi có phân tích theo bộ phận", fails)
        check(any("auto-tuning" in r["obs_text"] for r in traj), "quan sát báo bước tự động", fails)
        check(any("FAILED in part 'broken'" in r["obs_text"] for r in traj), "báo lỗi theo bộ phận", fails)

    md += ["", "## Kết quả", "", f"{'TẤT CẢ QUA' if not fails else f'{len(fails)} LỖI'}", ""] + [f"- {f}" for f in fails]
    with open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("SMOKE_AGENT", "OK" if not fails else f"FAIL {len(fails)}", flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
