"""Harness Forma thuần Python (thay harness Blender): chạy chương trình Forma-Pipe, đo hình học, render đa góc.

    from env.harness import run_job
    res = run_job({"key": "a", "kind": "code", "code": "...", "out_dir": "out/a", "render": True, "maps": True})
    python env/harness.py --job job.json      # debug

Job (JSON, giữ hợp đồng của harness cũ):
  key, kind "code" (chương trình Forma) | "mesh" (nạp .glb/.obj làm mục tiêu), code | code_path | mesh_path, out_dir
  render  : bool        — render các góc (một lần raster → mọi bản đồ)
  shading : "grey" | "color" | "both"   (grey → view_AAA.png, color → color_AAA.png)
  views   : [[az, el], ...] — mặc định 4 góc chuẩn (45/135/225/315°, el 25°)
  res, ss (siêu lấy mẫu, mặc định 2), points (số điểm bề mặt), timeout (giây → fuel của wasm), strict (mặc định False)
  part_ids / mat_ids / maps : như harness cũ (partid_AAA.png, matid_AAA.png, normal_AAA.png + depth_AAA.png)
  mesh_path: .glb / .obj / .stl (đọc qua Hullyeah, có áp transform của node glTF)

Kiểm tra lỗi hình học (env/hullyeah.py, audit trên mô hình cuối, hàn đỉnh trước): watertight, n_components,
n_islands, floating_parts (= floating_macro + floating_micro: mảnh không chạm đảo chính), self_intersections,
audit (đủ số đo); audit_error nếu bỏ qua/lỗi (job vẫn ok).

Bộ phận:
  - có dòng `# @part <tên>` (giao thức của agent): mỗi khối là một bộ phận, kết quả của khối = biến gán cuối trong
    khối; mô hình = hợp kết quả mọi khối (harness tự ghép, phần trước khối đầu là biến phụ dùng chung);
  - không có: các biến được gán (trừ biến gán cuối — thứ được xuất/render).
Mỗi tam giác của mô hình cuối được gắn nhãn bộ phận có bề mặt gần nó nhất (hoà → bộ phận nhỏ hơn).
Kết quả: out_dir/result.json + points.npy ([-1,1]^3) + points_part.npy + normals.npy + ảnh RGBA.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from env.forma import FormaError, FormaSession, FormaTrap, Mesh, parse_glb  # noqa: E402
from env.geom import geometry_stats  # noqa: E402
from env.hullyeah import MAX_AUDIT_TRIS, HullyeahError, audit, to_glb  # noqa: E402
from env.raster import lin_to_srgb, render_view  # noqa: E402

STD_VIEWS = [[45, 25], [135, 25], [225, 25], [315, 25]]
FUEL_PER_SEC = 4_000_000_000
ASSIGN = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)", re.M)
LINE_ERR = re.compile(r"line (\d+)")
PART_MARK = re.compile(r"^#\s*@part\s+([A-Za-z0-9_.\-]+)\s*$")
FINAL = "t2a_model"
NL = chr(10)


def view_name(prefix, az, el):
    return f"{prefix}_{int(az):03d}.png" if el == 25 else f"{prefix}_{int(az):03d}_{int(el):+03d}.png"


def assigned_names(code: str):
    """Tên biến theo thứ tự gán lần đầu, và tên gán cuối cùng (phần được xuất)."""
    names, last = [], None
    for m in ASSIGN.finditer(code):
        n = m.group(1)
        if n not in names:
            names.append(n)
        last = n
    return names, last


def part_blocks(code: str):
    """[(tên khối, biến kết quả, dòng bắt đầu)] theo dòng `# @part`; [] nếu không có dấu khối."""
    out, cur, start, last = [], None, 0, None
    for i, ln in enumerate(code.splitlines()):
        m = PART_MARK.match(ln.rstrip())
        if m:
            if cur is not None:
                out.append((cur, last, start))
            cur, start, last = m.group(1), i, None
            continue
        a = ASSIGN.match(ln)
        if a and cur is not None:
            last = a.group(1)
    if cur is not None:
        out.append((cur, last, start))
    return out


def error_part(code: str, msg: str):
    """'line N: ...' → bộ phận chứa dòng N (khối `# @part`, không có thì biến được gán) để phản hồi theo bộ phận."""
    m = LINE_ERR.search(msg or "")
    if not m:
        return None
    lines = code.splitlines()
    i = int(m.group(1)) - 1
    blocks = part_blocks(code)
    if blocks:
        own = [b for b in blocks if b[2] <= i]
        return own[-1][0] if own else "setup"
    # dòng tiếp nối (bắt đầu bằng '|') thuộc lệnh gán phía trên
    while 0 <= i < len(lines):
        a = ASSIGN.match(lines[i])
        if a:
            return a.group(1)
        i -= 1
    return None


# ---------------------------------------------------------------------------------------------- nhãn bộ phận
def _sample(tri, n, rng):
    a, b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    area = np.linalg.norm(np.cross(a, b), axis=1) / 2
    if area.sum() <= 0:
        return tri.reshape(-1, 3)
    idx = rng.choice(len(tri), size=n, p=area / area.sum())
    u, v = rng.random((n, 1)), rng.random((n, 1))
    f = (u + v) > 1
    u[f], v[f] = 1 - u[f], 1 - v[f]
    return tri[idx, 0] + u * a[idx] + v * b[idx]


def label_parts(final: Mesh, part_meshes: dict, extent: float):
    """Nhãn bộ phận (chỉ số vào danh sách tên) cho từng tam giác của mô hình cuối."""
    names = [n for n, m in part_meshes.items() if len(m.tri)]
    if not names:
        return [], None
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(0)
    cen = final.tri.mean(1)
    D = np.full((len(names), len(cen)), np.inf)
    areas, trees = [], []
    bound = 0.05 * max(extent, 1e-9)       # truy vấn có giới hạn: điểm xa bộ phận thì bỏ sớm (nhanh hơn ~50 lần)
    for i, n in enumerate(names):
        t = part_meshes[n].tri
        a = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum() / 2
        areas.append(a)
        pts = np.concatenate([_sample(t, min(30000, max(2000, 40 * len(t))), rng), t.mean(1), t.reshape(-1, 3)])
        trees.append(cKDTree(pts))
        D[i] = trees[-1].query(cen, distance_upper_bound=bound)[0]
    far = ~np.isfinite(D).any(0)
    if far.any():                          # hiếm: tam giác cách mọi bộ phận > bound → truy vấn đầy đủ
        for i, tr in enumerate(trees):
            D[i, far] = tr.query(cen[far])[0]
    # hoà (trong dung sai) → bộ phận diện tích nhỏ hơn
    tol = 1e-3 * max(extent, 1e-9)
    best = D.min(0)
    order = np.argsort(areas)                    # nhỏ → lớn
    lab = np.full(len(cen), -1, np.int64)
    for i in order:
        hit = (lab < 0) & (D[i] <= best + tol)
        lab[hit] = i
    return names, lab


# ---------------------------------------------------------------------------------------------- nạp mesh
MESH_EXT = (".glb", ".obj", ".stl")


def load_mesh(path) -> tuple[Mesh, bytes]:
    """Mesh mục tiêu → (Mesh, GLB). Đọc qua Hullyeah: áp transform của node glTF (parse_glb thì bỏ qua), đọc được
    .obj/.stl; GLB xuất ra cùng hệ với GLB của Forma nên dùng chung parse_glb và audit."""
    ext = os.path.splitext(path)[1].lower()
    if ext not in MESH_EXT:
        raise ValueError(f"định dạng mesh không hỗ trợ: {ext} (dùng {', '.join(MESH_EXT)})")
    glb = to_glb(open(path, "rb").read(), ext[1:])
    return parse_glb(glb), glb


def check_mesh(glb: bytes, extent: float, tris: int) -> dict:
    """Kiểm tra lỗi hình học bằng Hullyeah → các trường của result.json. Lỗi audit không làm hỏng job."""
    if tris > MAX_AUDIT_TRIS:
        return {"audit_error": f"SKIPPED: {tris} tris > {MAX_AUDIT_TRIS}"}
    try:
        a = audit(glb, "glb", extent)
    except HullyeahError as e:
        return {"audit_error": str(e)[:500]}
    return {"watertight": a["watertight"], "n_components": a["components"], "n_islands": a["islands"],
            "floating_parts": a["floating"], "floating_macro": a["floating_macro"],
            "floating_micro": a["floating_micro"], "self_intersections": a["self_intersections"], "audit": a}


# ---------------------------------------------------------------------------------------------- job
def _hex(rgb):
    srgb = lin_to_srgb(rgb[:3])
    return "#" + "".join(f"{int(round(max(0.0, min(1.0, float(x))) * 255)):02x}" for x in srgb)


def run_job(job: dict) -> dict:
    out_dir = job.get("out_dir") or ""
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    res = {"key": job.get("key"), "ok": False, "error": None, "exec_s": None, "render_s": None, "tris": 0,
           "n_objects": 0, "engine": "forma"}
    t0 = time.time()
    part_meshes, final_name = {}, None
    try:
        if job.get("kind", "code") == "mesh":
            final, glb = load_mesh(job["mesh_path"])
        else:
            code = job["code"] if "code" in job else open(job["code_path"], encoding="utf-8", errors="replace").read()
            res["code_chars"] = len(code)
            if re.search(r"\bload\s*\(", code):
                res["error"] = "SANDBOX: load() không được phép"
                return _finish(res, out_dir)
            names, final_name = assigned_names(code)
            if final_name is None:
                res["error"] = "NO_PART: chương trình phải gán ít nhất một biến (biến gán cuối là mô hình)"
                return _finish(res, out_dir)
            blocks = part_blocks(code)
            if blocks:
                empty = [b for b, v, _ in blocks if v is None]
                if empty:
                    res["error"] = (f"NO_PART: part {', '.join(empty)} assigns no variable "
                                    "(a part's result is the last variable assigned in it)")
                    res["error_part"] = empty[0]
                    return _finish(res, out_dir)
                outs = list(dict.fromkeys(v for _, v, _ in blocks))
                code = code.rstrip(NL) + NL + f"{FINAL} = {outs[0]}" + "".join(f" | add({v})" for v in outs[1:]) + NL
                final_name = FINAL
            fuel = int(job.get("fuel") or float(job.get("timeout", 20)) * FUEL_PER_SEC)
            s = FormaSession(fuel=fuel)
            try:
                obs = s.eval(code, strict=bool(job.get("strict", False)))
            except FormaTrap as e:
                res["error"] = "TIMEOUT" if str(e).startswith("TIMEOUT") else f"FORMA_TRAP: {e}"
                return _finish(res, out_dir)
            except FormaError as e:
                res["error"] = f"FormaError: {str(e)[:1500]}"
                ep = error_part(code, str(e))
                if ep:
                    res["error_part"] = ep
                return _finish(res, out_dir)
            res["forma"] = {"text": (obs.get("text") or "")[-1500:], "warnings": obs.get("warnings") or [],
                            "parts": {k: {kk: v.get(kk) for kk in ("tris", "watertight", "non_manifold_edges",
                                                                   "components", "volume")}
                                      for k, v in (obs.get("parts") or {}).items()}}
            glb = s.export("glb", final_name)
            final = parse_glb(glb)
            if blocks:
                res["blocks"] = [b for b, _, _ in blocks]
                srcs = {b: v for b, v, _ in blocks}
            else:
                res["blocks"] = [n for n in names if n != final_name]
                srcs = {n: n for n in res["blocks"]}
            for b, v in srcs.items():
                try:
                    part_meshes[b] = s.mesh(v)
                except (FormaError, FormaTrap):
                    pass
    except BaseException as e:
        res["error"] = f"HARNESS {type(e).__name__}: {e}"[:1500]
        res["traceback"] = traceback.format_exc()[-2500:]
        return _finish(res, out_dir)
    res["exec_s"] = round(time.time() - t0, 3)

    try:
        tri = final.tri
        res["tris"] = int(len(tri))
        if len(tri) == 0 or not np.isfinite(tri).all():
            res["error"] = "EMPTY_OR_DEGENERATE"
            return _finish(res, out_dir)
        flat = tri.reshape(-1, 3)
        mn, mx = flat.min(0), flat.max(0)
        center, extent = (mn + mx) / 2, float((mx - mn).max())
        if extent <= 1e-6:
            res["error"] = "EMPTY_OR_DEGENERATE"
            return _finish(res, out_dir)
        pnames, lab = label_parts(final, part_meshes, extent)
        if not pnames:
            pnames, lab = [final_name or "model"], np.zeros(len(tri), np.int64)
        res["n_objects"] = len(pnames)
        groups = [(pnames[i], tri[lab == i]) for i in range(len(pnames)) if (lab == i).any()]
        stats, P, Ppart, part_names, N = geometry_stats(groups, int(job.get("points", 4096)))
        res.update(stats)
        res["part_names"] = part_names
        res.update(check_mesh(glb, extent, len(tri)))
        if P is not None and out_dir:
            np.save(os.path.join(out_dir, "points.npy"), P)
            np.save(os.path.join(out_dir, "points_part.npy"), Ppart)
            np.save(os.path.join(out_dir, "normals.npy"), N)
        res["ok"] = True
        if job.get("render") and out_dir:
            t1 = time.time()
            _render(job, res, out_dir, final, lab, part_names, pnames, center, extent)
            res["render_s"] = round(time.time() - t1, 3)
    except BaseException as e:
        res["ok"] = False
        res["error"] = res["error"] or f"HARNESS {type(e).__name__}: {e}"[:1500]
        res["traceback"] = traceback.format_exc()[-2500:]
    return _finish(res, out_dir)


def _render(job, res, out_dir, final, lab, part_names, pnames, center, extent):
    from PIL import Image
    views = job.get("views") or STD_VIEWS
    shading = job.get("shading", "grey")
    rpx, ss = int(job.get("res", 256)), int(job.get("ss", 2))
    mats = final.materials
    tri_color = np.array([mats[i]["color"] if i < len(mats) else (0.8, 0.8, 0.8) for i in final.mat], float)
    # nhãn bộ phận theo thứ tự part_names (geometry_stats sắp theo lần xuất hiện)
    remap = np.array([part_names.index(n) if n in part_names else 0 for n in pnames], np.int64)
    tri_part = remap[lab]
    used_mats = sorted(set(int(m) for m in final.mat))
    mat_remap = {m: i for i, m in enumerate(used_mats)}
    tri_mat = np.array([mat_remap[int(m)] for m in final.mat], np.int64)
    files = {"view": [], "color": [], "normal": [], "depth": [], "matid": [], "partid": []}
    bases = []
    for az, el in views:
        o = render_view(final.tri, final.normal, tri_color, tri_mat if job.get("mat_ids") else None,
                        tri_part if job.get("part_ids") else None, center, extent, az, el, rpx, ss)
        if shading in ("grey", "both"):
            files["view"].append(_save(o["view"], out_dir, view_name("view", az, el)))
        if shading in ("color", "both"):
            files["color"].append(_save(o["color"], out_dir, view_name("color", az, el)))
        if job.get("maps"):
            files["normal"].append(_save(o["normal"], out_dir, view_name("normal", az, el)))
            Image.fromarray(o["depth"]).save(os.path.join(out_dir, view_name("depth", az, el)))
            files["depth"].append(view_name("depth", az, el))
            bases.append([[round(float(x), 6) for x in v] for v in o["basis"]])
        if job.get("mat_ids"):
            files["matid"].append(_save(o["matid"], out_dir, view_name("matid", az, el)))
        if job.get("part_ids"):
            files["partid"].append(_save(o["partid"], out_dir, view_name("partid", az, el)))
    res["views"] = files["view"] + files["color"]
    if job.get("maps"):
        res["maps"] = {"normal": files["normal"], "depth": files["depth"], "views": [list(v) for v in views],
                       "basis": bases, "raw": True, "depth_d": 2.6 * extent, "extent": extent,
                       "encoding": "normal rgb=(n_cam+1)/2 (x right, y up, z toward camera); "
                                   "depth16 t=(zview-d)/(2*extent)+0.5"}
    if job.get("mat_ids"):
        from env.raster import id_color
        res["mat_ids"] = {"files": files["matid"], "palette": [list(id_color(i + 1)) for i in range(len(used_mats))],
                          "view_transform": "Raw", "names": [mats[m]["name"] for m in used_mats],
                          "colors": [_hex(mats[m]["color"]) for m in used_mats],
                          "emissive": [False] * len(used_mats)}
    if job.get("part_ids"):
        from env.raster import id_color
        res["part_ids"] = {"files": files["partid"], "palette": [list(id_color(i + 1)) for i in range(len(part_names))],
                           "view_transform": "Raw"}


def _save(arr, out_dir, name):
    from PIL import Image
    Image.fromarray(arr, "RGBA").save(os.path.join(out_dir, name))
    return name


def _finish(res, out_dir):
    if out_dir:
        with open(os.path.join(out_dir, "result.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False)
    return res


def main():
    argv = sys.argv[1:]
    if "--job" in argv:
        job = json.load(open(argv[argv.index("--job") + 1], encoding="utf-8"))
        print(json.dumps(run_job(job), ensure_ascii=False)[:3000])


if __name__ == "__main__":
    main()
