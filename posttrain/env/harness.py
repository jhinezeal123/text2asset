"""Harness chạy BÊN TRONG Blender: thực thi chương trình bpy trong sandbox nhẹ, đo hình học, render đa góc.

Hai chế độ:
  blender -b --factory-startup --python harness.py -- --job job.json        # một job (debug)
  blender -b --factory-startup --python harness.py -- --worker [--max-jobs N] # worker sống lâu cho pool.py

Job (JSON):
  key        : str
  kind       : "code" (chạy chương trình) | "mesh" (nạp .glb/.gltf/.obj/.stl/.ply làm mục tiêu)
  code_path / mesh_path, out_dir
  render     : bool             — render các góc
  shading    : "grey" | "color" | "both"   (grey → view_AAA_EEE.png, color → color_AAA_EEE.png)
  views      : [[az, el], ...]  — mặc định 4 góc chuẩn (45/135/225/315°, el 25°) như score.py cũ
  res, samples, threads, points (số điểm bề mặt), timeout (giây, chỉ POSIX), lib_dir, sandbox (bool)
  parts      : "auto" (mặc định) | true | false — chương trình chia khối bằng dòng "# @part <tên>": chạy lần lượt
               từng khối, object tạo trong khối được gắn nhãn t2a_block = tên khối (bộ phận), lỗi báo kèm error_part
  part_ids   : bool — render thêm partid_AAA.png (mỗi bộ phận một màu phát sáng phẳng, palette trong result.json)
  mat_ids    : bool — render thêm matid_AAA.png theo vật liệu + bảng vật liệu (tên, màu nền) cho bước khớp màu
  maps       : bool — render thêm normal_AAA.png (pháp tuyến theo camera, RGBA 8-bit) + depth_AAA.png (độ sâu,
               xám 16-bit) cho từng góc; cách mã hoá trong result.json['maps'] (xem render_maps, env/maps.py)

Kết quả: out_dir/result.json + points.npy ([-1,1]^3) + points_part.npy (chỉ số bộ phận) + normals.npy (pháp tuyến
mặt tại từng điểm, chưa định hướng) + ảnh RGBA.

Chuẩn hóa & camera do HARNESS kiểm soát (chương trình không được đặt camera/đèn/world — mọi camera/đèn
chương trình tạo ra bị xóa trước khi render) → chặn kiểu hack thu nhỏ khung hình (RLRF).
Sandbox chỉ là lớp chặn nhẹ (allowlist import, cấm open/eval/exec, cấm một số bpy.ops) + tiến trình riêng
+ timeout; khi chạy trên máy dùng chung vẫn nên bọc thêm container không mạng.
"""

import ast
import builtins
import contextlib
import io
import json
import math
import os
import re
import sys
import time
import traceback

import bpy
import numpy as np
from mathutils import Vector

STD_VIEWS = [[45, 25], [135, 25], [225, 25], [315, 25]]
GEOM_TYPES = {"MESH", "CURVE", "SURFACE", "META", "FONT", "CURVES", "POINTCLOUD"}

ALLOWED_IMPORTS = {
    "bpy", "bmesh", "mathutils", "math", "cmath", "random", "numpy", "itertools", "functools", "collections",
    "colorsys", "typing", "dataclasses", "enum", "copy", "string", "statistics", "operator", "heapq", "bisect",
    "fractions", "decimal", "creature_lib", "t2a_lib", "re", "time",
    # thư viện tính toán thuần mà dữ liệu 3DCodeData dùng (cần cài vào Python của Blender: xem setup_blender.sh)
    "types", "hashlib", "scipy", "trimesh", "shapely", "skimage", "unicodedata", "warnings",
}
BANNED_CALLS = {"open", "eval", "exec", "compile", "__import__", "input", "breakpoint", "exit", "quit",
                "globals", "vars", "memoryview"}
# bpy.ops.<nhóm>... bị cấm: ghi/đọc file, thoát, render (harness tự render), script, preferences
BANNED_OPS = re.compile(r"^bpy\.ops\.(wm|render|script|preferences|file|image\.save|export_|import_|"
                        r"sound|screen|ed\.undo|ed\.redo|outliner\.lib|text|console|info)|^bpy\.utils\.")
ALLOWED_OPS = {"bpy.ops.wm.read_factory_settings"}  # reset scene: vô hại, dữ liệu hay dùng
# thuộc tính đọc/ghi file hoặc chạy code (np.save/load, Image.save, Text.as_module, ...): cấm ở mọi đối tượng
BANNED_ATTRS = {"save", "save_render", "save_as", "load", "tofile", "fromfile", "memmap", "loadtxt", "savetxt",
                "genfromtxt", "savez", "savez_compressed", "as_module", "execfile", "ctypeslib", "f2py",
                "distutils", "DataSource", "reload", "pack", "unpack", "driver_namespace", "handlers", "export",
                # module nguy hiểm lộ ra như thuộc tính của module được phép (vd random._os, numpy.lib...os)
                "os", "_os", "sys", "_sys", "subprocess", "_subprocess", "shutil", "socket", "builtins", "_builtins",
                "importlib", "_imp", "_bootstrap", "posix", "nt", "_io", "io", "pathlib", "ctypes", "marshal",
                "pickle", "_pickle", "platform", "tempfile", "glob", "threading", "_thread", "multiprocessing",
                "signal", "system", "popen", "spawn", "execv", "execve", "fork", "open", "urllib", "http"}
ALLOWED_DUNDER = {"__init__", "__name__", "__class__", "__len__", "__iter__", "__getitem__", "__setitem__",
                  "__repr__", "__str__", "__eq__", "__hash__", "__add__", "__sub__", "__mul__", "__truediv__",
                  "__neg__", "__call__", "__enter__", "__exit__", "__post_init__", "__doc__"}
BANNED_DUNDER_ACCESS = {"__globals__", "__builtins__", "__subclasses__", "__bases__", "__mro__", "__code__",
                        "__closure__", "__dict__", "__getattribute__", "__reduce__", "__reduce_ex__", "__loader__",
                        "__spec__", "__import__"}


# ---------------------------------------------------------------------------------------------- sandbox
def _attr_chain(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def check_code(src: str, allowed=ALLOWED_IMPORTS) -> list:
    """Kiểm tra tĩnh. Trả về danh sách vi phạm (rỗng = qua)."""
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return [f"SyntaxError: {e.msg} (line {e.lineno})"]
    bad = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                if a.name.split(".")[0] not in allowed:
                    bad.append(f"import {a.name}")
        elif isinstance(n, ast.ImportFrom):
            if n.level or (n.module or "").split(".")[0] not in allowed:
                bad.append(f"from {n.module} import")
        elif isinstance(n, ast.Call):
            if isinstance(n.func, ast.Name) and n.func.id in BANNED_CALLS:
                bad.append(f"call {n.func.id}()")
            chain = _attr_chain(n.func)
            if chain and BANNED_OPS.match(chain) and chain not in ALLOWED_OPS:
                bad.append(f"call {chain}()")
        elif isinstance(n, ast.Attribute):
            if n.attr in BANNED_DUNDER_ACCESS or (n.attr.startswith("__") and n.attr.endswith("__")
                                                    and n.attr not in ALLOWED_DUNDER):
                bad.append(f"attr {n.attr}")
            if n.attr in BANNED_ATTRS:
                bad.append(f"attr .{n.attr}")
            chain = _attr_chain(n)
            if chain and (chain.startswith("bpy.data.libraries") or chain.startswith("bpy.app.handlers")):
                bad.append(f"attr {chain}")
    return bad[:20]


def _safe_builtins(allowed):
    real_import = builtins.__import__

    def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level or name.split(".")[0] not in allowed:
            raise ImportError(f"sandbox: import '{name}' không được phép")
        return real_import(name, globals, locals, fromlist, level)

    def _check_name(name):
        if isinstance(name, str) and ((name.startswith("__") and name not in ALLOWED_DUNDER)
                                      or name in BANNED_ATTRS):
            raise AttributeError(f"sandbox: thuộc tính '{name}' không được phép")

    def safe_getattr(obj, name, *default):
        _check_name(name)
        return getattr(obj, name, *default)

    def safe_setattr(obj, name, value):
        _check_name(name)
        return setattr(obj, name, value)

    def safe_delattr(obj, name):
        _check_name(name)
        return delattr(obj, name)

    def safe_hasattr(obj, name):
        _check_name(name)
        return hasattr(obj, name)

    b = {k: getattr(builtins, k) for k in dir(builtins) if k not in BANNED_CALLS and not k.startswith("__")}
    b.update(getattr=safe_getattr, setattr=safe_setattr, delattr=safe_delattr, hasattr=safe_hasattr,
             __import__=safe_import, __build_class__=builtins.__build_class__, __name__="builtins")
    return b


# ---------------------------------------------------------------------------------------------- hình học
def _part_name(ob) -> str:
    """Bộ phận của object: khối '# @part' > nhãn thư viện (t2a_part) > tên object."""
    return str(ob.get("t2a_block") or ob.get("t2a_part") or ob.name)


def _collect_triangles():
    """Tam giác world-space theo từng object đã evaluate (gồm modifier/geometry nodes/instance)."""
    dg = bpy.context.evaluated_depsgraph_get()
    out = []  # (part_name, tri[N,3,3], vert_ids[N,3] (đã weld), nverts)
    for inst in dg.object_instances:
        ob = inst.object
        if ob.type not in GEOM_TYPES:
            continue
        try:
            me = ob.to_mesh()
        except Exception:
            continue
        if me is None:
            continue
        me.calc_loop_triangles()
        nt = len(me.loop_triangles)
        if nt and len(me.vertices):
            co = np.empty(len(me.vertices) * 3, dtype=np.float64)
            me.vertices.foreach_get("co", co)
            tri = np.empty(nt * 3, dtype=np.int64)
            me.loop_triangles.foreach_get("vertices", tri)
            M = np.array(inst.matrix_world, dtype=np.float64)
            wco = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
            src = inst.instance_object if inst.is_instance and inst.instance_object else ob
            src = getattr(src, "original", src)
            part = _part_name(src)
            out.append((part, wco[tri.reshape(-1, 3)], tri.reshape(-1, 3)))
        ob.to_mesh_clear()
    return out


def _components(tri_ids: np.ndarray, verts: np.ndarray) -> np.ndarray:
    """Nhãn thành phần liên thông cho từng tam giác (weld đỉnh trùng vị trí)."""
    q = np.round(verts / max(np.abs(verts).max(), 1e-9) * 1e5).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True)
    vid = inv.reshape(-1)[tri_ids]  # tri_ids trỏ vào verts của object → id sau khi weld
    lab = np.arange(inv.max() + 1)
    e = np.concatenate([vid[:, [0, 1]], vid[:, [1, 2]], vid[:, [0, 2]]])
    for _ in range(10000):
        a, b = lab[e[:, 0]], lab[e[:, 1]]
        m = np.minimum(a, b)
        prev = lab.copy()
        np.minimum.at(lab, e[:, 0], m)
        np.minimum.at(lab, e[:, 1], m)
        lab = lab[lab]
        if np.array_equal(lab, prev):
            break
    return lab[vid[:, 0]]


def geometry_stats(parts, npts: int):
    res = {}
    if not parts:
        return res, None, None, [], None
    T = np.concatenate([p[1] for p in parts])
    if not np.isfinite(T).all():
        res["nonfinite"] = True
        T = np.nan_to_num(T, nan=0.0, posinf=0.0, neginf=0.0)
    flat = T.reshape(-1, 3)
    mn, mx = flat.min(0), flat.max(0)
    center, extent = (mn + mx) / 2, float((mx - mn).max())
    res["bbox_size"] = [round(float(x), 6) for x in (mx - mn)]
    res["extent"] = extent
    scale = 2.0 / max(extent, 1e-9)
    Tn = (T - center) * scale
    a, b = Tn[:, 1] - Tn[:, 0], Tn[:, 2] - Tn[:, 0]
    area = np.linalg.norm(np.cross(a, b), axis=1) / 2

    # nhãn bộ phận & thành phần liên thông theo tam giác
    part_names, part_idx, comp_lab, off = [], [], [], 0
    for name, tri, tid in parts:
        if name not in part_names:
            part_names.append(name)
        pi = part_names.index(name)
        part_idx.append(np.full(len(tri), pi, dtype=np.int32))
        if len(tri) <= 400000:
            local = _components(tid, _verts_from(tri, tid))
        else:
            local = np.zeros(len(tri), dtype=np.int64)
        comp_lab.append(local + off)
        off += int(local.max()) + 1
    part_idx = np.concatenate(part_idx)
    comp = np.concatenate(comp_lab)
    _, comp = np.unique(comp, return_inverse=True)
    res["n_components"] = int(comp.max() + 1)

    # điểm bề mặt theo diện tích (+ pháp tuyến mặt tại điểm, cho normal consistency)
    P, Ppart, N = None, None, None
    if area.sum() > 0:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(Tn), size=npts, p=area / area.sum())
        u, v = rng.random((npts, 1)), rng.random((npts, 1))
        flip = (u + v) > 1
        u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
        P = (Tn[idx, 0] + u * a[idx] + v * b[idx]).astype(np.float32)
        Ppart = part_idx[idx].astype(np.int16)
        cr = np.cross(a[idx], b[idx])
        N = (cr / (np.linalg.norm(cr, axis=1, keepdims=True) + 1e-12)).astype(np.float32)
        res.update(_islands(P, comp[idx], area, comp))

    # thống kê bộ phận (bbox theo đơn vị của chương trình, chưa chuẩn hoá)
    tot = max(float(area.sum()), 1e-12)
    res["parts"] = {}
    for i, n in enumerate(part_names):
        Ti = T[part_idx == i].reshape(-1, 3)
        res["parts"][n] = {"tris": int((part_idx == i).sum()), "area_frac": round(float(area[part_idx == i].sum() / tot), 4),
                           "bbox": [[round(float(x), 3) for x in Ti.min(0)], [round(float(x), 3) for x in Ti.max(0)]]}
    return res, P, Ppart, part_names, N


def _verts_from(tri, tid):
    """Dựng mảng đỉnh theo chỉ số tid từ toạ độ tam giác (để weld)."""
    n = int(tid.max()) + 1
    V = np.zeros((n, 3))
    V[tid.reshape(-1)] = tri.reshape(-1, 3)
    return V


def _islands(P, pcomp, area, comp, grid=48):
    """Gộp các thành phần chạm nhau (voxel kề 26 hướng, ô ≈ 1/48 kích thước) thành 'đảo'.
    Trả về số đảo và tỉ lệ diện tích của đảo lớn nhất (1.0 = một khối liền)."""
    ncomp = int(comp.max() + 1)
    parent = list(range(ncomp))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    vox = np.floor((P + 1.0) / 2.0 * grid).astype(np.int64).clip(0, grid - 1)
    key = (vox[:, 0] * (grid + 2) + vox[:, 1]) * (grid + 2) + vox[:, 2]
    order = np.argsort(key)
    k_s, c_s = key[order], pcomp[order]
    same = np.nonzero((k_s[1:] == k_s[:-1]) & (c_s[1:] != c_s[:-1]))[0]
    for i in same:
        union(int(c_s[i]), int(c_s[i + 1]))
    uniq_k, first = np.unique(k_s, return_index=True)
    uniq_c = c_s[first]
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if (dx, dy, dz) <= (0, 0, 0):
                    continue
                nk = uniq_k + (dx * (grid + 2) + dy) * (grid + 2) + dz
                pos = np.searchsorted(uniq_k, nk)
                pos = pos.clip(0, len(uniq_k) - 1)
                hit = np.nonzero(uniq_k[pos] == nk)[0]
                for i in hit:
                    ca, cb = int(uniq_c[i]), int(uniq_c[pos[i]])
                    if ca != cb:
                        union(ca, cb)
    roots = np.array([find(c) for c in range(ncomp)])
    isl_area = np.bincount(roots[comp], weights=area, minlength=ncomp)
    # thành phần quá nhỏ không có điểm mẫu nào vẫn được tính theo diện tích của nó
    return {"n_islands": int(len(np.unique(roots[comp]))),
            "main_island_frac": round(float(isl_area.max() / max(area.sum(), 1e-12)), 4)}


# ---------------------------------------------------------------------------------------------- render
def _setup_scene(res_px, samples, threads):
    sc = bpy.context.scene
    for o in list(sc.objects):
        if o.type in {"LIGHT", "CAMERA", "LIGHT_PROBE", "SPEAKER"}:
            bpy.data.objects.remove(o, do_unlink=True)
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.use_denoising = False
    sc.cycles.max_bounces = 2
    sc.cycles.diffuse_bounces = 1
    sc.cycles.glossy_bounces = 1
    sc.cycles.transmission_bounces = 2
    sc.render.threads_mode = "FIXED"
    sc.render.threads = threads
    sc.render.resolution_x = sc.render.resolution_y = res_px
    sc.render.resolution_percentage = 100
    sc.render.film_transparent = True
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    sc.view_settings.view_transform = "Standard"
    world = bpy.data.worlds.new("t2a_world")
    sc.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs[0].default_value = (1, 1, 1, 1)
        bg.inputs[1].default_value = 0.6
    sun = bpy.data.objects.new("t2a_sun", bpy.data.lights.new("t2a_sun", "SUN"))
    sun.data.energy = 3.0
    sun.rotation_euler = (math.radians(50), 0, math.radians(30))
    sc.collection.objects.link(sun)
    cam_data = bpy.data.cameras.new("t2a_cam")
    cam_data.lens_unit = "FOV"
    cam_data.angle = math.radians(40)
    cam = bpy.data.objects.new("t2a_cam", cam_data)
    sc.collection.objects.link(cam)
    sc.camera = cam
    return sc, cam, cam_data


def render_views(out_dir, center, extent, views, shading, res_px, samples, threads):
    sc, cam, cam_data = _setup_scene(res_px, samples, threads)
    c = Vector([float(x) for x in center])
    d = 5.2 * (extent / 2.0)  # như blender_exec.py: bán kính cầu bao / sin(20°)
    cam_data.clip_start, cam_data.clip_end = max(d * 0.01, 1e-4), d * 10.0
    grey = bpy.data.materials.new("t2a_grey")
    grey.use_nodes = True
    bsdf = grey.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (0.7, 0.7, 0.7, 1)
    passes = {"grey": ("view", grey), "color": ("color", None)}
    files = []
    for mode in (["grey", "color"] if shading == "both" else [shading]):
        prefix, override = passes[mode]
        sc.view_layers[0].material_override = override
        for az, el in views:
            a_, e_ = math.radians(az), math.radians(el)
            pos = c + Vector((d * math.cos(e_) * math.cos(a_), d * math.cos(e_) * math.sin(a_), d * math.sin(e_)))
            cam.location = pos
            cam.rotation_euler = (c - pos).to_track_quat("-Z", "Y").to_euler()
            name = f"{prefix}_{int(az):03d}.png" if el == 25 else f"{prefix}_{int(az):03d}_{int(el):+03d}.png"
            sc.render.filepath = os.path.join(out_dir, name)
            bpy.ops.render.render(write_still=True)
            files.append(name)
    sc.view_layers[0].material_override = None
    return files


ID_LEVELS = (0.0, 1 / 3, 2 / 3, 1.0)


def _id_color(i: int):
    """Màu (tuyến tính) của bộ phận thứ i (1-based): 63 màu cách xa nhau trên lưới 4×4×4, bỏ đen."""
    k = (i - 1) % 63 + 1
    return (ID_LEVELS[k % 4], ID_LEVELS[(k // 4) % 4], ID_LEVELS[(k // 16) % 4])


def _to_8bit(v: float, raw: bool) -> int:
    if not raw:  # OETF sRGB của view transform Standard
        v = v * 12.92 if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055
    return int(round(max(0.0, min(1.0, v)) * 255))


def _id_material(i):
    m = bpy.data.materials.new(f"t2a_id_{i}")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*_id_color(i), 1.0)
    em.inputs["Strength"].default_value = 1.0
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return m


def _flat_scene(res_px, threads):
    """Scene cho ảnh dữ liệu (ID, pháp tuyến, độ sâu): emission phẳng, 1 sample, lọc điểm, view transform Raw.
    Trả về (scene, camera, camera data, raw)."""
    sc, cam, cam_data = _setup_scene(res_px, 1, threads)
    sc.view_layers[0].material_override = None
    sc.cycles.use_adaptive_sampling = False
    sc.cycles.max_bounces = 0
    for attr, val in (("filter_width", 0.01), ("pixel_filter_type", "BOX")):
        try:
            setattr(sc.cycles, attr, val)
        except (AttributeError, TypeError):
            pass
    sc.render.dither_intensity = 0.0
    try:
        sc.view_settings.view_transform = "Raw"
    except TypeError:
        pass
    sc.view_settings.look = "None"
    sc.view_settings.exposure, sc.view_settings.gamma = 0.0, 1.0
    return sc, cam, cam_data, sc.view_settings.view_transform == "Raw"


def _view_name(prefix, az, el):
    return f"{prefix}_{int(az):03d}.png" if el == 25 else f"{prefix}_{int(az):03d}_{int(el):+03d}.png"


def cam_basis(az, el):
    """(right, up, back) của camera nhìn vào tâm từ góc (az, el), Z lên — khớp to_track_quat('-Z', 'Y').
    Toạ độ camera của pháp tuyến n: (n·right, n·up, n·back), back = hướng từ vật về camera."""
    a, e = math.radians(az), math.radians(el)
    back = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    f = -back
    r = np.cross(f, [0.0, 0.0, 1.0])
    r = r / np.linalg.norm(r) if np.linalg.norm(r) > 1e-6 else np.array([-math.sin(a), math.cos(a), 0.0])
    return r, np.cross(r, f), back


def render_maps(out_dir, center, extent, views, res_px, threads):
    """Bản đồ hình học theo từng góc (ý tưởng image-to-sculpt: chấm bằng pháp tuyến + độ sâu, không chỉ bóng đổ):
      normal_AAA.png : RGBA 8-bit, rgb = (n_cam + 1) / 2, n_cam = (phải, lên, về phía camera); alpha = mask
      depth_AAA.png  : xám 16-bit, t = (z_view − d) / (2·extent) + 0.5 (d = khoảng cách camera→tâm hộp bao), nền 0
    Pháp tuyến là pháp tuyến shading của Cycles (đã quay về phía tia nhìn ở mặt sau). Dùng material_override nên
    không đụng vật liệu của scene. Trả về dict mô tả (đặt vào result.json['maps'])."""
    sc, cam, cam_data, raw = _flat_scene(res_px, threads)
    bg = sc.world.node_tree.nodes.get("Background") if sc.world and sc.world.node_tree else None
    if bg is not None:
        bg.inputs[1].default_value = 0.0
    c = Vector([float(x) for x in center])
    d = 5.2 * (extent / 2.0)
    cam_data.clip_start, cam_data.clip_end = max(d * 0.01, 1e-4), d * 10.0

    def emission_mat(name):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Strength"].default_value = 1.0
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        return m, nt, em

    # pháp tuyến: tích vô hướng với 3 trục camera (cập nhật mỗi góc) → (n+1)/2
    nm, nt, em = emission_mat("t2a_normal")
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    dots = []
    for k in range(3):
        dn = nt.nodes.new("ShaderNodeVectorMath")
        dn.operation = "DOT_PRODUCT"
        nt.links.new(geo.outputs["Normal"], dn.inputs[0])
        nt.links.new(dn.outputs["Value"], comb.inputs[k])
        dots.append(dn)
    ma = nt.nodes.new("ShaderNodeVectorMath")
    ma.operation = "MULTIPLY_ADD"
    nt.links.new(comb.outputs["Vector"], ma.inputs[0])
    ma.inputs[1].default_value = (0.5, 0.5, 0.5)
    ma.inputs[2].default_value = (0.5, 0.5, 0.5)
    nt.links.new(ma.outputs["Vector"], em.inputs["Color"])

    # độ sâu: View Z Depth → t (kẹp [0, 1])
    dm, dt, dem = emission_mat("t2a_depth")
    camd = dt.nodes.new("ShaderNodeCameraData")
    mad = dt.nodes.new("ShaderNodeMath")
    mad.operation = "MULTIPLY_ADD"
    mad.use_clamp = True
    dt.links.new(camd.outputs["View Z Depth"], mad.inputs[0])
    mad.inputs[1].default_value = 1.0 / (2.0 * extent)
    mad.inputs[2].default_value = 0.5 - d / (2.0 * extent)
    dt.links.new(mad.outputs["Value"], dem.inputs["Color"])

    nfiles, dfiles, bases = [], [], []
    for kind in ("normal", "depth"):
        sc.view_layers[0].material_override = nm if kind == "normal" else dm
        st = sc.render.image_settings
        if kind == "normal":
            st.file_format, st.color_mode, st.color_depth = "PNG", "RGBA", "8"
        else:
            st.file_format, st.color_mode, st.color_depth = "PNG", "BW", "16"
        for az, el in views:
            a_, e_ = math.radians(az), math.radians(el)
            pos = c + Vector((d * math.cos(e_) * math.cos(a_), d * math.cos(e_) * math.sin(a_), d * math.sin(e_)))
            cam.location = pos
            cam.rotation_euler = (c - pos).to_track_quat("-Z", "Y").to_euler()
            if kind == "normal":
                basis = cam_basis(az, el)
                for k in range(3):
                    dots[k].inputs[1].default_value = tuple(float(x) for x in basis[k])
                bases.append([[round(float(x), 6) for x in v] for v in basis])
            name = _view_name(kind, az, el)
            sc.render.filepath = os.path.join(out_dir, name)
            bpy.ops.render.render(write_still=True)
            (nfiles if kind == "normal" else dfiles).append(name)
    sc.view_layers[0].material_override = None
    st = sc.render.image_settings
    st.color_mode, st.color_depth = "RGBA", "8"
    return {"normal": nfiles, "depth": dfiles, "views": [list(v) for v in views], "basis": bases, "raw": raw,
            "depth_d": d, "extent": extent,
            "encoding": "normal rgb=(n_cam+1)/2 (x right, y up, z toward camera); depth16 t=(zview-d)/(2*extent)+0.5"}


def render_ids(out_dir, center, extent, views, keys, key_of, prefix, res_px, threads):
    """Ảnh ID: mỗi khoá (bộ phận hoặc vật liệu) một màu emission phẳng, 1 sample, lọc điểm (không trộn màu ở mép).
    key_of(object, vật liệu của slot | None) → khoá. Thay vật liệu của scene (gọi sau các lượt render thường).
    Trả về (files, palette 8-bit theo thứ tự keys, view_transform)."""
    sc, cam, cam_data, raw = _flat_scene(res_px, threads)
    idx = {k: i + 1 for i, k in enumerate(keys)}
    mats = {}

    def idm(i):
        if i not in mats:
            mats[i] = _id_material(i)
        return mats[i]
    for ob in sc.objects:
        if ob.type not in GEOM_TYPES:
            continue
        try:
            if ob.material_slots:
                for slot in ob.material_slots:
                    i = idx.get(key_of(ob, slot.material))
                    if i is not None:
                        slot.material = idm(i)
            elif hasattr(ob.data, "materials"):
                i = idx.get(key_of(ob, None))
                if i is not None:
                    ob.data.materials.append(idm(i))
        except Exception:
            pass
    c = Vector([float(x) for x in center])
    d = 5.2 * (extent / 2.0)
    cam_data.clip_start, cam_data.clip_end = max(d * 0.01, 1e-4), d * 10.0
    files = []
    for az, el in views:
        a_, e_ = math.radians(az), math.radians(el)
        pos = c + Vector((d * math.cos(e_) * math.cos(a_), d * math.cos(e_) * math.sin(a_), d * math.sin(e_)))
        cam.location = pos
        cam.rotation_euler = (c - pos).to_track_quat("-Z", "Y").to_euler()
        name = f"{prefix}_{int(az):03d}.png" if el == 25 else f"{prefix}_{int(az):03d}_{int(el):+03d}.png"
        sc.render.filepath = os.path.join(out_dir, name)
        bpy.ops.render.render(write_still=True)
        files.append(name)
    palette = [[_to_8bit(v, raw) for v in _id_color(i + 1)] for i in range(len(keys))]
    return files, palette, sc.view_settings.view_transform


def _lin_to_hex(c):
    return "#" + "".join(f"{_to_8bit(float(x), False):02x}" for x in c[:3])


def material_table():
    """Vật liệu đang dùng trên hình: [(tên, màu nền sRGB hex | None, phát sáng)] — đọc TRƯỚC khi render ID.
    Màu nền = Base Color của Principled BSDF (hoặc diffuse_color): dùng chung cho t2a_lib và bpy thuần."""
    names = {}
    for ob in bpy.context.scene.objects:
        if ob.type not in GEOM_TYPES:
            continue
        slots = [s.material for s in ob.material_slots] or [None]
        for m in slots:
            key = m.name if m is not None else "_none"
            if key in names:
                continue
            col, emis = None, False
            if m is not None:
                try:
                    nt = m.node_tree if m.use_nodes else None
                    b = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None) if nt else None
                    if b is not None and not b.inputs["Base Color"].is_linked:
                        col = _lin_to_hex(b.inputs["Base Color"].default_value)
                    elif b is None:
                        col = _lin_to_hex(m.diffuse_color)
                    if b is not None:
                        es = b.inputs.get("Emission Strength")
                        ec = b.inputs.get("Emission Color") or b.inputs.get("Emission")
                        emis = bool(es is not None and es.default_value > 0 and ec is not None
                                    and max(ec.default_value[:3]) > 0)
                    if nt and any(n.type == "EMISSION" for n in nt.nodes):
                        emis = True
                except Exception:
                    col = None
            names[key] = (col, emis)
    return [(k, c, e) for k, (c, e) in names.items()]


# ---------------------------------------------------------------------------------------------- khối bộ phận
PART_MARK = re.compile(r"^#\s*@part\s+([A-Za-z0-9_.\-]+)\s*$")


def split_blocks(src: str):
    """[(tên khối | None cho phần mở đầu, dòng bắt đầu (0-based), mã)] hoặc None nếu không có dòng '# @part'."""
    lines = src.splitlines(keepends=True)
    blocks, name, start, buf = [], None, 0, []
    for i, ln in enumerate(lines):
        m = PART_MARK.match(ln.rstrip("\r\n"))
        if m:
            blocks.append((name, start, "".join(buf)))
            name, start, buf = m.group(1), i + 1, []
        else:
            buf.append(ln)
    blocks.append((name, start, "".join(buf)))
    if not any(b[0] for b in blocks):
        return None
    return [b for b in blocks if b[0] is not None or b[2].strip()]


def _tag_new(name: str):
    for o in bpy.data.objects:
        try:
            if "t2a_block" not in o:
                o["t2a_block"] = name
        except Exception:
            pass


def exec_program(src: str, g: dict, res: dict, mode="auto"):
    """Chạy cả chương trình, hoặc từng khối '# @part' (gắn nhãn object theo khối). Lỗi → res['error_part']."""
    blocks = split_blocks(src) if mode not in (False, "false", "off") else None
    codes = None
    if blocks:
        try:  # mỗi khối phải tự biên dịch được; đệm dòng trống để số dòng trong traceback khớp cả chương trình
            codes = [(n, compile("\n" * start + text, "program.py", "exec")) for n, start, text in blocks]
        except SyntaxError:
            codes = None  # dấu khối nằm trong một khối lệnh thụt lề → chạy cả chương trình, không gắn nhãn
    if not codes:
        exec(compile(src, "program.py", "exec"), g)
        return
    res["blocks"] = [n or "setup" for n, _ in codes]
    for n, code in codes:
        res["error_part"] = n or "setup"
        exec(code, g)
        _tag_new(n or "setup")
    res.pop("error_part", None)


# ---------------------------------------------------------------------------------------------- job
class _Timeout(BaseException):
    pass


def _import_mesh(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=path)
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=path)
    elif ext == ".stl":
        bpy.ops.wm.stl_import(filepath=path)
    elif ext == ".ply":
        bpy.ops.wm.ply_import(filepath=path)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=path)
    elif ext == ".blend":
        with bpy.data.libraries.load(path) as (src, dst):
            dst.objects = src.objects
        for ob in dst.objects:
            if ob is not None:
                bpy.context.scene.collection.objects.link(ob)
    else:
        raise ValueError(f"định dạng mesh không hỗ trợ: {ext}")


def run_job(job: dict) -> dict:
    out_dir = job.get("out_dir") or ""
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    res = {"key": job.get("key"), "ok": False, "error": None, "exec_s": None, "render_s": None,
           "tris": 0, "n_objects": 0, "blender": bpy.app.version_string}
    bpy.ops.wm.read_factory_settings(use_empty=True)
    lib_dir = job.get("lib_dir")
    if lib_dir and lib_dir not in sys.path:
        sys.path.insert(0, lib_dir)
    for mod in [m for m in list(sys.modules) if m.split(".")[0] in ("creature_lib", "t2a_lib")]:
        del sys.modules[mod]  # nạp lại thư viện sạch cho mỗi job (thư viện có thể giữ trạng thái)

    t0 = time.time()
    buf = io.StringIO()
    try:
        if job.get("timeout") and hasattr(signal_mod, "SIGALRM"):
            signal_mod.alarm(int(job["timeout"]))
        if job.get("kind", "code") == "mesh":
            _import_mesh(job["mesh_path"])
        else:
            src = open(job["code_path"], encoding="utf-8", errors="replace").read()
            res["code_chars"] = len(src)
            if job.get("sandbox", True):
                bad = check_code(src)
                if bad:
                    res["error"] = "SANDBOX: " + "; ".join(bad)
                    return _finish(res, out_dir)
            g = {"__name__": "__main__", "__file__": "program.py"}
            if job.get("sandbox", True):
                g["__builtins__"] = _safe_builtins(ALLOWED_IMPORTS)
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                try:
                    exec_program(src, g, res, job.get("parts", "auto"))
                except SystemExit as e:
                    if e.code not in (None, 0):
                        raise RuntimeError(f"SystemExit({e.code})")
    except _Timeout:
        res["error"] = "TIMEOUT"
        return _finish(res, out_dir)
    except BaseException as e:
        res["error"] = f"{type(e).__name__}: {e}"[:1500]
        tb = traceback.format_exc()
        # chỉ giữ phần traceback trong chương trình (hữu ích làm phản hồi cho model sửa lỗi)
        res["traceback"] = "\n".join(l for l in tb.splitlines() if "program.py" in l or not l.startswith("  File"))[-2500:]
        return _finish(res, out_dir)
    finally:
        if hasattr(signal_mod, "SIGALRM"):
            signal_mod.alarm(0)
    res["exec_s"] = round(time.time() - t0, 3)
    res["stdout_tail"] = buf.getvalue()[-500:]

    try:
        parts = _collect_triangles()
        res["n_objects"] = len(parts)
        res["tris"] = int(sum(len(p[1]) for p in parts))
        stats, P, Ppart, part_names, N = geometry_stats(parts, int(job.get("points", 4096)))
        res.update(stats)
        res["part_names"] = part_names
        if P is not None and out_dir:
            np.save(os.path.join(out_dir, "points.npy"), P)
            np.save(os.path.join(out_dir, "points_part.npy"), Ppart)
            np.save(os.path.join(out_dir, "normals.npy"), N)
        res["ok"] = res["tris"] > 0 and res.get("extent", 0) > 1e-6 and not res.get("nonfinite")
        if not res["ok"] and res["error"] is None:
            res["error"] = "EMPTY_OR_DEGENERATE"
        if res["ok"] and job.get("render") and out_dir:
            t1 = time.time()
            T = np.concatenate([p[1] for p in parts]).reshape(-1, 3)
            mn, mx = T.min(0), T.max(0)
            res["views"] = render_views(out_dir, (mn + mx) / 2, float((mx - mn).max()),
                                        job.get("views") or STD_VIEWS, job.get("shading", "grey"),
                                        int(job.get("res", 256)), int(job.get("samples", 8)),
                                        int(job.get("threads", 1)))
            ctr, ext = (mn + mx) / 2, float((mx - mn).max())
            vws, rpx, thr = job.get("views") or STD_VIEWS, int(job.get("res", 256)), int(job.get("threads", 1))
            if job.get("maps"):  # pháp tuyến + độ sâu (material_override, không đổi vật liệu của scene)
                res["maps"] = render_maps(out_dir, ctr, ext, vws, rpx, thr)
            if job.get("mat_ids"):  # đặt sau render thường: thay vật liệu của scene
                table = material_table()
                keys = [k for k, _, _ in table]
                files, palette, vt = render_ids(out_dir, ctr, ext, vws, keys,
                                                lambda ob, m: m.name if m is not None else "_none", "matid", rpx, thr)
                res["mat_ids"] = {"files": files, "palette": palette, "view_transform": vt, "names": keys,
                                  "colors": [c for _, c, _ in table], "emissive": [e for _, _, e in table]}
            if job.get("part_ids"):
                files, palette, vt = render_ids(out_dir, ctr, ext, vws, part_names,
                                                lambda ob, m: _part_name(ob), "partid", rpx, thr)
                res["part_ids"] = {"files": files, "palette": palette, "view_transform": vt}
            res["render_s"] = round(time.time() - t1, 3)
    except _Timeout:
        res["ok"], res["error"] = False, "TIMEOUT"
    except BaseException as e:
        res["ok"] = False
        res["error"] = res["error"] or f"HARNESS {type(e).__name__}: {e}"[:1500]
        res["traceback"] = traceback.format_exc()[-2500:]
    return _finish(res, out_dir)


def _finish(res, out_dir):
    if out_dir:
        with open(os.path.join(out_dir, "result.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False)
    return res


# ---------------------------------------------------------------------------------------------- main
import signal as signal_mod  # noqa: E402


def _on_alarm(signum, frame):
    raise _Timeout()


def _worker(max_jobs: int, max_rss_mb: int):
    if hasattr(signal_mod, "SIGALRM"):
        signal_mod.signal(signal_mod.SIGALRM, _on_alarm)
    real_out = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)
    os.dup2(devnull, 2)
    real_out.write("@@READY@@\n")
    real_out.flush()
    for i in range(max_jobs):
        line = sys.stdin.readline()
        if not line or line.strip() == "__QUIT__":
            break
        if not line.strip():
            continue
        job = json.loads(line)
        try:
            res = run_job(job)
        except BaseException as e:  # lỗi của chính harness
            res = {"key": job.get("key"), "ok": False, "error": f"HARNESS_FATAL {type(e).__name__}: {e}"[:800]}
        rss = _rss_mb()
        res["worker_exit"] = (i + 1 >= max_jobs) or (rss > max_rss_mb) or res.get("error") == "TIMEOUT"
        real_out.write("@@RESULT@@" + json.dumps(res, ensure_ascii=False) + "\n")
        real_out.flush()
        if res["worker_exit"]:
            break
    real_out.flush()
    os._exit(0)


def _rss_mb():
    try:
        with open("/proc/self/status") as f:
            for l in f:
                if l.startswith("VmRSS:"):
                    return int(l.split()[1]) // 1024
    except Exception:
        pass
    return 0


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if "--worker" in argv:
        mj = int(argv[argv.index("--max-jobs") + 1]) if "--max-jobs" in argv else 50
        mr = int(argv[argv.index("--max-rss-mb") + 1]) if "--max-rss-mb" in argv else 3500
        _worker(mj, mr)
    elif "--job" in argv:
        if hasattr(signal_mod, "SIGALRM"):
            signal_mod.signal(signal_mod.SIGALRM, _on_alarm)
        job = json.load(open(argv[argv.index("--job") + 1], encoding="utf-8"))
        res = run_job(job)
        print("@@RESULT@@" + json.dumps(res, ensure_ascii=False), flush=True)
        os._exit(0)


main()
