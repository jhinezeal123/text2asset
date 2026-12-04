"""Multi-source external & open Blender 5.0 Python (`bpy` / `bmesh` / `creature_lib`) SFT corpus builder.

Collects, sanitizes, AST-filters (R-05), executes in Blender 5.0 (R-04), render-checks (RGBA alpha, R-03),
deduplicates globally (pre-seeded with R-02 held-out & seed-0 hashes), and exports both `.jsonl`+`.webp`
previews and Zstd-compressed Packed RGBA Parquet shards ready for `posttrain/sft/sft_replay.py`.

Sources (v2 expanded):
  1. creatures     Procedural creature_lib programs (`data/random_creatures.py`, CC0-1.0)
  2. github        Official Blender 5 templates + BlenderAlchemy + BlenderFORGE + building_tools
  3. 3dcode_clean  3DCodeData `_geo` scripts excluding 29 heldout categories + seed 0, re-rendered RGBA (MIT)
  4. blendnet      FreedomIntelligence/BlendNet pure-bpy scripts, category-balanced (Apache-2.0)
  5. blendercad    ThomasTheMaker/BlenderCAD-Filtered verified CAD-to-bpy scripts (CC-BY-4.0)
  6. regezen       gunduzcagri/ReGeZen-dLLM-Code-Blender-TR (`lang=en`, `blender_exec=True`, Apache-2.0)
  7. bse           Blender StackExchange XML dump (`archive.org`, CC-BY-SA-4.0)
"""

from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import html
import importlib.util
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import types
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
PT = os.path.dirname(HERE)
if PT not in sys.path:
    sys.path.insert(0, PT)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from algo.prompting import build_user_prompt, system_prompt  # noqa: E402
from env.pool import BlenderPool  # noqa: E402
from env.reward import STD_AZ  # noqa: E402
from pack_parquet import write_parquet_shards  # noqa: E402
from sft import bg_aug  # noqa: E402

_HARNESS_AST = None

_ALLOWED_IMPORTS = {
    "bpy", "bmesh", "mathutils", "math", "cmath", "random", "numpy", "itertools", "functools", "collections",
    "colorsys", "typing", "dataclasses", "enum", "copy", "string", "statistics", "operator", "heapq", "bisect",
    "fractions", "decimal", "creature_lib", "t2a_lib", "re", "time", "types", "hashlib", "scipy", "trimesh",
    "shapely", "skimage", "unicodedata", "warnings",
}
_BANNED_CALLS = {"open", "eval", "exec", "compile", "__import__", "input", "breakpoint", "exit", "quit", "globals", "vars", "memoryview"}
_BANNED_OPS = re.compile(
    r"^bpy\.ops\.(wm|render|script|preferences|file|image\.save|export_|import_|"
    r"sound|screen|ed\.undo|ed\.redo|outliner\.lib|text|console|info)|^bpy\.utils\."
)
_ALLOWED_OPS = {"bpy.ops.wm.read_factory_settings"}
_BANNED_ATTRS = {
    "save", "save_render", "save_as", "load", "tofile", "fromfile", "memmap", "loadtxt", "savetxt", "genfromtxt",
    "savez", "savez_compressed", "as_module", "execfile", "ctypeslib", "f2py", "distutils", "DataSource", "reload",
    "pack", "unpack", "driver_namespace", "handlers", "export", "os", "_os", "sys", "_sys", "subprocess",
    "_subprocess", "shutil", "socket", "builtins", "_builtins", "importlib", "_imp", "_bootstrap", "posix", "nt",
    "_io", "io", "pathlib", "ctypes", "marshal", "pickle", "_pickle", "platform", "tempfile", "glob", "threading",
    "_thread", "multiprocessing", "signal", "system", "popen", "spawn", "execv", "execve", "fork", "open",
    "urllib", "http",
}
_ALLOWED_DUNDER = {
    "__init__", "__name__", "__class__", "__len__", "__iter__", "__getitem__", "__setitem__", "__repr__",
    "__str__", "__eq__", "__hash__", "__add__", "__sub__", "__mul__", "__truediv__", "__neg__", "__call__",
    "__enter__", "__exit__", "__post_init__", "__doc__",
}


def _ast_check_fallback(src: str) -> list:
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return [f"SyntaxError: {e.msg} (line {e.lineno})"]
    bad = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                if a.name.split(".")[0] not in _ALLOWED_IMPORTS:
                    bad.append(f"import {a.name}")
        elif isinstance(n, ast.ImportFrom):
            if n.level or (n.module or "").split(".")[0] not in _ALLOWED_IMPORTS:
                bad.append(f"from {n.module} import")
        elif isinstance(n, ast.Call):
            if isinstance(n.func, ast.Name) and n.func.id in _BANNED_CALLS:
                bad.append(f"call {n.func.id}()")
            ch = _dotted_name(n.func)
            if ch and _BANNED_OPS.match(ch) and ch not in _ALLOWED_OPS:
                bad.append(f"call {ch}()")
        elif isinstance(n, ast.Attribute):
            if n.attr.startswith("__") and n.attr.endswith("__") and n.attr not in _ALLOWED_DUNDER:
                bad.append(f"attr {n.attr}")
            if n.attr in _BANNED_ATTRS:
                bad.append(f"attr .{n.attr}")
    return bad[:20]


def _check_code(src: str) -> list:
    global _HARNESS_AST
    if _HARNESS_AST is None:
        fake_bpy = types.ModuleType("bpy")
        fake_mu = types.ModuleType("mathutils")
        fake_mu.Vector = lambda *a: None
        old = {k: sys.modules.get(k) for k in ("bpy", "mathutils")}
        sys.modules.update(bpy=fake_bpy, mathutils=fake_mu)
        try:
            spec = importlib.util.spec_from_file_location("_t2a_harness_ast", os.path.join(PT, "env", "harness.py"))
            mod = importlib.util.module_from_spec(spec)
            argv = sys.argv
            sys.argv = ["x"]
            spec.loader.exec_module(mod)
            sys.argv = argv
            _HARNESS_AST = getattr(mod, "check_code", _ast_check_fallback)
        except Exception:
            _HARNESS_AST = _ast_check_fallback
        finally:
            for k, v in old.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v
    return _HARNESS_AST(src)


BSE_URL = "https://archive.org/download/stackexchange/blender.stackexchange.com.7z"
RENDER_BG = (226, 229, 233)

_UI_BOILERPLATE_RE = re.compile(
    r"bpy\.types\.(Panel|Operator|Menu|Header|AddonPreferences|UIList|PropertyGroup)"
    r"|bl_info\s*="
    r"|def\s+register\s*\("
    r"|bpy\.context\.(area|space_data|window|region|screen)"
    r"|bpy\.ops\.(wm|render|screen|view3d|preferences)\."
)
_PRE_CODE_RE = re.compile(r"<pre[^>]*>\s*<code[^>]*>(.*?)</code>\s*</pre>", re.S | re.I)
_TAG_RE = re.compile(r"<[^>]+>")
_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S | re.I)
_MESH_OP_RE = re.compile(
    r"(?:primitive_|bmesh\.ops|from_pydata|bpy\.data\.meshes\.new|bpy\.ops\.(?:mesh|curve|surface)\.)"
)

_STRIP_OPS = (
    "bpy.ops.export_mesh.",
    "bpy.ops.export_scene.",
    "bpy.ops.wm.stl_export",
    "bpy.ops.wm.obj_export",
    "bpy.ops.wm.gltf_export",
    "bpy.ops.wm.fbx_export",
    "bpy.ops.wm.save_as_mainfile",
    "bpy.ops.render.render",
)
_REJECT_PATTERNS = (
    "reference_mesh.json",
    "mesh fallback",
    "bpy_lib",
    "import torch",
    "open_mainfile",
    "libraries.load",
    "import_scene",
    "wm.obj_import",
    "wm.gltf_import",
    "wm.stl_import",
    "import_mesh",
    "images.load",
)
_HARDCODED_PATH_RE = re.compile(r"(?:['\"])(?:/home/|/Users/|[A-Za-z]:[/\\])")


def log(*args):
    print(f"[bpy_corpus {time.strftime('%H:%M:%S')}]", *args, flush=True)


def _clean_hf_file(path: str) -> None:
    try:
        real = os.path.realpath(path)
        if os.path.exists(path):
            os.remove(path)
        if real != path and os.path.exists(real):
            os.remove(real)
    except OSError:
        pass


# ---------------------------------------------------------------------------------------------- text & code helpers
def clean_html_text(raw: str, max_chars: int = 800) -> str:
    txt = _PRE_CODE_RE.sub(" ", raw or "")
    txt = _TAG_RE.sub(" ", txt)
    txt = re.sub(r"\s+", " ", html.unescape(txt)).strip()
    return txt[:max_chars]


def extract_python_blocks(raw_html: str) -> list[str]:
    blocks = []
    for m in _PRE_CODE_RE.finditer(raw_html or ""):
        code = html.unescape(m.group(1)).replace("\r\n", "\n")
        lines = []
        for ln in code.splitlines():
            if ln.startswith(">>> "):
                ln = ln[4:]
            elif ln.startswith("... "):
                ln = ln[4:]
            lines.append(ln)
        cleaned = "\n".join(lines).strip()
        if cleaned:
            blocks.append(cleaned)
    return blocks


def _dotted_name(node) -> str:
    parts = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return ""


def sanitize_code(raw: str, *, min_chars: int = 80) -> str | None:
    """Normalize standalone `bpy` code: unwrap fences, reject external/mesh deps, strip export/save/render calls."""
    if not raw:
        return None
    s = str(raw).replace("\r\n", "\n")
    m = _FENCE_RE.findall(s)
    if m:
        s = max(m, key=len)
    code = s.strip()
    if len(code) < min_chars or ("bpy" not in code and "bmesh" not in code):
        return None
    low = code.lower()
    if any(pat in low for pat in _REJECT_PATTERNS) or _HARDCODED_PATH_RE.search(code):
        return None

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None

    drop_ranges: list[tuple[int, int]] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            dn = _dotted_name(stmt.value.func)
            if any(dn.startswith(p) for p in _STRIP_OPS):
                if getattr(stmt, "lineno", None) and getattr(stmt, "end_lineno", None):
                    drop_ranges.append((stmt.lineno, stmt.end_lineno))

    if drop_ranges:
        lines = code.splitlines()
        keep = [True] * len(lines)
        for a, b in drop_ranges:
            for idx in range(a - 1, min(b, len(lines))):
                keep[idx] = False
        code = "\n".join(ln for ln, k in zip(lines, keep) if k).strip()
        if len(code) < min_chars or ("bpy" not in code and "bmesh" not in code):
            return None
        try:
            ast.parse(code)
        except SyntaxError:
            return None
    return code + "\n"


def normalize_code_for_dedup(code: str) -> str:
    out = []
    for ln in code.replace("\r\n", "\n").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        out.append(s)
    return hashlib.sha256("\n".join(out).encode("utf-8")).hexdigest()


def is_clean_bpy_candidate(code: str, *, min_lines: int = 4, max_chars: int = 18000, require_bpy: bool = True) -> bool:
    if not code or len(code) > max_chars:
        return False
    if _UI_BOILERPLATE_RE.search(code):
        return False
    if require_bpy and ("bpy" not in code and "bmesh" not in code):
        return False
    non_empty = [ln for ln in code.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if len(non_empty) < min_lines:
        return False
    if "import bpy" not in code and "from bpy" not in code and "import bmesh" not in code:
        code = "import bpy\n" + code
    return _check_code(code) == []


def ensure_bpy_header(code: str) -> str:
    s = code.replace("\r\n", "\n").strip()
    if "import bpy" not in s and "from bpy" not in s:
        s = "import bpy\n" + s
    if "bmesh." in s and "import bmesh" not in s:
        s = "import bmesh\n" + s
    return s + "\n"


def _round_robin_by_cat(items: list[dict], limit: int, seed: int = 42) -> list[dict]:
    by_cat: dict[str, list[dict]] = collections.defaultdict(list)
    for it in items:
        by_cat[str(it.get("category") or "other")].append(it)
    rng = random.Random(seed)
    for v in by_cat.values():
        rng.shuffle(v)
    cats = sorted(by_cat)
    rng.shuffle(cats)
    out: list[dict] = []
    k = 0
    while len(out) < limit:
        added = False
        for c in cats:
            if k < len(by_cat[c]) and len(out) < limit:
                out.append(by_cat[c][k])
                added = True
        if not added:
            break
        k += 1
    return out


def check_render_fg(img_paths: list[str], min_fg: float = 0.01, max_fg: float = 0.92) -> tuple[bool, float]:
    if not img_paths or any(not os.path.exists(p) for p in img_paths):
        return False, 0.0
    fracs = []
    for p in img_paths:
        with Image.open(p) as im:
            rgba = im.convert("RGBA")
            alpha = np.asarray(rgba.getchannel("A"), dtype=np.uint8)
            fracs.append(float((alpha > 127).mean()))
    mean_fg = float(sum(fracs) / len(fracs))
    return (min_fg <= mean_fg <= max_fg), round(mean_fg, 4)


def store_rgba_views(src_paths: list[str], out_dir: str, source: str, item_id: str, quality: int = 90) -> list[str]:
    rels = []
    h = hashlib.md5(item_id.encode("utf-8")).hexdigest()[:8]
    for p in src_paths:
        stem = os.path.splitext(os.path.basename(p))[0]
        rel = f"images/{source}/{h}_{stem}.webp"
        dst = os.path.join(out_dir, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with Image.open(p) as im:
            rgba = im.convert("RGBA")
            rgba.save(dst, "WEBP", quality=quality, method=4)
        rels.append(rel)
    return rels


def split_of(task_id: str, val_mod: int = 10) -> str:
    return "val" if int(hashlib.md5(task_id.encode("utf-8")).hexdigest(), 16) % val_mod == 0 else "train"


def load_system_prompts() -> tuple[str, str]:
    p_plain = os.path.join(PT, "sft", "prompts", "image_to_3d_system_prompt.txt")
    if os.path.exists(p_plain):
        plain_sys = open(p_plain, encoding="utf-8").read().strip()
    else:
        plain_sys = "You are an expert Blender 5.0 Python 3D modeling assistant. Write clean, self-contained bpy code."
    creature_sys = system_prompt(plain_sys, with_lib=True).strip()
    return plain_sys, creature_sys


# ---------------------------------------------------------------------------------------------- R-02 guard + 3DCodeData
def _parse_factory(name: str) -> tuple[str, int | None]:
    m = re.match(r"^(.*?)_(?:seed)?(\d+)$", str(name))
    base, seed = (m.group(1), int(m.group(2))) if m else (str(name), None)
    return re.sub(r"Factory$", "", base), seed


def load_3dcode_and_bench_hashes(work_dir: str, hf_token: str | None):
    """Download `3DCodeData/data/train.parquet` once; return `(held_cats, bench_hashes, df_clean)`."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    held_path = os.path.join(PT, "sft", "heldout_v2.json")
    held = set(json.load(open(held_path, encoding="utf-8")).get("heldout_categories", [])) if os.path.exists(held_path) else set()
    cache = os.path.join(work_dir, "hf_3dc")
    pq = hf_hub_download("YipengGao/3DCodeBench", "3DCodeData/data/train.parquet", repo_type="dataset",
                         local_dir=cache, token=hf_token)
    df = pd.read_parquet(pq, columns=["factory", "code_geo", "caption_object"]).dropna(subset=["factory", "code_geo"])
    shutil.rmtree(cache, ignore_errors=True)
    parsed = df["factory"].map(_parse_factory)
    df["category"] = parsed.map(lambda x: x[0])
    df["seed"] = parsed.map(lambda x: x[1])
    bench_mask = df["seed"].isna() | (df["seed"] == 0) | df["category"].isin(held)
    bench_hashes = {normalize_code_for_dedup(str(c)) for c in df.loc[bench_mask, "code_geo"]}
    df_clean = df[~bench_mask].copy()
    return held, bench_hashes, df_clean


def collect_3dcode_clean(held: set[str], df_clean, max_items: int) -> tuple[list[dict], dict]:
    df = df_clean[df_clean["code_geo"].astype(str).str.len() <= 18000]
    df = df.sample(frac=1.0, random_state=42).groupby("category").head(25).sample(frac=1.0, random_state=43)

    cands = []
    for r in df.to_dict("records"):
        code = str(r["code_geo"]).replace("\r\n", "\n").strip() + "\n"
        if not is_clean_bpy_candidate(code, min_lines=6, max_chars=18000):
            continue
        fid = re.sub(r"[^A-Za-z0-9_.-]", "_", str(r["factory"]))[:60]
        cands.append({
            "id": f"3dc_{fid}",
            "task": f"3dc_{fid}",
            "category": str(r["category"]),
            "title": str(r.get("caption_object") or r["category"]),
            "body": "",
            "score": 10,
            "code": code,
            "license": "MIT",
        })
        if len(cands) >= max_items:
            break
    return cands, {"heldout_excluded": len(held), "ast_ok": len(cands)}


# ---------------------------------------------------------------------------------------------- Source: BSE XML (outside HF)
def parse_bse_posts_xml(xml_path: str, *, max_cands: int = 8000, min_score: int = 1,
                        recent_cutoff: str = "2019-01-01") -> tuple[list[dict], dict]:
    """Stream `Posts.xml` using `iterparse` to pair questions with top clean `bpy` answers."""
    questions: dict[str, dict] = {}
    answers_by_q: dict[str, list[dict]] = collections.defaultdict(list)
    counts = collections.Counter()

    for _, elem in ET.iterparse(xml_path, events=("end",)):
        if elem.tag != "row":
            continue
        a = elem.attrib
        pt = a.get("PostTypeId")
        if pt == "1":
            counts["questions_total"] += 1
            questions[a["Id"]] = {
                "title": html.unescape(a.get("Title", "")).strip(),
                "body": clean_html_text(a.get("Body", ""), 500),
                "accepted": a.get("AcceptedAnswerId", ""),
                "tags": a.get("Tags", ""),
                "date": a.get("CreationDate", ""),
            }
        elif pt == "2":
            counts["answers_total"] += 1
            score = int(a.get("Score", 0))
            body = a.get("Body", "")
            if score >= min_score and "<pre" in body and ("bpy" in body or "bmesh" in body):
                blocks = [b for b in extract_python_blocks(body) if ("bpy" in b or "bmesh" in b)]
                if blocks:
                    raw_best = max(blocks, key=len)
                    clean = sanitize_code(raw_best, min_chars=80)
                    if clean and is_clean_bpy_candidate(clean, min_lines=4, max_chars=12000):
                        counts["answers_ast_ok"] += 1
                        answers_by_q[a.get("ParentId", "")].append({
                            "id": a["Id"],
                            "score": score,
                            "date": a.get("CreationDate", ""),
                            "has_mesh_op": bool(_MESH_OP_RE.search(clean)),
                            "code": ensure_bpy_header(clean),
                        })
        elem.clear()

    cands = []
    for qid, q in questions.items():
        ans_list = answers_by_q.get(qid)
        if not ans_list:
            continue
        acc = q["accepted"]
        ans_list.sort(
            key=lambda x: (
                1 if x["id"] == acc else 0,
                1 if x["has_mesh_op"] else 0,
                1 if x["date"] >= recent_cutoff else 0,
                x["score"],
            ),
            reverse=True,
        )
        best = ans_list[0]
        is_recent = best["date"] >= recent_cutoff or q["date"] >= recent_cutoff
        cands.append({
            "id": f"bse_{qid}_{best['id']}",
            "task": f"bse_{qid}",
            "category": "bse_qa",
            "title": q["title"],
            "body": q["body"],
            "score": best["score"],
            "accepted": best["id"] == acc,
            "has_mesh_op": best["has_mesh_op"],
            "recent": is_recent,
            "code": best["code"],
            "license": "CC-BY-SA-4.0",
        })

    # Put mesh-building candidates first so render quota fills cleanly before text-only fast pass.
    cands.sort(
        key=lambda x: (1 if x["has_mesh_op"] else 0, 1 if x["accepted"] else 0, 1 if x["recent"] else 0, x["score"]),
        reverse=True,
    )
    counts["paired_cands"] = len(cands)
    return cands[:max_cands], dict(counts)


def _ensure_7z() -> str | None:
    exe = shutil.which("7z") or shutil.which("7za")
    if exe:
        return exe
    subprocess.run("apt-get update -qq && apt-get install -qq -y p7zip-full", shell=True, check=False)
    return shutil.which("7z") or shutil.which("7za")


def collect_bse(work_dir: str, max_cands: int) -> tuple[list[dict], dict]:
    bdir = os.path.join(work_dir, "bse")
    os.makedirs(bdir, exist_ok=True)
    arc = os.path.join(bdir, "bse.7z")
    xml_path = os.path.join(bdir, "Posts.xml")
    if not os.path.exists(xml_path):
        log(f"Downloading Blender StackExchange from {BSE_URL}...")
        req = urllib.request.Request(BSE_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=180) as resp, open(arc, "wb") as out_f:
            shutil.copyfileobj(resp, out_f)
        sz = _ensure_7z()
        if sz:
            subprocess.run([sz, "e", arc, f"-o{bdir}", "Posts.xml", "-y"], check=True)
        else:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "py7zr"], check=True)
            import py7zr  # type: ignore

            with py7zr.SevenZipFile(arc, mode="r") as zf:
                zf.extract(path=bdir, targets=["Posts.xml"])
        if os.path.exists(arc):
            os.remove(arc)
    cands, stats = parse_bse_posts_xml(xml_path, max_cands=max_cands)
    shutil.rmtree(bdir, ignore_errors=True)
    return cands, stats


# ---------------------------------------------------------------------------------------------- Source: GitHub (outside HF)
def _gh_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "t2a-corpus"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _fetch_gh_raw(repo: str, branch: str, subdirs: tuple[str, ...], license_id: str, tag: str,
                  max_files: int = 80) -> list[dict]:
    files: list[tuple[str, str]] = []
    if repo == "blender/blender":
        for sd in subdirs:
            items = _gh_json(f"https://api.github.com/repos/{repo}/contents/{sd.rstrip('/')}?ref={branch}")
            for it in items:
                p = it.get("path", "")
                dl = it.get("download_url", "")
                if it.get("type") == "file" and p.endswith(".py") and dl:
                    files.append((p, dl))
    else:
        tree = _gh_json(f"https://api.github.com/repos/{repo}/git/trees/{branch}?recursive=1")
        for entry in tree.get("tree", []):
            p = entry.get("path", "")
            if entry.get("type") != "blob" or not p.endswith(".py"):
                continue
            if subdirs and not any(p.startswith(sd) for sd in subdirs):
                continue
            files.append((p, f"https://raw.githubusercontent.com/{repo}/{branch}/{p}"))

    out = []
    for rel, raw_url in files:
        if any(skip in rel.lower() for skip in ("/ui/", "/gizmo/", "/operator/", "__init__.py", "test_")):
            continue
        if len(out) >= max_files:
            break
        try:
            req = urllib.request.Request(raw_url, headers={"User-Agent": "t2a-corpus"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw_code = resp.read().decode("utf-8", "replace").replace("\r\n", "\n")
        except Exception:
            continue
        clean = sanitize_code(raw_code, min_chars=100)
        if not clean or not is_clean_bpy_candidate(clean, min_lines=6, max_chars=12000, require_bpy=True):
            continue
        stem = os.path.splitext(os.path.basename(rel))[0]
        out.append({
            "id": f"gh_{tag}_{len(out):04d}_{stem[:24]}",
            "task": f"gh_{tag}_{stem[:24]}",
            "category": f"gh_{tag}",
            "title": f"Blender Python script ({repo}: {rel})",
            "body": "",
            "score": 10,
            "code": ensure_bpy_header(clean),
            "license": license_id,
        })
    return out


def collect_github() -> tuple[list[dict], dict]:
    specs = [
        ("blender/blender", "main", ("scripts/templates_py/",), "GPL-3.0", "blender_tpl"),
        ("ianhuang0630/BlenderAlchemyOfficial", "main", ("blender_scripts/", "blender_base/"), "MIT", "alchemy"),
        ("SenseTime-FVG/BlenderFORGE", "main", ("src/BlenderFORGE_Data_Pipeline/",), "MIT", "forge"),
        ("ranjian0/building_tools", "master", ("btools/building/",), "MIT", "btools"),
    ]
    all_cands, stats = [], {}
    for repo, br, subdirs, lic, tag in specs:
        try:
            got = _fetch_gh_raw(repo, br, subdirs, lic, tag)
            stats[tag] = len(got)
            all_cands.extend(got)
        except Exception as e:
            stats[tag] = f"err:{type(e).__name__}"
    return all_cands, stats


# ---------------------------------------------------------------------------------------------- Source: BlendNet / BlenderCAD / ReGeZen
def collect_blendnet(work_dir: str, hf_token: str | None, max_cands: int) -> tuple[list[dict], dict]:
    from huggingface_hub import hf_hub_download

    cache = os.path.join(work_dir, "hf_bn")
    p_bn = hf_hub_download("FreedomIntelligence/BlendNet", "BlendNet.jsonl", repo_type="dataset",
                           local_dir=cache, token=hf_token)
    raw_ok = []
    total = 0
    with open(p_bn, encoding="utf-8", errors="replace") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            total += 1
            try:
                r = json.loads(line)
            except ValueError:
                continue
            clean = sanitize_code(r.get("script", ""), min_chars=150)
            if not clean or not is_clean_bpy_candidate(clean, min_lines=6, max_chars=18000):
                continue
            title = clean_html_text(r.get("instruction") or r.get("name") or "", 500)
            if not title:
                continue
            rid = re.sub(r"[^A-Za-z0-9_.-]", "_", str(r.get("id") or idx))[:40]
            raw_ok.append({
                "id": f"bn_{rid}",
                "task": f"bn_{rid}",
                "category": str(r.get("category") or "blendnet"),
                "title": title,
                "body": "",
                "score": 10,
                "code": ensure_bpy_header(clean),
                "license": "Apache-2.0",
            })
    shutil.rmtree(cache, ignore_errors=True)
    picked = _round_robin_by_cat(raw_ok, max_cands, seed=42)
    return picked, {"total": total, "ast_ok": len(raw_ok), "picked": len(picked)}


def collect_blendercad(work_dir: str, hf_token: str | None, max_cands: int) -> tuple[list[dict], dict]:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    cache = os.path.join(work_dir, "hf_bc")
    shards = ["data/train-00000-of-00007.parquet", "data/train-00001-of-00007.parquet"]
    raw_ok = []
    total = 0
    for bf in shards:
        pq = hf_hub_download("ThomasTheMaker/BlenderCAD-Filtered", bf, repo_type="dataset",
                             local_dir=cache, token=hf_token)
        df = pd.read_parquet(pq, columns=["input", "script", "error"])
        _clean_hf_file(pq)
        total += len(df)
        df = df[df["error"].isna() & df["script"].notna()]
        for r in df.to_dict("records"):
            clean = sanitize_code(r.get("script", ""), min_chars=150)
            if not clean or not is_clean_bpy_candidate(clean, min_lines=6, max_chars=18000):
                continue
            title = clean_html_text(r.get("input") or "", 500)
            if not title:
                continue
            h = hashlib.sha256(clean.encode("utf-8")).hexdigest()[:12]
            raw_ok.append({
                "id": f"bc_{h}",
                "task": f"bc_{h}",
                "category": "blendercad",
                "title": title,
                "body": "",
                "score": 10,
                "code": ensure_bpy_header(clean),
                "license": "CC-BY-4.0",
            })
            if len(raw_ok) >= max_cands * 2:
                break
        if len(raw_ok) >= max_cands * 2:
            break
    shutil.rmtree(cache, ignore_errors=True)
    random.Random(42).shuffle(raw_ok)
    picked = raw_ok[:max_cands]
    return picked, {"total": total, "ast_ok": len(raw_ok), "picked": len(picked)}


def collect_regezen(work_dir: str, hf_token: str | None, max_cands: int) -> tuple[list[dict], dict]:
    from huggingface_hub import hf_hub_download

    cache = os.path.join(work_dir, "hf_rg")
    raw_ok = []
    total = 0
    for fn in ("train_v2_polish.jsonl", "train_v2.jsonl"):
        if len(raw_ok) >= max_cands:
            break
        prg = hf_hub_download("gunduzcagri/ReGeZen-dLLM-Code-Blender-TR", fn, repo_type="dataset",
                              local_dir=cache, token=hf_token)
        with open(prg, encoding="utf-8", errors="replace") as f:
            for line in f:
                if len(raw_ok) >= max_cands:
                    break
                if not line.strip():
                    continue
                total += 1
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("lang") != "en":
                    continue
                ver = r.get("verified")
                if not (isinstance(ver, dict) and ver.get("blender_exec")):
                    continue
                msgs = r.get("messages") or []
                if len(msgs) < 2:
                    continue
                ans = msgs[-1].get("content", "")
                if "import bpy" not in ans:
                    continue
                clean = sanitize_code(ans, min_chars=150)
                if not clean or not is_clean_bpy_candidate(clean, min_lines=6, max_chars=18000):
                    continue
                user_msg = ""
                for m in msgs[:-1]:
                    if m.get("role") == "user":
                        user_msg = clean_html_text(m.get("content", ""), 500)
                if not user_msg:
                    continue
                h = hashlib.sha256(clean.encode("utf-8")).hexdigest()[:12]
                rid = re.sub(r"[^A-Za-z0-9_.-]", "_", str(r.get("id") or h))[:32]
                raw_ok.append({
                    "id": f"rg_{rid}_{h[:6]}",
                    "task": f"rg_{rid}",
                    "category": str(r.get("category") or "regezen"),
                    "title": user_msg,
                    "body": "",
                    "score": 10,
                    "code": ensure_bpy_header(clean),
                    "license": "Apache-2.0",
                })
        _clean_hf_file(prg)
    shutil.rmtree(cache, ignore_errors=True)
    return raw_ok, {"total": total, "ast_ok": len(raw_ok)}


# ---------------------------------------------------------------------------------------------- Source: creature_lib
def collect_creatures(n_creatures: int, seed: int) -> tuple[list[dict], dict]:
    from random_creatures import gen_program

    cands = []
    for i in range(n_creatures):
        rng = random.Random(seed + i)
        code, meta = gen_program(rng)
        if _check_code(code) == []:
            cands.append({
                "id": f"cr_{seed + i:05d}",
                "task": f"cr_{seed + i:05d}",
                "category": meta.get("template", "creature"),
                "title": f"Procedural {meta.get('template', 'creature')}",
                "body": "",
                "score": 10,
                "code": code,
                "license": "CC0-1.0",
            })
    return cands, {"generated": n_creatures, "ast_ok": len(cands)}


# ---------------------------------------------------------------------------------------------- execution + packing
def run_and_collect(pool: BlenderPool, source: str, cands: list[dict], out_dir: str, work_dir: str,
                    *, plain_sys: str, creature_sys: str, seen_hashes: set[str],
                    max_mesh: int, max_text: int, res: int, samples: int, points: int,
                    keep_text_only: bool, max_tris: int = 60000,
                    keep_text_on_mesh_overflow: bool = False) -> tuple[list[dict], list[tuple[str, list[str]]], dict]:
    """Execute candidates in Blender 5.0 and export verified RGBA mesh + text QA samples."""
    funnel = collections.Counter(cands=len(cands))
    if not cands:
        return [], [], dict(funnel)

    batch_work = os.path.join(work_dir, f"exec_{source}")
    os.makedirs(batch_work, exist_ok=True)
    rows: list[dict] = []
    mesh_previews: list[tuple[str, list[str]]] = []
    n_mesh = n_text = 0

    def _add_qa(c: dict, code_hash: str) -> None:
        nonlocal n_text
        seen_hashes.add(code_hash)
        q_text = c.get("title") or c.get("category") or "Blender 5.0 Python script"
        if c.get("body"):
            q_text += "\n\n" + c["body"]
        obs = f"Write a clean Blender 5.0 Python script to solve the following task:\n\n{q_text}"
        rows.append({
            "id": c["id"],
            "task": c["task"],
            "source": source,
            "category": c["category"],
            "kind": "bpy_qa",
            "split": split_of(c["task"]),
            "system": plain_sys,
            "obs_text": obs,
            "images": [],
            "target": c["code"].strip(),
            "tris": 0,
            "fg_frac": 0.0,
            "license": c["license"],
        })
        n_text += 1
        funnel["kept_text"] += 1

    chunk_sz = 120
    for start in range(0, len(cands), chunk_sz):
        if n_mesh >= max_mesh and (not keep_text_only or n_text >= max_text):
            break
        need_render = n_mesh < max_mesh
        chunk = cands[start : start + chunk_sz]
        jobs = [{
            "key": c["id"],
            "kind": "code",
            "code": c["code"],
            "out_dir": os.path.join(batch_work, c["id"]),
            "render": need_render,
            "shading": "color",
            "res": res,
            "samples": samples,
            "points": points,
            "timeout": 20,
            "sandbox": True,
        } for c in chunk]
        results = pool.run(jobs, label=f"{source}{'_nornd' if not need_render else ''}")
        for c in chunk:
            r = results.get(c["id"], {})
            tris = int(r.get("tris") or 0)
            is_mesh_ok = bool(r.get("ok"))
            is_clean_empty = (
                (not is_mesh_ok)
                and (r.get("error") == "EMPTY_OR_DEGENERATE")
                and (r.get("exec_s") is not None)
                and (tris == 0)
            )
            if not is_mesh_ok and not is_clean_empty:
                funnel["exec_fail"] += 1
                continue
            funnel["exec_ok"] += 1

            code_hash = normalize_code_for_dedup(c["code"])
            if code_hash in seen_hashes:
                funnel["dedup_skip"] += 1
                continue

            if not need_render:
                if keep_text_only and n_text < max_text and (is_clean_empty or (keep_text_on_mesh_overflow and is_mesh_ok)) and c.get("title"):
                    _add_qa(c, code_hash)
                continue

            od = r.get("out_dir") or ""
            pngs = [os.path.join(od, f"color_{az:03d}.png") for az in STD_AZ]
            if is_mesh_ok and 12 <= tris <= max_tris:
                if n_mesh < max_mesh:
                    ok_fg, fg_frac = check_render_fg(pngs)
                    if not ok_fg:
                        funnel["render_bad_fg"] += 1
                        continue
                    if source == "creatures" and (tris > 20000 or r.get("main_island_frac", 1.0) < 0.90):
                        funnel["creature_filter"] += 1
                        continue
                    seen_hashes.add(code_hash)
                    rels = store_rgba_views(pngs, out_dir, source, c["id"])
                    sys_txt = creature_sys if source == "creatures" else plain_sys
                    kind = "creature_lib" if source == "creatures" else "bpy_mesh"
                    prompt = build_user_prompt([f"color_{az:03d}.png" for az in STD_AZ])
                    if source in ("bse", "blendnet", "blendercad", "regezen") and c.get("title"):
                        prompt += f"\nTask context: {c['title']}"
                    rows.append({
                        "id": c["id"],
                        "task": c["task"],
                        "source": source,
                        "category": c["category"],
                        "kind": kind,
                        "split": split_of(c["task"]),
                        "system": sys_txt,
                        "obs_text": prompt,
                        "images": rels,
                        "target": c["code"].strip(),
                        "tris": tris,
                        "fg_frac": fg_frac,
                        "license": c["license"],
                    })
                    mesh_previews.append((c["id"], [os.path.join(out_dir, rp) for rp in rels]))
                    n_mesh += 1
                    funnel["kept_mesh"] += 1
                elif keep_text_only and keep_text_on_mesh_overflow and n_text < max_text and c.get("title"):
                    _add_qa(c, code_hash)
            elif keep_text_only and is_clean_empty and n_text < max_text:
                _add_qa(c, code_hash)
        shutil.rmtree(batch_work, ignore_errors=True)
        os.makedirs(batch_work, exist_ok=True)

    shutil.rmtree(batch_work, ignore_errors=True)
    return rows, mesh_previews, dict(funnel)


def save_gallery(previews: list[tuple[str, list[str]]], path: str, cols: int = 8, sz: int = 128, max_items: int = 40):
    if not previews:
        return
    picked = previews[:max_items]
    n_rows = math.ceil(len(picked) / cols)
    canvas = Image.new("RGB", (cols * sz, n_rows * sz), RENDER_BG)
    for i, (_, imgs) in enumerate(picked):
        with Image.open(imgs[0]) as im:
            rgba = im.convert("RGBA").resize((sz, sz), Image.Resampling.LANCZOS)
            tile = Image.new("RGB", (sz, sz), RENDER_BG)
            tile.paste(rgba, mask=rgba.getchannel("A"))
        canvas.paste(tile, ((i % cols) * sz, (i // cols) * sz))
    canvas.save(path)


def save_bg_preview(previews_by_src: dict[str, list[tuple[str, list[str]]]], path: str, sz: int = 128):
    picked = []
    for src, lst in sorted(previews_by_src.items()):
        for item in lst[:2]:
            picked.append((src, item[0], item[1][0]))
    if not picked:
        return
    kinds = bg_aug.EVAL_KINDS
    canvas = Image.new("RGB", (len(kinds) * sz, len(picked) * sz), (255, 255, 255))
    for r, (_, _, img_p) in enumerate(picked):
        rgba = bg_aug.to_rgba(img_p)
        for c, kind in enumerate(kinds):
            tile = bg_aug.fixed_variant([rgba], kind=kind, seed=r * 17 + c, size=sz)[0]
            canvas.paste(tile, (c * sz, r * sz))
    dr = ImageDraw.Draw(canvas)
    for c, kind in enumerate(kinds):
        dr.text((c * sz + 4, 4), kind, fill=(255, 0, 0) if kind == "black" else (20, 20, 20))
    canvas.save(path)


def _pct(xs: list, q: float):
    if not xs:
        return 0
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * len(s)))]


def build_summary(rows: list[dict], source_stats: dict[str, dict], funnels: dict[str, dict], elapsed_s: float) -> str:
    by_src = collections.Counter(r["source"] for r in rows)
    by_kind = collections.Counter(r["kind"] for r in rows)
    by_split = collections.Counter(r["split"] for r in rows)
    lens = [len(r["target"]) for r in rows]
    triss = [r["tris"] for r in rows if r["tris"] > 0]
    fgs = [r["fg_frac"] for r in rows if r["fg_frac"] > 0]

    md = [
        "# External & Multi-Source Blender 5.0 SFT Corpus (v2 Expanded)",
        "",
        f"- Total verified samples: **{len(rows)}** (train={by_split['train']}, val={by_split['val']}) in {elapsed_s:.0f}s",
        "- Kinds: " + ", ".join(f"{k}={v}" for k, v in sorted(by_kind.items())),
        f"- Code length (chars): p50={_pct(lens, 0.5)}, p90={_pct(lens, 0.9)}, max={max(lens or [0])}",
        f"- Mesh triangles: p50={_pct(triss, 0.5)}, p90={_pct(triss, 0.9)}; foreground alpha frac p50={_pct(fgs, 0.5):.3f}",
        "",
        "## Source Funnel (AST -> Blender 5.0 -> Render Gate -> Dedup)",
        "",
        "| Source | Collect info | Cands | Exec OK | Kept Mesh | Kept Text | Rejected (fail/fg/dedup) |",
        "|---|---|---|---|---|---|---|",
    ]
    for src in sorted(set(source_stats) | set(funnels)):
        fn = funnels.get(src, {})
        info = json.dumps(source_stats.get(src, {}), ensure_ascii=False)[:70]
        rej = f"{fn.get('exec_fail', 0)}/{fn.get('render_bad_fg', 0)}/{fn.get('dedup_skip', 0)}"
        md.append(
            f"| {src} | `{info}` | {fn.get('cands', 0)} | {fn.get('exec_ok', 0)} | "
            f"{fn.get('kept_mesh', 0)} | {fn.get('kept_text', 0)} | {rej} |"
        )
    md.append("")
    for src in sorted(by_src):
        sample = next((r for r in rows if r["source"] == src), None)
        if sample:
            md += [
                f"### Sample `{src}` ({sample['id']}, kind={sample['kind']}, tris={sample['tris']}, lic={sample['license']})",
                "```text",
                sample["obs_text"][:500],
                "```",
                "```python",
                sample["target"][:700],
                "```",
                "",
            ]
    return "\n".join(md) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blender", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--parquet-dir", default="", help="Optional output directory for Packed RGBA Parquet shards")
    ap.add_argument("--shard-rows", type=int, default=2000)
    ap.add_argument("--work", default="/tmp/bpy_corpus_work")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--samples", type=int, default=6)
    ap.add_argument("--n-creatures", type=int, default=300)
    ap.add_argument("--max-3dcode", type=int, default=2000)
    ap.add_argument("--max-bse-cands", type=int, default=8000)
    ap.add_argument("--max-bse-mesh", type=int, default=500)
    ap.add_argument("--max-bse-text", type=int, default=1500)
    ap.add_argument("--max-blendnet-cands", type=int, default=2500)
    ap.add_argument("--max-blendercad-cands", type=int, default=2500)
    ap.add_argument("--max-regezen-cands", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.work, exist_ok=True)
    hf_token = os.environ.get("HF_TOKEN") or None
    plain_sys, creature_sys = load_system_prompts()

    all_rows: list[dict] = []
    seen_hashes: set[str] = set()
    source_stats: dict[str, dict] = {}
    funnels: dict[str, dict] = {}
    previews_by_src: dict[str, list[tuple[str, list[str]]]] = {}

    held_cats, bench_hashes, df_3dc_clean = set(), set(), None
    try:
        held_cats, bench_hashes, df_3dc_clean = load_3dcode_and_bench_hashes(a.work, hf_token)
        seen_hashes.update(bench_hashes)
        log(f"Seeded {len(bench_hashes)} R-02 held-out / seed-0 hashes ({len(held_cats)} held categories)")
    except Exception as e:
        log(f"WARN could not pre-load 3DCodeData bench hashes: {type(e).__name__}: {e}")

    def _collect_3dc():
        if df_3dc_clean is None:
            return [], {"error": "3dcode_load_failed"}
        return collect_3dcode_clean(held_cats, df_3dc_clean, a.max_3dcode)

    collectors = [
        # (source, fn, max_mesh, max_text, keep_text_only, max_tris, keep_text_on_mesh_overflow)
        ("creatures", lambda: collect_creatures(a.n_creatures, a.seed), a.n_creatures, 0, False, 20000, False),
        ("github", collect_github, 200, 150, True, 60000, True),
        ("3dcode_clean", _collect_3dc, 1200, 0, False, 60000, False),
        ("blendnet", lambda: collect_blendnet(a.work, hf_token, a.max_blendnet_cands), 700, 700, True, 60000, True),
        ("blendercad", lambda: collect_blendercad(a.work, hf_token, a.max_blendercad_cands), 600, 600, True, 60000, True),
        ("regezen", lambda: collect_regezen(a.work, hf_token, a.max_regezen_cands), 300, 1000, True, 60000, True),
        ("bse", lambda: collect_bse(a.work, a.max_bse_cands), a.max_bse_mesh, a.max_bse_text, True, 60000, True),
    ]

    with BlenderPool(a.blender, workers=a.workers, work_dir=a.work, default_timeout=45) as pool:
        for src, fn, m_lim, t_lim, keep_txt, m_tris, overflow_txt in collectors:
            log(f"--- Collecting {src} ---")
            try:
                cands, st = fn()
            except Exception as e:
                log(f"WARN collector {src} failed: {type(e).__name__}: {e}")
                source_stats[src] = {"error": f"{type(e).__name__}: {str(e)[:120]}"}
                funnels[src] = {}
                continue
            source_stats[src] = st
            log(f"{src}: {len(cands)} candidates ({st})")
            pts = 1024 if src == "creatures" else 0
            rows, prevs, fnl = run_and_collect(
                pool, src, cands, a.out, a.work,
                plain_sys=plain_sys, creature_sys=creature_sys, seen_hashes=seen_hashes,
                max_mesh=m_lim, max_text=t_lim, res=a.res, samples=a.samples, points=pts,
                keep_text_only=keep_txt, max_tris=m_tris, keep_text_on_mesh_overflow=overflow_txt,
            )
            all_rows.extend(rows)
            funnels[src] = fnl
            if prevs:
                previews_by_src[src] = prevs
                save_gallery(prevs, os.path.join(a.out, f"gallery_{src}.png"))
            log(f"{src} done: {fnl}")

    save_bg_preview(previews_by_src, os.path.join(a.out, "bg_preview.png"))

    with open(os.path.join(a.out, "dataset.jsonl"), "w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(os.path.join(a.out, "dataset_sample.jsonl"), "w", encoding="utf-8") as f:
        seen_sk = set()
        for r in all_rows:
            sk = (r["source"], r["kind"])
            if sk not in seen_sk:
                seen_sk.add(sk)
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    if a.parquet_dir:
        pq_rows = []
        for r in all_rows:
            rels = r.get("images") or []
            blobs = [open(os.path.join(a.out, rel), "rb").read() for rel in rels]
            pq_rows.append({
                **r,
                "turn": 0,
                "img_names": [os.path.basename(rel) for rel in rels],
                "img_bytes": blobs,
            })
        shards = write_parquet_shards(pq_rows, a.parquet_dir, prefix="bpy_corpus_v2", shard_rows=a.shard_rows)
        log(f"Wrote {len(shards)} parquet shards -> {a.parquet_dir}")

    md = build_summary(all_rows, source_stats, funnels, time.time() - t0)
    with open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md[:3000], flush=True)
    print("BPY_CORPUS_DONE", len(all_rows), "samples", flush=True)


if __name__ == "__main__":
    main()
