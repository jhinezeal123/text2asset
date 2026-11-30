"""Lọc thực thi Blender 5.0, render 4 góc chuẩn hóa & đóng gói đa nguồn cho SFT V2 -> Parquet shards.

Tận dụng 8 vCPU + 50 GiB RAM qua BlenderWorkerPool trên RAM-disk (/dev/shm):
- 8 nguồn Blender Python thuần (bpy/bmesh):
  1. YipengGao/3DCodeBench (3DCodeData, loại trừ 29 category held-out & seed 0/bench)
  2. 3dcodeverse/3dcodeverse-2m :: blender_coding_agent (ảnh nhúng sẵn trong parquet)
  3. 3dcodeverse/3dcodeverse-2m :: bioinspired3d (ảnh pair_renders + text captions)
  4. 3dcodeverse/3dcodeverse-2m :: thingiverse/blender_5_1_2_parametric* (trích renders từ tar stream, xóa tar ngay)
  5. FreedomIntelligence/BlendNet (lọc Blender 5.0 + render 4 góc cân bằng category)
  6. ThomasTheMaker/BlenderCAD-Filtered (strip export_mesh.stl + lọc Blender 5.0 + render 4 góc)
  7. gunduzcagri/ReGeZen-dLLM-Code-Blender-TR (lang=en, blender_exec=True, import bpy)
  8. BinjieW/3DCodeEdit (sources) & MaxRondelli/BlenderRAG
- Xuất Parquet shards (2,000 dòng/shard) ở --out-dir/shards/ + prep_v2_meta.json + exec_v2_cache.json.
"""

from __future__ import annotations

import argparse
import ast
import collections
import concurrent.futures
import hashlib
import io
import json
import os
import random
import re
import shutil
import sys
import tarfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from blender_worker_pool import BlenderWorkerPool  # noqa: E402
from sft_gpu import (  # noqa: E402
    IMG_NAMES,
    fetch_images,
    load_prompts,
    make_msgs,
    norm_code,
    parse_factory,
    render_template,
)


def log(msg: str) -> None:
    print(f"[prep_v2 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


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


def sanitize_code(raw: str) -> str | None:
    """Chuẩn hóa code bpy độc lập: bỏ fence, bỏ lệnh export/save/render thừa, kiểm AST & tạp chất."""
    if not raw:
        return None
    s = str(raw).replace("\r\n", "\n")
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", s, flags=re.S | re.I)
    if m:
        s = max(m, key=len)
    code = norm_code(s)
    if "bpy" not in code or len(code) < 150:
        return None
    low = code.lower()
    if any(pat in low for pat in _REJECT_PATTERNS) or _HARDCODED_PATH_RE.search(code):
        return None

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None

    # Loại bỏ top-level export/save/render calls (rất phổ biến ở cuối BlendNet / BlenderCAD-Filtered)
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
        code = norm_code("\n".join(l for l, k in zip(lines, keep) if k))
        if "bpy" not in code or len(code) < 150:
            return None
        try:
            ast.parse(code)
        except SyntaxError:
            return None
    return code


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def encode_webp_pil(im, size: int) -> bytes:
    from PIL import Image

    rgb = im.convert("RGB")
    if rgb.size != (size, size):
        rgb = rgb.resize((size, size), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    try:
        rgb.save(buf, format="WEBP", quality=88)
    except (ValueError, OSError):
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def encode_webp_file(path: str, size: int) -> bytes:
    from PIL import Image

    with Image.open(path) as im:
        return encode_webp_pil(im, size)


def encode_webp_raw(raw_bytes: bytes, size: int) -> bytes:
    from PIL import Image

    with Image.open(io.BytesIO(raw_bytes)) as im:
        return encode_webp_pil(im, size)


def clean_caption(txt: str, strip_openscad: bool = False) -> str:
    s = re.sub(r"<image>\s*", "", str(txt or "")).strip()
    s = re.sub(
        r"^These are reference renders of one object\. Write the Blender Python code that builds it\.\s*",
        "",
        s,
    ).strip()
    if strip_openscad:
        s = re.sub(r"\bopenscad\b", "Blender Python", s, flags=re.I)
        s = re.sub(r"\.scad\b", ".py", s, flags=re.I)
    return s


def pick_3dc_caption(row: dict) -> str:
    c1 = str(row.get("caption_object") or "").strip()
    c2 = str(row.get("caption_create_3D_object") or "").strip()
    if c1 and c2:
        idx = int(hashlib.md5(str(row["factory"]).encode()).hexdigest(), 16) % 2
        return c1 if idx == 0 else c2
    return c1 or c2


def round_robin_by_cat(rows: list[dict], limit: int, seed: int = 42) -> list[dict]:
    """Lấy tối đa limit mẫu phân bố đều theo category."""
    if len(rows) <= limit:
        return list(rows)
    buckets = collections.defaultdict(list)
    for r in rows:
        buckets[r.get("category") or "misc"].append(r)
    rng = random.Random(seed)
    keys = sorted(buckets)
    rng.shuffle(keys)
    for k in keys:
        rng.shuffle(buckets[k])
    out = []
    idx = 0
    while len(out) < limit:
        added = False
        for k in keys:
            if idx < len(buckets[k]):
                out.append(buckets[k][idx])
                added = True
                if len(out) >= limit:
                    break
        if not added:
            break
        idx += 1
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="/content/t2a/results/prep_v2")
    p.add_argument("--cache-in", default="/content/t2a/cache_in")
    p.add_argument("--work", default="/content/t2a_prep_v2")
    p.add_argument("--blender", default="/content/blender/blender")
    p.add_argument("--tokenizer", default="Qwen/Qwen3.5-9B")
    p.add_argument("--img-size", type=int, default=448)
    p.add_argument("--max-len", type=int, default=12288)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--render-workers", type=int, default=8)
    p.add_argument("--img-workers", type=int, default=16)
    p.add_argument("--per-cat-3dc", type=int, default=45)
    p.add_argument("--blendnet-render-max", type=int, default=1500)
    p.add_argument("--blendercad-render-max", type=int, default=1000)
    p.add_argument("--regezen-max", type=int, default=3000)
    p.add_argument("--shard-size", type=int, default=2000)
    a = p.parse_args()

    import pandas as pd
    import requests
    from datasets import load_dataset
    from huggingface_hub import HfApi, get_token, hf_hub_download
    from transformers import AutoTokenizer

    t0 = time.time()
    rng = random.Random(42)
    hf_token = os.environ.get("HF_TOKEN") or get_token() or None
    hdrs = {"Authorization": f"Bearer {hf_token}"} if hf_token else {}
    api = HfApi(token=hf_token)

    os.makedirs(a.out_dir, exist_ok=True)
    shards_dir = os.path.join(a.out_dir, "shards")
    os.makedirs(shards_dir, exist_ok=True)
    os.makedirs(a.work, exist_ok=True)

    # 1. Nạp held-out & exec_ok từ V1
    meta_v1 = json.load(open(os.path.join(a.cache_in, "prep_meta.json"), encoding="utf-8"))
    held_cats = set(meta_v1["heldout_categories"])
    eval_ids = list(meta_v1["eval_ids"])
    eval_id_set = set(eval_ids)
    exec_ok_v1 = json.load(open(os.path.join(a.cache_in, "exec_ok.json"), encoding="utf-8"))
    log(f"nạp V1 meta: {len(held_cats)} heldout cats, {len(eval_ids)} eval IDs, {len(exec_ok_v1)} exec_ok V1")

    cache_v2_path = os.path.join(a.out_dir, "exec_v2_cache.json")
    pool = BlenderWorkerPool(
        blender_path=a.blender,
        workers=a.workers,
        threads=1,
        max_jobs_per_worker=120,
        timeout=20,
        cache_path=cache_v2_path,
    )

    # 2. Tokenizer & hàm tính độ dài chính xác
    sysp = load_prompts(a.work)
    tok = AutoTokenizer.from_pretrained(a.tokenizer, token=hf_token)
    vis_tok_1 = (a.img_size // 32) ** 2  # 196 tok cho ảnh 448x448
    img_prompt_len = {}
    for k in (1, 2, 3, 4):
        txt_k = render_template(tok, make_msgs(sysp, "image", IMG_NAMES[:k], "", "", 0)[:-1], True)
        img_prompt_len[k] = len(tok(txt_k, add_special_tokens=False)["input_ids"]) + k * vis_tok_1 + 16
    p_txt_base = len(tok(render_template(tok, make_msgs(sysp, "text", [], "", "", 0)[:-1], True), add_special_tokens=False)["input_ids"])

    def est_tokens(mode: str, n_imgs: int, caption: str, code_clean: str) -> int:
        if mode == "image":
            p_len = img_prompt_len[max(1, min(4, n_imgs or 4))]
        else:
            p_len = p_txt_base + len(tok(caption, add_special_tokens=False)["input_ids"])
        return p_len + len(tok(code_clean, add_special_tokens=False)["input_ids"]) + 8

    # Global zero-leakage & deduplication sets
    bench_hashes: set[str] = set()
    seen_hashes: set[str] = set()
    stats = collections.OrderedDict()

    # =========================================================================
    # SOURCE 1: YipengGao/3DCodeBench (3DCodeData)
    # =========================================================================
    log("=== Source 1: YipengGao/3DCodeBench (3DCodeData) ===")
    pq_3d = hf_hub_download("YipengGao/3DCodeBench", "3DCodeData/data/train.parquet", repo_type="dataset", token=hf_token)
    df_3d = pd.read_parquet(pq_3d, columns=["factory", "code_geo", "caption_object", "caption_create_3D_object"]).dropna(
        subset=["factory", "code_geo"]
    )
    parsed = df_3d["factory"].map(parse_factory)
    df_3d["category"] = parsed.map(lambda x: x[0])
    df_3d["seed"] = parsed.map(lambda x: x[1])
    df_3d["code_clean"] = df_3d["code_geo"].map(norm_code)
    df_3d["code_hash"] = df_3d["code_clean"].map(sha)

    # Khóa toàn bộ hash của seed 0, *Factory và đúng 32 mẫu eval V1
    bench_mask = df_3d["seed"].isna() | (df_3d["seed"] == 0) | df_3d["factory"].isin(eval_id_set)
    bench_hashes.update(df_3d.loc[bench_mask, "code_hash"])
    for c_raw in df_3d.loc[bench_mask, "code_geo"]:
        sc = sanitize_code(c_raw)
        if sc:
            bench_hashes.add(sha(sc))

    # Đưa kết quả exec_ok V1 vào pool.cache trước khi chạy Blender
    v1_injected = 0
    for row in df_3d.itertuples():
        if row.factory in exec_ok_v1 and row.code_hash not in pool.cache:
            pool.cache[row.code_hash] = {"ok": bool(exec_ok_v1[row.factory]), "tris": 100 if exec_ok_v1[row.factory] else 0, "error": None}
            v1_injected += 1
    log(f"3DCodeData: rows={len(df_3d)}, bench_hashes={len(bench_hashes)}, pre-seeded from exec_ok V1={v1_injected}")

    # Eval rows (giữ nguyên 32 mẫu V1)
    eval_df = df_3d[df_3d["factory"].isin(eval_id_set)].drop_duplicates("factory")
    eval_rows_raw = []
    for r in eval_df.to_dict("records"):
        L = est_tokens("image", 4, "", r["code_clean"])
        eval_rows_raw.append({
            "factory": r["factory"],
            "source": "3dcodebench",
            "category": r["category"],
            "split": "eval",
            "mode": "image",
            "caption": pick_3dc_caption(r),
            "code_clean": r["code_clean"],
            "est_len": L,
        })
    eval_rows_raw = fetch_images(eval_rows_raw, a.work, hf_token, workers=a.img_workers, strict=True)
    eval_packed = [
        {
            "factory": r["factory"],
            "source": "3dcodebench",
            "category": r["category"],
            "split": "eval",
            "mode": "image",
            "caption": r["caption"],
            "code_clean": r["code_clean"],
            "est_len": int(r["est_len"]),
            "img_bytes": [encode_webp_file(p_img, a.img_size) for p_img in r["images"]],
        }
        for r in eval_rows_raw
    ]
    log(f"Eval V1 giữ nguyên: {len(eval_packed)} mẫu")

    # Train rows từ 3DCodeData (loại held-out, loại bench_hashes, cap per-category)
    tr_3d = df_3d[
        df_3d["seed"].notna()
        & (df_3d["seed"] != 0)
        & (~df_3d["category"].isin(held_cats))
        & (~df_3d["code_hash"].isin(bench_hashes))
    ].drop_duplicates("code_hash")
    cands_3dc = []
    by_cat_cnt = collections.Counter()
    # Ưu tiên giữ các mẫu đã pass V1 trước, sau đó bổ sung tới per-cat-3dc
    tr_3d_list = sorted(tr_3d.to_dict("records"), key=lambda r: (0 if exec_ok_v1.get(r["factory"]) else 1, r["factory"]))
    for r in tr_3d_list:
        cat = r["category"]
        if by_cat_cnt[cat] >= a.per_cat_3dc:
            continue
        if r["factory"] in exec_ok_v1 and not exec_ok_v1[r["factory"]]:
            continue
        code = sanitize_code(r["code_clean"]) or r["code_clean"]
        if not code:
            continue
        h = sha(code)
        if h in bench_hashes or h in seen_hashes:
            continue
        cap = pick_3dc_caption(r)
        L_img = est_tokens("image", 4, "", code)
        if L_img > a.max_len:
            continue
        seen_hashes.add(h)
        by_cat_cnt[cat] += 1
        cands_3dc.append({
            "key": h,
            "factory": r["factory"],
            "source": "3dcodebench",
            "category": cat,
            "caption": cap,
            "code": code,
            "est_len_img": L_img,
        })

    res_3dc = pool.run_jobs(cands_3dc, label="3dcodebench")
    pass_3dc = [c for c in cands_3dc if res_3dc.get(c["key"], {}).get("ok")]
    rng.shuffle(pass_3dc)
    n_3dc_img = int(len(pass_3dc) * 0.8)
    pass_3dc_img = fetch_images(
        [{**c, "mode": "image"} for c in pass_3dc[:n_3dc_img]],
        a.work, hf_token, workers=a.img_workers, strict=False,
    )
    train_packed: list[dict] = []
    for c in pass_3dc_img:
        train_packed.append({
            "factory": c["factory"],
            "source": "3dcodebench",
            "category": c["category"],
            "split": "train",
            "mode": "image",
            "caption": c["caption"],
            "code_clean": c["code"],
            "est_len": int(c["est_len_img"]),
            "img_bytes": [encode_webp_file(pi, a.img_size) for pi in c["images"]],
        })
    n_3dc_txt = 0
    for c in pass_3dc[n_3dc_img:]:
        if not c["caption"]:
            continue
        L_txt = est_tokens("text", 0, c["caption"], c["code"])
        if L_txt <= a.max_len:
            n_3dc_txt += 1
            train_packed.append({
                "factory": c["factory"],
                "source": "3dcodebench",
                "category": c["category"],
                "split": "train",
                "mode": "text",
                "caption": c["caption"],
                "code_clean": c["code"],
                "est_len": int(L_txt),
                "img_bytes": [],
            })
    stats["3dcodebench"] = {"cands": len(cands_3dc), "pass": len(pass_3dc), "image": len(pass_3dc_img), "text": n_3dc_txt}
    log(f"Source 1 done: {stats['3dcodebench']}")

    # Helper tải danh sách parquet con trong 3dcodeverse-2m
    def list_cv_parquets(sub: str) -> list[str]:
        return sorted([
            f.path for f in api.list_repo_tree("3dcodeverse/3dcodeverse-2m", path_in_repo=sub, recursive=True, repo_type="dataset")
            if getattr(f, "path", "").endswith(".parquet")
        ])

    # Helper tải 4 ảnh từ HF đường dẫn (có retry nhẹ, trả về list[bytes] đã encode WebP hoặc [])
    sess = requests.Session()
    sess.headers.update(hdrs)

    def fetch_hf_webp(img_paths: list[str], repo_id: str = "3dcodeverse/3dcodeverse-2m") -> list[bytes]:
        out_b = []
        for ip in img_paths[:4]:
            url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{ip}"
            ok_b = None
            for _ in range(3):
                try:
                    rr = sess.get(url, timeout=20)
                    if rr.status_code == 200 and rr.content:
                        ok_b = encode_webp_raw(rr.content, a.img_size)
                        break
                except Exception:
                    pass
                time.sleep(0.5)
            if ok_b is None:
                return []
            out_b.append(ok_b)
        return out_b

    # =========================================================================
    # SOURCE 2: 3dcodeverse/3dcodeverse-2m :: blender_coding_agent
    # =========================================================================
    log("=== Source 2: 3dcodeverse-2m :: blender_coding_agent ===")
    bca_text_map = {}
    for f in list_cv_parquets("blender_coding_agent/blender_coding_agent_llamafactory_text"):
        dt = pd.read_parquet(hf_hub_download("3dcodeverse/3dcodeverse-2m", f, repo_type="dataset"))
        for r in dt.to_dict("records"):
            conv = r.get("conversations")
            if conv is not None and len(conv) >= 2:
                sc = sanitize_code(conv[-1].get("value", ""))
                if sc:
                    bca_text_map[sha(sc)] = clean_caption(conv[0].get("value", ""))

    cands_bca = []
    # Ưu tiên bca_mm (ảnh bytes nhúng sẵn), sau đó bổ sung bca_img / distill_img
    for sub, has_embedded in [
        ("blender_coding_agent/blender_coding_agent_llamafactory_mm", True),
        ("blender_coding_agent/blender_coding_agent_llamafactory_img", False),
        ("blender_coding_agent/blender_distill_llamafactory_img", False),
    ]:
        for f in list_cv_parquets(sub):
            df_b = pd.read_parquet(hf_hub_download("3dcodeverse/3dcodeverse-2m", f, repo_type="dataset"))
            for idx, r in enumerate(df_b.to_dict("records")):
                conv = r.get("conversations")
                if conv is None or len(conv) < 2:
                    continue
                code = sanitize_code(conv[-1].get("value", ""))
                if not code:
                    continue
                h = sha(code)
                if h in bench_hashes or h in seen_hashes:
                    continue
                imgs = r.get("images")
                n_im = len(imgs) if imgs is not None else 0
                if n_im == 0:
                    continue
                L_img = est_tokens("image", min(4, n_im), "", code)
                if L_img > a.max_len:
                    continue
                seen_hashes.add(h)
                cap_raw = clean_caption(conv[0].get("value", ""))
                cap = cap_raw if len(cap_raw) >= 25 else bca_text_map.get(h, "")
                cands_bca.append({
                    "key": h,
                    "factory": str(r.get("id") or f"bca_{idx}"),
                    "category": str(r.get("folder") or "agent_3d"),
                    "code": code,
                    "cap": cap,
                    "has_embedded": has_embedded,
                    "imgs_raw": list(imgs)[:4],
                    "est_len_img": L_img,
                })

    res_bca = pool.run_jobs(cands_bca, label="3dcv_agent")
    pass_bca = [c for c in cands_bca if res_bca.get(c["key"], {}).get("ok")]

    def _pack_bca(c):
        if c["has_embedded"]:
            bs = []
            for item in c["imgs_raw"]:
                raw_b = item.get("bytes") if isinstance(item, dict) else bytes(item)
                if raw_b:
                    bs.append(encode_webp_raw(raw_b, a.img_size))
        else:
            bs = fetch_hf_webp([str(x) for x in c["imgs_raw"]])
        return bs

    with concurrent.futures.ThreadPoolExecutor(max_workers=a.img_workers) as ex:
        bca_imgs_list = list(ex.map(_pack_bca, pass_bca))

    cnt_bca_img, cnt_bca_txt = 0, 0
    for c, ib in zip(pass_bca, bca_imgs_list):
        if ib:
            train_packed.append({
                "factory": c["factory"],
                "source": "3dcv_agent",
                "category": c["category"],
                "split": "train",
                "mode": "image",
                "caption": c["cap"],
                "code_clean": c["code"],
                "est_len": int(c["est_len_img"]),
                "img_bytes": ib,
            })
            cnt_bca_img += 1
        elif c["cap"]:
            L_t = est_tokens("text", 0, c["cap"], c["code"])
            if L_t <= a.max_len:
                train_packed.append({
                    "factory": c["factory"],
                    "source": "3dcv_agent",
                    "category": c["category"],
                    "split": "train",
                    "mode": "text",
                    "caption": c["cap"],
                    "code_clean": c["code"],
                    "est_len": int(L_t),
                    "img_bytes": [],
                })
                cnt_bca_txt += 1
    stats["3dcv_agent"] = {"cands": len(cands_bca), "pass": len(pass_bca), "image": cnt_bca_img, "text": cnt_bca_txt}
    log(f"Source 2 done: {stats['3dcv_agent']}")

    # =========================================================================
    # SOURCE 3: 3dcodeverse/3dcodeverse-2m :: bioinspired3d
    # =========================================================================
    log("=== Source 3: 3dcodeverse-2m :: bioinspired3d ===")
    bio_cap_map = {}
    for sub in ("bioinspired3d/bpy_structures_tex_llamafactory_text", "bioinspired3d/bpy_structures_geo_llamafactory_text"):
        for f in list_cv_parquets(sub):
            dt = pd.read_parquet(hf_hub_download("3dcodeverse/3dcodeverse-2m", f, repo_type="dataset"))
            for r in dt.to_dict("records"):
                conv = r.get("conversations")
                if conv is not None and len(conv) >= 2:
                    sc = sanitize_code(conv[-1].get("value", ""))
                    if sc:
                        h = sha(sc)
                        if h not in bio_cap_map:
                            bio_cap_map[h] = clean_caption(conv[0].get("value", ""))

    cands_bio = []
    for sub in ("bioinspired3d/bpy_structures_tex_llamafactory_img", "bioinspired3d/bpy_structures_geo_llamafactory_img"):
        for f in list_cv_parquets(sub):
            db = pd.read_parquet(hf_hub_download("3dcodeverse/3dcodeverse-2m", f, repo_type="dataset"))
            for idx, r in enumerate(db.to_dict("records")):
                conv = r.get("conversations")
                if conv is None or len(conv) < 2:
                    continue
                code = sanitize_code(conv[-1].get("value", ""))
                if not code:
                    continue
                h = sha(code)
                if h in bench_hashes or h in seen_hashes:
                    continue
                raw_imgs = r.get("images")
                imgs = [str(x) for x in raw_imgs][:4] if raw_imgs is not None and len(raw_imgs) > 0 else []
                if not imgs:
                    continue
                L_img = est_tokens("image", len(imgs), "", code)
                if L_img > a.max_len:
                    continue
                seen_hashes.add(h)
                cands_bio.append({
                    "key": h,
                    "factory": str(r.get("id") or f"bio_{idx}"),
                    "category": "bioinspired3d",
                    "code": code,
                    "cap": bio_cap_map.get(h, ""),
                    "img_paths": imgs,
                    "est_len_img": L_img,
                })

    res_bio = pool.run_jobs(cands_bio, label="3dcv_bio")
    pass_bio = [c for c in cands_bio if res_bio.get(c["key"], {}).get("ok")]
    rng.shuffle(pass_bio)
    n_bio_img = int(len(pass_bio) * 0.7)
    bio_img_cands = pass_bio[:n_bio_img]
    bio_txt_cands = pass_bio[n_bio_img:]

    with concurrent.futures.ThreadPoolExecutor(max_workers=a.img_workers) as ex:
        bio_bytes_list = list(ex.map(lambda c: fetch_hf_webp(c["img_paths"]), bio_img_cands))

    cnt_bio_img, cnt_bio_txt = 0, 0
    for c, ib in zip(bio_img_cands, bio_bytes_list):
        if ib:
            train_packed.append({
                "factory": c["factory"],
                "source": "3dcv_bio",
                "category": "bioinspired3d",
                "split": "train",
                "mode": "image",
                "caption": c["cap"],
                "code_clean": c["code"],
                "est_len": int(c["est_len_img"]),
                "img_bytes": ib,
            })
            cnt_bio_img += 1
        elif c["cap"]:
            bio_txt_cands.append(c)

    for c in bio_txt_cands:
        if not c["cap"]:
            continue
        L_t = est_tokens("text", 0, c["cap"], c["code"])
        if L_t <= a.max_len:
            train_packed.append({
                "factory": c["factory"],
                "source": "3dcv_bio",
                "category": "bioinspired3d",
                "split": "train",
                "mode": "text",
                "caption": c["cap"],
                "code_clean": c["code"],
                "est_len": int(L_t),
                "img_bytes": [],
            })
            cnt_bio_txt += 1
    stats["3dcv_bio"] = {"cands": len(cands_bio), "pass": len(pass_bio), "image": cnt_bio_img, "text": cnt_bio_txt}
    log(f"Source 3 done: {stats['3dcv_bio']}")

    # =========================================================================
    # SOURCE 4: 3dcodeverse/3dcodeverse-2m :: thingiverse/blender_5_1_2_parametric*
    # =========================================================================
    log("=== Source 4: 3dcodeverse-2m :: thingiverse_5_1_2_parametric ===")
    tv_dirs = sorted([
        f.path for f in api.list_repo_tree("3dcodeverse/3dcodeverse-2m", path_in_repo="thingiverse", recursive=False, repo_type="dataset")
        if "blender_5_1_2_parametric" in f.path
    ])
    tv_pqs = []
    for td in tv_dirs:
        tv_pqs.extend(list_cv_parquets(td))
    cands_tv = []
    for f in tv_pqs:
        dtv = pd.read_parquet(hf_hub_download("3dcodeverse/3dcodeverse-2m", f, repo_type="dataset"))
        for r in dtv.to_dict("records"):
            code = sanitize_code(r.get("code", ""))
            if not code:
                continue
            h = sha(code)
            if h in bench_hashes or h in seen_hashes:
                continue
            caps = r.get("captions")
            if isinstance(caps, str):
                try:
                    caps = json.loads(caps)
                except Exception:
                    caps = {}
            cap_raw = ""
            if isinstance(caps, dict):
                cap_raw = caps.get("instruction") or caps.get("detailed") or ""
            cap = clean_caption(cap_raw or r.get("name") or "", strip_openscad=True)
            L_img = est_tokens("image", 4, "", code)
            if L_img > a.max_len:
                continue
            seen_hashes.add(h)
            cands_tv.append({
                "key": h,
                "factory": str(r.get("key") or r.get("id")),
                "category": "thingiverse_cad",
                "code": code,
                "cap": cap,
                "tar": str(r.get("tar") or ""),
                "byte_start": int(r.get("byte_start") or 0),
                "byte_len": int(r.get("byte_len") or 0),
                "est_len_img": L_img,
            })

    res_tv = pool.run_jobs(cands_tv, label="3dcv_thingiverse")
    pass_tv = [c for c in cands_tv if res_tv.get(c["key"], {}).get("ok")]
    rng.shuffle(pass_tv)
    n_tv_img = int(len(pass_tv) * 0.6)
    tv_img_cands = pass_tv[:n_tv_img]
    tv_txt_cands = pass_tv[n_tv_img:]

    # Nhóm theo file tar: tải từng tar, đọc slice byte_start..byte_len lấy renders/view_00..03.png, rồi xóa tar ngay!
    by_tar = collections.defaultdict(list)
    for c in tv_img_cands:
        if c["tar"] and c["byte_len"] > 0:
            by_tar[c["tar"]].append(c)
        else:
            tv_txt_cands.append(c)

    cnt_tv_img = 0
    for ti, (tar_rel, grp) in enumerate(sorted(by_tar.items()), 1):
        tar_p = hf_hub_download("3dcodeverse/3dcodeverse-2m", tar_rel, repo_type="dataset", token=hf_token)
        try:
            with open(tar_p, "rb") as tf_raw:
                for c in grp:
                    tf_raw.seek(c["byte_start"])
                    chunk = tf_raw.read(c["byte_len"])
                    ib = []
                    try:
                        with tarfile.open(fileobj=io.BytesIO(chunk)) as tf:
                            vnames = sorted([
                                n for n in tf.getnames()
                                if ("/renders/view_" in n or "/view_" in n) and n.lower().endswith((".png", ".jpg", ".jpeg"))
                            ])[:4]
                            for vn in vnames:
                                mem = tf.extractfile(vn)
                                if mem is not None:
                                    ib.append(encode_webp_raw(mem.read(), a.img_size))
                    except Exception:
                        ib = []
                    if ib:
                        train_packed.append({
                            "factory": c["factory"],
                            "source": "3dcv_thingiverse",
                            "category": "thingiverse_cad",
                            "split": "train",
                            "mode": "image",
                            "caption": c["cap"],
                            "code_clean": c["code"],
                            "est_len": est_tokens("image", len(ib), "", c["code"]),
                            "img_bytes": ib,
                        })
                        cnt_tv_img += 1
                    elif c["cap"]:
                        tv_txt_cands.append(c)
        finally:
            try:
                real_t = os.path.realpath(tar_p)
                if os.path.exists(tar_p):
                    os.remove(tar_p)
                if os.path.exists(real_t) and real_t != tar_p:
                    os.remove(real_t)
            except OSError:
                pass
        if ti % 10 == 0 or ti == len(by_tar):
            log(f"  thingiverse tar {ti}/{len(by_tar)} -> image_packed={cnt_tv_img}")

    cnt_tv_txt = 0
    for c in tv_txt_cands:
        if not c["cap"]:
            continue
        L_t = est_tokens("text", 0, c["cap"], c["code"])
        if L_t <= a.max_len:
            train_packed.append({
                "factory": c["factory"],
                "source": "3dcv_thingiverse",
                "category": "thingiverse_cad",
                "split": "train",
                "mode": "text",
                "caption": c["cap"],
                "code_clean": c["code"],
                "est_len": int(L_t),
                "img_bytes": [],
            })
            cnt_tv_txt += 1
    stats["3dcv_thingiverse"] = {"cands": len(cands_tv), "pass": len(pass_tv), "image": cnt_tv_img, "text": cnt_tv_txt}
    log(f"Source 4 done: {stats['3dcv_thingiverse']}")

    # =========================================================================
    # SOURCE 5: FreedomIntelligence/BlendNet
    # =========================================================================
    log("=== Source 5: FreedomIntelligence/BlendNet ===")
    p_bn = hf_hub_download("FreedomIntelligence/BlendNet", "BlendNet.jsonl", repo_type="dataset", token=hf_token)
    cands_bn = []
    with open(p_bn, encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            code = sanitize_code(r.get("script", ""))
            if not code:
                continue
            h = sha(code)
            if h in bench_hashes or h in seen_hashes:
                continue
            cap = clean_caption(r.get("instruction") or r.get("name") or "")
            if not cap:
                continue
            L_t = est_tokens("text", 0, cap, code)
            if L_t > a.max_len:
                continue
            seen_hashes.add(h)
            cands_bn.append({
                "key": h,
                "factory": f"bn_{r.get('id') or idx}",
                "category": str(r.get("category") or "blendnet"),
                "code": code,
                "cap": cap,
                "est_len_txt": L_t,
            })

    res_bn = pool.run_jobs(cands_bn, label="blendnet_exec")
    pass_bn = [c for c in cands_bn if res_bn.get(c["key"], {}).get("ok")]

    # Chọn tối đa 1500 mẫu cân bằng theo category để render 4 góc -> image mode, phần còn lại -> text mode
    bn_ren_sel = round_robin_by_cat(pass_bn, a.blendnet_render_max, seed=42)
    bn_ren_keys = {c["key"] for c in bn_ren_sel}
    bn_txt_sel = [c for c in pass_bn if c["key"] not in bn_ren_keys]

    render_pool = BlenderWorkerPool(
        blender_path=a.blender,
        workers=a.render_workers,
        threads=1,
        max_jobs_per_worker=30,
        timeout=45,
        cache_path=None,
    )
    bn_img_bytes: dict[str, list[bytes]] = {}
    def _on_bn_render(it, r_obj, out_dir):
        if r_obj.get("ok") and out_dir and os.path.exists(out_dir):
            ib = []
            for az in (45, 135, 225, 315):
                vp = os.path.join(out_dir, f"view_{az:03d}.png")
                if os.path.exists(vp):
                    ib.append(encode_webp_file(vp, a.img_size))
            if len(ib) == 4:
                bn_img_bytes[it["key"]] = ib

    if bn_ren_sel:
        render_pool.run_jobs(bn_ren_sel, render=True, res_px=a.img_size, samples=4, use_cache=False, on_result=_on_bn_render, label="blendnet_render")

    cnt_bn_img, cnt_bn_txt = 0, 0
    for c in bn_ren_sel:
        ib = bn_img_bytes.get(c["key"])
        L_i = est_tokens("image", 4, "", c["code"])
        if ib and L_i <= a.max_len:
            train_packed.append({
                "factory": c["factory"],
                "source": "blendnet",
                "category": c["category"],
                "split": "train",
                "mode": "image",
                "caption": c["cap"],
                "code_clean": c["code"],
                "est_len": int(L_i),
                "img_bytes": ib,
            })
            cnt_bn_img += 1
        else:
            bn_txt_sel.append(c)

    for c in bn_txt_sel:
        train_packed.append({
            "factory": c["factory"],
            "source": "blendnet",
            "category": c["category"],
            "split": "train",
            "mode": "text",
            "caption": c["cap"],
            "code_clean": c["code"],
            "est_len": int(c["est_len_txt"]),
            "img_bytes": [],
        })
        cnt_bn_txt += 1
    stats["blendnet"] = {"cands": len(cands_bn), "pass": len(pass_bn), "image": cnt_bn_img, "text": cnt_bn_txt}
    log(f"Source 5 done: {stats['blendnet']}")

    # =========================================================================
    # SOURCE 6: ThomasTheMaker/BlenderCAD-Filtered (strip export_mesh.stl)
    # =========================================================================
    log("=== Source 6: ThomasTheMaker/BlenderCAD-Filtered ===")
    bc_files = sorted([
        f.path for f in api.list_repo_tree("ThomasTheMaker/BlenderCAD-Filtered", recursive=True, repo_type="dataset")
        if getattr(f, "path", "").endswith(".parquet")
    ])
    cands_bc = []
    for bf in bc_files:
        dbc = pd.read_parquet(hf_hub_download("ThomasTheMaker/BlenderCAD-Filtered", bf, repo_type="dataset", token=hf_token), columns=["input", "script", "error"])
        dbc = dbc[dbc["error"].isna() & dbc["script"].notna()]
        for idx, r in enumerate(dbc.to_dict("records")):
            code = sanitize_code(r.get("script", ""))
            if not code:
                continue
            h = sha(code)
            if h in bench_hashes or h in seen_hashes:
                continue
            cap = clean_caption(r.get("input") or "")
            if not cap:
                continue
            L_t = est_tokens("text", 0, cap, code)
            if L_t > a.max_len:
                continue
            seen_hashes.add(h)
            cands_bc.append({
                "key": h,
                "factory": f"bc_{h[:12]}",
                "category": "blendercad",
                "code": code,
                "cap": cap,
                "est_len_txt": L_t,
            })

    res_bc = pool.run_jobs(cands_bc, label="blendercad_exec")
    pass_bc = [c for c in cands_bc if res_bc.get(c["key"], {}).get("ok")]
    rng.shuffle(pass_bc)
    bc_ren_sel = pass_bc[: min(a.blendercad_render_max, len(pass_bc))]
    bc_ren_keys = {c["key"] for c in bc_ren_sel}
    bc_txt_sel = [c for c in pass_bc if c["key"] not in bc_ren_keys]

    bc_img_bytes: dict[str, list[bytes]] = {}
    def _on_bc_render(it, r_obj, out_dir):
        if r_obj.get("ok") and out_dir and os.path.exists(out_dir):
            ib = []
            for az in (45, 135, 225, 315):
                vp = os.path.join(out_dir, f"view_{az:03d}.png")
                if os.path.exists(vp):
                    ib.append(encode_webp_file(vp, a.img_size))
            if len(ib) == 4:
                bc_img_bytes[it["key"]] = ib

    if bc_ren_sel:
        render_pool.run_jobs(bc_ren_sel, render=True, res_px=a.img_size, samples=4, use_cache=False, on_result=_on_bc_render, label="blendercad_render")

    cnt_bc_img, cnt_bc_txt = 0, 0
    for c in bc_ren_sel:
        ib = bc_img_bytes.get(c["key"])
        L_i = est_tokens("image", 4, "", c["code"])
        if ib and L_i <= a.max_len:
            train_packed.append({
                "factory": c["factory"],
                "source": "blendercad",
                "category": "blendercad",
                "split": "train",
                "mode": "image",
                "caption": c["cap"],
                "code_clean": c["code"],
                "est_len": int(L_i),
                "img_bytes": ib,
            })
            cnt_bc_img += 1
        else:
            bc_txt_sel.append(c)

    for c in bc_txt_sel:
        train_packed.append({
            "factory": c["factory"],
            "source": "blendercad",
            "category": "blendercad",
            "split": "train",
            "mode": "text",
            "caption": c["cap"],
            "code_clean": c["code"],
            "est_len": int(c["est_len_txt"]),
            "img_bytes": [],
        })
        cnt_bc_txt += 1
    stats["blendercad"] = {"cands": len(cands_bc), "pass": len(pass_bc), "image": cnt_bc_img, "text": cnt_bc_txt}
    log(f"Source 6 done: {stats['blendercad']}")

    # =========================================================================
    # SOURCE 7: gunduzcagri/ReGeZen-dLLM-Code-Blender-TR
    # =========================================================================
    log("=== Source 7: ReGeZen (en + blender_exec + import bpy) ===")
    cands_rg = []
    for fn in ("train_v2_polish.jsonl", "train_v2.jsonl"):
        if len(cands_rg) >= a.regezen_max:
            break
        prg = hf_hub_download("gunduzcagri/ReGeZen-dLLM-Code-Blender-TR", fn, repo_type="dataset", token=hf_token)
        with open(prg, encoding="utf-8", errors="replace") as f:
            for line in f:
                if len(cands_rg) >= a.regezen_max:
                    break
                if not line.strip():
                    continue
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
                code = sanitize_code(ans)
                if not code:
                    continue
                h = sha(code)
                if h in bench_hashes or h in seen_hashes:
                    continue
                user_msg = ""
                for m in msgs[:-1]:
                    if m.get("role") == "user":
                        user_msg = clean_caption(m.get("content", ""))
                if not user_msg:
                    continue
                L_t = est_tokens("text", 0, user_msg, code)
                if L_t > a.max_len:
                    continue
                seen_hashes.add(h)
                cands_rg.append({
                    "key": h,
                    "factory": f"rg_{r.get('id') or h[:12]}",
                    "category": str(r.get("category") or "regezen"),
                    "code": code,
                    "cap": user_msg,
                    "est_len_txt": L_t,
                })
        try:
            real_r = os.path.realpath(prg)
            if os.path.exists(prg): os.remove(prg)
            if os.path.exists(real_r) and real_r != prg: os.remove(real_r)
        except OSError:
            pass

    if cands_rg:
        res_rg = pool.run_jobs(cands_rg, label="regezen_exec")
        pass_rg = [c for c in cands_rg if res_rg.get(c["key"], {}).get("ok")]
        for c in pass_rg:
            train_packed.append({
                "factory": c["factory"],
                "source": "regezen",
                "category": c["category"],
                "split": "train",
                "mode": "text",
                "caption": c["cap"],
                "code_clean": c["code"],
                "est_len": int(c["est_len_txt"]),
                "img_bytes": [],
            })
        stats["regezen"] = {"cands": len(cands_rg), "pass": len(pass_rg), "image": 0, "text": len(pass_rg)}
    else:
        stats["regezen"] = {"cands": 0, "pass": 0, "image": 0, "text": 0}
    log(f"Source 7 done: {stats['regezen']}")

    # =========================================================================
    # SOURCE 8: BinjieW/3DCodeEdit (sources) & MaxRondelli/BlenderRAG
    # =========================================================================
    log("=== Source 8: 3DCodeEdit (sources) & BlenderRAG ===")
    cands_misc = []
    ds_ed = load_dataset("BinjieW/3DCodeEdit", "sources", split="test")
    for idx, r in enumerate(ds_ed):
        code = sanitize_code(r.get("program", ""))
        if not code:
            continue
        h = sha(code)
        if h in bench_hashes or h in seen_hashes:
            continue
        cap = clean_caption(r.get("description") or r.get("name") or "")
        L_i = est_tokens("image", 4, "", code)
        if L_i <= a.max_len:
            seen_hashes.add(h)
            cands_misc.append({
                "key": h, "factory": f"3dce_{r.get('source_id') or idx}",
                "source": "3dcodeedit", "category": str(r.get("category") or "3dcodeedit"),
                "code": code, "cap": cap, "est_len_img": L_i,
            })

    ds_br = load_dataset("MaxRondelli/BlenderRAG")
    for sp in ds_br:
        for idx, r in enumerate(ds_br[sp]):
            code = sanitize_code(r.get("code", ""))
            if not code:
                continue
            h = sha(code)
            if h in bench_hashes or h in seen_hashes:
                continue
            cap = clean_caption(r.get("description") or r.get("name") or "")
            L_i = est_tokens("image", 4, "", code)
            if L_i <= a.max_len:
                seen_hashes.add(h)
                cands_misc.append({
                    "key": h, "factory": f"brag_{sp}_{r.get('name') or idx}",
                    "source": "blenderrag", "category": str(r.get("scene") or "blenderrag"),
                    "code": code, "cap": cap, "est_len_img": L_i,
                })

    res_misc = pool.run_jobs(cands_misc, label="misc_exec")
    pass_misc = [c for c in cands_misc if res_misc.get(c["key"], {}).get("ok")]
    misc_imgs: dict[str, list[bytes]] = {}
    def _on_misc_render(it, r_obj, out_dir):
        if r_obj.get("ok") and out_dir and os.path.exists(out_dir):
            ib = [encode_webp_file(os.path.join(out_dir, f"view_{az:03d}.png"), a.img_size)
                  for az in (45, 135, 225, 315) if os.path.exists(os.path.join(out_dir, f"view_{az:03d}.png"))]
            if len(ib) == 4:
                misc_imgs[it["key"]] = ib

    if pass_misc:
        render_pool.run_jobs(pass_misc, render=True, res_px=a.img_size, samples=4, use_cache=False, on_result=_on_misc_render, label="misc_render")
    cnt_m_img, cnt_m_txt = 0, 0
    for c in pass_misc:
        ib = misc_imgs.get(c["key"])
        if ib:
            train_packed.append({
                "factory": c["factory"], "source": c["source"], "category": c["category"],
                "split": "train", "mode": "image", "caption": c["cap"],
                "code_clean": c["code"], "est_len": int(c["est_len_img"]), "img_bytes": ib,
            })
            cnt_m_img += 1
        elif c["cap"]:
            L_t = est_tokens("text", 0, c["cap"], c["code"])
            if L_t <= a.max_len:
                train_packed.append({
                    "factory": c["factory"], "source": c["source"], "category": c["category"],
                    "split": "train", "mode": "text", "caption": c["cap"],
                    "code_clean": c["code"], "est_len": int(L_t), "img_bytes": [],
                })
                cnt_m_txt += 1
    stats["misc_edit_rag"] = {"cands": len(cands_misc), "pass": len(pass_misc), "image": cnt_m_img, "text": cnt_m_txt}
    log(f"Source 8 done: {stats['misc_edit_rag']}")

    # =========================================================================
    # ĐÓNG GÓI SHARDED PARQUET + METADATA
    # =========================================================================
    pool.save_cache()
    rng.shuffle(train_packed)
    all_rows = eval_packed + train_packed

    shard_files = []
    total_mb = 0.0
    for si, off in enumerate(range(0, len(all_rows), a.shard_size)):
        chunk = all_rows[off : off + a.shard_size]
        sf_name = f"part_{si:03d}.parquet"
        sf_path = os.path.join(shards_dir, sf_name)
        pd.DataFrame(chunk).to_parquet(sf_path, index=False)
        mb = os.path.getsize(sf_path) / 1e6
        total_mb += mb
        shard_files.append({"file": sf_name, "rows": len(chunk), "mb": round(mb, 2)})

    lens_sorted = sorted(r["est_len"] for r in train_packed)
    n_tr = len(train_packed)
    n_img_tot = sum(1 for r in train_packed if r["mode"] == "image")
    n_txt_tot = sum(1 for r in train_packed if r["mode"] == "text")
    cats_all = sorted({r["category"] for r in all_rows})

    meta_out = {
        "version": "v2",
        "tokenizer": a.tokenizer,
        "img_size": a.img_size,
        "max_len": a.max_len,
        "n_train": n_tr,
        "n_eval": len(eval_packed),
        "n_train_image": n_img_tot,
        "n_train_text": n_txt_tot,
        "n_categories": len(cats_all),
        "heldout_categories": sorted(held_cats),
        "eval_ids": eval_ids,
        "tok_stats": {
            "min": lens_sorted[0] if lens_sorted else 0,
            "p50": lens_sorted[n_tr // 2] if lens_sorted else 0,
            "p95": lens_sorted[int(n_tr * 0.95)] if lens_sorted else 0,
            "max": lens_sorted[-1] if lens_sorted else 0,
        },
        "sources": stats,
        "shards": shard_files,
        "total_mb": round(total_mb, 2),
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(a.out_dir, "prep_v2_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2, ensure_ascii=False)
    log(
        f"PREP_DONE train={n_tr} (img={n_img_tot}, txt={n_txt_tot}) eval={len(eval_packed)} "
        f"shards={len(shard_files)} ({total_mb:.1f} MB, {time.time() - t0:.0f}s)"
    )


if __name__ == "__main__":
    main()
