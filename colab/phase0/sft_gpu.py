"""SFT VLM (mặc định Qwen/Qwen3.5-9B, ảnh + chữ -> code Blender 5.0), tối ưu cho A100.

Tối ưu hệ thống & thuật toán:
- Nạp trực tiếp từ 1 file Parquet đóng gói sẵn (`--packed-parquet`) trong ~2 giây (không tải ảnh lẻ / lọc Blender trên GPU).
- Hỗ trợ bf16 LoRA thuần trên A100 (>= 36 GB) cho model <= 9B (tránh sai số lượng tử trên Gated DeltaNet của Qwen3.5).
- Bật HF Hub Kernels (`use_kernels=True` cho causal-conv1d / flash-linear-attention) + Liger Kernel (`apply_liger_kernel_to_qwen3_5` / `gemma4`).
- LoRA theo "LoRA Without Regret" + rsLoRA (`r=64, a=128, use_rslora=True`): target tất cả linear layers của LLM (kể cả Gated DeltaNet) + multimodal projector (`visual.merger`), giữ frozen ViT encoder.
- Lịch LR `wsd` (Warmup-Stable-Decay) để dễ nối Stage 2 / RFT; `tf32=True`, `prediction_loss_only=True`, `SFTCollator` 1× processor, `num_workers=4`, `DynamicTokenBatchSampler`.
"""

import argparse
import collections
import hashlib
import importlib.metadata
import inspect
import io
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

REPO = "YipengGao/3DCodeBench"
GH_RAW = "https://raw.githubusercontent.com/gaoypeng/3dcodebench/main/prompts/"
IMG_NAMES = ["Image_005.webp", "Image_015.webp", "Image_025.webp", "Image_035.webp"]
MODEL = "Qwen/Qwen3.5-9B"
DEFAULT_PACKED = "/content/t2a/cache_in/sft_3dcodedata_qwen35.parquet"
HERE = os.path.dirname(os.path.abspath(__file__))


def log(msg):
    print(f"[sft {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_factory(name: str) -> tuple[str, int | None]:
    """Tách (category chuẩn hóa, seed). Ví dụ 'TreeFactory_005' -> ('Tree', 5), 'AgaveMonocotFactory' -> ('AgaveMonocot', None)."""
    m = re.match(r"^(.*?)_(?:seed)?(\d+)$", str(name))
    if m:
        base, seed = m.group(1), int(m.group(2))
    else:
        base, seed = str(name), None
    cat = re.sub(r"Factory$", "", base)
    return cat, seed


def is_heldout(cat, frac):
    return int(hashlib.md5(cat.encode()).hexdigest(), 16) % 1000 < frac * 1000


def norm_code(code: str) -> str:
    return str(code).replace("\r\n", "\n").strip() + "\n"


def load_prompts(cache_dir: str) -> dict[str, str]:
    pdir = os.path.join(cache_dir, "prompts")
    os.makedirs(pdir, exist_ok=True)
    out = {}
    for key, fname in (("image", "image_to_3d_system_prompt.txt"), ("text", "text_to_3d_system_prompt.txt")):
        dst = os.path.join(pdir, fname)
        if not os.path.exists(dst):
            urllib.request.urlretrieve(GH_RAW + fname, dst)
        with open(dst, encoding="utf-8") as f:
            out[key] = f.read()
    return out


def build_user_prompt(mode: str, view_names: list[str], caption: str) -> str:
    if mode == "text":
        return caption
    vlist = ", ".join(n.replace(".webp", ".png") for n in view_names)
    return (
        "Reconstruct the object shown in the following reference image(s) as a Blender 5.0 Python script. "
        f"Treat all images as views of the SAME object.\n\n[reference images: {vlist}]"
    )


def render_template(processor, msgs, add_generation_prompt=False) -> str:
    try:
        s = processor.apply_chat_template(
            msgs, add_generation_prompt=add_generation_prompt, enable_thinking=False, tokenize=False
        )
    except TypeError:
        s = processor.apply_chat_template(
            msgs, add_generation_prompt=add_generation_prompt, tokenize=False
        )
    return s if add_generation_prompt else s.strip()


def make_msgs(sysp: dict[str, str], mode: str, view_names: list[str], caption: str, code_clean: str, img_placeholders: int):
    if mode == "text":
        u_content = [{"type": "text", "text": build_user_prompt("text", [], caption)}]
    else:
        u_content = [{"type": "image"}] * img_placeholders + [
            {"type": "text", "text": build_user_prompt("image", view_names, "")}
        ]
    return [
        {"role": "system", "content": [{"type": "text", "text": sysp[mode]}]},
        {"role": "user", "content": u_content},
        {"role": "assistant", "content": [{"type": "text", "text": code_clean}]},
    ]


def configure_vision_processor(processor, img_tokens: int = 280):
    ip = getattr(processor, "image_processor", None)
    if ip is None:
        return
    if hasattr(ip, "max_soft_tokens"):
        ip.max_soft_tokens = img_tokens
    else:
        min_px, max_px = 128 * 32 * 32, 256 * 32 * 32
        sz = getattr(ip, "size", None)
        if isinstance(sz, dict):
            ip.size = {"shortest_edge": min_px, "longest_edge": max_px}
        elif sz is not None and hasattr(sz, "longest_edge"):
            sz.shortest_edge = min_px
            sz.longest_edge = max_px
        if getattr(ip, "min_pixels", None) is not None:
            ip.min_pixels = min_px
        if getattr(ip, "max_pixels", None) is not None:
            ip.max_pixels = max_px


def compute_response_marker(processor, tok) -> list[int]:
    """Lấy chuỗi token kết thúc phần generation prompt (hỗ trợ cả Qwen3.5 `<|im_start|>assistant` và Gemma 4 `<|turn>model`)."""
    dummy = [{"role": "user", "content": [{"type": "text", "text": "HELLO_MARKER_XYZ"}]}]
    p_full = render_template(processor, dummy, add_generation_prompt=True)
    tail = None
    for anchor in ("<|im_start|>assistant", "<|turn>model", "<|turn>"):
        idx = p_full.rfind(anchor)
        if idx != -1:
            tail = p_full[idx:]
            break
    if tail is None:
        tail = "<|im_start|>assistant\n"
    ids = tok.encode(tail, add_special_tokens=False)
    if not ids:
        raise ValueError(f"Không mã hóa được marker từ tail={tail!r}")
    return ids


def collect_special_ids(processor, tok, model_cfg=None) -> list[int]:
    ids = {tok.pad_token_id}
    for obj in (processor, model_cfg):
        if obj is None:
            continue
        for attr in ("boi_token_id", "image_token_id", "eoi_token_id", "vision_start_token_id", "vision_end_token_id"):
            v = getattr(obj, attr, None)
            if isinstance(v, int):
                ids.add(v)
    for tstr in ("<|image_pad|>", "<|vision_start|>", "<|vision_end|>"):
        tid = tok.convert_tokens_to_ids(tstr)
        if isinstance(tid, int) and tid != tok.unk_token_id:
            ids.add(tid)
    return sorted(i for i in ids if i is not None)


def pick_caption(row: dict) -> str:
    c1 = str(row.get("caption_object") or "").strip()
    c2 = str(row.get("caption_create_3D_object") or "").strip()
    if c1 and c2:
        idx = int(hashlib.md5(row["factory"].encode()).hexdigest(), 16) % 2
        return c1 if idx == 0 else c2
    return c1 or c2


class SFTCollator:
    """Data collator picklable: nhận đường dẫn ảnh hoặc bytes ảnh (từ packed Parquet), gọi processor đúng 1 lần/batch."""

    def __init__(self, processor, sysp: dict[str, str], marker: list[int], special: list[int], view_drop_prob: float, seed: int):
        self.processor = processor
        self.tok = processor.tokenizer
        self.sysp = sysp
        self.marker = list(marker)
        self.special = list(special)
        self.view_drop_prob = view_drop_prob
        self.seed = seed
        self._rng = None

    def _get_rng(self):
        if self._rng is None:
            self._rng = random.Random(self.seed + os.getpid())
        return self._rng

    def __call__(self, examples):
        from PIL import Image

        rng = self._get_rng()
        texts, batch_imgs = [], []
        has_img = False
        for e in examples:
            raw_imgs = e.get("img_bytes") if e.get("img_bytes") else e.get("images")
            if e["mode"] == "text" or not raw_imgs:
                msgs = make_msgs(self.sysp, "text", [], e["caption"], e["code_clean"], 0)
                texts.append(render_template(self.processor, msgs, add_generation_prompt=False))
                batch_imgs.append([])
            else:
                has_img = True
                pairs = list(zip(IMG_NAMES, raw_imgs))
                if len(pairs) > 1 and e["is_train"] and self.view_drop_prob > 0 and rng.random() < self.view_drop_prob:
                    k = min(rng.choice([1, 2]), len(pairs) - 1)
                    idxs = sorted(rng.sample(range(len(pairs)), k))
                    pairs = [pairs[idx] for idx in idxs]
                vnames = [vn for vn, _ in pairs]
                imgs = []
                for _, src in pairs:
                    if isinstance(src, (bytes, bytearray, memoryview)):
                        with Image.open(io.BytesIO(bytes(src))) as im:
                            imgs.append(im.convert("RGB"))
                    else:
                        with Image.open(src) as im:
                            imgs.append(im.convert("RGB"))
                msgs = make_msgs(self.sysp, "image", vnames, "", e["code_clean"], len(imgs))
                texts.append(render_template(self.processor, msgs, add_generation_prompt=False))
                batch_imgs.append(imgs)

        if has_img and all(batch_imgs):
            batch = self.processor(text=texts, images=batch_imgs, return_tensors="pt", padding=True)
        elif not has_img:
            batch = self.processor(text=texts, return_tensors="pt", padding=True)
        else:
            raise RuntimeError("Không hỗ trợ trộn image và text trong cùng 1 micro-batch")

        labels = batch["input_ids"].clone()
        m = len(self.marker)
        for row in labels:
            ids = row.tolist()
            end = next((i + m for i in range(len(ids) - m, -1, -1) if ids[i : i + m] == self.marker), None)
            if end is None:
                raise ValueError(f"Không tìm thấy marker {self.marker} trong mẫu")
            row[:end] = -100
        for sid in self.special:
            labels[labels == sid] = -100
        batch["labels"] = labels
        return batch


class DynamicTokenBatchSampler:
    """Gom batch cùng modality (image/text) và độ dài gần nhau theo ngân sách token (deterministic khi resume)."""

    def __init__(self, modes: list[str], lengths: list[int], max_tokens: int, max_batch_size: int = 4, seed: int = 42):
        assert len(modes) == len(lengths)
        by_mode = collections.defaultdict(list)
        for idx, md in enumerate(modes):
            by_mode[md].append(idx)

        batches = []
        for md in sorted(by_mode):
            idxs = sorted(by_mode[md], key=lambda i: lengths[i])
            cur, cur_max = [], 0
            for i in idxs:
                L = lengths[i]
                if not cur:
                    cur, cur_max = [i], L
                else:
                    new_max = max(cur_max, L)
                    if len(cur) < max_batch_size and new_max * (len(cur) + 1) <= max_tokens:
                        cur.append(i)
                        cur_max = new_max
                    else:
                        batches.append(cur)
                        cur, cur_max = [i], L
            if cur:
                batches.append(cur)

        random.Random(seed).shuffle(batches)
        self.batches = batches

    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)


def select_data(a, cache_dir: str, hf_token: str | None):
    import pandas as pd
    from huggingface_hub import hf_hub_download

    pq = hf_hub_download(REPO, "3DCodeData/data/train.parquet", repo_type="dataset", local_dir=cache_dir, token=hf_token)
    df = pd.read_parquet(pq, columns=["factory", "code_geo", "caption_object", "caption_create_3D_object"]).dropna(
        subset=["factory", "code_geo"]
    )
    parsed = df["factory"].map(parse_factory)
    df["category"] = parsed.map(lambda x: x[0])
    df["seed"] = parsed.map(lambda x: x[1])
    df["code_clean"] = df["code_geo"].map(norm_code)
    df["code_hash"] = df["code_clean"].map(lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest())

    # Loại bỏ mọi mẫu seed 0, mẫu *Factory (seed=None), và mẫu có code_hash trùng với chúng
    bench_hashes = set(df.loc[df["seed"].isna() | (df["seed"] == 0), "code_hash"])
    df = df[df["seed"].notna() & (df["seed"] != 0) & (~df["code_hash"].isin(bench_hashes))]
    df = df.drop_duplicates(subset=["code_hash"], keep="first").reset_index(drop=True)

    # Nếu đang resume và có split.json cũ -> khôi phục đúng thứ tự mẫu để Trainer skip batch chính xác
    if getattr(a, "resume", ""):
        candidates = [
            os.path.join(a.resume, "split.json"),
            os.path.join(os.path.dirname(a.resume.rstrip("/\\")), "split.json"),
            os.path.join(a.out, "split.json"),
        ]
        sp_path = next((p for p in candidates if os.path.exists(p)), None)
        if sp_path:
            with open(sp_path, encoding="utf-8") as f:
                sp = json.load(f)
            by_id = df.set_index("factory").to_dict("index")
            t_modes = sp.get("train_modes") or ["image"] * len(sp["train_ids"])
            tr_rows = []
            for fid, md in zip(sp["train_ids"], t_modes):
                if fid not in by_id:
                    raise RuntimeError(f"Resume: thiếu mẫu '{fid}' trong train.parquet")
                r = dict(by_id[fid], factory=fid, mode=md)
                r["caption"] = pick_caption(r)
                tr_rows.append(r)
            ev_rows = []
            for fid in sp["eval_ids"]:
                if fid in by_id:
                    r = dict(by_id[fid], factory=fid, mode="image")
                    r["caption"] = pick_caption(r)
                    ev_rows.append(r)
            log(f"khôi phục split từ {sp_path}: train {len(tr_rows)}, eval {len(ev_rows)}")
            return tr_rows, ev_rows, sp.get("heldout_categories", []), df["category"].nunique(), True
        log("WARN --resume nhưng không tìm thấy split.json, sẽ tạo split mới (cẩn thận lệch batch!)")

    cats = sorted(df["category"].unique())
    held = [c for c in cats if is_heldout(c, a.heldout_frac)]
    tr_pool = (
        df[~df["category"].isin(held)]
        .sample(frac=1.0, random_state=0)
        .groupby("category")
        .head(a.per_category)
        .sample(frac=1.0, random_state=1)
    )
    ev_pool = (
        df[df["category"].isin(held)]
        .sample(frac=1.0, random_state=2)
        .groupby("category")
        .head(4)
        .sample(frac=1.0, random_state=3)
    )

    def to_recs(sub, is_train):
        out = []
        for r in sub.to_dict("records"):
            cap = pick_caption(r)
            use_txt = is_train and a.text_frac > 0 and bool(cap) and (
                int(hashlib.md5(f"mode:{r['factory']}".encode()).hexdigest(), 16) % 1000 < a.text_frac * 1000
            )
            r["caption"] = cap
            r["mode"] = "text" if use_txt else "image"
            out.append(r)
        return out

    tr_rows, ev_rows = to_recs(tr_pool, True), to_recs(ev_pool, False)
    log(f"{len(cats)} category chuẩn hóa, held-out {len(held)}; pool train {len(tr_rows)}, eval {len(ev_rows)}")
    return tr_rows, ev_rows, held, len(cats), False


def load_packed_parquet(path: str, n_train: int, n_eval: int, resume_split_path: str = ""):
    import pandas as pd

    t0 = time.time()
    df = pd.read_parquet(path)
    recs = df.to_dict("records")
    for r in recs:
        ib = r.get("img_bytes")
        r["img_bytes"] = [bytes(x) for x in ib] if ib is not None and len(ib) > 0 else []
        r["images"] = []

    if resume_split_path and os.path.exists(resume_split_path):
        with open(resume_split_path, encoding="utf-8") as f:
            sp = json.load(f)
        by_id = {r["factory"]: r for r in recs}
        t_modes = sp.get("train_modes") or ["image"] * len(sp["train_ids"])
        tr = [dict(by_id[fid], mode=md) for fid, md in zip(sp["train_ids"], t_modes) if fid in by_id]
        ev = [dict(by_id[fid], mode="image") for fid in sp["eval_ids"] if fid in by_id]
        held = sp.get("heldout_categories", sorted({r["category"] for r in ev}))
        log(f"nạp packed Parquet ({time.time() - t0:.1f}s) theo split resume: train {len(tr)}, eval {len(ev)}")
        return tr, ev, held, int(sp.get("n_categories", 212)), True

    tr_all = [r for r in recs if r["split"] == "train"]
    ev_all = [r for r in recs if r["split"] == "eval"]
    tr = tr_all if n_train <= 0 else tr_all[:n_train]
    ev = ev_all if n_eval <= 0 else ev_all[:n_eval]
    meta_cands = [
        os.path.join(path, "prep_v2_meta.json"),
        os.path.join(path, "prep_meta.json"),
        os.path.join(os.path.dirname(path.rstrip("/\\")), "prep_v2_meta.json"),
        os.path.join(os.path.dirname(path.rstrip("/\\")), "prep_meta.json"),
    ]
    meta_p = next((p for p in meta_cands if os.path.exists(p)), "")
    if meta_p:
        with open(meta_p, encoding="utf-8") as f:
            meta = json.load(f)
        held = meta.get("heldout_categories", [])
        n_cats = int(meta.get("n_categories", 212))
    else:
        held = sorted({r["category"] for r in ev})
        n_cats = len({r["category"] for r in recs})
    log(f"nạp packed Parquet {os.path.basename(path)} ({time.time() - t0:.1f}s): train {len(tr)}, eval {len(ev)}")
    return tr, ev, held, n_cats, False


def filter_executable(rows, cache_dir: str, work_dir: str, blender_path: str):
    """Lọc mẫu chạy được (ok=True, tris>0) trên Blender 5.0; tự nạp cache sẵn có ở cache_in/resume nếu có."""
    cache_path = os.path.join(cache_dir, "exec_ok.json")
    exec_map = {}
    for seed_p in (
        cache_path,
        "/content/t2a/cache_in/exec_ok.json",
        "/content/t2a/resume/exec_ok.json",
    ):
        if os.path.exists(seed_p):
            with open(seed_p, encoding="utf-8") as f:
                exec_map.update(json.load(f))
    if exec_map and not os.path.exists(cache_path):
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(exec_map, f)

    todo = [r for r in rows if r["factory"] not in exec_map]
    if todo and not os.path.exists(blender_path):
        if len(exec_map) >= 500:
            log(f"WARN exec-filter: không có Blender tại {blender_path}, bỏ qua {len(todo)} mẫu chưa có trong exec_ok.json (dùng cache {len(exec_map)} mẫu)")
            todo = []
        else:
            raise FileNotFoundError(f"--exec-filter cần Blender tại {blender_path} (còn {len(todo)} mẫu chưa có trong exec_ok.json)")
    if todo:
        tmp_dir = os.path.join(work_dir, "exec_filter_tmp")
        os.makedirs(tmp_dir, exist_ok=True)
        man_path = os.path.join(tmp_dir, "manifest.jsonl")
        jobs = []
        with open(man_path, "w", encoding="utf-8") as mf:
            for r in todo:
                d = os.path.join(tmp_dir, r["factory"])
                os.makedirs(d, exist_ok=True)
                cp = os.path.join(d, "script.py")
                with open(cp, "w", encoding="utf-8") as sf:
                    sf.write(r["code_clean"])
                out_d = os.path.join(d, "out")
                jobs.append((r["factory"], out_d))
                mf.write(json.dumps({"code_path": cp, "out_dir": out_d}) + "\n")
        cmd = [
            sys.executable,
            os.path.join(HERE, "exec_runner.py"),
            "--blender",
            blender_path,
            "--manifest",
            man_path,
            "--timeout",
            "60",
            "--threads",
            "1",
            "--label",
            "sft exec",
        ]
        subprocess.run(cmd, check=True)
        for fid, out_d in jobs:
            rj = os.path.join(out_d, "result.json")
            ok = False
            if os.path.exists(rj):
                with open(rj, encoding="utf-8") as f:
                    ok = bool(json.load(f).get("ok"))
            exec_map[fid] = ok
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(exec_map, f)
        shutil.rmtree(tmp_dir, ignore_errors=True)

    active_out = os.environ.get("T2A_ACTIVE_OUT", "")
    if active_out and os.path.exists(cache_path):
        dst_exec = os.path.join(active_out, "exec_ok.json")
        if os.path.abspath(cache_path) != os.path.abspath(dst_exec):
            os.makedirs(active_out, exist_ok=True)
            shutil.copy(cache_path, dst_exec)

    kept = [r for r in rows if exec_map.get(r["factory"], False)]
    log(f"exec-filter: giữ {len(kept)}/{len(rows)} mẫu chạy được trên Blender 5.0")
    return kept


def fetch_images(rows, data_dir: str, hf_token: str | None, workers=12, strict=False):
    from huggingface_hub import hf_hub_download

    img_rows = [r for r in rows if r["mode"] == "image"]
    t_img = time.time()
    lock = threading.Lock()
    prog = {"done": 0, "fail": 0}

    def one(r):
        local_paths = [os.path.join(data_dir, "3DCodeData", r["factory"], "renders", n) for n in IMG_NAMES]
        if all(os.path.exists(p) for p in local_paths):
            res = local_paths
        else:
            res = None
            for k in range(5):
                try:
                    res = [
                        hf_hub_download(
                            REPO,
                            f"3DCodeData/{r['factory']}/renders/{n}",
                            repo_type="dataset",
                            local_dir=data_dir,
                            token=hf_token,
                        )
                        for n in IMG_NAMES
                    ]
                    break
                except Exception as e:
                    if "404" in str(e) or "EntryNotFound" in type(e).__name__:
                        break
                    time.sleep(min(180, 10 * 2**k))
        with lock:
            prog["done"] += 1
            if res is None:
                prog["fail"] += 1
            if prog["done"] % 200 == 0 or prog["done"] == len(img_rows):
                log(f"tải ảnh {prog['done']}/{len(img_rows)} ({time.time() - t_img:.0f}s), lỗi {prog['fail']}")
        return res

    paths_map = {}
    if img_rows:
        with ThreadPoolExecutor(workers) as ex:
            results = list(ex.map(one, img_rows))
        for r, p in zip(img_rows, results):
            if p is None and strict:
                raise RuntimeError(f"Resume strict: không tải được ảnh cho {r['factory']}")
            if p is not None:
                paths_map[r["factory"]] = p

    out = []
    for r in rows:
        if r["mode"] == "text":
            out.append(dict(r, images=[]))
        elif r["factory"] in paths_map:
            out.append(dict(r, images=paths_map[r["factory"]]))
    return out


def _get_liger_fn(model_name: str):
    try:
        from liger_kernel import transformers as lt

        m = model_name.lower()
        if "qwen3.5" in m or "qwen3_5" in m:
            cands = ("apply_liger_kernel_to_qwen3_5", "apply_liger_kernel_to_qwen3_5_vl", "apply_liger_kernel_to_qwen2_5_vl")
        else:
            cands = ("apply_liger_kernel_to_gemma4", "apply_liger_kernel_to_gemma4_text")
        for name in cands:
            fn = getattr(lt, name, None)
            if fn is not None:
                return name, fn
    except Exception:
        pass
    return None, None


def patch_liger_before_load(want_liger: bool, model_name: str) -> tuple[bool, str]:
    if not want_liger:
        return False, "disabled"
    name, fn = _get_liger_fn(model_name)
    if fn is None:
        return False, "no_patch"
    sig = inspect.signature(fn)
    mp = sig.parameters.get("model")
    if mp is not None and mp.default is inspect.Parameter.empty:
        return False, f"defer:{name}"
    try:
        fn()
        try:
            from dataclasses import dataclass
            from liger_kernel.transformers.model import qwen3_5 as _lq
            from transformers import modeling_outputs as _mo
            from transformers.utils import ModelOutput

            for _cn in ("MultimodalBaseModelOutputWithPast", "BaseModelOutputWithPast"):
                _cls = getattr(_mo, _cn, None)
                if _cls is not None and not hasattr(_cls, "rope_deltas"):
                    _cls.rope_deltas = None
            if getattr(_lq, "LigerQwen3_5CausalLMOutputWithPast", None) is None:

                @dataclass
                class _CompatQwen35Output(ModelOutput):
                    loss: object = None
                    logits: object = None
                    past_key_values: object = None
                    hidden_states: object = None
                    attentions: object = None
                    rope_deltas: object = None
                    token_accuracy: object = None
                    predicted_tokens: object = None

                _lq.LigerQwen3_5CausalLMOutputWithPast = _CompatQwen35Output
        except Exception:
            pass
        return True, f"pre:{name}"
    except Exception as e:
        return False, f"err:{type(e).__name__}:{str(e)[:120]}"


def patch_liger_after_load(model, model_name: str, pre_status: str) -> tuple[bool, str]:
    if pre_status.startswith("pre:"):
        active, _ = check_liger_active(model)
        if active:
            return True, pre_status
        name, fn = _get_liger_fn(model_name)
        if fn is not None and "model" in inspect.signature(fn).parameters:
            try:
                fn(model=model)
                return True, f"post:{name}"
            except Exception as e:
                return False, f"err:{type(e).__name__}:{str(e)[:120]}"
        return False, f"{pre_status}:inactive"
    if not pre_status.startswith("defer:"):
        return False, pre_status
    _, fn = _get_liger_fn(model_name)
    if fn is None:
        return False, "no_fn"
    try:
        fn(model=model)
        return True, pre_status.replace("defer:", "post:")
    except Exception as e:
        return False, f"err:{type(e).__name__}:{str(e)[:120]}"


def check_liger_active(model) -> tuple[bool, str]:
    try:
        ver = importlib.metadata.version("liger-kernel")
    except Exception:
        return False, "not_installed"
    hits = [
        type(m).__name__
        for m in model.modules()
        if "liger" in type(m).__name__.lower() or "liger" in getattr(type(m), "__module__", "").lower()
    ]
    if not hits:
        hits = [
            name
            for name, m in model.named_modules()
            if "liger" in getattr(getattr(m, "forward", None), "__module__", "").lower()
        ]
    return bool(hits), f"v={ver}, mod_hits={len(hits)}"


def find_target_linear_names(model, include_projector: bool = True) -> list[str]:
    """Tìm toàn bộ nn.Linear trong LLM (kể cả Gated DeltaNet) + multimodal projector; loại bỏ ViT encoder & lm_head."""
    import torch

    targets = []
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        low = name.lower()
        if any(bad in low for bad in ("lm_head", "mtp", "audio_tower", "vision_tower")):
            continue
        if ".visual." in low or low.startswith("visual.") or low.startswith("model.visual."):
            is_proj = any(p in low for p in ("merger", "projector", "proj")) and "blocks" not in low and "patch_embed" not in low
            if not (include_projector and is_proj):
                continue
        if any(p in low for p in ("embed_vision", "multi_modal_projector")) and not include_projector:
            continue
        targets.append(name)
    return sorted(targets)


def load_vlm_model(model_name: str, load_kw: dict, try_hub_kernels: bool):
    from transformers import AutoModelForImageTextToText

    try:
        from transformers import AutoModelForMultimodalLM
    except ImportError:
        AutoModelForMultimodalLM = AutoModelForImageTextToText

    cls_list = [AutoModelForImageTextToText, AutoModelForMultimodalLM]
    use_kernels_used = False
    if try_hub_kernels:
        try:
            import kernels  # noqa: F401

            for cls in cls_list:
                try:
                    m = cls.from_pretrained(model_name, use_kernels=True, **load_kw)
                    return m, True
                except Exception as ex:
                    log(f"WARN {cls.__name__}(use_kernels=True) lỗi ({type(ex).__name__}: {str(ex)[:120]}) -> fallback")
        except ImportError:
            log("WARN chưa cài gói `kernels` -> bỏ qua use_kernels=True")

    for cls in cls_list:
        try:
            return cls.from_pretrained(model_name, **load_kw), use_kernels_used
        except Exception as ex:
            last_err = ex
    raise last_err


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=MODEL)
    p.add_argument("--work", default="/content/t2a_sft")
    p.add_argument("--out", default="/content/t2a/results/sft_gpu")
    p.add_argument("--resume", default="", help="thư mục checkpoint-N của Trainer (từ máy trước)")
    p.add_argument("--packed-parquet", default="", help="file Parquet đã đóng gói sẵn (ảnh+code+caption)")
    p.add_argument("--data-cache", default=os.environ.get("T2A_DATA_CACHE", ""), help="thư mục cache dữ liệu bền vững")
    p.add_argument("--exec-filter", action="store_true", help="lọc mẫu code_geo chạy được trên Blender 5.0")
    p.add_argument("--blender", default="/content/blender/blender")
    p.add_argument("--n-train", type=int, default=3000)
    p.add_argument("--per-category", type=int, default=20)
    p.add_argument("--heldout-frac", type=float, default=0.1)
    p.add_argument("--n-eval", type=int, default=32)
    p.add_argument("--text-frac", type=float, default=0.20, help="tỉ lệ mẫu text->3D trộn vào train")
    p.add_argument("--view-drop-prob", type=float, default=0.15, help="xác suất giảm xuống 1-2 góc nhìn ở train")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max-len", type=int, default=12288)
    p.add_argument("--img-tokens", type=int, default=280)
    p.add_argument("--quant", choices=["auto", "none", "4bit"], default="auto")
    p.add_argument("--grad-ckpt", choices=["auto", "on", "off"], default="auto", help="auto: tắt nếu VRAM >= 70 GB")
    p.add_argument("--ckpt-skip-layers", type=int, default=0, help="tắt gradient checkpointing trên N decoder layers cuối để tận dụng VRAM A100 tăng tốc ~20-25%")
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--alpha", type=int, default=128)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--no-rslora", action="store_true", help="tắt rsLoRA scaling alpha/sqrt(r)")
    p.add_argument("--freeze-projector", action="store_true", help="đóng băng multimodal projector")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--lr-scheduler", choices=["wsd", "cosine"], default="wsd")
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--max-batch-tokens", type=int, default=0, help="0 = tự động (16384 nếu Liger bật, else 12288)")
    p.add_argument("--max-batch-size", type=int, default=4)
    p.add_argument("--no-dynamic-batch", action="store_true")
    p.add_argument("--max-hours", type=float, default=10.0)
    p.add_argument("--save-min", type=float, default=10.0)
    p.add_argument("--no-hub-kernels", action="store_true", help="tắt HF Hub use_kernels=True")
    p.add_argument("--no-liger", action="store_true", help="tắt Liger kernel")
    p.add_argument("--use-liger", action="store_true", help="giữ tương thích CLI cũ")
    p.add_argument("--regional-compile", action="store_true", help="bật torch.compile từng decoder block (dynamic=True)")
    p.add_argument("--hub-repo", default=os.environ.get("T2A_HUB_REPO", ""), help="HF repo private dự phòng checkpoint")
    p.add_argument("--dry-run", action="store_true", help="chạy thử nhanh 64 mẫu train / 8 mẫu eval")
    a = p.parse_args()
    os.environ["T2A_ACTIVE_OUT"] = a.out

    if a.dry_run:
        a.n_train = min(a.n_train, 64)
        a.n_eval = min(a.n_eval, 8)
        a.epochs = 1.0
        a.save_min = 999.0
        a.max_hours = 0.5

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from PIL import Image
    from torch.utils.data import DataLoader
    from transformers import AutoProcessor, BitsAndBytesConfig, Trainer, TrainerCallback, TrainingArguments

    t0 = time.time()
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    log(f"GPU {torch.cuda.get_device_name(0)}, {vram_gb:.1f} GB | model={a.model}")

    hf_token = os.environ.get("HF_TOKEN") or None
    cache_dir = a.data_cache or os.path.join(a.work, "data")
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(a.out, exist_ok=True)

    processor = AutoProcessor.from_pretrained(a.model, token=hf_token)
    configure_vision_processor(processor, a.img_tokens)
    tok = processor.tokenizer
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token

    sysp = load_prompts(cache_dir)

    packed = a.packed_parquet or (DEFAULT_PACKED if os.path.exists(DEFAULT_PACKED) else "")
    if packed and os.path.exists(packed):
        res_split = ""
        if a.resume:
            for cand in (
                os.path.join(a.resume, "split.json"),
                os.path.join(os.path.dirname(a.resume.rstrip("/\\")), "split.json"),
                os.path.join(a.out, "split.json"),
            ):
                if os.path.exists(cand):
                    res_split = cand
                    break
        tr_rows, ev_rows, held, n_cats, resumed_split = load_packed_parquet(packed, a.n_train, a.n_eval, res_split)
    else:
        tr_rows, ev_rows, held, n_cats, resumed_split = select_data(a, cache_dir, hf_token)
        dummy_img = Image.new("RGB", (448, 448), "white")
        p_img_4 = render_template(processor, make_msgs(sysp, "image", IMG_NAMES, "", "", 4)[:-1], add_generation_prompt=True)
        prompt_img_len = processor(text=[p_img_4], images=[[dummy_img] * 4], return_tensors="pt")["input_ids"].shape[1]
        p_txt_0 = render_template(processor, make_msgs(sysp, "text", [], "", "", 0)[:-1], add_generation_prompt=True)
        prompt_txt_base = len(tok(p_txt_0, add_special_tokens=False)["input_ids"])

        def filter_len(rows, strict=False):
            out, lens = [], []
            for r in rows:
                p_len = prompt_img_len if r["mode"] == "image" else prompt_txt_base + len(
                    tok(r["caption"], add_special_tokens=False)["input_ids"]
                )
                L = p_len + len(tok(r["code_clean"], add_special_tokens=False)["input_ids"]) + 8
                lens.append(L)
                if L <= a.max_len:
                    out.append(dict(r, est_len=L, img_bytes=[]))
                elif strict:
                    raise RuntimeError(f"Resume strict: mẫu {r['factory']} dài {L} > max_len {a.max_len}")
            return out, lens

        tr_rows, lens = filter_len(tr_rows, strict=resumed_split)
        ev_rows, _ = filter_len(ev_rows, strict=resumed_split)
        lens.sort()
        log(f"prompt_img={prompt_img_len} tok; p50={lens[len(lens) // 2]}, <= {a.max_len}: {len(tr_rows)}/{len(lens)}")
        if not resumed_split:
            tr_rows = tr_rows[: max(int(a.n_train * 1.3) + 32, a.n_train)]
            ev_rows = ev_rows[: max(int(a.n_eval * 1.5) + 16, a.n_eval)]
        if a.exec_filter and not resumed_split:
            tr_rows = filter_executable(tr_rows, cache_dir, a.work, a.blender)
            ev_rows = filter_executable(ev_rows, cache_dir, a.work, a.blender)
        tr_rows = fetch_images(tr_rows, cache_dir, hf_token, workers=12, strict=resumed_split)
        ev_rows = fetch_images(ev_rows, cache_dir, hf_token, workers=12, strict=resumed_split)
        if not resumed_split:
            tr_rows = tr_rows[: a.n_train]
            ev_rows = ev_rows[: a.n_eval]

    if not tr_rows or not ev_rows:
        raise RuntimeError(f"Thiếu dữ liệu sau lọc: train={len(tr_rows)}, eval={len(ev_rows)}")

    split_meta = {
        "model": a.model,
        "n_categories": n_cats,
        "heldout_categories": held,
        "train_ids": [r["factory"] for r in tr_rows],
        "train_modes": [r["mode"] for r in tr_rows],
        "eval_ids": [r["factory"] for r in ev_rows],
    }
    split_file = os.path.join(a.out, "split.json")
    with open(split_file, "w", encoding="utf-8") as f:
        json.dump(split_meta, f, indent=1)

    def slim(rows, is_train):
        return [
            {
                "factory": r["factory"],
                "mode": r["mode"],
                "caption": r["caption"],
                "code_clean": r["code_clean"],
                "images": r.get("images") or [],
                "img_bytes": r.get("img_bytes") or [],
                "est_len": int(r["est_len"]),
                "is_train": is_train,
            }
            for r in rows
        ]

    tr_clean, ev_clean = slim(tr_rows, True), slim(ev_rows, False)
    train_ds, eval_ds = Dataset.from_list(tr_clean), Dataset.from_list(ev_clean)

    # ---------- Liger + model ----------
    want_liger = not a.no_liger
    pre_ok, pre_status = patch_liger_before_load(want_liger, a.model)

    if a.quant == "none":
        use_4bit = False
    elif a.quant == "4bit":
        use_4bit = True
    else:
        use_4bit = not (vram_gb >= 36.0 and any(k in a.model.lower() for k in ("e2b", "e4b", "4b", "7b", "8b", "9b")))

    if a.grad_ckpt == "off":
        use_gc = False
    elif a.grad_ckpt == "on":
        use_gc = True
    else:
        use_gc = not (vram_gb >= 70.0 and not use_4bit)

    log(f"chế độ nạp: {'QLoRA 4-bit' if use_4bit else 'bf16 LoRA'} (quant={a.quant}), grad_ckpt={use_gc} ({a.grad_ckpt})")

    load_kw = {
        "dtype": torch.bfloat16,
        "device_map": "auto",
        "attn_implementation": "sdpa",
        "token": hf_token,
    }
    if use_4bit:
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_storage=torch.bfloat16,
        )
    model, hub_kernels_ok = load_vlm_model(a.model, load_kw, try_hub_kernels=(not a.no_hub_kernels))
    _, post_status = patch_liger_after_load(model, a.model, pre_status)

    if use_4bit:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=use_gc, gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    else:
        model.config.use_cache = False

    target_mods = find_target_linear_names(model, include_projector=(not a.freeze_projector))
    if not target_mods:
        raise RuntimeError("Không tìm thấy target linear modules nào cho LoRA")
    peft_config = LoraConfig(
        r=a.rank,
        lora_alpha=a.alpha,
        lora_dropout=a.lora_dropout,
        use_rslora=(not a.no_rslora),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_mods,
    )
    model = get_peft_model(model, peft_config)
    if use_gc and not use_4bit and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    if a.regional_compile:
        compiled = 0
        for name, mod in model.named_modules():
            if name.endswith("layers") and hasattr(mod, "__len__") and hasattr(mod, "__setitem__"):
                for idx in range(len(mod)):
                    mod[idx] = torch.compile(mod[idx], dynamic=True)
                    compiled += 1
        log(f"regional torch.compile: {compiled} blocks")

    liger_ok, liger_info = check_liger_active(model) if want_liger else (False, "disabled")
    log(
        f"HUB_KERNELS={hub_kernels_ok} | LIGER active={liger_ok} ({post_status}; {liger_info}) | "
        f"targets={len(target_mods)} (projector={not a.freeze_projector}) | VRAM {torch.cuda.memory_allocated() / 2**30:.1f} GB"
    )

    marker = compute_response_marker(processor, tok)
    special = collect_special_ids(processor, tok, getattr(model, "config", None))
    collator = SFTCollator(processor, sysp, marker, special, a.view_drop_prob, seed=42)

    # Kiểm chứng masking trên mẫu text & mẫu image đầu tiên
    probes = [tr_clean[0]] + [x for x in tr_clean if x["mode"] != tr_clean[0]["mode"]][:1]
    for probe in probes:
        sb = collator([dict(probe, is_train=False)])
        sup_mask = sb["labels"][0] != -100
        sup_ids = sb["labels"][0][sup_mask].tolist()
        n_tot = int(sb["input_ids"].shape[1])
        n_sup = int(sup_mask.sum())
        raw_imgs = probe["img_bytes"] or probe["images"]
        msgs_p = make_msgs(sysp, probe["mode"], IMG_NAMES, probe["caption"], probe["code_clean"], len(raw_imgs))
        p_txt = render_template(processor, msgs_p[:-1], add_generation_prompt=True)
        p_imgs = None
        if raw_imgs:
            p_imgs = []
            for src in raw_imgs:
                if isinstance(src, (bytes, bytearray, memoryview)):
                    with Image.open(io.BytesIO(bytes(src))) as im:
                        p_imgs.append(im.convert("RGB"))
                else:
                    with Image.open(src) as im:
                        p_imgs.append(im.convert("RGB"))
            p_imgs = [p_imgs]
        exact_p = processor(text=[p_txt], images=p_imgs, return_tensors="pt")["input_ids"].shape[1]
        log(
            f"kiểm tra {probe['mode']}: total={n_tot}, masked={n_tot - n_sup} (prompt={exact_p}), "
            f"supervised={n_sup}, prefix={repr(tok.decode(sup_ids[:24])[:90])}"
        )

    # ---------- Dynamic token-budget batch sampler ----------
    train_sampler = None
    if not a.no_dynamic_batch:
        budget = a.max_batch_tokens or (16384 if liger_ok else 12288)
        train_sampler = DynamicTokenBatchSampler(
            modes=[r["mode"] for r in tr_clean],
            lengths=[r["est_len"] for r in tr_clean],
            max_tokens=budget,
            max_batch_size=a.max_batch_size,
            seed=42,
        )
        avg_bs = len(tr_clean) / max(len(train_sampler), 1)
        log(f"dynamic batch: {len(tr_clean)} mẫu -> {len(train_sampler)} micro-batch (tb {avg_bs:.2f} mẫu/batch, budget={budget})")

    n_batches = len(train_sampler) if train_sampler is not None else len(tr_clean)
    total_steps = max(1, math.ceil((n_batches / a.grad_accum) * a.epochs))

    class TokenBudgetTrainer(Trainer):
        def __init__(self, *args, train_batch_sampler=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.train_batch_sampler = train_batch_sampler
            base = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
            try:
                self._supports_skip_logits = "skip_logits" in inspect.signature(base.forward).parameters
            except Exception:
                self._supports_skip_logits = False

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            if self._supports_skip_logits and "labels" in inputs and "skip_logits" not in inputs:
                inputs = {**inputs, "skip_logits": True}
            return super().compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )

        def get_train_dataloader(self):
            if self.train_batch_sampler is None:
                return super().get_train_dataloader()
            nw = self.args.dataloader_num_workers
            dl_kw = {
                "batch_sampler": self.train_batch_sampler,
                "collate_fn": self.data_collator,
                "num_workers": nw,
                "pin_memory": self.args.dataloader_pin_memory,
            }
            if nw > 0:
                dl_kw["persistent_workers"] = True
                dl_kw["prefetch_factor"] = 2
            return self.accelerator.prepare(DataLoader(self.train_dataset, **dl_kw))

    class TimeBudget(TrainerCallback):
        def __init__(self):
            self.start = self.last = time.time()

        def on_step_end(self, args, state, control, **kw):
            now = time.time()
            if state.global_step <= 3 or state.global_step % (1 if a.dry_run else 10) == 0:
                log(
                    f"bước {state.global_step}/{state.max_steps}, {(now - self.start) / 60:.1f} phút, "
                    f"VRAM đỉnh {torch.cuda.max_memory_allocated() / 2**30:.1f} GB"
                )
            if now - self.last > a.save_min * 60:
                control.should_save = control.should_evaluate = True
                self.last = now
            if now - self.start > a.max_hours * 3600:
                log("hết thời gian trên máy này -> lưu và dừng")
                control.should_save = True
                control.should_training_stop = True
            return control

        def on_log(self, args, state, control, logs=None, **kw):
            if not logs:
                return
            parts = []
            for k in ("loss", "eval_loss", "learning_rate", "grad_norm"):
                if k in logs and isinstance(logs[k], (int, float)):
                    parts.append(f"{k}={logs[k]:.4g}" if k == "learning_rate" else f"{k}={logs[k]:.4f}")
            if parts:
                log(f"step={state.global_step} " + " ".join(parts))

        def on_evaluate(self, args, state, control, **kw):
            torch.cuda.empty_cache()

        def on_save(self, args, state, control, **kw):
            ck_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
            if os.path.isdir(ck_dir):
                shutil.copy(split_file, os.path.join(ck_dir, "split.json"))
                with open(os.path.join(ck_dir, ".ready"), "w", encoding="utf-8") as f:
                    f.write(str(state.global_step))
                log(f"CKPT_READY checkpoint-{state.global_step}")
                if a.hub_repo and hf_token:
                    try:
                        from huggingface_hub import HfApi

                        HfApi(token=hf_token).upload_folder(
                            folder_path=ck_dir,
                            repo_id=a.hub_repo,
                            path_in_repo=f"checkpoints/checkpoint-{state.global_step}",
                            repo_type="model",
                        )
                        log(f"đã đẩy checkpoint-{state.global_step} lên HF Hub {a.hub_repo}")
                    except Exception as ex:
                        log(f"WARN đẩy HF Hub lỗi: {type(ex).__name__}: {str(ex)[:150]}")

    sched_type, sched_kw = "cosine", {}
    if a.lr_scheduler == "wsd":
        try:
            from transformers.optimization import get_wsd_schedule  # noqa: F401

            n_warm = max(1, int(total_steps * 0.05))
            n_dec = max(1, min(int(total_steps * 0.15), max(1, total_steps - n_warm - 1)))
            sched_type = "warmup_stable_decay"
            sched_kw = {"num_decay_steps": n_dec}
        except Exception:
            log("WARN transformers chưa hỗ trợ warmup_stable_decay -> dùng cosine")

    ta_kw = dict(
        output_dir=os.path.join(a.out, "ckpt"),
        num_train_epochs=a.epochs,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=a.grad_accum,
        optim="adamw_torch_fused",
        learning_rate=a.lr,
        weight_decay=a.weight_decay,
        lr_scheduler_type=sched_type,
        warmup_steps=0.05,
        max_grad_norm=1.0,
        bf16=True,
        tf32=True,
        gradient_checkpointing=use_gc,
        prediction_loss_only=True,
        dataloader_num_workers=a.num_workers,
        dataloader_pin_memory=True,
        dataloader_persistent_workers=(a.num_workers > 0),
        disable_tqdm=True,
        logging_steps=1 if a.dry_run else 10,
        save_strategy="steps",
        save_steps=10**9,
        save_total_limit=1,
        eval_strategy="steps",
        eval_steps=10**9,
        eval_on_start=not a.resume,
        report_to="none",
        seed=42,
        remove_unused_columns=False,
    )
    if sched_kw:
        ta_kw["lr_scheduler_kwargs"] = sched_kw
    if use_gc:
        ta_kw["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    if a.num_workers > 0:
        ta_kw["dataloader_prefetch_factor"] = 2

    args = TrainingArguments(**ta_kw)
    trainer = TokenBudgetTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=processor,
        data_collator=collator,
        callbacks=[TimeBudget()],
        train_batch_sampler=train_sampler,
    )

    if use_gc and a.ckpt_skip_layers > 0:
        layers_mod = None
        for mod_name, mod in trainer.model.named_modules():
            if hasattr(mod, "__len__") and hasattr(mod, "__getitem__") and (
                mod_name.endswith("language_model.layers") or (mod_name.endswith(".layers") and len(mod) >= 24)
            ):
                layers_mod = mod
                break
        if layers_mod is not None:
            n_layers = len(layers_mod)
            n_skip = min(a.ckpt_skip_layers, max(0, n_layers - 1))
            for idx in range(n_layers - n_skip, n_layers):
                layers_mod[idx].gradient_checkpointing = False
            log(f"selective grad_ckpt: tắt checkpointing trên {n_skip}/{n_layers} decoder layers cuối")

    n_lora = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    log(
        f"LoRA r={a.rank}/a={a.alpha} rsLoRA={not a.no_rslora} sched={sched_type}, {n_lora / 1e6:.1f}M tham số; "
        f"train {len(train_ds)} mẫu ({total_steps} steps), eval {len(eval_ds)}"
        + (f"; nối tiếp từ {a.resume}" if a.resume else "")
    )
    if n_lora == 0:
        raise RuntimeError("LoRA không gắn vào lớp nào")

    trainer.train(resume_from_checkpoint=a.resume or None)
    st = trainer.state
    done = st.global_step >= st.max_steps
    trainer.save_model(os.path.join(a.out, "adapter_latest"))
    ev = trainer.evaluate()
    res = {
        "ok": True,
        "done": done,
        "dry_run": a.dry_run,
        "model": a.model,
        "quant": "4bit" if use_4bit else "none",
        "grad_ckpt": use_gc,
        "hub_kernels": hub_kernels_ok,
        "liger_active": liger_ok,
        "rslora": not a.no_rslora,
        "scheduler": sched_type,
        "dynamic_batch": train_sampler is not None,
        "micro_batches": n_batches,
        "global_step": st.global_step,
        "max_steps": st.max_steps,
        "eval_loss": ev.get("eval_loss"),
        "log_history": st.log_history,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
        "hours": round((time.time() - t0) / 3600, 2),
    }
    with open(os.path.join(a.out, "run_result.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    if done:
        trainer.save_model(os.path.join(a.out, "final"))
    log(f"SFT_OK done={done} bước {st.global_step}/{st.max_steps} eval_loss {ev.get('eval_loss')} peak_vram={res['peak_vram_gb']}GB")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback

        traceback.print_exc()
        out = os.environ.get("T2A_ACTIVE_OUT", "/content/t2a/results/sft_gpu")
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "run_result.json"), "w", encoding="utf-8") as f:
            json.dump({"ok": False, "error": f"{type(e).__name__}: {e}"[:2000]}, f)
        print(f"[sft] SFT_FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
        raise SystemExit(1)
