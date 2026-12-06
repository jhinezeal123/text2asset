"""Multi-turn "one part per turn" SFT trainer for `allenai/Molmo3-4B` on `data/replay.py` data.

Applies rule R-03 at collation time: reference views (`images[:4]`) are composited onto random
backgrounds via `sft/bg_aug.py` (`TRAIN_MIX` for train, deterministic `EVAL_KINDS` for val) so the
model never learns a black-background shortcut. Current-program renders (`images[4:8]`) keep the
fixed neutral render background `(226, 229, 233)` matching `agent/run.py`, and all images in a turn
are resized to `(img_size, img_size)` (default 378x378 for Molmo3 native crops).

Anti-bias mix (`--mix-parquet`): replay data only ever shows t2a_lib programs of 5 synthetic categories, so the model
would drift away from general bpy. A fraction (`--mix-frac`, default 0.25 when a parquet is given) of single-turn
3DCodeData rows (packed parquet from colab/phase0/prep_sft_v2.py, mode=image) is mixed in with their own system prompt
(`sft/prompts/image_to_3d_system_prompt.txt`) and the original SFT user prompt, images passed through unchanged.
"""

from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import inspect
import io
import json
import math
import os
import random
import re
import sys
import tarfile
import time
from typing import Any

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
PT = os.path.dirname(HERE)
if PT not in sys.path:
    sys.path.insert(0, PT)

from algo.code_style import style_stats  # noqa: E402
from algo.prompting import build_user_prompt, render_template  # noqa: E402
from models.molmo3 import (  # noqa: E402
    DEFAULT_IMG_SIZE,
    DEFAULT_MAX_CROPS,
    DEFAULT_MODEL,
    collect_special_ids,
    compute_response_marker,
    find_lora_targets,
    load_vlm,
    prepare_processor_inputs,
    save_molmo3_processor,
    stop_token_ids,
)
from sft import bg_aug  # noqa: E402

RENDER_BG = (226, 229, 233)


def log(*args: Any) -> None:
    print(f"[sft_replay {time.strftime('%H:%M:%S')}]", *args, flush=True)


def _extract_archive(src: str, dst_dir: str) -> str:
    marker = os.path.join(dst_dir, ".extracted_ok")
    if os.path.exists(marker) and os.path.exists(os.path.join(dst_dir, "dataset.jsonl")):
        return dst_dir
    os.makedirs(dst_dir, exist_ok=True)
    with tarfile.open(src, "r:*") as tf:
        tf.extractall(dst_dir, filter="data")
    if not os.path.exists(os.path.join(dst_dir, "dataset.jsonl")):
        # Handle archives that wrap files inside a single top-level directory.
        for name in os.listdir(dst_dir):
            sub = os.path.join(dst_dir, name)
            if os.path.isdir(sub) and os.path.exists(os.path.join(sub, "dataset.jsonl")):
                return sub
    open(marker, "w", encoding="utf-8").write("ok\n")
    return dst_dir


def _load_parquet_rows(parquet_paths: list[str]) -> tuple[list[dict], list[dict]]:
    import pyarrow.parquet as pq

    train_rows: list[dict] = []
    val_rows: list[dict] = []
    for pf in sorted(parquet_paths):
        table = pq.read_table(pf)
        for row in table.to_pylist():
            imgs = [bytes(b) for b in (row.get("img_bytes") or [])]
            rec = {
                "id": row["id"],
                "task": row.get("task", ""),
                "category": row.get("category", ""),
                "turn": int(row.get("turn", 0)),
                "kind": row.get("kind", "add"),
                "split": row.get("split", "train"),
                "obs_text": row["obs_text"],
                "target": row["target"],
                "images": imgs,
                "system": row.get("system", ""),
                "raw_images": False,
            }
            if rec["split"] == "val":
                val_rows.append(rec)
            else:
                train_rows.append(rec)
    return train_rows, val_rows


def load_replay_dataset(data_paths: list[str], work_dir: str) -> tuple[list[dict], list[dict], str]:
    """Load SFT rows from `.parquet` files/dirs, `.tar`/`.tar.gz` archives, or `dataset.jsonl` dirs."""
    train_rows: list[dict] = []
    val_rows: list[dict] = []
    sys_text = ""
    missing_images = 0

    for idx, raw_path in enumerate(data_paths):
        p = os.path.abspath(raw_path)
        if os.path.isfile(p) and p.endswith(".parquet"):
            tr_p, va_p = _load_parquet_rows([p])
            train_rows.extend(tr_p)
            val_rows.extend(va_p)
            continue
        if os.path.isdir(p) and not os.path.exists(os.path.join(p, "dataset.jsonl")):
            pq_files = sorted(glob.glob(os.path.join(p, "*.parquet")))
            if pq_files:
                sp = os.path.join(p, "system.txt")
                if not sys_text and os.path.exists(sp):
                    with open(sp, encoding="utf-8") as f:
                        sys_text = f.read().strip()
                tr_p, va_p = _load_parquet_rows(pq_files)
                train_rows.extend(tr_p)
                val_rows.extend(va_p)
                continue
        if os.path.isfile(p) and (p.endswith(".tar") or p.endswith(".tar.gz") or p.endswith(".tgz")):
            base_dir = _extract_archive(p, os.path.join(work_dir, f"extracted_{idx}"))
        elif os.path.isdir(p):
            base_dir = p
        else:
            raise FileNotFoundError(f"Replay dataset path not found: {raw_path}")

        if not sys_text:
            sp = os.path.join(base_dir, "system.txt")
            if os.path.exists(sp):
                with open(sp, encoding="utf-8") as f:
                    sys_text = f.read().strip()

        ds_path = os.path.join(base_dir, "dataset.jsonl")
        if not os.path.exists(ds_path):
            raise FileNotFoundError(f"Missing dataset.jsonl in {base_dir}")

        with open(ds_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                raw_imgs = row.get("images") or []
                abs_imgs = [os.path.join(base_dir, rel) for rel in raw_imgs]
                if raw_imgs and not all(os.path.exists(ip) for ip in abs_imgs):
                    missing_images += 1
                    continue
                rec = {
                    "id": row["id"],
                    "task": row.get("task", ""),
                    "category": row.get("category", ""),
                    "turn": int(row.get("turn", 0)),
                    "kind": row.get("kind", "add"),
                    "split": row.get("split", "train"),
                    "obs_text": row["obs_text"],
                    "target": row["target"],
                    "images": abs_imgs,
                    "system": row.get("system", ""),
                    "raw_images": bool(row.get("raw_images", False)),
                }
                if rec["split"] == "val":
                    val_rows.append(rec)
                else:
                    train_rows.append(rec)

    if not sys_text:
        sys_text = next((r["system"] for r in (train_rows + val_rows) if r.get("system")), "")
    if not sys_text:
        from agent.run import system_text

        sys_text = system_text()
    if missing_images:
        log(f"WARN skipped {missing_images} rows with missing images")
    return train_rows, val_rows, sys_text


def load_mix_rows(paths: list[str], n_train: int, n_val: int, work_dir: str, sys_text: str, *,
                  max_est_len: int = 0, seed: int = 42) -> tuple[list[dict], list[dict]]:
    """Single-turn general-bpy rows (3DCodeData) from packed parquet(s): mode=image rows only, images written to
    `work_dir/mix_imgs`. Train rows come from split=train, val rows from split=eval (or train when there is none)."""
    import pandas as pd

    frames = []
    for path in paths:
        cols = [c for c in ("factory", "category", "split", "mode", "code_clean", "est_len", "img_bytes")]
        frames.append(pd.read_parquet(path, columns=cols))
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if df.empty:
        return [], []
    df = df[(df["mode"] == "image") & df["img_bytes"].map(lambda x: x is not None and len(x) > 0)]
    if max_est_len > 0 and "est_len" in df:
        df = df[df["est_len"].fillna(0) <= max_est_len]
    recs = df.to_dict("records")
    rng = random.Random(seed)
    rng.shuffle(recs)
    tr = [r for r in recs if r.get("split") != "eval"]
    ev = [r for r in recs if r.get("split") == "eval"] or tr[n_train:]
    img_dir = os.path.join(work_dir, "mix_imgs")
    os.makedirs(img_dir, exist_ok=True)

    def to_row(r, split):
        fid = re.sub(r"[^A-Za-z0-9_.-]", "_", str(r["factory"]))[:80]
        paths_ = []
        for i, b in enumerate(list(r["img_bytes"])[:4]):
            ip = os.path.join(img_dir, f"{fid}_{i}.webp")
            if not os.path.exists(ip):
                with open(ip, "wb") as f:
                    f.write(bytes(b))
            paths_.append(ip)
        return {"id": f"plain_{fid}", "task": fid, "category": str(r.get("category") or ""), "turn": 0,
                "kind": "plain_bpy", "split": split, "obs_text": build_user_prompt([os.path.basename(x) for x in paths_]),
                "target": str(r["code_clean"]), "images": paths_, "system": sys_text, "raw_images": True}
    return [to_row(r, "train") for r in tr[:n_train]], [to_row(r, "val") for r in ev[:n_val]]


def _stable_seed(key: str) -> int:
    return int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16)


def _open_image(src: Any) -> Image.Image:
    if isinstance(src, Image.Image):
        return src.copy()
    if isinstance(src, (bytes, bytearray, memoryview)):
        with Image.open(io.BytesIO(src)) as im:
            im.load()
            return im.copy()
    with Image.open(src) as im:
        im.load()
        return im.copy()


def _composite_fixed(src: Any, size: int, bg: tuple[int, int, int], fast: bool = False) -> Image.Image:
    with _open_image(src) as im:
        if im.mode in ("RGBA", "LA", "P"):
            rgba = im.convert("RGBA")
            out = Image.new("RGB", rgba.size, bg)
            out.paste(rgba, mask=rgba.getchannel("A"))
        else:
            out = im.convert("RGB")
    if out.size != (size, size):
        resamp = Image.Resampling.BILINEAR if fast else Image.Resampling.LANCZOS
        out = out.resize((size, size), resamp)
    return out


def prepare_turn_images(
    img_paths: list[Any],
    *,
    is_train: bool,
    img_size: int = DEFAULT_IMG_SIZE,
    seed_key: str = "sample",
    rng: random.Random | None = None,
    bg_aug_enabled: bool = True,
    ref_bg: str | None = None,
    fast_resize: bool = False,
) -> list[Image.Image]:
    """Prepare uniform `(img_size, img_size)` RGB images for a replay turn.

    - `img_paths[:4]` are reference views (RGBA): random train bg/framing or deterministic val bg.
    - `img_paths[4:8]` (if present) are current-program renders (RGBA): composited on `RENDER_BG`.
    - `img_paths[8:]` (if present) is overlay (RGB): resized cleanly to `(img_size, img_size)`.
    """
    ref_paths = img_paths[:4]
    ref_rgbas = [bg_aug.to_rgba(p) for p in ref_paths]
    if is_train and bg_aug_enabled:
        local_rng = rng if rng is not None else random.Random(_stable_seed(seed_key))
        ref_imgs, _ = bg_aug.augment_views(ref_rgbas, local_rng, cfg=bg_aug.AugConfig(size=img_size))
    else:
        det_seed = _stable_seed(seed_key)
        kind = ref_bg or bg_aug.EVAL_KINDS[det_seed % len(bg_aug.EVAL_KINDS)]
        ref_imgs = bg_aug.fixed_variant(ref_rgbas, kind=kind, seed=det_seed, size=img_size)

    resamp = Image.Resampling.BILINEAR if fast_resize else Image.Resampling.LANCZOS
    out = list(ref_imgs)
    for p in img_paths[4:8]:
        out.append(_composite_fixed(p, img_size, RENDER_BG, fast=fast_resize))
    for p in img_paths[8:]:
        with _open_image(p) as im:
            rgb = im.convert("RGB")
            if rgb.size != (img_size, img_size):
                rgb = rgb.resize((img_size, img_size), resamp)
            out.append(rgb)
    return out


def build_sft_messages(ex: dict[str, Any], sys_text: str, n_imgs: int, *, with_target: bool = True) -> list[dict]:
    """Chat messages for one SFT row; shared by the collator and token-length measurement so they never drift."""
    msgs = [
        {"role": "system", "content": [{"type": "text", "text": ex.get("system") or sys_text}]},
        {"role": "user", "content": [{"type": "image"}] * n_imgs + [{"type": "text", "text": ex["obs_text"]}]},
    ]
    if with_target:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": ex["target"].strip()}]})
    return msgs


def calibrate_image_tokens(processor, img_size: int) -> tuple[int, int]:
    """Measure how the processor expands images: `len(processor ids) = len(text ids) + c0 + n_imgs * tpi`.

    Every SFT image is resized to `(img_size, img_size)` first, so `tpi` is constant for a given processor config.
    """
    img = Image.new("RGB", (img_size, img_size), (128, 128, 128))
    tok = processor.tokenizer

    def extra(n: int) -> int:
        msgs = [{"role": "user", "content": [{"type": "image"}] * n + [{"type": "text", "text": "calibrate"}]}]
        text = render_template(processor, msgs, add_generation_prompt=True)
        enc = prepare_processor_inputs(processor, [text], [[img] * n] if n else None, return_tensors="pt")
        return int(enc["input_ids"].shape[1]) - len(tok.encode(text, add_special_tokens=False))

    e0, e1, e2 = extra(0), extra(1), extra(2)
    tpi = e2 - e1
    if e1 - e0 != tpi:
        log(f"WARN image tokens not linear: +0={e0} +1={e1} +2={e2}; using the larger step")
        tpi = max(tpi, e1 - e0)
    return e0, tpi


def measure_row_tokens(processor, rows: list[dict[str, Any]], sys_text: str, c0: int, tpi: int) -> list[int]:
    """Exact processor sequence length per row (text tokenized for real, images via `calibrate_image_tokens`)."""
    tok = processor.tokenizer
    out = []
    for r in rows:
        n_imgs = len(r.get("images") or [])
        text = render_template(processor, build_sft_messages(r, sys_text, n_imgs), add_generation_prompt=False)
        out.append(len(tok.encode(text, add_special_tokens=False)) + c0 + n_imgs * tpi)
    return out


def drop_overlong(rows: list[dict[str, Any]], max_len: int, split: str) -> list[dict[str, Any]]:
    """Drop rows whose measured length (`n_tok`) exceeds `max_len`: truncating would cut the target and its stop
    token, teaching the model never to finish."""
    if max_len <= 0:
        return rows
    keep = [r for r in rows if int(r.get("n_tok", 0)) <= max_len]
    dropped = [r for r in rows if int(r.get("n_tok", 0)) > max_len]
    if dropped:
        by_kind = collections.Counter(str(r.get("kind", "")) for r in dropped)
        log(f"WARN dropped {len(dropped)}/{len(rows)} {split} rows longer than max_len={max_len}: {dict(by_kind)}")
    return keep


def estimate_row_tokens(row: dict[str, Any], tokens_per_img: int = 410) -> int:
    """Sequence length for dynamic token-budget batching: measured `n_tok` when available, else a char estimate."""
    if row.get("n_tok"):
        return int(row["n_tok"])
    txt_chars = len(row.get("system") or "") + len(row.get("obs_text") or "") + len(row.get("target") or "")
    n_imgs = len(row.get("images") or [])
    return int(txt_chars / 3.4 + n_imgs * tokens_per_img + 32)


class DynamicTokenBatchSampler:
    """Group same-modality samples of similar length into token/image-budgeted micro-batches."""

    def __init__(
        self,
        n_images: list[int],
        lengths: list[int],
        *,
        max_tokens: int = 6144,
        max_batch_size: int = 4,
        max_images: int = 10,
        seed: int = 42,
    ):
        assert len(n_images) == len(lengths)
        by_mod: dict[str, list[int]] = collections.defaultdict(list)
        for idx, nim in enumerate(n_images):
            by_mod["img" if nim > 0 else "txt"].append(idx)

        batches: list[list[int]] = []
        for md in sorted(by_mod):
            idxs = sorted(by_mod[md], key=lambda i: (n_images[i], lengths[i]))
            cur: list[int] = []
            cur_max = 0
            cur_imgs = 0
            for i in idxs:
                L, im = lengths[i], n_images[i]
                if not cur:
                    cur, cur_max, cur_imgs = [i], L, im
                else:
                    new_max = max(cur_max, L)
                    if (
                        len(cur) < max_batch_size
                        and new_max * (len(cur) + 1) <= max_tokens
                        and (cur_imgs + im) <= max_images
                    ):
                        cur.append(i)
                        cur_max = new_max
                        cur_imgs += im
                    else:
                        batches.append(cur)
                        cur, cur_max, cur_imgs = [i], L, im
            if cur:
                batches.append(cur)

        random.Random(seed).shuffle(batches)
        self.batches = batches

    def __iter__(self):
        return iter(self.batches)

    def __len__(self) -> int:
        return len(self.batches)


class ReplayCollator:
    """Data collator for multi-turn replay SFT with prompt/image-token loss masking."""

    def __init__(
        self,
        processor,
        sys_text: str,
        marker: list[int],
        special_ids: list[int],
        *,
        img_size: int = DEFAULT_IMG_SIZE,
        max_len: int = 8192,
        bg_aug_enabled: bool = True,
        seed: int = 42,
    ):
        self.processor = processor
        self.tok = processor.tokenizer
        self.sys_text = sys_text
        self.marker = list(marker)
        self.special_ids = list(special_ids)
        self.img_size = int(img_size)
        self.max_len = int(max_len)
        self.bg_aug_enabled = bool(bg_aug_enabled)
        self.seed = int(seed)
        self.stop_ids = set(stop_token_ids(self.tok))
        self._rng: random.Random | None = None

    def _get_rng(self) -> random.Random:
        if self._rng is None:
            self._rng = random.Random(self.seed + os.getpid())
        return self._rng

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        rng = self._get_rng()
        texts: list[str] = []
        batch_imgs: list[list[Image.Image]] = []

        for ex in examples:
            is_train = bool(ex.get("is_train", True))
            if not ex.get("images"):
                imgs = []
            elif ex.get("raw_images"):  # dòng 3DCodeData: ảnh giữ nguyên như SFT gốc (RGB, chỉ đổi kích thước)
                imgs = [_composite_fixed(p, self.img_size, RENDER_BG, fast=is_train) for p in ex["images"]]
            else:
                imgs = prepare_turn_images(
                    ex["images"],
                    is_train=is_train,
                    img_size=self.img_size,
                    seed_key=str(ex.get("id", "ex")),
                    rng=rng if is_train else None,
                    bg_aug_enabled=self.bg_aug_enabled,
                    fast_resize=is_train,
                )
            msgs = build_sft_messages(ex, self.sys_text, len(imgs))
            texts.append(render_template(self.processor, msgs, add_generation_prompt=False))
            batch_imgs.append(imgs)

        batch = prepare_processor_inputs(self.processor, texts, batch_imgs, padding=True, return_tensors="pt")

        if self.max_len > 0 and batch["input_ids"].shape[1] > self.max_len:
            # Never truncate: with left padding, cutting columns would also cut the tail (target + stop token) of
            # every shorter row. Rows are pre-filtered by measured length, so this is only a safety net.
            keep = []
            for i in range(len(texts)):
                one = prepare_processor_inputs(
                    self.processor, [texts[i]], [batch_imgs[i]], padding=True, return_tensors="pt"
                )
                if int(one["input_ids"].shape[1]) <= self.max_len:
                    keep.append(i)
            dropped = [str(examples[i].get("id")) for i in range(len(texts)) if i not in keep]
            log(f"WARN collator dropped {len(dropped)} over-length rows (> {self.max_len}): {dropped[:4]}")
            if not keep:
                raise ValueError(f"Every row in the batch exceeds max_len={self.max_len}: {dropped[:4]}")
            examples = [examples[i] for i in keep]
            texts = [texts[i] for i in keep]
            batch_imgs = [batch_imgs[i] for i in keep]
            batch = prepare_processor_inputs(self.processor, texts, batch_imgs, padding=True, return_tensors="pt")

        labels = batch["input_ids"].clone()
        m = len(self.marker)
        for idx, row in enumerate(labels):
            ids = row.tolist()
            end = next((i + m for i in range(len(ids) - m, -1, -1) if ids[i : i + m] == self.marker), None)
            if end is None:
                raise ValueError(f"Response marker {self.marker} not found in sample {examples[idx].get('id')}")
            row[:end] = -100
        attn = batch.get("attention_mask")
        if attn is not None:
            labels[attn == 0] = -100  # padding by position: the pad id may equal a stop token id
        for sid in self.special_ids:
            labels[labels == sid] = -100
        if int((labels != -100).sum()) == 0:
            raise ValueError("All target tokens were masked out (-100)")
        if self.stop_ids:
            for idx, row in enumerate(labels):
                sup = [v for v in row.tolist() if v != -100]
                if not sup or sup[-1] not in self.stop_ids:
                    raise ValueError(
                        f"Sample {examples[idx].get('id')}: last supervised token {sup[-1] if sup else None} is not "
                        f"a stop token {sorted(self.stop_ids)}; the model would never learn to finish"
                    )
        batch["labels"] = labels
        return dict(batch)


def _stratified_slice(rows: list[dict], n: int, rng: random.Random) -> list[dict]:
    if n <= 0 or len(rows) <= n:
        out = list(rows)
        rng.shuffle(out)
        return out
    buckets: dict[tuple[str, int], list[dict]] = collections.defaultdict(list)
    for r in rows:
        buckets[(str(r.get("kind", "")), len(r.get("images") or []))].append(r)
    keys = sorted(buckets)
    for k in keys:
        rng.shuffle(buckets[k])
    picked: list[dict] = []
    idx = 0
    while len(picked) < n:
        added = False
        for k in keys:
            if idx < len(buckets[k]) and len(picked) < n:
                picked.append(buckets[k][idx])
                added = True
        if not added:
            break
        idx += 1
    rng.shuffle(picked)
    return picked


def _check_replay_reply(text: str) -> bool:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:python|py|forma)?\s*\n?", "", s)
        s = re.sub(r"\n?```\s*$", "", s).strip()
    return bool(re.search(r"#\s*@(part\s+\w+|delete\s+\w+|done\b)", s))


def run_eval_gen(model, processor, val_rows: list[dict], sys_text: str, *, img_size: int, n_samples: int, out_path: str):
    import torch

    if not val_rows or n_samples <= 0:
        return {}
    by_kind: dict[str, list[dict]] = collections.defaultdict(list)
    for r in val_rows:
        by_kind[r["kind"]].append(r)
    picked: list[dict] = []
    kinds = sorted(by_kind)
    idx = 0
    while len(picked) < min(n_samples, len(val_rows)):
        added = False
        for k in kinds:
            if idx < len(by_kind[k]) and len(picked) < n_samples:
                picked.append(by_kind[k][idx])
                added = True
        if not added:
            break
        idx += 1

    model.eval()
    old_side = processor.tokenizer.padding_side
    old_cache = getattr(model.config, "use_cache", False)
    processor.tokenizer.padding_side = "left"
    model.config.use_cache = True
    results = []
    device = next(model.parameters()).device
    try:
        for row in picked:
            if not row.get("images"):
                imgs = []
            elif row.get("raw_images"):
                imgs = [_composite_fixed(p, img_size, RENDER_BG) for p in row["images"]]
            else:
                imgs = prepare_turn_images(row["images"], is_train=False, img_size=img_size, seed_key=row["id"])
            msgs = build_sft_messages(row, sys_text, len(imgs), with_target=False)
            prompt = render_template(processor, msgs, add_generation_prompt=True)
            enc = prepare_processor_inputs(processor, [prompt], [imgs] if imgs else None, padding=True, return_tensors="pt").to(device)
            p_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    max_new_tokens=256,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id,
                )
            seqs = out.sequences if hasattr(out, "sequences") else out
            gen_txt = processor.tokenizer.decode(seqs[0, p_len:], skip_special_tokens=True).strip()
            results.append(
                {
                    "id": row["id"],
                    "kind": row["kind"],
                    "target": row["target"],
                    "pred": gen_txt,
                    "valid_directive": ("bpy" in gen_txt) if row["kind"] == "plain_bpy" else _check_replay_reply(gen_txt),
                    "style": style_stats(gen_txt)["style"],
                }
            )
    finally:
        processor.tokenizer.padding_side = old_side
        model.config.use_cache = old_cache
    with open(out_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    valid_rate = sum(r["valid_directive"] for r in results) / max(1, len(results))
    log(f"eval_gen: {len(results)} samples, valid_directive={valid_rate:.2%} -> {out_path}")
    plain = [r for r in results if r["kind"] == "plain_bpy"]
    stats = {"eval_gen_n": len(results), "eval_gen_valid_rate": valid_rate}
    if plain:  # lưới an toàn: trên prompt 3DCodeData, model còn viết bpy thuần hay chuyển sang t2a_lib?
        stats["plain_prompt_lib_rate"] = sum(r["style"] in ("lib", "mixed") for r in plain) / len(plain)
        stats["plain_prompt_plain_rate"] = sum(r["style"] in ("plain", "mixed") for r in plain) / len(plain)
        log(f"eval_gen plain prompts: {stats}")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True, help="Replay output dir(s) or pilot_data.tar archive(s)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="/tmp/t2a_replay_work")
    ap.add_argument("--resume", default="", help="Checkpoint directory to resume Trainer from")
    ap.add_argument("--img-size", type=int, default=DEFAULT_IMG_SIZE)
    ap.add_argument("--max-crops", type=int, default=DEFAULT_MAX_CROPS)
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-val", type=int, default=200)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-scheduler", choices=["wsd", "cosine"], default="cosine")
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=int, default=128)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--no-rslora", action="store_true")
    ap.add_argument("--freeze-projector", action="store_true")
    ap.add_argument("--quant", choices=["auto", "none", "4bit"], default="none")
    ap.add_argument("--grad-ckpt", choices=["auto", "on", "off"], default="auto")
    ap.add_argument("--ce-chunk", type=int, default=512)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--dynamic-batch", action="store_true")
    ap.add_argument("--max-batch-tokens", type=int, default=6144)
    ap.add_argument("--max-batch-size", type=int, default=4)
    ap.add_argument("--max-batch-images", type=int, default=10)
    ap.add_argument("--eff-batch-size", type=int, default=0, help=">0 auto-tunes grad_accum when --dynamic-batch is enabled")
    ap.add_argument("--use-liger", action="store_true")
    ap.add_argument("--attn-impl", choices=["auto", "sdpa", "flex_attention", "eager"], default="sdpa")
    ap.add_argument("--ckpt-skip-layers", type=int, default=0)
    ap.add_argument("--save-min", type=float, default=20.0, help="time-based checkpoint interval in minutes (0 = off)")
    ap.add_argument("--no-bg-aug", action="store_true")
    ap.add_argument("--eval-steps", type=int, default=100)
    ap.add_argument("--save-steps", type=int, default=100)
    ap.add_argument("--eval-gen", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--mix-parquet", nargs="*", default=[],
                    help="packed parquet 3DCodeData (prep_sft_v2.py) để trộn dòng bpy thuần chống thiên vị t2a_lib")
    ap.add_argument("--mix-frac", type=float, default=0.25, help="tỉ lệ dòng bpy thuần trong tập train sau khi trộn")
    ap.add_argument("--mix-sys", default=os.path.join(HERE, "prompts", "image_to_3d_system_prompt.txt"))
    ap.add_argument("--pipe-2gpu", action="store_true", help="2-stage 1F1B pipeline parallelism across 2 GPUs")
    ap.add_argument("--pipe-split", type=int, default=18, help="decoder layer index splitting GPU 0 and GPU 1")
    ap.add_argument("--pipe-in-flight", type=int, default=2, help="max overlapping micro-batches in 1F1B pipeline")
    ap.add_argument("--init-adapter", default="", help="Warm-start LoRA weights from adapter dir (fresh optimizer)")
    ap.add_argument("--max-wall-min", type=float, default=0.0, help="Graceful stop & checkpoint limit in minutes")
    a = ap.parse_args()

    if a.dry_run:
        a.max_train = min(a.max_train or 24, 32)
        a.max_val = min(a.max_val or 8, 8)
        a.epochs = 1.0
        a.eval_steps = 5
        a.save_steps = 999999
        a.save_min = 0.0

    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from torch.utils.data import DataLoader
    from transformers import Trainer, TrainerCallback, TrainingArguments

    class _MonitorCallback(TrainerCallback):
        def __init__(self):
            self.start = time.time()
            self.last_save = time.time()

        def on_step_end(self, args, state, control, **kwargs):
            now = time.time()
            if state.global_step <= 3 or state.global_step % (1 if a.dry_run else 10) == 0:
                peak_gb = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
                log(
                    f"bước {state.global_step}/{state.max_steps}, "
                    f"{(now - self.start) / 60:.1f} phút, VRAM đỉnh {peak_gb:.1f} GB"
                )
            if not a.dry_run and a.save_min > 0 and (now - self.last_save) >= a.save_min * 60.0:
                control.should_save = True
                self.last_save = now
            return control

        def on_save(self, args, state, control, **kwargs):
            self.last_save = time.time()
            ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
            if os.path.isdir(ckpt_dir):
                with open(os.path.join(ckpt_dir, ".ready"), "w", encoding="utf-8") as f:
                    f.write("ok\n")
                log(f"CKPT_READY checkpoint-{state.global_step}")

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if metrics and "eval_loss" in metrics:
                log(f"step={state.global_step} eval_loss={metrics['eval_loss']:.4f}")

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "loss" in logs:
                log(
                    f"step={state.global_step} loss={logs['loss']:.4f} "
                    f"lr={logs.get('learning_rate', 0.0):.2e} epoch={logs.get('epoch', 0.0):.2f}"
                )

    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.work, exist_ok=True)

    train_rows, val_rows, sys_text = load_replay_dataset(a.data, a.work)
    rng = random.Random(a.seed)
    if a.max_train > 0:
        train_rows = _stratified_slice(train_rows, a.max_train, rng)
    else:
        rng.shuffle(train_rows)
    if a.max_val > 0 and len(val_rows) > a.max_val:
        val_rows = _stratified_slice(val_rows, a.max_val, random.Random(a.seed))
    if not train_rows:
        raise RuntimeError("No training rows loaded from --data")
    if a.mix_parquet and a.mix_frac > 0:
        frac = min(a.mix_frac, 0.9)
        n_mix = int(round(frac / (1 - frac) * len(train_rows)))
        n_mix_val = max(4, int(round(frac * len(val_rows)))) if val_rows else 4
        with open(a.mix_sys, encoding="utf-8") as f:
            mix_sys = f.read().strip()
        mix_tr, mix_val = load_mix_rows(a.mix_parquet, n_mix, n_mix_val, a.work, mix_sys, max_est_len=a.max_len,
                                        seed=a.seed)
        train_rows += mix_tr
        val_rows += mix_val
        rng.shuffle(train_rows)
        log(f"mix bpy thuần: +{len(mix_tr)} train, +{len(mix_val)} val (frac {frac})")
    log(f"dataset: train={len(train_rows)}, val={len(val_rows)}, model={a.model}")

    has_cuda = torch.cuda.is_available()
    use_bf16 = has_cuda and torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    use_fp16 = has_cuda and not use_bf16
    compute_dtype_str = "bfloat16" if use_bf16 else ("float16" if has_cuda else "float32")
    compute_dtype = getattr(torch, compute_dtype_str)

    use_pipe = bool(a.pipe_2gpu and torch.cuda.device_count() >= 2)
    if a.pipe_2gpu and not use_pipe:
        log(f"WARN --pipe-2gpu requested with {torch.cuda.device_count()} GPU(s) -> falling back to single-GPU")

    vram_gb = torch.cuda.get_device_properties(0).total_memory / 2**30 if has_cuda else 0.0
    use_4bit = False if use_pipe else (a.quant == "4bit" or (a.quant == "auto" and 0.0 < vram_gb < 20.0))
    use_gc = a.grad_ckpt == "on" or (a.grad_ckpt == "auto" and (vram_gb < 70.0 or use_4bit))
    log(
        f"VRAM={vram_gb:.1f} GB (gpus={torch.cuda.device_count()}) | quant={'4bit' if use_4bit else compute_dtype_str} "
        f"| pipe_2gpu={use_pipe} | grad_ckpt={use_gc}"
    )

    hf_token = os.environ.get("HF_TOKEN") or None
    model, processor = load_vlm(
        a.model,
        dtype=compute_dtype_str,
        attn_implementation=a.attn_impl,
        device_map=None if (use_pipe or not has_cuda) else "auto",
        quant_4bit=use_4bit,
        token=hf_token,
        patch_for_train=(not use_pipe),
        ce_chunk=a.ce_chunk,
        omit_logits_when_labels=True,
        max_crops=a.max_crops,
        use_liger=(a.use_liger and not use_pipe),
        ckpt_skip_layers=a.ckpt_skip_layers,
    )
    attn_impl = getattr(model, "_t2a_attn_impl", a.attn_impl)
    liger_status = getattr(model, "_t2a_liger_status", "disabled")
    log(f"ATTN={attn_impl} | LIGER={liger_status}")
    if use_4bit:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=use_gc, gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    else:
        model.config.use_cache = False

    if use_pipe and a.resume and os.path.exists(os.path.join(a.resume, "adapter_config.json")):
        model = PeftModel.from_pretrained(model, a.resume, is_trainable=True)
        log(f"loaded adapter weights for resume from {a.resume}")
    elif a.init_adapter and not a.resume:
        model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
        log(f"warm-started LoRA adapter from {a.init_adapter}")
    else:
        targets = find_lora_targets(model, include_projector=(not a.freeze_projector))
        if not targets:
            raise RuntimeError("No LoRA target linear modules found")
        peft_cfg = LoraConfig(
            r=a.rank,
            lora_alpha=a.alpha,
            lora_dropout=a.lora_dropout,
            use_rslora=(not a.no_rslora),
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=targets,
        )
        model = get_peft_model(model, peft_cfg)
    if use_gc and not use_4bit and not use_pipe and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.print_trainable_parameters()

    marker = compute_response_marker(processor)
    special_ids = collect_special_ids(processor, getattr(model, "config", None))
    collator = ReplayCollator(
        processor,
        sys_text,
        marker,
        special_ids,
        img_size=a.img_size,
        max_len=a.max_len,
        bg_aug_enabled=(not a.no_bg_aug),
        seed=a.seed,
    )

    t_len = time.time()
    c0, tpi = calibrate_image_tokens(processor, a.img_size)
    for rows in (train_rows, val_rows):
        for r, n in zip(rows, measure_row_tokens(processor, rows, sys_text, c0, tpi)):
            r["n_tok"] = n
    all_len = sorted(r["n_tok"] for r in train_rows + val_rows)
    log(
        f"TOKENS: {tpi} token/ảnh (img_size={a.img_size}, max_crops={a.max_crops}), c0={c0} | seq p50="
        f"{all_len[len(all_len) // 2]} p95={all_len[int(len(all_len) * 0.95)]} max={all_len[-1]} "
        f"({time.time() - t_len:.0f}s)"
    )
    train_rows = drop_overlong(train_rows, a.max_len, "train")
    val_rows = drop_overlong(val_rows, a.max_len, "val")
    if not train_rows:
        raise RuntimeError(f"No training rows fit max_len={a.max_len}")
    a.tokens_per_img = tpi

    for r in train_rows:
        r["is_train"] = True
    for r in val_rows:
        r["is_train"] = False

    with open(os.path.join(a.out, "sft_config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(a), f, indent=2)
    if use_pipe:
        from sft.pipe_2gpu import train_pipe_2gpu

        train_pipe_2gpu(
            model,
            processor,
            train_rows=train_rows,
            val_rows=val_rows,
            collator=collator,
            sys_text=sys_text,
            args=a,
            compute_dtype=compute_dtype,
            attn_impl=attn_impl,
            liger_status=liger_status,
        )
        return
    train_ds = Dataset.from_list(train_rows)
    val_ds = Dataset.from_list(val_rows) if val_rows else None

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    train_sampler = None
    avg_bs = float(a.batch_size)
    grad_accum = int(a.grad_accum)
    if a.dynamic_batch:
        train_sampler = DynamicTokenBatchSampler(
            n_images=[len(r.get("images") or []) for r in train_rows],
            lengths=[estimate_row_tokens(r, tokens_per_img=a.tokens_per_img) for r in train_rows],
            max_tokens=a.max_batch_tokens,
            max_batch_size=a.max_batch_size,
            max_images=a.max_batch_images,
            seed=a.seed,
        )
        avg_bs = len(train_rows) / max(len(train_sampler), 1)
        if a.eff_batch_size > 0:
            grad_accum = max(1, int(round(a.eff_batch_size / max(avg_bs, 1e-6))))
        log(
            f"dynamic batch: {len(train_rows)} mẫu -> {len(train_sampler)} micro-batch "
            f"(tb {avg_bs:.2f} mẫu/batch, budget={a.max_batch_tokens}, max_bs={a.max_batch_size}, "
            f"max_imgs={a.max_batch_images}, grad_accum={grad_accum})"
        )

    n_batches = len(train_sampler) if train_sampler is not None else math.ceil(len(train_rows) / max(1, a.batch_size))
    total_steps = max(1, math.ceil((n_batches / max(1, grad_accum)) * a.epochs))

    sched_type = "cosine"
    sched_kw: dict[str, Any] = {}
    if a.lr_scheduler == "wsd":
        try:
            from transformers.optimization import get_wsd_schedule  # noqa: F401

            n_warm = max(1, int(total_steps * a.warmup_ratio))
            n_dec = max(1, min(int(total_steps * 0.15), max(1, total_steps - n_warm - 1)))
            sched_type = "warmup_stable_decay"
            sched_kw["lr_scheduler_kwargs"] = {"num_decay_steps": n_dec}
        except Exception:
            log("WARN transformers chưa hỗ trợ warmup_stable_decay -> dùng cosine")

    dl_kw: dict[str, Any] = {}
    if a.num_workers > 0:
        dl_kw["dataloader_persistent_workers"] = True
        dl_kw["dataloader_prefetch_factor"] = 4

    ta_params = set(inspect.signature(TrainingArguments.__init__).parameters)
    warmup_kw = (
        {"warmup_ratio": a.warmup_ratio}
        if "warmup_ratio" in ta_params
        else {"warmup_steps": max(1, int(total_steps * a.warmup_ratio))}
    )
    targs = TrainingArguments(
        output_dir=a.out,
        num_train_epochs=a.epochs,
        per_device_train_batch_size=1 if train_sampler is not None else a.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=grad_accum,
        optim="adamw_torch_fused" if torch.cuda.is_available() else "adamw_torch",
        learning_rate=a.lr,
        weight_decay=a.weight_decay,
        lr_scheduler_type=sched_type,
        max_grad_norm=1.0,
        bf16=use_bf16,
        fp16=use_fp16,
        tf32=use_bf16,
        gradient_checkpointing=use_gc,
        gradient_checkpointing_kwargs={"use_reentrant": False} if use_gc else None,
        disable_tqdm=True,
        logging_steps=1 if a.dry_run else 10,
        eval_strategy="steps" if val_ds is not None else "no",
        eval_steps=a.eval_steps,
        eval_on_start=(val_ds is not None and not a.resume and not a.dry_run),
        save_strategy="no" if a.dry_run else "steps",
        save_steps=a.save_steps,
        save_total_limit=2,
        prediction_loss_only=True,
        remove_unused_columns=False,
        dataloader_num_workers=a.num_workers,
        dataloader_pin_memory=torch.cuda.is_available(),
        seed=a.seed,
        report_to="none",
        **warmup_kw,
        **dl_kw,
        **sched_kw,
    )

    with open(os.path.join(a.out, "sft_config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(a), f, indent=2)

    class TokenBudgetTrainer(Trainer):
        def __init__(self, *args, train_batch_sampler=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.train_batch_sampler = train_batch_sampler

        def get_train_dataloader(self):
            if self.train_batch_sampler is None:
                return super().get_train_dataloader()
            nw = self.args.dataloader_num_workers
            loader_kw: dict[str, Any] = {
                "batch_sampler": self.train_batch_sampler,
                "collate_fn": self.data_collator,
                "num_workers": nw,
                "pin_memory": self.args.dataloader_pin_memory,
            }
            if nw > 0:
                loader_kw["persistent_workers"] = True
                loader_kw["prefetch_factor"] = 4
            return self.accelerator.prepare(DataLoader(self.train_dataset, **loader_kw))

    trainer = TokenBudgetTrainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        callbacks=[_MonitorCallback()],
        train_batch_sampler=train_sampler,
    )
    train_out = trainer.train(resume_from_checkpoint=a.resume or None)
    eval_metrics = trainer.evaluate() if val_ds is not None else {}

    model.save_pretrained(a.out)
    save_molmo3_processor(processor, a.out)
    with open(os.path.join(a.out, "system.txt"), "w", encoding="utf-8") as f:
        f.write(sys_text)

    gen_stats = run_eval_gen(
        model,
        processor,
        val_rows,
        sys_text,
        img_size=a.img_size,
        n_samples=a.eval_gen,
        out_path=os.path.join(a.out, "eval_gen.jsonl"),
    )

    summary = {
        "done": True,
        "model": a.model,
        "attn_impl": attn_impl,
        "liger_status": liger_status,
        "dynamic_batch": bool(train_sampler is not None),
        "avg_batch_size": round(avg_bs, 3),
        "grad_accum": grad_accum,
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "train_loss": float(getattr(train_out, "training_loss", 0.0) or 0.0),
        "eval_metrics": eval_metrics,
        "gen_stats": gen_stats,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else 0.0,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(a.out, "run_result.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    log("SFT_OK", json.dumps(summary))


if __name__ == "__main__":
    main()
