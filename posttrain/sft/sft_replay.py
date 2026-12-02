"""Multi-turn "one part per turn" SFT trainer for `tencent/Youtu-VL-4B-Instruct` on `data/replay.py` data.

Applies rule R-03 at collation time: reference views (`images[:4]`) are composited onto random
backgrounds via `sft/bg_aug.py` (`TRAIN_MIX` for train, deterministic `EVAL_KINDS` for val) so the
model never learns a black-background shortcut. Current-program renders (`images[4:8]`) keep the
fixed neutral render background `(226, 229, 233)` matching `agent/run.py`, and all images in a turn
are resized to exact `(img_size, img_size)` so SigLIP-2's `torch.stack` always succeeds.

Anti-bias mix (`--mix-parquet`): replay data only ever shows t2a_lib programs of 5 synthetic categories, so the model
would drift away from general bpy. A fraction (`--mix-frac`, default 0.25 when a parquet is given) of single-turn
3DCodeData rows (packed parquet from colab/phase0/prep_sft_v2.py, mode=image) is mixed in with their own system prompt
(`sft/prompts/image_to_3d_system_prompt.txt`) and the original SFT user prompt, images passed through unchanged.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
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
from models.youtu_vl import (  # noqa: E402
    DEFAULT_MODEL,
    collect_special_ids,
    compute_response_marker,
    find_lora_targets,
    load_vlm,
    prepare_processor_inputs,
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


def load_replay_dataset(data_paths: list[str], work_dir: str) -> tuple[list[dict], list[dict], str]:
    """Load `dataset.jsonl` and `system.txt` from directory or `.tar`/`.tar.gz` paths."""
    train_rows: list[dict] = []
    val_rows: list[dict] = []
    sys_text = ""
    missing_images = 0

    for idx, raw_path in enumerate(data_paths):
        p = os.path.abspath(raw_path)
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


def _composite_fixed(path: str, size: int, bg: tuple[int, int, int]) -> Image.Image:
    with Image.open(path) as im:
        if im.mode in ("RGBA", "LA", "P"):
            rgba = im.convert("RGBA")
            out = Image.new("RGB", rgba.size, bg)
            out.paste(rgba, mask=rgba.getchannel("A"))
        else:
            out = im.convert("RGB")
    if out.size != (size, size):
        out = out.resize((size, size), Image.Resampling.LANCZOS)
    return out


def prepare_turn_images(
    img_paths: list[str],
    *,
    is_train: bool,
    img_size: int = 448,
    seed_key: str = "sample",
    rng: random.Random | None = None,
    bg_aug_enabled: bool = True,
    ref_bg: str | None = None,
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

    out = list(ref_imgs)
    for p in img_paths[4:8]:
        out.append(_composite_fixed(p, img_size, RENDER_BG))
    for p in img_paths[8:]:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            if rgb.size != (img_size, img_size):
                rgb = rgb.resize((img_size, img_size), Image.Resampling.LANCZOS)
            out.append(rgb)
    return out


class ReplayCollator:
    """Data collator for multi-turn replay SFT with prompt/image-token loss masking."""

    def __init__(
        self,
        processor,
        sys_text: str,
        marker: list[int],
        special_ids: list[int],
        *,
        img_size: int = 448,
        max_len: int = 8192,
        max_image_patches: int = 36864,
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
        self.max_image_patches = int(max_image_patches)
        self.bg_aug_enabled = bool(bg_aug_enabled)
        self.seed = int(seed)
        self._rng: random.Random | None = None
        self._warned_trunc = False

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
                imgs = [_composite_fixed(p, self.img_size, RENDER_BG) for p in ex["images"]]
            else:
                imgs = prepare_turn_images(
                    ex["images"],
                    is_train=is_train,
                    img_size=self.img_size,
                    seed_key=str(ex.get("id", "ex")),
                    rng=rng if is_train else None,
                    bg_aug_enabled=self.bg_aug_enabled,
                )
            user_content = [{"type": "image"}] * len(imgs) + [{"type": "text", "text": ex["obs_text"]}]
            msgs = [
                {"role": "system", "content": [{"type": "text", "text": ex.get("system") or self.sys_text}]},
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": [{"type": "text", "text": ex["target"].strip()}]},
            ]
            texts.append(render_template(self.processor, msgs, add_generation_prompt=False))
            batch_imgs.append(imgs)

        batch = prepare_processor_inputs(
            self.processor,
            texts,
            batch_imgs,
            padding=True,
            max_image_patches=self.max_image_patches,
            return_tensors="pt",
        )

        if self.max_len > 0 and batch["input_ids"].shape[1] > self.max_len:
            if not self._warned_trunc:
                log(f"WARN truncating sequence {batch['input_ids'].shape[1]} -> {self.max_len}")
                self._warned_trunc = True
            for k in ("input_ids", "attention_mask", "token_type_ids"):
                if k in batch and batch[k].dim() == 2 and batch[k].shape[1] > self.max_len:
                    batch[k] = batch[k][:, : self.max_len]

        labels = batch["input_ids"].clone()
        m = len(self.marker)
        for idx, row in enumerate(labels):
            ids = row.tolist()
            end = next((i + m for i in range(len(ids) - m, -1, -1) if ids[i : i + m] == self.marker), None)
            if end is None:
                raise ValueError(f"Response marker {self.marker} not found in sample {examples[idx].get('id')}")
            row[:end] = -100
        for sid in self.special_ids:
            labels[labels == sid] = -100
        if int((labels != -100).sum()) == 0:
            raise ValueError("All target tokens were masked out (-100)")
        batch["labels"] = labels
        return dict(batch)


def _check_replay_reply(text: str) -> bool:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:python|py)?\s*\n?", "", s)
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
    processor.tokenizer.padding_side = "left"
    results = []
    device = next(model.parameters()).device
    for row in picked:
        if not row.get("images"):
            imgs = []
        elif row.get("raw_images"):
            imgs = [_composite_fixed(p, img_size, RENDER_BG) for p in row["images"]]
        else:
            imgs = prepare_turn_images(row["images"], is_train=False, img_size=img_size, seed_key=row["id"])
        msgs = [
            {"role": "system", "content": [{"type": "text", "text": row.get("system") or sys_text}]},
            {"role": "user", "content": [{"type": "image"}] * len(imgs) + [{"type": "text", "text": row["obs_text"]}]},
        ]
        prompt = render_template(processor, msgs, add_generation_prompt=True)
        enc = prepare_processor_inputs(processor, [prompt], [imgs] if imgs else None, padding=True, return_tensors="pt").to(device)
        p_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id,
            )
        gen_txt = processor.tokenizer.decode(out[0, p_len:], skip_special_tokens=True).strip()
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
    processor.tokenizer.padding_side = old_side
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
    ap.add_argument("--img-size", type=int, default=448)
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
    ap.add_argument("--num-workers", type=int, default=2)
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
    a = ap.parse_args()

    if a.dry_run:
        a.max_train = min(a.max_train or 32, 32)
        a.max_val = min(a.max_val or 8, 8)
        a.epochs = 1.0
        a.eval_steps = 5
        a.save_steps = 999999

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import Trainer, TrainingArguments

    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.work, exist_ok=True)

    train_rows, val_rows, sys_text = load_replay_dataset(a.data, a.work)
    rng = random.Random(a.seed)
    rng.shuffle(train_rows)
    if a.max_train > 0:
        train_rows = train_rows[: a.max_train]
    if a.max_val > 0 and len(val_rows) > a.max_val:
        val_rows = val_rows[: a.max_val]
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

    vram_gb = torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 0.0
    use_4bit = a.quant == "4bit" or (a.quant == "auto" and 0.0 < vram_gb < 20.0)
    use_gc = a.grad_ckpt == "on" or (a.grad_ckpt == "auto" and (vram_gb < 70.0 or use_4bit))
    log(f"VRAM={vram_gb:.1f} GB | quant={'4bit' if use_4bit else 'bf16'} | grad_ckpt={use_gc}")

    hf_token = os.environ.get("HF_TOKEN") or None
    model, processor = load_vlm(
        a.model,
        dtype="bfloat16",
        attn_implementation="sdpa",
        device_map="auto" if torch.cuda.is_available() else None,
        quant_4bit=use_4bit,
        token=hf_token,
        patch_for_train=True,
        ce_chunk=a.ce_chunk,
        omit_logits_when_labels=True,
    )
    if use_4bit:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=use_gc, gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    else:
        model.config.use_cache = False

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
    if use_gc and not use_4bit and hasattr(model, "enable_input_require_grads"):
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

    for r in train_rows:
        r["is_train"] = True
    for r in val_rows:
        r["is_train"] = False
    train_ds = Dataset.from_list(train_rows)
    val_ds = Dataset.from_list(val_rows) if val_rows else None

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    sched_kw: dict[str, Any] = {}
    if a.lr_scheduler == "wsd":
        sched_kw["lr_scheduler_kwargs"] = {"num_decay_steps": max(1, int(0.1 * len(train_rows) // max(1, a.batch_size * a.grad_accum)))}

    targs = TrainingArguments(
        output_dir=a.out,
        num_train_epochs=a.epochs,
        per_device_train_batch_size=a.batch_size,
        per_device_eval_batch_size=max(1, a.batch_size),
        gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.lr,
        weight_decay=a.weight_decay,
        warmup_ratio=a.warmup_ratio,
        lr_scheduler_type=a.lr_scheduler,
        bf16=torch.cuda.is_available(),
        tf32=torch.cuda.is_available(),
        gradient_checkpointing=use_gc,
        gradient_checkpointing_kwargs={"use_reentrant": False} if use_gc else None,
        logging_steps=1 if a.dry_run else 10,
        eval_strategy="steps" if val_ds is not None else "no",
        eval_steps=a.eval_steps,
        save_strategy="no" if a.dry_run else "steps",
        save_steps=a.save_steps,
        save_total_limit=2,
        prediction_loss_only=True,
        remove_unused_columns=False,
        dataloader_num_workers=a.num_workers,
        seed=a.seed,
        report_to="none",
        **sched_kw,
    )

    with open(os.path.join(a.out, "sft_config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(a), f, indent=2)

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )
    train_out = trainer.train(resume_from_checkpoint=a.resume or None)
    eval_metrics = trainer.evaluate() if val_ds is not None else {}

    model.save_pretrained(a.out)
    processor.save_pretrained(a.out)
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
        "model": a.model,
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "train_loss": float(getattr(train_out, "training_loss", 0.0) or 0.0),
        "eval_metrics": eval_metrics,
        "gen_stats": gen_stats,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(a.out, "run_result.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    log("SFT_OK", json.dumps(summary))


if __name__ == "__main__":
    main()
