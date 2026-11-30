"""Chuẩn bị & đóng gói sẵn dữ liệu SFT trên máy CPU thành 1 file Parquet (ảnh WebP 448x448 nhúng bytes + code + caption).

Chạy trên CPU Colab để A100 không phải chờ tải ảnh hay chạy Blender:
  python prep_sft_data.py --out-cache /content/t2a_prep/cache --out-parquet /content/t2a/results/prep/sft_3dcodedata_qwen35.parquet
"""

import argparse
import io
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sft_gpu import fetch_images, filter_executable, load_prompts, log, make_msgs, render_template, select_data  # noqa: E402


def encode_webp_bytes(path: str, size: int) -> bytes:
    from PIL import Image

    with Image.open(path) as im:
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-cache", default="/content/t2a_prep/cache")
    p.add_argument("--work", default="/content/t2a_prep")
    p.add_argument("--out-parquet", default="/content/t2a/results/prep/sft_3dcodedata_qwen35.parquet")
    p.add_argument("--tokenizer", default="Qwen/Qwen3.5-9B")
    p.add_argument("--img-size", type=int, default=448)
    p.add_argument("--exec-filter", action="store_true")
    p.add_argument("--blender", default="/content/blender/blender")
    p.add_argument("--n-train", type=int, default=3000)
    p.add_argument("--per-category", type=int, default=20)
    p.add_argument("--heldout-frac", type=float, default=0.1)
    p.add_argument("--n-eval", type=int, default=32)
    p.add_argument("--text-frac", type=float, default=0.20)
    p.add_argument("--max-len", type=int, default=12288)
    a = p.parse_args()
    a.resume = ""
    a.out = a.out_cache

    import pandas as pd
    from transformers import AutoTokenizer

    t0 = time.time()
    hf_token = os.environ.get("HF_TOKEN") or None
    os.makedirs(a.out_cache, exist_ok=True)
    os.makedirs(a.work, exist_ok=True)
    os.makedirs(os.path.dirname(a.out_parquet), exist_ok=True)

    tr_rows, ev_rows, held, n_cats, _ = select_data(a, a.out_cache, hf_token)
    sysp = load_prompts(a.out_cache)
    tok = AutoTokenizer.from_pretrained(a.tokenizer, token=hf_token)

    # Ở 448x448 với Qwen3.5 (32x32 px/token), mỗi ảnh = 196 token; 4 ảnh = 784 token.
    vis_tok_4 = 4 * ((a.img_size // 32) ** 2)
    p_img_text = len(tok(render_template(tok, make_msgs(sysp, "image", ["Image_005.webp"] * 4, "", "", 0)[:-1], True), add_special_tokens=False)["input_ids"])
    prompt_img_len = p_img_text + vis_tok_4 + 16
    p_txt_base = len(tok(render_template(tok, make_msgs(sysp, "text", [], "", "", 0)[:-1], True), add_special_tokens=False)["input_ids"])

    def filter_len(rows):
        out = []
        for r in rows:
            p_len = prompt_img_len if r["mode"] == "image" else p_txt_base + len(
                tok(r["caption"], add_special_tokens=False)["input_ids"]
            )
            L = p_len + len(tok(r["code_clean"], add_special_tokens=False)["input_ids"]) + 8
            if L <= a.max_len:
                out.append(dict(r, est_len=L))
        return out

    tr_rows = filter_len(tr_rows)[: max(int(a.n_train * 1.3) + 32, a.n_train)]
    ev_rows = filter_len(ev_rows)[: max(int(a.n_eval * 1.5) + 16, a.n_eval)]
    log(f"[prep] sau lọc độ dài <= {a.max_len}: train_pool={len(tr_rows)}, eval_pool={len(ev_rows)}")

    if a.exec_filter:
        tr_rows = filter_executable(tr_rows, a.out_cache, a.work, a.blender)
        ev_rows = filter_executable(ev_rows, a.out_cache, a.work, a.blender)

    tr_rows = fetch_images(tr_rows, a.out_cache, hf_token, workers=16)[: a.n_train]
    ev_rows = fetch_images(ev_rows, a.out_cache, hf_token, workers=16)[: a.n_eval]

    log(f"[prep] nén {sum(1 for r in tr_rows + ev_rows if r['mode'] == 'image')} mẫu ảnh về {a.img_size}x{a.img_size} WebP...")
    packed = []
    for split_name, rows in (("train", tr_rows), ("eval", ev_rows)):
        for r in rows:
            ib = [encode_webp_bytes(p, a.img_size) for p in r["images"]] if r["mode"] == "image" else []
            packed.append(
                {
                    "factory": r["factory"],
                    "category": r["category"],
                    "split": split_name,
                    "mode": r["mode"],
                    "caption": r["caption"],
                    "code_clean": r["code_clean"],
                    "est_len": int(r["est_len"]),
                    "img_bytes": ib,
                }
            )

    pd.DataFrame(packed).to_parquet(a.out_parquet, index=False)
    sz_mb = os.path.getsize(a.out_parquet) / 1e6
    meta = {
        "tokenizer": a.tokenizer,
        "img_size": a.img_size,
        "n_categories": n_cats,
        "heldout_categories": held,
        "n_train": len(tr_rows),
        "n_eval": len(ev_rows),
        "parquet_mb": round(sz_mb, 2),
        "train_ids": [r["factory"] for r in tr_rows],
        "eval_ids": [r["factory"] for r in ev_rows],
    }
    meta_path = os.path.join(os.path.dirname(a.out_parquet), "prep_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    log(f"[prep] PREP_DONE train={len(tr_rows)} eval={len(ev_rows)} -> {a.out_parquet} ({sz_mb:.1f} MB, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
