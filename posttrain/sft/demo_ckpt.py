"""Quick evaluation demo comparing Base `allenai/Molmo3-4B` vs a trained LoRA checkpoint on held-out Forma samples."""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
import re
import sys
import textwrap
import time
from contextlib import nullcontext
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
PT = os.path.dirname(HERE)
if PT not in sys.path:
    sys.path.insert(0, PT)

from agent.program import Program, apply_action, parse_action  # noqa: E402
from algo.prompting import clean_code, render_template  # noqa: E402
from env.harness import STD_VIEWS, run_job, view_name  # noqa: E402
from models.molmo3 import DEFAULT_IMG_SIZE, DEFAULT_MAX_CROPS, DEFAULT_MODEL, load_vlm, prepare_processor_inputs  # noqa: E402
from sft.sft_replay import _check_replay_reply, prepare_turn_images  # noqa: E402

CELL_BG = (240, 242, 245)


def log(*args: Any) -> None:
    print(f"[demo_ckpt {time.strftime('%H:%M:%S')}]", *args, flush=True)


def _resolve_adapter_dir(path: str) -> str:
    if os.path.isdir(path) and (
        os.path.exists(os.path.join(path, "adapter_model.safetensors"))
        or os.path.exists(os.path.join(path, "adapter_model.bin"))
        or os.path.exists(os.path.join(path, "adapter_config.json"))
    ):
        return path
    parent = os.path.dirname(path.rstrip("/\\")) or "."
    cands = sorted(
        glob.glob(os.path.join(parent, "checkpoint-*")),
        key=lambda p: int(re.sub(r"\D", "", os.path.basename(p)) or 0),
    )
    if cands:
        return cands[-1]
    raise FileNotFoundError(f"Adapter checkpoint directory not found: {path}")


def _disable_adapter_ctx(model):
    if hasattr(model, "disable_adapter"):
        return model.disable_adapter()

    class _Ctx:
        def __enter__(self_inner):
            if hasattr(model, "disable_adapter_layers"):
                model.disable_adapter_layers()

        def __exit__(self_inner, *exc):
            if hasattr(model, "enable_adapter_layers"):
                model.enable_adapter_layers()

    return _Ctx()


def _extract_current_program(obs_text: str) -> str:
    m = re.search(r"Current program:\s*```(?:forma|python|py)?\s*\n(.*?)```", obs_text, flags=re.S)
    return m.group(1) if m else ""


def _build_exec_program(row: dict[str, Any], reply_text: str) -> tuple[str, dict[str, Any]]:
    kind = row.get("kind", "")
    if kind == "add":
        cur_code = _extract_current_program(row.get("obs_text") or "")
        cur_prog = Program.parse(cur_code)
        act = parse_action(reply_text, first_turn=False)
        new_prog, changes = apply_action(cur_prog, act)
        meta = {
            "changes": [list(c) for c in changes],
            "done": bool(act.done),
            "revert": bool(act.revert),
            "empty_action": bool(act.empty),
            "action_warnings": list(act.warnings),
        }
        return new_prog.to_code(), meta
    return clean_code(reply_text), {}


def _open_bytes_or_path(src: Any) -> Image.Image:
    if isinstance(src, (bytes, bytearray, memoryview)):
        with Image.open(io.BytesIO(src)) as im:
            im.load()
            return im.copy()
    with Image.open(src) as im:
        im.load()
        return im.copy()


def _mask_from_img(src: Any, size: int) -> np.ndarray:
    im = _open_bytes_or_path(src)
    if im.size != (size, size):
        im = im.resize((size, size), Image.Resampling.BILINEAR)
    if im.mode in ("RGBA", "LA"):
        rgba = im.convert("RGBA")
        alpha = np.asarray(rgba)[:, :, 3]
        if int(alpha.min()) < 250:
            return alpha > 127
    rgb = np.asarray(im.convert("RGB"), dtype=np.int16)
    corner = rgb[0, 0]
    return np.abs(rgb - corner).max(axis=-1) > 12


def _compute_4view_iou(out_dir: str, ref_srcs: list[Any], size: int) -> float | None:
    if len(ref_srcs) < 4:
        return None
    ious: list[float] = []
    for (az, el), ref_src in zip(STD_VIEWS, ref_srcs[:4]):
        pred_path = os.path.join(out_dir, view_name("color", az, el))
        if not os.path.exists(pred_path):
            return None
        pm = _mask_from_img(pred_path, size)
        rm = _mask_from_img(ref_src, size)
        inter = float(np.logical_and(pm, rm).sum())
        union = float(np.logical_or(pm, rm).sum())
        ious.append(inter / union if union > 0 else (1.0 if inter == 0 else 0.0))
    return round(sum(ious) / len(ious), 4) if ious else None


def _run_and_measure(
    *,
    key: str,
    code: str,
    out_dir: str,
    render_res: int,
    ref_imgs: list[Any] | None = None,
) -> dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    res = run_job(
        {
            "key": key,
            "kind": "code",
            "code": code,
            "out_dir": out_dir,
            "render": True,
            "shading": "color",
            "res": render_res,
            "timeout": 30,
        }
    )
    iou = None
    if res.get("ok") and ref_imgs:
        iou = _compute_4view_iou(out_dir, ref_imgs, render_res)
    return {
        "ok": bool(res.get("ok")),
        "error": res.get("error"),
        "error_part": res.get("error_part"),
        "tris": int(res.get("tris") or 0),
        "n_objects": int(res.get("n_objects") or 0),
        "exec_s": res.get("exec_s"),
        "render_s": res.get("render_s"),
        "sil_iou": iou,
        "out_dir": out_dir,
        "exec_code": code,
    }


def _composite_card(src: Any, size: int, bg: tuple[int, int, int] = CELL_BG) -> Image.Image:
    im = _open_bytes_or_path(src)
    if im.mode in ("RGBA", "LA", "P"):
        rgba = im.convert("RGBA")
        out = Image.new("RGB", rgba.size, bg)
        out.paste(rgba, mask=rgba.getchannel("A"))
    else:
        out = im.convert("RGB")
    if out.size != (size, size):
        out = out.resize((size, size), Image.Resampling.LANCZOS)
    return out


def _load_font(size: int = 14) -> ImageFont.ImageFont:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _make_grid(records: list[dict[str, Any]], out_path: str, view_px: int = 180, ckpt_label: str = "Checkpoint") -> None:
    font_hdr = _load_font(15)
    font_sm = _load_font(12)

    pad = 12
    header_h = 34
    cell_hdr_h = 38
    pair_gap = 6
    cell_w = view_px * 2 + pair_gap
    col_gap = 16
    row_gap = 18
    row_h = cell_hdr_h + view_px + 8
    cols = ["Reference / Prompt", "Ground Truth", "Base 4B", ckpt_label]

    total_w = pad * 2 + len(cols) * cell_w + (len(cols) - 1) * col_gap
    total_h = pad * 2 + header_h + len(records) * row_h + max(0, len(records) - 1) * row_gap
    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    for ci, title in enumerate(cols):
        cx = pad + ci * (cell_w + col_gap)
        draw.rectangle([cx, pad, cx + cell_w, pad + header_h - 4], fill=(232, 236, 242), outline=(205, 212, 222))
        draw.text((cx + 8, pad + 8), title, fill=(25, 32, 44), font=font_hdr)

    for ri, rec in enumerate(records):
        ry = pad + header_h + ri * (row_h + row_gap)
        draw.rectangle([pad - 4, ry - 4, total_w - pad + 4, ry + row_h], fill=(250, 251, 253), outline=(220, 225, 232))

        # Col 0: Reference / Prompt
        cx0 = pad
        label0 = f"{rec['id'][:26]} ({rec['kind']})"
        draw.text((cx0 + 2, ry + 2), label0, fill=(30, 41, 59), font=font_sm)
        ref_bytes = rec.get("_ref_bytes") or []
        if len(ref_bytes) >= 3:
            draw.text((cx0 + 2, ry + 18), "ref az=45 / az=225", fill=(90, 100, 115), font=font_sm)
            im_a = _composite_card(ref_bytes[0], view_px, CELL_BG)
            im_b = _composite_card(ref_bytes[2], view_px, CELL_BG)
            canvas.paste(im_a, (cx0, ry + cell_hdr_h))
            canvas.paste(im_b, (cx0 + view_px + pair_gap, ry + cell_hdr_h))
        else:
            draw.text((cx0 + 2, ry + 18), "text-only prompt", fill=(90, 100, 115), font=font_sm)
            box_y = ry + cell_hdr_h
            draw.rectangle([cx0, box_y, cx0 + cell_w, box_y + view_px], fill=CELL_BG, outline=(205, 212, 222))
            prompt_body = (rec.get("obs_text") or "").strip().splitlines()[-1]
            wrapped = textwrap.wrap(prompt_body, width=44)[:9]
            for li, line in enumerate(wrapped):
                draw.text((cx0 + 10, box_y + 12 + li * 17), line, fill=(30, 41, 59), font=font_sm)

        # Cols 1..3: GT, Base 4B, Checkpoint-36
        for ci, key in enumerate(("gt", "base", "ckpt36"), start=1):
            cx = pad + ci * (cell_w + col_gap)
            info = rec[key]
            status_color = (22, 120, 62) if info.get("ok") else (185, 28, 28)
            iou_str = f" | IoU={info['sil_iou']:.2f}" if info.get("sil_iou") is not None else ""
            top_line = f"{'OK' if info.get('ok') else 'FAIL'} | tris={info.get('tris', 0)}{iou_str}"
            sub_line = ""
            if key in ("base", "ckpt36"):
                sub_line = f"dir={'Y' if info.get('valid_directive') else 'N'} | {info.get('gen_s', 0):.1f}s ({info.get('gen_tokens', 0)} tok)"
                if info.get("changes"):
                    sub_line += " | " + ",".join(f"{c[0]}:{c[1]}" for c in info["changes"])
            else:
                sub_line = f"objs={info.get('n_objects', 0)} | exec={info.get('exec_s', 0)}s"
            draw.text((cx + 2, ry + 2), top_line[:46], fill=status_color, font=font_sm)
            draw.text((cx + 2, ry + 18), sub_line[:46], fill=(90, 100, 115), font=font_sm)

            vy = ry + cell_hdr_h
            v1 = os.path.join(info["out_dir"], view_name("color", 45, 25))
            v2 = os.path.join(info["out_dir"], view_name("color", 225, 25))
            if info.get("ok") and os.path.exists(v1) and os.path.exists(v2):
                canvas.paste(_composite_card(v1, view_px, CELL_BG), (cx, vy))
                canvas.paste(_composite_card(v2, view_px, CELL_BG), (cx + view_px + pair_gap, vy))
            else:
                draw.rectangle([cx, vy, cx + cell_w, vy + view_px], fill=(254, 242, 242), outline=(239, 180, 180))
                err_txt = str(info.get("error") or "no rendered output")
                for li, line in enumerate(textwrap.wrap(err_txt, width=44)[:8]):
                    draw.text((cx + 10, vy + 12 + li * 17), line, fill=(153, 27, 27), font=font_sm)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    canvas.save(out_path)
    log(f"saved visual grid -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--samples", required=True, help="Parquet file containing the demo rows")
    ap.add_argument("--adapter", required=True, help="Path to LoRA checkpoint directory")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--img-size", type=int, default=DEFAULT_IMG_SIZE)
    ap.add_argument("--max-crops", type=int, default=DEFAULT_MAX_CROPS)
    ap.add_argument("--render-res", type=int, default=256)
    a = ap.parse_args()

    import pyarrow.parquet as pq
    import torch

    os.makedirs(a.out, exist_ok=True)
    adapter_dir = _resolve_adapter_dir(a.adapter)
    rows = pq.read_table(a.samples).to_pylist()
    if not rows:
        raise RuntimeError(f"No rows found in {a.samples}")

    has_cuda = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if has_cuda else "CPU"
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 2**30 if has_cuda else 0.0
    use_4bit = has_cuda and vram_gb < 18.0
    dtype_str = "float16" if use_4bit else ("bfloat16" if has_cuda else "float32")
    log(f"GPU={gpu_name} | VRAM={vram_gb:.1f} GB | quant={'4bit' if use_4bit else 'none'} | dtype={dtype_str}")
    log(f"loading model={a.model} + adapter={adapter_dir}")

    t_load0 = time.time()
    hf_token = os.environ.get("HF_TOKEN") or None
    model, processor = load_vlm(
        a.model,
        dtype=dtype_str,
        attn_implementation="sdpa",
        device_map="auto" if has_cuda else None,
        quant_4bit=use_4bit,
        token=hf_token,
        adapter_path=adapter_dir,
        patch_for_train=True,
        omit_logits_when_labels=False,
        max_crops=a.max_crops,
    )
    model.eval()
    model.config.use_cache = True
    processor.tokenizer.padding_side = "left"

    lora_modules = sorted(
        {
            name.rsplit(".lora_A.", 1)[0]
            for name, _ in model.named_modules()
            if ".lora_A." in name
        }
    )
    lora_param_count = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)
    total_param_count = sum(p.numel() for p in model.parameters())
    target_modules_cfg = sorted(list(getattr(model.peft_config.get("default"), "target_modules", []) or []))
    log(
        f"loaded in {time.time() - t_load0:.1f}s | lora_modules={len(lora_modules)} "
        f"| lora_params={lora_param_count:,} | model_params={total_param_count:,}"
    )

    device = next(model.parameters()).device
    pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id

    def generate_reply(enc: dict[str, Any], *, use_adapter: bool) -> tuple[str, float, int]:
        ctx = nullcontext() if use_adapter else _disable_adapter_ctx(model)
        t0 = time.time()
        with torch.no_grad(), ctx:
            out = model.generate(
                **enc,
                max_new_tokens=a.max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_id,
            )
        dt = time.time() - t0
        seqs = out.sequences if hasattr(out, "sequences") else out
        p_len = enc["input_ids"].shape[1]
        gen_ids = seqs[0, p_len:]
        txt = processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        return txt, round(dt, 2), int(gen_ids.shape[0])

    records: list[dict[str, Any]] = []
    for row in rows:
        sid = str(row["id"])
        kind = str(row.get("kind") or "")
        raw_imgs = [bytes(b) for b in (row.get("img_bytes") or [])]
        imgs = (
            prepare_turn_images(raw_imgs, is_train=False, img_size=a.img_size, seed_key=sid, ref_bg="white")
            if raw_imgs
            else []
        )
        msgs = [
            {"role": "system", "content": [{"type": "text", "text": row.get("system") or ""}]},
            {"role": "user", "content": [{"type": "image"}] * len(imgs) + [{"type": "text", "text": row["obs_text"]}]},
        ]
        prompt = render_template(processor, msgs, add_generation_prompt=True)
        enc = prepare_processor_inputs(processor, [prompt], [imgs] if imgs else None, padding=True, return_tensors="pt").to(
            device
        )

        log(f"generating sample={sid} (kind={kind}, imgs={len(imgs)}, prompt_toks={enc['input_ids'].shape[1]})")
        base_reply, base_s, base_tok = generate_reply(enc, use_adapter=False)
        ckpt_reply, ckpt_s, ckpt_tok = generate_reply(enc, use_adapter=True)

        gt_code, gt_meta = _build_exec_program(row, row["target"])
        base_code, base_meta = _build_exec_program(row, base_reply)
        ckpt_code, ckpt_meta = _build_exec_program(row, ckpt_reply)

        sample_dir = os.path.join(a.out, "renders", re.sub(r"[^A-Za-z0-9_.-]", "_", sid))
        ref_views = raw_imgs[:4] if len(raw_imgs) >= 4 else None

        gt_info = _run_and_measure(
            key=f"{sid}_gt",
            code=gt_code,
            out_dir=os.path.join(sample_dir, "gt"),
            render_res=a.render_res,
            ref_imgs=ref_views,
        )
        gt_info.update(gt_meta)

        if ref_views is None and gt_info.get("ok"):
            eval_refs = [os.path.join(gt_info["out_dir"], view_name("color", az, el)) for az, el in STD_VIEWS]
            iou_target = "sil_iou_vs_gt"
        else:
            eval_refs = ref_views
            iou_target = "sil_iou_vs_ref"

        if gt_info.get("ok") and iou_target == "sil_iou_vs_gt":
            gt_info["sil_iou"] = 1.0

        base_info = _run_and_measure(
            key=f"{sid}_base",
            code=base_code,
            out_dir=os.path.join(sample_dir, "base"),
            render_res=a.render_res,
            ref_imgs=eval_refs,
        )
        base_info.update(base_meta)
        base_info.update(
            {
                "raw_reply": base_reply,
                "gen_s": base_s,
                "gen_tokens": base_tok,
                "valid_directive": bool(_check_replay_reply(base_reply)),
            }
        )

        ckpt_info = _run_and_measure(
            key=f"{sid}_ckpt36",
            code=ckpt_code,
            out_dir=os.path.join(sample_dir, "ckpt36"),
            render_res=a.render_res,
            ref_imgs=eval_refs,
        )
        ckpt_info.update(ckpt_meta)
        ckpt_info.update(
            {
                "raw_reply": ckpt_reply,
                "gen_s": ckpt_s,
                "gen_tokens": ckpt_tok,
                "valid_directive": bool(_check_replay_reply(ckpt_reply)),
            }
        )

        log(
            f"result {sid}: "
            f"GT(ok={gt_info['ok']}, tris={gt_info['tris']}) | "
            f"Base(dir={base_info['valid_directive']}, ok={base_info['ok']}, tris={base_info['tris']}, iou={base_info['sil_iou']}) | "
            f"Ckpt36(dir={ckpt_info['valid_directive']}, ok={ckpt_info['ok']}, tris={ckpt_info['tris']}, iou={ckpt_info['sil_iou']})"
        )

        records.append(
            {
                "id": sid,
                "task": row.get("task", ""),
                "category": row.get("category", ""),
                "kind": kind,
                "turn": int(row.get("turn", 0)),
                "n_images": len(raw_imgs),
                "iou_target": iou_target,
                "obs_text": row["obs_text"],
                "target": row["target"],
                "gt": gt_info,
                "base": base_info,
                "ckpt36": ckpt_info,
                "_ref_bytes": raw_imgs,
            }
        )

    ckpt_label = os.path.basename(os.path.normpath(adapter_dir)) or "Checkpoint"
    grid_path = os.path.join(a.out, "demo_grid.png")
    _make_grid(records, grid_path, ckpt_label=ckpt_label)

    for rec in records:
        rec.pop("_ref_bytes", None)

    peak_vram_gb = round(torch.cuda.max_memory_allocated() / 2**30, 2) if has_cuda else 0.0
    summary = {
        "model": a.model,
        "adapter": adapter_dir,
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "peak_vram_gb": peak_vram_gb,
        "quant_4bit": use_4bit,
        "dtype": dtype_str,
        "lora_module_count": len(lora_modules),
        "lora_param_count": lora_param_count,
        "target_module_prefixes": target_modules_cfg,
        "samples": records,
    }
    json_path = os.path.join(a.out, "demo_result.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    log(f"saved results -> {json_path} (peak_vram={peak_vram_gb:.2f} GB)")


if __name__ == "__main__":
    main()
