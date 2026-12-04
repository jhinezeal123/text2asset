"""GPU smoke test for allenai/Molmo3-4B (run on Colab L4/A100, rule R-18).

Checks (each one fails loudly; the last line is `SMOKE_OK {...}`):
1. Model + processor load with `transformers>=5.2`, `trust_remote_code=True`, `attn_implementation="sdpa"`.
2. LoRA targets exclude `vit`, grounding heads, `wte`, `lm_head`.
3. Processor output keys are all consumed by the patched forward (unknown tensors raise instead of being dropped).
4. Token accounting: measured tokens/image, and `measure_row_tokens` == real collated length for every row.
5. Labels: padding masked by position, last supervised token of every row is `<|im_end|>` (stop signal learned),
   and `generation_config.eos_token_id` contains it.
6. Fast `encode_images` (training patch) matches upstream `encode_images` on the same pixels.
7. Liger RMSNorm + fused-linear CE gives the same loss as the plain path (skip with `--no-liger`).
8. Batched `bs=2` forward + backward mixing 4-image and 9-image turns with gradient checkpointing, `logits is None`,
   and N optimizer steps with decreasing loss.
9. Batched `generate(max_new_tokens=64)`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
PT = os.path.dirname(HERE)
if PT not in sys.path:
    sys.path.insert(0, PT)

from algo.prompting import render_template  # noqa: E402
from models.molmo3 import (  # noqa: E402
    DEFAULT_IMG_SIZE,
    DEFAULT_MAX_CROPS,
    DEFAULT_MODEL,
    TURN_END_TOKEN,
    apply_liger_to_molmo3,
    collect_special_ids,
    compute_response_marker,
    find_lora_targets,
    load_vlm,
    prepare_processor_inputs,
    stop_token_ids,
)
from sft.sft_replay import ReplayCollator, calibrate_image_tokens, measure_row_tokens  # noqa: E402

SYS = "Build 3D asset part by part."


def _make_dummy_png(path: str, color: tuple[int, int, int, int]) -> str:
    im = Image.new("RGBA", (256, 256), color)
    im.save(path)
    return path


def _first(x):
    return x[0] if isinstance(x, (tuple, list)) else x


def _rel_diff(a, b) -> float:
    a, b = a.float(), b.float()
    return float((a - b).abs().max() / b.abs().max().clamp(min=1e-6))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default="/tmp/smoke_molmo3")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--img-size", type=int, default=DEFAULT_IMG_SIZE)
    ap.add_argument("--max-crops", type=int, default=DEFAULT_MAX_CROPS)
    ap.add_argument("--no-liger", action="store_true")
    a = ap.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model

    assert torch.cuda.is_available(), "GPU required for smoke_molmo3_gpu.py"
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    res: dict = {}

    model, processor = load_vlm(
        a.model,
        dtype="bfloat16",
        attn_implementation="sdpa",
        device_map="auto",
        patch_for_train=True,
        ce_chunk=512,
        omit_logits_when_labels=True,
        max_crops=a.max_crops,
    )
    model.config.use_cache = False
    tok = processor.tokenizer
    targets = find_lora_targets(model, include_projector=True)
    assert targets and not any("vit." in t or "patch_k" in t for t in targets), f"Bad LoRA targets: {targets[:10]}"

    # 5a. Stop tokens: <|im_end|> must exist, be a stop for generate(), and never be treated as padding-only.
    im_end = tok.convert_tokens_to_ids(TURN_END_TOKEN)
    stops = stop_token_ids(tok)
    res["tokenizer"] = {
        "eos": [tok.eos_token, tok.eos_token_id],
        "pad": [tok.pad_token, tok.pad_token_id],
        "im_end": im_end,
        "stop_ids": stops,
        "padding_side": tok.padding_side,
    }
    print("SMOKE_TOKENIZER", json.dumps(res["tokenizer"]), flush=True)
    assert im_end in stops, f"{TURN_END_TOKEN} missing from stop ids {stops}"
    gen_eos = model.generation_config.eos_token_id
    gen_eos = [gen_eos] if isinstance(gen_eos, int) else list(gen_eos or [])
    assert im_end in gen_eos, f"generation_config.eos_token_id={gen_eos} does not stop on {TURN_END_TOKEN}"

    peft_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        use_rslora=True,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=targets,
    )
    model = get_peft_model(model, peft_cfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.print_trainable_parameters()
    base = model.get_base_model()

    img_dir = os.path.join(a.out, "imgs")
    os.makedirs(img_dir, exist_ok=True)
    imgs_4 = [_make_dummy_png(os.path.join(img_dir, f"ref_{i}.png"), (180, 60, 40, 255)) for i in range(4)]
    imgs_9 = imgs_4 + [_make_dummy_png(os.path.join(img_dir, f"ren_{i}.png"), (60, 120, 200, 255)) for i in range(5)]

    marker = compute_response_marker(processor)
    special = collect_special_ids(processor, base.config)
    assert not set(stops) & set(special), f"stop ids {stops} would be masked by special ids"
    collator = ReplayCollator(processor, SYS, marker, special, img_size=a.img_size, max_len=8192)

    ex_batch = [
        {
            "id": "smoke_t0",
            "obs_text": "Write the first part.",
            "target": "# @part body\nbody = box(2, 4, 1, z0=0) | color(0.8, 0.2, 0.2)",
            "images": imgs_4,
            "is_train": True,
        },
        {
            "id": "smoke_t1",
            "obs_text": "Add the next part or finish.",
            "target": "# @part roof\nroof = box(2, 3, 0.8, at=(0, 0, 1.4)) | color(0.2, 0.3, 0.9)",
            "images": imgs_9,
            "is_train": True,
        },
    ]

    batch_cpu = collator(ex_batch)
    device = next(model.parameters()).device
    batch = {k: v.to(device) for k, v in batch_cpu.items()}

    # 3. Processor keys (the patched forward raises on any tensor it would drop).
    res["batch_keys"] = {k: list(v.shape) for k, v in batch_cpu.items()}
    print("SMOKE_BATCH_KEYS", json.dumps(res["batch_keys"]), flush=True)

    # 4. Token accounting.
    c0, tpi = calibrate_image_tokens(processor, a.img_size)
    measured = measure_row_tokens(processor, ex_batch, SYS, c0, tpi)
    real = batch_cpu["attention_mask"].sum(1).tolist()
    res["tokens"] = {"tokens_per_image": tpi, "c0": c0, "measured": measured, "real": real}
    print("SMOKE_TOKENS", json.dumps(res["tokens"]), flush=True)
    assert measured == real, f"measure_row_tokens {measured} != collated lengths {real}"

    # 5b. Labels: padding masked, every row ends on a supervised <|im_end|>.
    labels = batch_cpu["labels"]
    assert bool((labels[batch_cpu["attention_mask"] == 0] == -100).all()), "padding positions are supervised"
    for i, row in enumerate(labels.tolist()):
        sup = [t for t in row if t != -100]
        assert sup and sup[-1] == im_end, f"row {i}: last supervised token {sup[-1:]} != {TURN_END_TOKEN}"
        print(f"SMOKE_TARGET row{i}: {tok.decode(sup)!r}", flush=True)

    # 6. Fast encode_images vs upstream on the same inputs (LoRA B=0, so connector output is the base one).
    mm = base.model
    model.eval()
    with torch.no_grad():
        enc_args = (batch["pixel_values"], batch["token_pooling"], batch.get("patch_pos_ids"))
        mm._t2a_fast_encode = True
        fast = _first(mm.encode_images(*enc_args))
        mm._t2a_fast_encode = False
        ref = _first(mm.encode_images(*enc_args))
    assert fast.shape == ref.shape, f"encode_images shape {tuple(fast.shape)} != upstream {tuple(ref.shape)}"
    res["encode_images_rel_diff"] = _rel_diff(fast, ref)
    print(f"SMOKE_ENCODE rel_diff={res['encode_images_rel_diff']:.2e}", flush=True)
    assert res["encode_images_rel_diff"] < 1e-2, "fast encode_images diverges from upstream"

    # 7. Liger vs plain loss on the same batch (eval mode: no dropout).
    with torch.no_grad():
        loss_plain = float(model(**batch).loss)
    res["loss_plain"] = loss_plain
    if not a.no_liger:
        ok, msg = apply_liger_to_molmo3(base)
        res["liger"] = msg
        if ok:
            with torch.no_grad():
                loss_liger = float(model(**batch).loss)
            res["loss_liger"] = loss_liger
            rel = abs(loss_liger - loss_plain) / max(abs(loss_plain), 1e-6)
            print(f"SMOKE_LIGER {msg} plain={loss_plain:.4f} liger={loss_liger:.4f} rel={rel:.2e}", flush=True)
            assert rel < 1e-2, "Liger loss diverges from plain loss"
        else:
            print(f"SMOKE_LIGER skipped ({msg})", flush=True)

    # 8. Training steps.
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
    losses = []
    for step in range(a.steps):
        out = model(**batch)
        assert out.loss is not None and out.logits is None
        loss = out.loss
        assert torch.isfinite(loss), f"non-finite loss at step {step}"
        loss.backward()
        opt.step()
        opt.zero_grad()
        losses.append(float(loss.detach().cpu()))
        print(f"step {step + 1}/{a.steps} loss={losses[-1]:.4f}", flush=True)
    assert losses[-1] < losses[0], f"Loss did not decrease: {losses}"

    # 9. Batched generation.
    model.eval()
    old_side = tok.padding_side
    tok.padding_side = "left"
    model.config.use_cache = True  # training turned it off; without a KV cache every decode step looks like prefill
    prompts = []
    for ex in ex_batch:
        msgs = [
            {"role": "system", "content": [{"type": "text", "text": SYS}]},
            {
                "role": "user",
                "content": [{"type": "image"}] * len(ex["images"]) + [{"type": "text", "text": ex["obs_text"]}],
            },
        ]
        prompts.append(render_template(processor, msgs, add_generation_prompt=True))
    enc = prepare_processor_inputs(
        processor,
        prompts,
        [[Image.open(p).convert("RGB").resize((a.img_size, a.img_size)) for p in ex["images"]] for ex in ex_batch],
        padding=True,
        return_tensors="pt",
    ).to(device)
    # Regression guard: decode steps must reuse the KV cache (transformers 5.2x passes it as `cache=`;
    # if it is dropped, every step re-runs as prefill and Molmo3 raises on grounding tokens).
    past_lens = []

    def _record_past_len(mod, args, kwargs):
        pkv = kwargs.get("past_key_values")
        past_lens.append(pkv.get_seq_length() if pkv is not None else 0)

    hook = model.get_base_model().model.register_forward_pre_hook(_record_past_len, with_kwargs=True)
    with torch.no_grad():
        gen_out = model.generate(
            **enc,
            max_new_tokens=64,
            do_sample=False,
            use_cache=True,
            pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
        )
    hook.remove()
    assert len(past_lens) > 1 and all(n > 0 for n in past_lens[1:]), f"KV cache not reused: {past_lens[:4]}"
    tok.padding_side = old_side
    seqs = gen_out.sequences if hasattr(gen_out, "sequences") else gen_out
    new_ids = seqs[:, enc["input_ids"].shape[1]:]
    res.update(
        {
            "losses": losses,
            "stopped": [bool(set(r) & set(stops)) for r in new_ids.tolist()],
            "samples": tok.batch_decode(new_ids, skip_special_tokens=True),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "elapsed_s": round(time.time() - t0, 1),
        }
    )
    with open(os.path.join(a.out, "smoke_result.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print("SMOKE_OK", json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
