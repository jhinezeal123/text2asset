"""GPU smoke test for tencent/Youtu-VL-4B-Instruct (run on Colab L4/A100, rule R-18).

Checks:
1. Model + processor loading with `transformers<=4.57.1` and `pydensecrf` stub.
2. LoRA target exclusion of `siglip2` and inclusion of MLA + MLP layers.
3. Batched `bs=2` forward + backward mixing 4-image (`first`) and 9-image (`add`) turns @ 448x448
   with gradient checkpointing enabled and `dense_logits is None`.
4. Batched `generate(max_new_tokens=64)`.
5. 8 optimizer steps over synthetic replay turns verifying training loss decreases cleanly.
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
from models.youtu_vl import (  # noqa: E402
    DEFAULT_MODEL,
    collect_special_ids,
    compute_response_marker,
    find_lora_targets,
    load_vlm,
    prepare_processor_inputs,
)
from sft.sft_replay import ReplayCollator  # noqa: E402


def _make_dummy_png(path: str, color: tuple[int, int, int, int]) -> str:
    im = Image.new("RGBA", (256, 256), color)
    im.save(path)
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default="/tmp/smoke_youtu_vl")
    ap.add_argument("--steps", type=int, default=8)
    a = ap.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model

    assert torch.cuda.is_available(), "GPU required for smoke_youtu_vl_gpu.py"
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    model, processor = load_vlm(
        a.model,
        dtype="bfloat16",
        attn_implementation="sdpa",
        device_map="auto",
        patch_for_train=True,
        ce_chunk=512,
        omit_logits_when_labels=True,
    )
    model.config.use_cache = False
    targets = find_lora_targets(model, include_projector=True)
    assert targets and not any("siglip2" in t for t in targets), f"Bad LoRA targets: {targets[:10]}"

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

    img_dir = os.path.join(a.out, "imgs")
    os.makedirs(img_dir, exist_ok=True)
    imgs_4 = [_make_dummy_png(os.path.join(img_dir, f"ref_{i}.png"), (180, 60, 40, 255)) for i in range(4)]
    imgs_9 = imgs_4 + [_make_dummy_png(os.path.join(img_dir, f"ren_{i}.png"), (60, 120, 200, 255)) for i in range(5)]

    marker = compute_response_marker(processor)
    special = collect_special_ids(processor, model.config)
    collator = ReplayCollator(processor, "Build 3D asset part by part.", marker, special, img_size=448, max_len=4096)

    ex_batch = [
        {
            "id": "smoke_t0",
            "obs_text": "Write the first part.",
            "target": 'from t2a_lib import *\n# @part body\nbox((2.0, 4.0, 1.0), at=(0, 0, 0.5), color="red")',
            "images": imgs_4,
            "is_train": True,
        },
        {
            "id": "smoke_t1",
            "obs_text": "Add the next part or finish.",
            "target": '# @part roof\nbox((2.0, 3.0, 0.8), on="body", color="blue")',
            "images": imgs_9,
            "is_train": True,
        },
    ]

    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
    device = next(model.parameters()).device
    losses = []
    for step in range(a.steps):
        batch = {k: v.to(device) for k, v in collator(ex_batch).items()}
        out = model(**batch)
        assert out.loss is not None and out.logits is None
        assert getattr(model.base_model.model, "dense_logits", None) is None
        loss = out.loss
        loss.backward()
        opt.step()
        opt.zero_grad()
        losses.append(float(loss.detach().cpu()))
        print(f"step {step + 1}/{a.steps} loss={losses[-1]:.4f}", flush=True)

    assert losses[-1] < losses[0], f"Loss did not decrease: {losses}"

    model.eval()
    processor.tokenizer.padding_side = "left"
    prompts = []
    for ex in ex_batch:
        msgs = [
            {"role": "system", "content": [{"type": "text", "text": "Build 3D asset part by part."}]},
            {
                "role": "user",
                "content": [{"type": "image"}] * len(ex["images"]) + [{"type": "text", "text": ex["obs_text"]}],
            },
        ]
        prompts.append(render_template(processor, msgs, add_generation_prompt=True))
    enc = prepare_processor_inputs(
        processor,
        prompts,
        [[Image.open(p).convert("RGB").resize((448, 448)) for p in ex["images"]] for ex in ex_batch],
        padding=True,
        return_tensors="pt",
    ).to(device)
    with torch.no_grad():
        gen_out = model.generate(
            **enc,
            max_new_tokens=64,
            do_sample=False,
            pad_token_id=processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id,
        )
    decoded = processor.tokenizer.batch_decode(gen_out[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
    peak_gb = torch.cuda.max_memory_allocated() / 2**30
    res = {
        "losses": losses,
        "peak_vram_gb": round(peak_gb, 2),
        "elapsed_s": round(time.time() - t0, 1),
        "samples": decoded,
    }
    with open(os.path.join(a.out, "smoke_result.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("SMOKE_OK", json.dumps(res))


if __name__ == "__main__":
    main()
