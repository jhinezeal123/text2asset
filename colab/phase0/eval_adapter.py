"""Sinh code từ model HuggingFace (zero-shot hoặc có LoRA adapter) để score.py chấm trên 3DCodeBench / held-out."""

import argparse
import gc
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sft_gpu import configure_vision_processor, load_vlm_model, render_template  # noqa: E402


def log(msg):
    print(f"[eval {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def clean_code(text: str) -> str:
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    if "<channel|>" in text:
        text = text.rsplit("<channel|>", 1)[1]
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S)
    if blocks:
        return max(blocks, key=len).strip() + "\n"
    text = re.sub(r"^\s*```(?:python|py)?\s*\n", "", text)
    text = re.sub(r"\n```\s*$", "", text)
    return text.strip() + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--adapter", default="", help="đường dẫn LoRA adapter (trống = zero-shot)")
    p.add_argument("--tag", required=True)
    p.add_argument("--work", default="/content/t2a")
    p.add_argument("--settings", default="image,text")
    p.add_argument("--img-tokens", type=int, default=280)
    p.add_argument("--max-new-tokens", type=int, default=12288)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--quant", choices=["auto", "none", "4bit"], default="auto")
    p.add_argument("--only", default="", help="danh sách task id phẩy hoặc đường dẫn tới split.json (lọc heldout_categories)")
    a = p.parse_args()

    import torch
    from PIL import Image
    from transformers import AutoProcessor, BitsAndBytesConfig

    with open(os.path.join(a.work, "tasks.jsonl"), encoding="utf-8") as f:
        tasks = [json.loads(l) for l in f if l.strip()]

    if a.only:
        if a.only.endswith(".json") and os.path.exists(a.only):
            with open(a.only, encoding="utf-8") as f:
                held = set(json.load(f).get("heldout_categories", []))
            tasks = [t for t in tasks if re.sub(r"Factory$", "", t["category"]) in held]
            log(f"lọc {len(tasks)} task thuộc {len(held)} category held-out từ {a.only}")
        else:
            keep = {x.strip() for x in a.only.split(",") if x.strip()}
            tasks = [t for t in tasks if t["id"] in keep]
            log(f"lọc {len(tasks)} task theo --only")

    sysp = {}
    for s in ("text", "image"):
        with open(os.path.join(a.work, "bench", f"{s}_to_3d_system_prompt.txt"), encoding="utf-8") as f:
            sysp[s] = f.read()

    out_path = os.path.join(a.work, "gen", f"{a.tag}.jsonl")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    done = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            for l in f:
                if l.strip():
                    r = json.loads(l)
                    done.add((r["task"], r["setting"]))

    hf_token = os.environ.get("HF_TOKEN") or None
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    processor = AutoProcessor.from_pretrained(a.model, token=hf_token)
    configure_vision_processor(processor, a.img_tokens)
    tok = processor.tokenizer

    def load_model_for_eval(use_4bit_flag: bool):
        kw = {"dtype": torch.bfloat16, "device_map": "auto", "attn_implementation": "sdpa", "token": hf_token}
        if use_4bit_flag:
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        m, hk = load_vlm_model(a.model, kw, try_hub_kernels=True)
        if a.adapter:
            from peft import PeftModel

            m = PeftModel.from_pretrained(m, a.adapter)
            if not use_4bit_flag and hasattr(m, "merge_and_unload"):
                m = m.merge_and_unload()
        m.eval()
        return m, hk

    t0 = time.time()
    is_small = any(k in a.model.lower() for k in ("e2b", "e4b", "4b", "7b", "8b", "9b"))
    if a.quant == "none":
        use_4bit = False
        model, hub_kernels_ok = load_model_for_eval(False)
    elif a.quant == "4bit":
        use_4bit = True
        model, hub_kernels_ok = load_model_for_eval(True)
    else:
        want_4bit = not (vram_gb >= 21.0 and is_small)
        try:
            use_4bit = want_4bit
            model, hub_kernels_ok = load_model_for_eval(use_4bit)
        except torch.cuda.OutOfMemoryError:
            if want_4bit:
                raise
            log("WARN bf16 nạp/merge hết VRAM -> fallback 4-bit QLoRA")
            gc.collect()
            torch.cuda.empty_cache()
            use_4bit = True
            model, hub_kernels_ok = load_model_for_eval(True)

    log(
        f"nạp model xong ({time.time() - t0:.0f}s), HUB_KERNELS={hub_kernels_ok}, "
        f"adapter={a.adapter or 'none'}, quant={'4bit' if use_4bit else 'bf16+merged'}, "
        f"VRAM {torch.cuda.memory_allocated() / 2**30:.1f} GB"
    )

    for setting in [s.strip() for s in a.settings.split(",") if s.strip()]:
        todo = [t for t in tasks if (t["id"], setting) not in done]
        log(f"bắt đầu {setting}: {len(todo)}/{len(tasks)} task")
        for idx, t in enumerate(todo, 1):
            t1 = time.time()
            imgs = []
            if setting == "image":
                for pth in t["images"]:
                    with Image.open(pth) as im:
                        rgb = im.convert("RGB")
                        if rgb.size != (448, 448):
                            rgb = rgb.resize((448, 448), Image.Resampling.LANCZOS)
                        imgs.append(rgb)
                u_content = [{"type": "image"}] * len(imgs) + [{"type": "text", "text": t["image_prompt"]}]
            else:
                u_content = [{"type": "text", "text": t["text_prompt"]}]
            msgs = [{"role": "system", "content": [{"type": "text", "text": sysp[setting]}]}, {"role": "user", "content": u_content}]
            prompt = render_template(processor, msgs, add_generation_prompt=True)
            proc_kw = {"images": [imgs]} if imgs else {}
            inputs = processor(text=[prompt], return_tensors="pt", **proc_kw).to(model.device)
            in_len = int(inputs["input_ids"].shape[1])

            gen_kw = {
                "max_new_tokens": a.max_new_tokens,
                "pad_token_id": tok.pad_token_id or tok.eos_token_id,
                "do_sample": a.temperature > 0,
            }
            if tok.eos_token_id is not None:
                gen_kw["eos_token_id"] = tok.eos_token_id
            if a.temperature > 0:
                gen_kw["temperature"] = a.temperature
                gen_kw["top_p"] = 0.95

            with torch.inference_mode():
                out_ids = model.generate(**inputs, **gen_kw)
            gen_ids = out_ids[0, in_len:]
            n_out = int(gen_ids.shape[0])
            raw = tok.decode(gen_ids, skip_special_tokens=True)
            del inputs, out_ids, gen_ids
            torch.cuda.empty_cache()
            fin = "length" if n_out >= a.max_new_tokens else "stop"
            rec = {
                "tag": a.tag,
                "model": a.model + (f"+{os.path.basename(a.adapter.rstrip('/'))}" if a.adapter else ""),
                "task": t["id"],
                "setting": setting,
                "thinking": "off",
                "raw": raw,
                "code": clean_code(raw),
                "out_tokens": n_out,
                "finish_reason": fin,
                "prompt_tokens": in_len,
            }
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            dt = time.time() - t1
            log(f"{setting} {idx}/{len(todo)} {t['id']}: {n_out} tok, {dt:.1f}s ({n_out / max(dt, 1e-6):.1f} tok/s), fin={fin}")
    log("EVAL_DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback

        traceback.print_exc()
        print(f"[eval] EVAL_FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
        raise SystemExit(1)
