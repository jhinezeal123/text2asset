"""Sinh ảnh cho mọi tổ hợp của MỘT mô hình nền (chạy trong tiến trình riêng để giải phóng VRAM khi xong).

python remote_gen.py --gen zit --items items.json --out OUT [--combo-budget 1800]
Ghi OUT/images/<combo>/<idx>.png và nối thêm OUT/images/meta.jsonl.

Bài học từ lần chạy thử trên T4 (sm_75, 15 GB/GPU, không bf16 gốc):
- Z-Image-Turbo fp16 → NaN (ảnh hỏng); bf16 đầy đủ → OOM ở GPU0 (transformer 12.3 GB + attention bf16 không có
  kernel tiết kiệm bộ nhớ trên sm_75). Cách chữa: lưu weights transformer dạng fp8, tính bf16 (layerwise casting).
- FLUX.1-dev NF4 với device_map="balanced" → diffusers đẩy một phần sang CPU, bnb từ chối. Cách chữa: 2 giai đoạn —
  nạp text encoder mã hóa hết prompt rồi giải phóng, sau đó nạp transformer + VAE trên GPU0.
- FLUX.2 klein 4B fp16 + device_map="balanced": chạy tốt (~10 s/ảnh 1024²).
"""
import argparse
import gc
import json
import os
import sys
import time
import traceback

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import GENS  # noqa: E402

DT = {"fp16": torch.float16, "bf16": torch.bfloat16}


def log(*a):
    print(time.strftime("%H:%M:%S"), "[gen]", *a, flush=True)


def degenerate(img) -> bool:
    a = np.asarray(img.convert("RGB"), dtype=np.float32)
    return bool(not np.isfinite(a).all() or a.std() < 3.0 or a.mean() < 5.0)


def free():
    gc.collect()
    torch.cuda.empty_cache()


class Generator:
    """Bọc pipeline diffusers theo từng mô hình nền; giao diện chung: load_lora / unload_lora / __call__(item)."""

    def __init__(self, gen: str, dtype, items: list):
        self.gen, self.dtype, self.g = gen, dtype, GENS[gen]
        self.embeds = {}
        t0 = time.time()
        if self.g.get("two_stage"):
            self._load_two_stage(items)
        else:
            self._load_balanced()
        self.pipe.set_progress_bar_config(disable=True)
        log(f"nạp {self.g['repo']} dtype={dtype} trong {time.time() - t0:.0f}s; "
            f"device_map={getattr(self.pipe, 'hf_device_map', None)}")

    # -- nạp
    def _load_balanced(self):
        from diffusers import DiffusionPipeline
        kw = {"torch_dtype": self.dtype}
        if torch.cuda.device_count() > 1:
            kw["device_map"] = "balanced"
        self.pipe = DiffusionPipeline.from_pretrained(self.g["repo"], **kw)
        if "device_map" not in kw:
            self.pipe.to("cuda")
        if self.g.get("fp8_storage"):
            self.pipe.transformer.enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn,
                                                           compute_dtype=self.dtype)
            free()
            log(f"transformer: lưu fp8, tính {self.dtype}; VRAM GPU0 {torch.cuda.memory_allocated(0) / 2**30:.1f} GiB")

    def _set_4bit_compute(self, model):
        import bitsandbytes as bnb
        n = 0
        for m in model.modules():
            if isinstance(m, bnb.nn.Linear4bit):
                m.compute_dtype = self.dtype
                n += 1
        return n

    def _load_two_stage(self, items):
        from diffusers import FluxPipeline
        repo = self.g["repo"]
        # giai đoạn A: chỉ text encoder, mã hóa mọi prompt của mô hình này
        te = FluxPipeline.from_pretrained(repo, transformer=None, vae=None, torch_dtype=self.dtype)
        te.text_encoder.to("cuda:0")
        if next(te.text_encoder_2.parameters()).device.type != "cuda":
            te.text_encoder_2.to("cuda:0")
        with torch.no_grad():
            for it in items:
                pe, pp, _ = te.encode_prompt(prompt=it["prompt"], prompt_2=None, device=torch.device("cuda:0"),
                                             num_images_per_prompt=1, max_sequence_length=512)
                self.embeds[it["id"]] = (pe.cpu(), pp.cpu())
        log(f"đã mã hóa {len(self.embeds)} prompt; giải phóng text encoder")
        del te
        free()
        # giai đoạn B: transformer NF4 + VAE trên GPU0
        self.pipe = FluxPipeline.from_pretrained(repo, text_encoder=None, text_encoder_2=None, tokenizer=None,
                                                 tokenizer_2=None, torch_dtype=self.dtype)
        if next(self.pipe.transformer.parameters()).device.type != "cuda":
            self.pipe.transformer.to("cuda:0")
        self.pipe.vae.to("cuda:0")
        log(f"transformer NF4: compute_dtype={self.dtype} cho {self._set_4bit_compute(self.pipe.transformer)} lớp")

    # -- LoRA
    def load_lora(self, lora):
        self.pipe.load_lora_weights(lora[0], weight_name=lora[1], adapter_name="style")

    def unload_lora(self):
        self.pipe.unload_lora_weights()

    # -- sinh
    def __call__(self, it):
        kw = {"num_inference_steps": self.g["steps"], "height": self.g["size"], "width": self.g["size"],
              "generator": torch.Generator("cpu").manual_seed(it["seed"])}
        if self.g["guidance"] is not None:
            kw["guidance_scale"] = self.g["guidance"]
        if self.embeds:
            pe, pp = self.embeds[it["id"]]
            kw["prompt_embeds"] = pe.to("cuda:0", self.dtype)
            kw["pooled_prompt_embeds"] = pp.to("cuda:0", self.dtype)
        else:
            kw["prompt"] = it["prompt"]
        return self.pipe(**kw).images[0]

    def close(self):
        del self.pipe
        self.embeds = {}
        free()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--combo-budget", type=float, default=1800, help="giây tối đa mỗi tổ hợp")
    ap.add_argument("--shard-k", type=int, default=0, help="chỉ làm các idx %% shard_n == shard_k")
    ap.add_argument("--shard-n", type=int, default=1)
    a = ap.parse_args()

    items = [it for it in json.load(open(a.items))
             if it["gen"] == a.gen and it["idx"] % a.shard_n == a.shard_k]
    if not items:
        return
    os.makedirs(f"{a.out}/images", exist_ok=True)
    meta_f = open(f"{a.out}/images/meta.jsonl", "a", encoding="utf-8")

    bf16_native = torch.cuda.get_device_capability(0)[0] >= 8
    dtypes = [torch.bfloat16] if bf16_native else [DT[d] for d in GENS[a.gen].get("t4_dtypes", ["fp16", "bf16"])]
    di = 0
    G = Generator(a.gen, dtypes[di], items)
    checked = False

    combos = []
    for it in items:
        if it["combo"] not in combos:
            combos.append(it["combo"])

    for combo in combos:
        c_items = [it for it in items if it["combo"] == combo]
        lora = c_items[0]["lora"]
        os.makedirs(f"{a.out}/images/{combo}", exist_ok=True)
        if lora:
            try:
                G.load_lora(lora)
                log(f"{combo}: đã nạp LoRA {lora[0]}")
            except Exception as e:
                log(f"{combo}: LỖI nạp LoRA → bỏ tổ hợp: {type(e).__name__}: {e}")
                traceback.print_exc()
                for it in c_items:
                    meta_f.write(json.dumps({**it, "ok": False, "error": f"lora_load: {type(e).__name__}: {e}"[:400]}) + "\n")
                meta_f.flush()
                continue
        for d in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(d)
        t_combo = time.time()
        combo_dead = False
        for it in c_items:
            if time.time() - t_combo > a.combo_budget:
                log(f"{combo}: hết ngân sách {a.combo_budget:.0f}s, bỏ {it['id']}")
                meta_f.write(json.dumps({**it, "ok": False, "error": "budget"}) + "\n")
                continue
            rec = {**it, "ok": False}
            try:
                torch.cuda.synchronize()
                t0 = time.time()
                img = G(it)
                torch.cuda.synchronize()
                dt = time.time() - t0
                bad = degenerate(img)
                if bad and not checked and di + 1 < len(dtypes):
                    log(f"{combo}: ảnh đầu hỏng ở {dtypes[di]} → nạp lại {dtypes[di + 1]}")
                    if lora:
                        G.unload_lora()
                    G.close()
                    di += 1
                    G = Generator(a.gen, dtypes[di], items)
                    if lora:
                        combo_dead = True  # nạp lại LoRA lỗi → không sinh tiếp tổ hợp này mà thiếu LoRA
                        G.load_lora(lora)
                        combo_dead = False
                    t0 = time.time()
                    img = G(it)
                    torch.cuda.synchronize()
                    dt = time.time() - t0
                    bad = degenerate(img)
                checked = True
                path = f"{a.out}/images/{combo}/{it['idx']:02d}.png"
                img.save(path)
                rec.update(ok=not bad, degenerate=bad, path=path, gen_s=round(dt, 2),
                           dtype=str(dtypes[di]).replace("torch.", ""), size=list(img.size),
                           repo=GENS[a.gen]["repo"], gen_license=GENS[a.gen]["license"])
                log(f"{it['id']}: {dt:.1f}s{' HỎNG' if bad else ''} | {it['prompt'][:70]}")
            except Exception as e:
                rec["error"] = f"{type(e).__name__}: {e}"[:400]
                log(f"{it['id']}: LỖI {rec['error'][:200]}")
                traceback.print_exc()
                free()
            meta_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            meta_f.flush()
            if combo_dead:
                log(f"{combo}: bỏ phần còn lại vì không nạp lại được LoRA")
                lora = None
                break
        peaks = [round(torch.cuda.max_memory_allocated(d) / 2**30, 2) for d in range(torch.cuda.device_count())]
        log(f"{combo}: xong trong {time.time() - t_combo:.0f}s, VRAM đỉnh (GiB/GPU) {peaks}")
        with open(f"{a.out}/images/combo_stats.jsonl", "a") as f:
            f.write(json.dumps({"combo": combo, "shard": f"{a.shard_k}/{a.shard_n}",
                                "wall_s": round(time.time() - t_combo, 1), "peak_gib": peaks,
                                "dtype": str(dtypes[di]).replace("torch.", "")}) + "\n")
        if lora:
            try:
                G.unload_lora()
            except Exception as e:
                log(f"unload LoRA lỗi: {e}")
    meta_f.close()


if __name__ == "__main__":
    main()
