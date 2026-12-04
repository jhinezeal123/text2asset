"""Đo độ bền theo nền của một checkpoint SFT, tách 2 giai đoạn để chạy trên 2 loại máy:

  gen    (GPU, vd Colab A100): base + adapter (merge) → sinh code greedy cho mọi task trong tasks_bg.jsonl → gen.jsonl
  score  (CPU, Kaggle): render code bằng harness (sandbox) → chấm với target → per_sample.jsonl, summary.json,
         summary.md, metric_report.json (Spearman giữa IoU/F-score/NC/DINO/Chamfer), sheet_<id>.png
         --target-geo gt.jsonl: thêm pháp tuyến cho target dựng trước (cần cho normal consistency)

python sft/eval_bg.py gen   --root out/bg_eval --adapter results/sft_v2_final --out out/bg_eval/gen_v2.jsonl
python sft/eval_bg.py score --root out/bg_eval --gen out/bg_eval/gen_v2.jsonl --out out/bg_eval/score_v2

Prompt/ảnh khớp SFT: system prompt image_to_3d (sft/prompts), user prompt chuẩn, 4 ảnh 378 RGB (đã ghép nền sẵn).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from algo.prompting import (clean_code, configure_vision_processor, load_images, make_msgs,  # noqa: E402
                            render_template, system_prompt)
from algo.code_style import style_stats  # noqa: E402
from models.molmo3 import (  # noqa: E402
    DEFAULT_MAX_CROPS,
    DEFAULT_MODEL,
    is_molmo3,
    load_vlm,
    prepare_processor_inputs,
    save_molmo3_processor,
    stop_token_ids,
)

SYS_PROMPT = os.path.join(HERE, "prompts", "image_to_3d_system_prompt.txt")


def log(*a):
    print(time.strftime("[evalbg %H:%M:%S]"), *a, flush=True)


def load_tasks(root, path=None):
    path = path or os.path.join(root, "tasks_bg.jsonl")
    out = []
    for line in open(path, encoding="utf-8"):
        if line.strip():
            t = json.loads(line)
            t["images"] = [os.path.join(root, p) for p in t["images_rel"]]
            t["target_dir"] = os.path.join(root, t["target_rel"])
            out.append(t)
    return out


# ------------------------------------------------------------------------------------------------ gen (GPU)
def merge_adapter(a):
    """base + adapter SFT → thư mục model đã merge."""
    if os.path.exists(os.path.join(a.merged, "config.json")):  # kiểm tra TRƯỚC import: venv vLLM không có peft
        log("dùng model đã merge:", a.merged)
        return a.merged
    log(f"merge {a.adapter} vào {a.model} ({a.dtype}) → {a.merged}")
    model, proc = load_vlm(
        a.model,
        dtype=a.dtype,
        device_map="cpu",
        adapter_path=a.adapter or "",
        merge_adapter=bool(a.adapter),
        patch_for_train=False,
        img_tokens=280,
        max_crops=a.max_crops,
    )
    model.save_pretrained(a.merged, safe_serialization=True)
    save_molmo3_processor(proc, a.merged)
    del model
    return a.merged


def build_prompts(tasks, proc, sys_text):
    out = []
    for t in tasks:
        imgs = load_images(t["images"])
        msgs = make_msgs(sys_text, [os.path.basename(p) for p in t["images"]], len(imgs))
        out.append((render_template(proc, msgs, True), imgs))
    return out


def gen_vllm(a, tasks, sys_text):
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    path = merge_adapter(a)
    proc = AutoProcessor.from_pretrained(path, trust_remote_code=is_molmo3(a.model))
    configure_vision_processor(proc, 280, max_crops=a.max_crops)
    prompts = build_prompts(tasks, proc, sys_text)
    # kiểm tra số token prompt HF vs vLLM (lệch → tiền xử lý ảnh khác SFT)
    hf_len = int(prepare_processor_inputs(proc, [prompts[0][0]], [prompts[0][1]], return_tensors="pt")["input_ids"].shape[1])
    llm = LLM(model=path, tensor_parallel_size=a.tp, dtype={"bf16": "bfloat16", "fp16": "float16"}[a.dtype],
              max_model_len=a.max_model_len, gpu_memory_utilization=a.vllm_mem, limit_mm_per_prompt={"image": 4},
              trust_remote_code=is_molmo3(a.model), seed=0)
    sp = SamplingParams(n=1, temperature=0.0, max_tokens=a.max_new_tokens)
    inputs = [{"prompt": p, "multi_modal_data": {"image": imgs}} for p, imgs in prompts]
    t0 = time.time()
    outs = llm.generate(inputs, sp, use_tqdm=True)
    n_tok = sum(len(o.outputs[0].token_ids) for o in outs)
    log(f"vLLM: {len(outs)} mẫu, {n_tok} token trong {time.time() - t0:.0f}s; prompt token HF={hf_len} "
        f"vLLM={len(outs[0].prompt_token_ids)}" + ("" if hf_len == len(outs[0].prompt_token_ids) else "  WARN LỆCH"))
    return [(o.outputs[0].text, len(o.outputs[0].token_ids), o.outputs[0].finish_reason, len(o.prompt_token_ids))
            for o in outs]


def gen_hf(a, tasks, sys_text):
    import torch

    merged = getattr(a, "model_for_hf", None)  # đã merge sẵn (từ bước vLLM) → nạp thẳng, khỏi merge lại
    model, proc = load_vlm(
        merged or a.model,
        dtype=a.dtype,
        device_map="auto",
        adapter_path="" if merged else (a.adapter or ""),
        merge_adapter=(not merged and bool(a.adapter)),
        patch_for_train=True,
        omit_logits_when_labels=False,
        img_tokens=280,
        max_crops=a.max_crops,
    )
    configure_vision_processor(proc, 280, max_crops=a.max_crops)
    proc.tokenizer.padding_side = "left"
    model.eval()
    prompts = build_prompts(tasks, proc, sys_text)
    tok = proc.tokenizer
    eos = (set(stop_token_ids(tok)) | {tok.pad_token_id}) - {None}  # <|im_end|> kết thúc lượt SFT
    res = []
    for i in range(0, len(prompts), a.batch):
        chunk = prompts[i:i + a.batch]
        enc = prepare_processor_inputs(proc, [p for p, _ in chunk], [im for _, im in chunk], padding=True,
                                       return_tensors="pt").to(model.device)
        P = enc["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        seqs = out.sequences if hasattr(out, "sequences") else out
        for j, row in enumerate(seqs[:, P:].tolist()):
            ids, stopped = [], False
            for t in row:
                if t in eos:  # gồm cả pad của các chuỗi đã xong sớm trong batch
                    stopped = True
                    break
                ids.append(t)
            fin = "stop" if stopped else "length"
            res.append((tok.decode(ids, skip_special_tokens=True), len(ids), fin,
                        int(enc["attention_mask"][j].sum())))
        log(f"HF gen {min(i + a.batch, len(prompts))}/{len(prompts)}")
    return res


def cmd_gen(a):
    tasks = load_tasks(a.root, a.tasks)
    if a.limit:
        tasks = tasks[:a.limit]
    sys_text = system_prompt(open(a.system_prompt, encoding="utf-8").read(), False)
    a.merged = a.merged or os.path.join(os.path.dirname(os.path.abspath(a.out)), "_merged")
    if a.merge_only:
        merge_adapter(a)
        log("MERGE_DONE", a.merged)
        return
    log(f"{len(tasks)} task, backend={a.backend}, adapter={a.adapter or 'none'}")
    if a.backend == "vllm" and is_molmo3(a.model) and not a.no_fallback:
        log("vLLM chuẩn chưa hỗ trợ Molmo3ForConditionalGeneration (cần plugin molmo3-vllm) -> dùng HF generate (batched SDPA)")
        outs = gen_hf(a, tasks, sys_text)
    elif a.backend == "vllm":
        try:
            outs = gen_vllm(a, tasks, sys_text)
        except Exception as e:  # vLLM chưa hỗ trợ / lỗi cài đặt → vẫn có kết quả bằng HF (chậm hơn)
            if a.no_fallback:
                raise
            import traceback
            traceback.print_exc()
            log(f"WARN vLLM lỗi ({type(e).__name__}: {str(e)[:200]}) → chuyển sang HF generate")
            import gc
            gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
            a.model_for_hf = a.merged if os.path.exists(os.path.join(a.merged, "config.json")) else None
            outs = gen_hf(a, tasks, sys_text)
    else:
        outs = gen_hf(a, tasks, sys_text)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for t, (text, n, fin, p_len) in zip(tasks, outs):
            f.write(json.dumps({"id": t["id"], "base_id": t["base_id"], "bg": t["bg"], "code": clean_code(text),
                                "out_tokens": n, "finish_reason": fin, "prompt_tokens": p_len,
                                "ckpt": a.tag or os.path.basename(os.path.normpath(a.adapter or a.model))},
                               ensure_ascii=False) + "\n")
    log(f"GEN_DONE → {a.out}")


# ------------------------------------------------------------------------------------------------ score (CPU)
def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _se(xs):
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return None
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1) / len(xs))


def summarize(rows, ref_bg="black"):
    kinds = sorted({r["bg"] for r in rows}, key=lambda k: (k != ref_bg, k))
    by = {(r["base_id"], r["bg"]): r for r in rows}
    bases = sorted({r["base_id"] for r in rows})
    summ = {}
    for k in kinds:
        rs = [by[(b, k)] for b in bases if (b, k) in by]
        iou_all = [r.get("iou") if r["ok_score"] else 0.0 for r in rs]
        ok = [r for r in rs if r["ok_score"]]
        d = {"n": len(rs), "exec_rate": _mean([1.0 if r["ok_score"] else 0.0 for r in rs]),
             "trunc_rate": _mean([1.0 if r["finish_reason"] == "length" else 0.0 for r in rs]),
             "iou_all": _mean(iou_all), "sem_all": _mean([r.get("sem") if r["ok_score"] else 0.0 for r in rs]),
             "f5_all": _mean([(r.get("f_5") or 0.0) if r["ok_score"] else 0.0 for r in rs]),
             "total_all": _mean([r.get("total") for r in rs]),
             "iou_ok": _mean([r.get("iou") for r in ok]),
             "f5_ok": _mean([r.get("f_5") for r in ok]), "f2_ok": _mean([r.get("f_2") for r in ok]),
             "nc_ok": _mean([r.get("nc") for r in ok]), "sem_cos_ok": _mean([r.get("sem_cos") for r in ok]),
             "chamfer_ok": _mean([r.get("chamfer") for r in ok]),
             "cd_sim_ok": _mean([r.get("cd_sim") for r in ok]),
             "out_tokens": _mean([r["out_tokens"] for r in rs]),
             # lưới an toàn chống thiên vị thư viện (algo/code_style.py): bộ eval này là bpy thuần
             "lib_rate": _mean([1.0 if r.get("uses_lib") else 0.0 for r in rs]),
             "plain_rate": _mean([1.0 if r.get("uses_plain") else 0.0 for r in rs])}
        if k != ref_bg:  # so cặp với nền đen (cùng object)
            pairs = [(by[(b, ref_bg)], by[(b, k)]) for b in bases if (b, ref_bg) in by and (b, k) in by]
            v = lambda r, key: (r.get(key) or 0.0) if r["ok_score"] else 0.0  # noqa: E731 — thất bại = 0
            di = [v(y, "iou") - v(x, "iou") for x, y in pairs]
            df = [v(y, "f_5") - v(x, "f_5") for x, y in pairs]
            de = [(1.0 if y["ok_score"] else 0.0) - (1.0 if x["ok_score"] else 0.0) for x, y in pairs]
            d.update(d_iou_vs_black=_mean(di), se_d_iou=_se(di), d_f5_vs_black=_mean(df), se_d_f5=_se(df),
                     d_exec_vs_black=_mean(de), se_d_exec=_se(de),
                     lost_exec=sum(1 for x, y in pairs if x["ok_score"] and not y["ok_score"]),
                     gained_exec=sum(1 for x, y in pairs if y["ok_score"] and not x["ok_score"]))
        summ[k] = d
    return summ


def to_markdown(summ, title):
    f = lambda v, p=3: "—" if v is None else (f"{v:+.{p}f}" if isinstance(v, float) and v < 0 else f"{v:.{p}f}")  # noqa: E731
    lines = [f"# {title}", "", "Tất cả = tính cả mẫu lỗi là 0. Chạy được = chỉ mẫu chạy được.", "",
             "| nền | n | chạy được | IoU (tất cả) | F@5% (tất cả) | DINO (tất cả) | ΔIoU vs đen (±SE) | "
             "ΔF@5% vs đen (±SE) | Δchạy được vs đen | mất / được | cắt cụt |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, d in summ.items():
        pm = lambda key, se: "mốc" if key not in d else f"{f(d[key])} ± {f(d[se])}"  # noqa: E731
        lg = "" if "lost_exec" not in d else f"{d['lost_exec']} / {d['gained_exec']}"
        lines.append(f"| {k} | {d['n']} | {f(d['exec_rate'])} | {f(d['iou_all'])} | {f(d.get('f5_all'))} | "
                     f"{f(d['sem_all'])} | {pm('d_iou_vs_black', 'se_d_iou')} | {pm('d_f5_vs_black', 'se_d_f5')} | "
                     f"{pm('d_exec_vs_black', 'se_d_exec')} | {lg} | {f(d['trunc_rate'])} |")
    lines += ["", "Chỉ mẫu chạy được:", "", "| nền | IoU | F@2% | F@5% | NC | DINO cos | Chamfer |",
              "|---|---|---|---|---|---|---|"]
    for k, d in summ.items():
        lines.append(f"| {k} | {f(d.get('iou_ok'))} | {f(d.get('f2_ok'))} | {f(d.get('f5_ok'))} | {f(d.get('nc_ok'))} | "
                     f"{f(d.get('sem_cos_ok'))} | {f(d.get('chamfer_ok'))} |")
    lines += ["", "Kiểu code (lưới an toàn chống thiên vị t2a_lib; bộ eval này là bpy thuần):", "",
              "| nền | dùng t2a_lib | tự dựng bằng bpy thuần |", "|---|---|---|"]
    for k, d in summ.items():
        lines.append(f"| {k} | {f(d.get('lib_rate'))} | {f(d.get('plain_rate'))} |")
    return "\n".join(lines) + "\n"


METRIC_KEYS = ["iou", "edge", "sem_cos", "f_2", "f_5", "nc", "chamfer"]


def _rank(x):
    o = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    r[o] = np.arange(len(x))
    for v in np.unique(x):  # hạng trung bình cho giá trị trùng
        m = x == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def metric_report(rows):
    """Tương quan Spearman giữa các metric (mẫu chạy được) + các ca nghi 'đúng bóng đổ, sai hình'."""
    ok = [r for r in rows if r["ok_score"] and all(r.get(k) is not None for k in METRIC_KEYS)]
    rep = {"n": len(ok), "spearman": {}, "suspects": []}
    if len(ok) < 3:
        return rep
    M = {k: np.array([float(r[k]) for r in ok]) for k in METRIC_KEYS}
    M["chamfer"] = -M["chamfer"]  # cùng chiều: lớn hơn = tốt hơn
    R = {k: _rank(v) for k, v in M.items()}
    for a in METRIC_KEYS:
        rep["spearman"][a] = {b: round(float(np.corrcoef(R[a], R[b])[0, 1]), 3) for b in METRIC_KEYS}
    q_iou, q_f5 = np.percentile(M["iou"], 60), np.percentile(M["f_5"], 30)
    rep["suspects"] = [{"id": r["id"], "iou": round(r["iou"], 3), "f_5": round(r["f_5"], 3),
                        "sem_cos": round(r["sem_cos"], 3), "nc": round(r["nc"], 3)}
                       for r in ok if r["iou"] >= q_iou and r["f_5"] <= q_f5]
    return rep


def refresh_target_geometry(pool, gt_path, tasks, points=8192):
    """Chạy lại code GT (không render) để có points.npy + normals.npy cho target dựng trước khi harness lưu pháp tuyến.
    Cùng code + cùng seed lấy mẫu → điểm trùng điểm cũ; log Chamfer cũ↔mới để chắc là cùng một mesh."""
    from env.reward import _chamfer
    gt = {}
    for line in open(gt_path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            gt[str(r["id"])] = r["code"]
    tdirs = {t["base_id"]: t["target_dir"] for t in tasks.values()}
    work = os.path.join(os.path.dirname(os.path.abspath(gt_path)), "_target_geo")
    jobs = [{"key": b, "code": gt[b], "sandbox": False, "render": False, "points": points, "timeout": 180,
             "out_dir": os.path.join(work, b)} for b in sorted(tdirs) if b in gt]
    res = pool.run(jobs, label="target-geo")
    n_ok, drift = 0, []
    for j in jobs:
        r = res.get(j["key"], {})
        src = j["out_dir"]
        if not (r.get("ok") and os.path.exists(os.path.join(src, "normals.npy"))):
            log(f"WARN target-geo {j['key']}: {r.get('error')}")
            continue
        dst = tdirs[j["key"]]
        old = os.path.join(dst, "points.npy")
        if os.path.exists(old):
            drift.append(_chamfer(np.load(old), np.load(os.path.join(src, "points.npy"))))
        for name in ("points.npy", "normals.npy"):
            shutil.copy(os.path.join(src, name), os.path.join(dst, name))
        n_ok += 1
    log(f"target-geo: {n_ok}/{len(tdirs)} target có pháp tuyến; Chamfer điểm cũ↔mới max "
        f"{max(drift) if drift else float('nan'):.4f} (≈0 → cùng mesh)")
    shutil.rmtree(work, ignore_errors=True)


def sheet_for(base_id, rows, root, out_path, cell=150):
    """Mỗi hàng một nền: ảnh ref (góc 045) | render của model (góc 045)."""
    from PIL import Image, ImageDraw
    rs = sorted([r for r in rows if r["base_id"] == base_id], key=lambda r: (r["bg"] != "black", r["bg"]))
    sheet = Image.new("RGB", (cell * 2 + 150, cell * len(rs)), "white")
    dr = ImageDraw.Draw(sheet)
    for i, r in enumerate(rs):
        with Image.open(os.path.join(root, r["images_rel"][0])) as im:
            sheet.paste(im.convert("RGB").resize((cell, cell)), (150, i * cell))
        od = r.get("out_dir")
        p = os.path.join(od, "color_045.png") if od else None
        if p and os.path.exists(p):
            with Image.open(p) as im:
                bg = Image.new("RGB", im.size, (255, 255, 255))
                bg.paste(im.convert("RGBA"), mask=im.convert("RGBA").getchannel("A"))
                sheet.paste(bg.resize((cell, cell)), (150 + cell, i * cell))
        txt = f"{r['bg']}\n{'OK' if r['ok_score'] else 'FAIL'}\niou={r.get('iou') or 0:.2f}"
        if r["ok_score"]:
            txt += f"\nF@5%={r.get('f_5') or 0:.2f}\nNC={r.get('nc') or 0:.2f}\nDINO={r.get('sem_cos') or 0:.2f}"
        dr.text((4, i * cell + 4), txt, fill=(0, 0, 0))
    sheet.save(out_path)


def cmd_score(a):
    from algo.rewarder import Rewarder
    from env.pool import HarnessPool
    from env.reward import RewardConfig

    tasks = {t["id"]: t for t in load_tasks(a.root, a.tasks)}
    gens = [json.loads(line) for line in open(a.gen, encoding="utf-8") if line.strip()]
    gens = [g for g in gens if g["id"] in tasks]
    os.makedirs(a.out, exist_ok=True)
    bases = sorted({g["base_id"] for g in gens})
    keep_bases = set(bases[:a.sheets])
    keep = {i for i, g in enumerate(gens) if g["base_id"] in keep_bases}
    cfg = RewardConfig(use_sem=not a.no_sem)
    t0 = time.time()
    with HarnessPool(workers=a.workers, threads=a.threads, work_dir=os.path.join(a.out, "_work")) as pool:
        if a.target_geo:
            refresh_target_geometry(pool, a.target_geo, tasks)
        rw = Rewarder(pool, cfg, os.path.join(a.out, "render"), device=a.device, res=a.res, samples=a.samples,
                      timeout=a.timeout)
        scores = rw.score([(tasks[g["id"]], g["code"]) for g in gens], tag="bg", keep=keep)
    log(f"chấm {len(gens)} mẫu trong {time.time() - t0:.0f}s")
    rows = []
    for g, s in zip(gens, scores):
        t = tasks[g["id"]]
        rows.append({**{k: g[k] for k in ("id", "base_id", "bg", "out_tokens", "finish_reason")},
                     "category": t.get("category"), "images_rel": t["images_rel"],
                     **{k: v for k, v in style_stats(g.get("code")).items() if k in ("uses_lib", "uses_plain", "style")},
                     "ok_score": bool(s.get("ok")) and s.get("total", -1) > cfg.fail,
                     **{k: s.get(k) for k in ("total", "iou", "iou_min", "sem", "sem_cos", "edge", "cd_sim", "chamfer",
                                              "f_2", "f_5", "prec_5", "rec_5", "nc", "tris", "error", "out_dir")}})
    with open(os.path.join(a.out, "per_sample.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: v for k, v in r.items() if k != "out_dir"}, ensure_ascii=False) + "\n")
    summ = summarize(rows)
    ck = gens[0].get("ckpt", "?") if gens else "?"
    json.dump({"ckpt": ck, "by_bg": summ, "n_objects": len(bases)}, open(os.path.join(a.out, "summary.json"), "w",
              encoding="utf-8"), indent=1, ensure_ascii=False)
    md = to_markdown(summ, f"Độ bền theo nền — {ck} ({len(bases)} object)")
    rep = metric_report(rows)
    json.dump(rep, open(os.path.join(a.out, "metric_report.json"), "w", encoding="utf-8"), indent=1)
    if rep["spearman"]:
        md += ("\nTương quan Spearman giữa metric (mẫu chạy được, n=%d; chamfer đã đổi dấu):\n\n| | %s |\n|---|%s\n"
               % (rep["n"], " | ".join(METRIC_KEYS), "---|" * len(METRIC_KEYS)))
        for m in METRIC_KEYS:
            md += f"| {m} | " + " | ".join(f"{rep['spearman'][m][b]:.2f}" for b in METRIC_KEYS) + " |\n"
        md += f"\nNghi 'đúng bóng đổ, sai hình' (IoU ≥ P60 nhưng F@5% ≤ P30): {len(rep['suspects'])} mẫu\n"
    open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8").write(md)
    for b in sorted(keep_bases):
        sheet_for(b, rows, a.root, os.path.join(a.out, f"sheet_{b}.png"))
    print(md, flush=True)
    log(f"SCORE_DONE → {a.out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--root", required=True, help="thư mục đầu ra của build_eval bgrobust")
    g.add_argument("--tasks", default="")
    g.add_argument("--model", default=DEFAULT_MODEL)
    g.add_argument("--adapter", default="", help="thư mục adapter SFT (hoặc repo HF)")
    g.add_argument("--merged", default="", help="nơi lưu model đã merge (mặc định <out dir>/_merged)")
    g.add_argument("--system-prompt", default=SYS_PROMPT)
    g.add_argument("--out", required=True)
    g.add_argument("--tag", default="")
    g.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    g.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16")
    g.add_argument("--tp", type=int, default=1)
    g.add_argument("--vllm-mem", type=float, default=0.9)
    g.add_argument("--max-model-len", type=int, default=16384)
    g.add_argument("--max-new-tokens", type=int, default=12288, help="= max_len lúc SFT (eval30 dùng 8192 → cắt cụt)")
    g.add_argument("--max-crops", type=int, default=DEFAULT_MAX_CROPS)
    g.add_argument("--batch", type=int, default=8, help="backend hf")
    g.add_argument("--no-fallback", action="store_true", help="vLLM lỗi thì dừng, không chuyển sang HF")
    g.add_argument("--merge-only", action="store_true", help="chỉ merge base+adapter ra --merged rồi thoát")
    g.add_argument("--limit", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("--root", required=True)
    s.add_argument("--tasks", default="")
    s.add_argument("--gen", required=True)
    s.add_argument("--blender", default=None, help="bỏ qua (lõi Forma không cần Blender)")
    s.add_argument("--out", required=True)
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--threads", type=int, default=1)
    s.add_argument("--res", type=int, default=256)
    s.add_argument("--samples", type=int, default=8)
    s.add_argument("--timeout", type=int, default=120)
    s.add_argument("--device", default="cpu")
    s.add_argument("--no-sem", action="store_true")
    s.add_argument("--sheets", type=int, default=8, help="số object xuất lưới ảnh ref|render")
    s.add_argument("--target-geo", default="", help="gt.jsonl: chạy lại code GT để thêm pháp tuyến cho target cũ")
    a = ap.parse_args()
    if a.cmd == "gen":
        a.tasks = a.tasks or None
        cmd_gen(a)
    else:
        a.tasks = a.tasks or None
        cmd_score(a)


if __name__ == "__main__":
    main()
