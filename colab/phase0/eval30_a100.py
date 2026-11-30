"""Evaluate a LoRA adapter on A100 (bf16 + HUB_KERNELS) on 30 image tasks (15 unseen + 15 seen),
render all 60 scenes with Blender 5.0 in parallel on CPU, score IoU/DINO/Chamfer, and draw 2 comparison sheets.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import os
import re
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from eval_adapter import clean_code  # noqa: E402
from sft_gpu import configure_vision_processor, load_vlm_model, render_template  # noqa: E402

IMG_NAMES = ["Image_005.webp", "Image_015.webp", "Image_025.webp", "Image_035.webp"]
VIEWS = ["view_045.png", "view_135.png", "view_225.png", "view_315.png"]


def log(msg: str) -> None:
    print(f"[eval30_a100 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def safe_slug(group: str, tid: str, idx: int) -> str:
    tail = re.sub(r"[^A-Za-z0-9._-]+", "_", tid).strip("_")[:60]
    return f"{group}__{idx:02d}_{tail}"


def start_blender_bg_install(bl_path: str, log_path: str) -> subprocess.Popen | None:
    if os.path.exists(bl_path) and os.access(bl_path, os.X_OK):
        log(f"Blender already installed: {bl_path}")
        return None
    bl_dir = os.path.dirname(bl_path)
    cmd = f"""
set -uo pipefail
DEBIAN_FRONTEND=noninteractive apt-get -qq update >/dev/null 2>&1 || true
DEBIAN_FRONTEND=noninteractive apt-get -qq install -y libxi6 libxkbcommon0 libsm6 libxrender1 libxxf86vm1 libxfixes3 libgl1 libegl1 >/dev/null 2>&1 || true
V=$(curl -s https://download.blender.org/release/Blender5.0/ | grep -oE 'blender-5\\.0\\.[0-9]+-linux-x64\\.tar\\.xz' | sort -uV | tail -1)
[ -n "$V" ]
curl -sL "https://download.blender.org/release/Blender5.0/$V" -o /tmp/blender_eval30.tar.xz
mkdir -p "{bl_dir}" && tar -xf /tmp/blender_eval30.tar.xz -C "{bl_dir}" --strip-components=1 && rm -f /tmp/blender_eval30.tar.xz
BPY=$(ls "{bl_dir}"/*/python/bin/python3.* 2>/dev/null | grep -v config | head -1)
if [ -n "$BPY" ] && ! "$BPY" -c "import scipy" 2>/dev/null; then
  SP=$("$BPY" -c "import site; print(site.getsitepackages()[0])")
  PV=$("$BPY" -c "import sys; print(f'{{sys.version_info[0]}}.{{sys.version_info[1]}}')")
  pip install -q --no-deps --only-binary=:all: --python-version "$PV" --target "$SP" 'scipy<1.16' 2>&1 | tail -2 || {{ "$BPY" -m ensurepip -q && "$BPY" -m pip install -q 'scipy<1.16'; }} >/dev/null 2>&1 || true
fi
"{bl_path}" -b --factory-startup --version | head -1
"""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    fh = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(["bash", "-lc", cmd], stdout=fh, stderr=subprocess.STDOUT)
    proc._log_fh = fh  # type: ignore[attr-defined]
    log(f"Started background Blender 5.0 install (pid={proc.pid}, log={log_path})")
    return proc


def finish_blender_bg_install(proc: subprocess.Popen | None, bl_path: str) -> None:
    if proc is not None:
        log("Waiting for background Blender 5.0 install...")
        rc = proc.wait()
        fh = getattr(proc, "_log_fh", None)
        if fh is not None:
            fh.close()
        if rc != 0:
            raise RuntimeError(f"Blender background install failed with rc={rc}")
    ver = subprocess.check_output([bl_path, "-b", "--factory-startup", "--version"], text=True, errors="replace")
    log(f"Verified Blender: {ver.splitlines()[0]}")


def generate_all(a, rows: list[dict], sys_prompt: str) -> list[dict]:
    import torch
    from peft import PeftModel
    from PIL import Image
    from transformers import AutoProcessor

    hf_token = os.environ.get("HF_TOKEN") or None
    processor = AutoProcessor.from_pretrained(a.model, token=hf_token)
    configure_vision_processor(processor, 280)
    tok = processor.tokenizer

    t0 = time.time()
    load_kw = {
        "dtype": torch.bfloat16,
        "device_map": "auto",
        "attn_implementation": "sdpa",
        "token": hf_token,
    }
    model, hub_kernels_ok = load_vlm_model(a.model, load_kw, try_hub_kernels=True)
    if a.adapter:
        model = PeftModel.from_pretrained(model, a.adapter)
        if hasattr(model, "merge_and_unload"):
            model = model.merge_and_unload()
    model.eval()
    log(
        f"Model ready in {time.time() - t0:.0f}s | HUB_KERNELS={hub_kernels_ok} | "
        f"adapter={a.adapter or 'none'} | bf16+merged | VRAM {torch.cuda.memory_allocated() / 2**30:.1f} GB"
    )

    gen_jsonl = os.path.join(a.out, "eval30_gen.jsonl")
    done_by_slug: dict[str, dict] = {}
    if os.path.exists(gen_jsonl):
        with open(gen_jsonl, encoding="utf-8", errors="replace") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                    if rec.get("slug") and rec.get("code"):
                        done_by_slug[rec["slug"]] = rec
                except ValueError:
                    continue

    todo = [r for r in rows if r["slug"] not in done_by_slug]
    todo.sort(key=lambda r: int(r.get("est_len") or 0))
    log(f"Resume state: {len(done_by_slug)}/{len(rows)} done, {len(todo)} todo (batch_size={a.batch_size})")

    tok.padding_side = "left"
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id or eos_id
    emb_dev = model.get_input_embeddings().weight.device

    def build_prompt_and_imgs(row: dict):
        imgs = []
        for raw_b in list(row["img_bytes"])[:4]:
            with Image.open(io.BytesIO(bytes(raw_b))) as im:
                rgb = im.convert("RGB")
                if rgb.size != (448, 448):
                    rgb = rgb.resize((448, 448), Image.Resampling.LANCZOS)
                imgs.append(rgb)
        vlist = ", ".join(n.replace(".webp", ".png") for n in IMG_NAMES[: len(imgs)])
        user_txt = (
            "Reconstruct the object shown in the following reference image(s) as a Blender 5.0 Python script. "
            f"Treat all images as views of the SAME object.\n\n[reference images: {vlist}]"
        )
        u_content = [{"type": "image"}] * len(imgs) + [{"type": "text", "text": user_txt}]
        msgs = [{"role": "system", "content": [{"type": "text", "text": sys_prompt}]}, {"role": "user", "content": u_content}]
        prompt = render_template(processor, msgs, add_generation_prompt=True)
        return prompt, imgs

    def record_item(row: dict, ids_list: list[int], in_len: int) -> dict:
        if eos_id is not None and eos_id in ids_list:
            ids_list = ids_list[: ids_list.index(eos_id)]
        elif pad_id is not None:
            while ids_list and ids_list[-1] == pad_id:
                ids_list.pop()
        n_out = len(ids_list)
        raw = tok.decode(ids_list, skip_special_tokens=True)
        fin = "length" if n_out >= a.max_new_tokens else "stop"
        rec = {
            "slug": row["slug"],
            "group": row["group"],
            "source": row["source"],
            "task": row["factory"],
            "category": row["category"],
            "ckpt": a.ckpt_label,
            "mode_tag": "bf16+merged",
            "prompt_tokens": in_len,
            "out_tokens": n_out,
            "finish_reason": fin,
            "code": clean_code(raw),
        }
        done_by_slug[row["slug"]] = rec
        with open(gen_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def run_single(row: dict) -> dict:
        t1 = time.time()
        prompt, imgs = build_prompt_and_imgs(row)
        inputs = processor(text=[prompt], images=[imgs], padding=True, return_tensors="pt").to(emb_dev)
        in_len = int(inputs["input_ids"].shape[1])
        gen_kw = {
            "max_new_tokens": a.max_new_tokens,
            "pad_token_id": pad_id,
            "do_sample": True,
            "temperature": 0.2,
            "top_p": 0.95,
        }
        if eos_id is not None:
            gen_kw["eos_token_id"] = eos_id
        with torch.inference_mode():
            try:
                out_ids = model.generate(**inputs, **gen_kw)
            except Exception as ex:
                log(f"WARN sampling failed on {row['factory']} ({type(ex).__name__}) -> greedy")
                gen_kw.pop("temperature", None)
                gen_kw.pop("top_p", None)
                gen_kw["do_sample"] = False
                out_ids = model.generate(**inputs, **gen_kw)
        ids_list = out_ids[0, in_len:].tolist()
        del inputs, out_ids
        torch.cuda.empty_cache()
        rec = record_item(row, ids_list, in_len)
        dt = time.time() - t1
        log(
            f"{len(done_by_slug)}/{len(rows)} [{row['group']}/{row['source']}] {row['factory'][:45]}: "
            f"{rec['out_tokens']} tok, {dt:.1f}s ({rec['out_tokens'] / max(dt, 1e-6):.1f} tok/s), fin={rec['finish_reason']}"
        )
        return rec

    bs = max(1, int(a.batch_size))
    n_batches = (len(todo) + bs - 1) // bs if todo else 0
    for bi in range(n_batches):
        chunk = todo[bi * bs : (bi + 1) * bs]
        if bs == 1 or len(chunk) == 1:
            for r in chunk:
                run_single(r)
            continue
        t_b = time.time()
        try:
            prompts, batch_imgs = [], []
            for r in chunk:
                pr, ims = build_prompt_and_imgs(r)
                prompts.append(pr)
                batch_imgs.append(ims)
            inputs = processor(text=prompts, images=batch_imgs, padding=True, return_tensors="pt").to(emb_dev)
            in_len = int(inputs["input_ids"].shape[1])
            gen_kw = {
                "max_new_tokens": a.max_new_tokens,
                "pad_token_id": pad_id,
                "do_sample": True,
                "temperature": 0.2,
                "top_p": 0.95,
            }
            if eos_id is not None:
                gen_kw["eos_token_id"] = eos_id
            with torch.inference_mode():
                out_ids = model.generate(**inputs, **gen_kw)
            sum_tok = 0
            for j, r in enumerate(chunk):
                rec = record_item(r, out_ids[j, in_len:].tolist(), in_len)
                sum_tok += rec["out_tokens"]
            del inputs, out_ids
            torch.cuda.empty_cache()
            dt = time.time() - t_b
            log(
                f"batch {bi + 1}/{n_batches}: {len(chunk)} tasks, {sum_tok} tok in {dt:.1f}s "
                f"({sum_tok / max(dt, 1e-6):.1f} tok/s total) | done {len(done_by_slug)}/{len(rows)}"
            )
        except Exception as ex:
            log(f"WARN batch {bi + 1}/{n_batches} fallback to bs=1 ({type(ex).__name__}: {str(ex)[:150]})")
            gc.collect()
            torch.cuda.empty_cache()
            for r in chunk:
                if r["slug"] not in done_by_slug:
                    run_single(r)

    del model, processor
    gc.collect()
    torch.cuda.empty_cache()
    return [done_by_slug[r["slug"]] for r in rows]


def render_pair_worker(job: tuple[str, str, str, str, int]) -> dict:
    bl_bin, blender_exec_py, code_path, out_dir, timeout_s = job
    os.makedirs(out_dir, exist_ok=True)
    rj = os.path.join(out_dir, "result.json")
    cmd = [
        bl_bin,
        "-b",
        "--factory-startup",
        "--python",
        blender_exec_py,
        "--",
        code_path,
        out_dir,
        "--render",
        "--res",
        "256",
        "--samples",
        "8",
        "--threads",
        "2",
    ]
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout_s)
        if os.path.exists(rj):
            return json.load(open(rj, encoding="utf-8"))
        res = {"ok": False, "error": f"NO_RESULT rc={p.returncode}: {(p.stdout or '')[-250:]}", "tris": 0}
        with open(rj, "w", encoding="utf-8") as f:
            json.dump(res, f)
        return res
    except subprocess.TimeoutExpired:
        res = {"ok": False, "error": f"TIMEOUT {timeout_s}s", "tris": 0}
        with open(rj, "w", encoding="utf-8") as f:
            json.dump(res, f)
        return res
    except Exception as ex:
        res = {"ok": False, "error": f"{type(ex).__name__}: {str(ex)[:250]}", "tris": 0}
        with open(rj, "w", encoding="utf-8") as f:
            json.dump(res, f)
        return res


class DinoScorer:
    def __init__(self):
        import numpy as np
        import torch
        from PIL import Image
        from transformers import AutoImageProcessor, AutoModel

        self.np = np
        self.torch = torch
        self.Image = Image
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
        self.model = AutoModel.from_pretrained("facebook/dinov2-base").to(self.dev).eval()
        self.cache = {}

    def emb(self, path: str):
        if path not in self.cache:
            im = self.Image.open(path).convert("RGBA")
            bg = self.Image.new("RGBA", im.size, (255, 255, 255, 255))
            rgb = self.Image.alpha_composite(bg, im).convert("RGB")
            with self.torch.inference_mode():
                x = self.proc(images=rgb, return_tensors="pt").to(self.dev)
                e = self.model(**x).pooler_output[0].float().cpu().numpy()
            self.cache[path] = e / (self.np.linalg.norm(e) + 1e-8)
        return self.cache[path]


def agg_subset(items: list[dict]) -> dict:
    if not items:
        return {"n": 0, "n_ok": 0, "exec_rate": 0.0}
    ok_rows = [x for x in items if x["ok"]]
    ious_ok = [x["iou"] for x in ok_rows if x["iou"] is not None]
    dinos_ok = [x["dino"] for x in ok_rows if x["dino"] is not None]
    cds_ok = [x["chamfer"] for x in ok_rows if x["chamfer"] is not None]
    return {
        "n": len(items),
        "n_ok": len(ok_rows),
        "exec_rate": len(ok_rows) / len(items),
        "iou_ok": statistics.mean(ious_ok) if ious_ok else None,
        "dino_ok": statistics.mean(dinos_ok) if dinos_ok else None,
        "chamfer_ok": statistics.mean(cds_ok) if cds_ok else None,
        "iou_all": statistics.mean((x["iou"] or 0.0) for x in items),
        "dino_all": statistics.mean((x["dino"] or 0.0) for x in items),
    }


def draw_group_sheet(
    title_prefix: str,
    ckpt_name: str,
    mode_tag: str,
    subset_rows: list[dict],
    per_by_slug: dict[str, dict],
    agg: dict,
    gt_dirs: dict[str, str],
    gen_dirs: dict[str, str],
    out_png: str,
) -> None:
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
        font_bold = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    except Exception:
        font = ImageFont.load_default()
        font_bold = font

    cell, lab_w, head_h = 160, 270, 64
    col_w = cell * 2
    sheet = Image.new("RGB", (lab_w + col_w * 3, head_h + cell * len(subset_rows)), "white")
    d = ImageDraw.Draw(sheet)

    iou_s = f"{agg['iou_ok']:.3f}" if agg.get("iou_ok") is not None else "n/a"
    dino_s = f"{agg['dino_ok']:.3f}" if agg.get("dino_ok") is not None else "n/a"
    cd_s = f"{agg['chamfer_ok']:.4f}" if agg.get("chamfer_ok") is not None else "n/a"
    hdr = (
        f"SFT V2 {ckpt_name} ({mode_tag}) | {title_prefix} | "
        f"Exec {agg['n_ok']}/{agg['n']} ({agg['exec_rate']*100:.1f}%) | "
        f"IoU(ok)={iou_s} | DINO(ok)={dino_s} | Chamfer(ok)={cd_s}"
    )
    d.text((10, 8), hdr, fill="black", font=font_bold)
    col_titles = [
        ("Input GT 448x448 (views)", lab_w),
        ("GT Blender 5.0 (view 45, 225)", lab_w + col_w),
        (f"SFT V2 {ckpt_name} (view 45, 225)", lab_w + col_w * 2),
    ]
    for title, x in col_titles:
        d.line((x, 34, x, sheet.height), fill=(190, 190, 190))
        d.text((x + 8, 38), title, fill=(30, 30, 30), font=font)
    d.line((0, head_h, sheet.width, head_h), fill=(160, 160, 160))

    def paste_rgba(path: str, x: int, y: int) -> bool:
        if not os.path.exists(path):
            return False
        im = Image.open(path).convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        rgb = Image.alpha_composite(bg, im).convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS)
        sheet.paste(rgb, (x, y))
        return True

    for ri, row in enumerate(subset_rows):
        slug = row["slug"]
        ps = per_by_slug[slug]
        y = head_h + ri * cell
        d.line((0, y, sheet.width, y), fill=(220, 220, 220))

        short_id = ps["task"].split("/")[-1][:34]
        status = "OK" if ps["ok"] else f"FAIL ({ps['finish_reason']})"
        d.text((8, y + 8), f"[{ps['source']}]", fill=(80, 80, 140), font=font)
        d.text((8, y + 28), short_id, fill="blue", font=font)
        d.text((8, y + 48), status, fill=(0, 128, 0) if ps["ok"] else (200, 0, 0), font=font)
        d.text((8, y + 68), f"tris={ps['tris']} | tok={ps['out_tokens']}", fill="black", font=font)
        if ps["ok"]:
            m_iou = f"{ps['iou']:.2f}" if ps["iou"] is not None else "n/a"
            m_dn = f"{ps['dino']:.2f}" if ps["dino"] is not None else "n/a"
            m_cd = f"{ps['chamfer']:.4f}" if ps["chamfer"] is not None else "n/a"
            d.text((8, y + 88), f"IoU={m_iou} | DINO={m_dn}", fill="black", font=font)
            d.text((8, y + 108), f"CD={m_cd}", fill="black", font=font)
        else:
            err_s = (ps.get("error") or "UNKNOWN")[:34]
            d.text((8, y + 88), err_s, fill=(200, 0, 0), font=font)

        raw_imgs = list(row["img_bytes"])
        if len(raw_imgs) >= 3:
            img_idxs = [0, 2]
        elif len(raw_imgs) == 2:
            img_idxs = [0, 1]
        elif len(raw_imgs) == 1:
            img_idxs = [0]
        else:
            img_idxs = []
        for vi, img_idx in enumerate(img_idxs):
            im = Image.open(io.BytesIO(bytes(raw_imgs[img_idx]))).convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS)
            sheet.paste(im, (lab_w + vi * cell, y))

        g_dir = gt_dirs[slug]
        for vi, vn in enumerate(("view_045.png", "view_225.png")):
            if not paste_rgba(os.path.join(g_dir, vn), lab_w + col_w + vi * cell, y) and vi == 0:
                d.text((lab_w + col_w + 10, y + 70), "GT RENDER FAIL", fill="red", font=font)

        p_dir = gen_dirs[slug]
        if ps["ok"]:
            for vi, vn in enumerate(("view_045.png", "view_225.png")):
                if not paste_rgba(os.path.join(p_dir, vn), lab_w + col_w * 2 + vi * cell, y) and vi == 0:
                    d.text((lab_w + col_w * 2 + 10, y + 70), "IMG MISSING", fill="red", font=font)
        else:
            err = ps.get("error") or "ERROR"
            d.text((lab_w + col_w * 2 + 8, y + 58), "EXEC FAIL:", fill="red", font=font)
            d.text((lab_w + col_w * 2 + 8, y + 80), err[:38], fill="red", font=font)
            if len(err) > 38:
                d.text((lab_w + col_w * 2 + 8, y + 100), err[38:76], fill="red", font=font)

    sheet.save(out_png)
    log(f"Saved {out_png}")


def score_and_draw(a, rows: list[dict], recs: list[dict], gt_dirs: dict[str, str], gen_dirs: dict[str, str]) -> None:
    import numpy as np
    from PIL import Image
    from scipy.spatial import cKDTree

    dino = DinoScorer()

    def alpha_mask(path: str):
        return np.array(Image.open(path).convert("RGBA"))[..., 3] > 127

    def chamfer(p_dir: str, q_dir: str):
        pa, qa = os.path.join(p_dir, "points.npy"), os.path.join(q_dir, "points.npy")
        if not (os.path.exists(pa) and os.path.exists(qa)):
            return None
        P, Q = np.load(pa), np.load(qa)
        return float((cKDTree(Q).query(P)[0].mean() + cKDTree(P).query(Q)[0].mean()) / 2)

    per_sample = []
    rec_by_slug = {r["slug"]: r for r in recs}
    for row in rows:
        slug = row["slug"]
        r = rec_by_slug[slug]
        g_dir = gt_dirs[slug]
        p_dir = gen_dirs[slug]
        p_res = json.load(open(os.path.join(p_dir, "result.json"), encoding="utf-8"))
        ok = bool(p_res.get("ok"))
        iou, dino_sim, cd = None, None, None
        if ok:
            cd = chamfer(p_dir, g_dir)
            pairs = [(os.path.join(p_dir, v), os.path.join(g_dir, v)) for v in VIEWS]
            if all(os.path.exists(x) and os.path.exists(y) for x, y in pairs):
                ious, sims = [], []
                for x, y in pairs:
                    ma, mb = alpha_mask(x), alpha_mask(y)
                    union = (ma | mb).sum()
                    ious.append(float((ma & mb).sum() / union) if union else 0.0)
                    sims.append(float(dino.emb(x) @ dino.emb(y)))
                iou = float(np.mean(ious))
                dino_sim = float(np.mean(sims))
        per_sample.append({
            "slug": slug,
            "group": row["group"],
            "source": row["source"],
            "task": row["factory"],
            "category": row["category"],
            "ok": ok,
            "tris": p_res.get("tris", 0),
            "error": p_res.get("error"),
            "iou": iou,
            "dino": dino_sim,
            "chamfer": cd,
            "out_tokens": r["out_tokens"],
            "finish_reason": r["finish_reason"],
        })

    unseen_ps = [x for x in per_sample if x["group"] == "unseen"]
    seen_ps = [x for x in per_sample if x["group"] == "seen"]
    seen_3dcb_ps = [x for x in seen_ps if x["source"] == "3dcodebench"]
    seen_other_ps = [x for x in seen_ps if x["source"] != "3dcodebench"]

    agg_unseen = agg_subset(unseen_ps)
    agg_seen = agg_subset(seen_ps)
    summary = {
        "ckpt": a.ckpt_label,
        "model": a.model,
        "mode_tag": recs[0]["mode_tag"] if recs else "",
        "unseen_15": agg_unseen,
        "seen_15": agg_seen,
        "seen_3dcodebench_6": agg_subset(seen_3dcb_ps),
        "seen_other_sources_9": agg_subset(seen_other_ps),
    }
    with open(os.path.join(a.out, "eval30_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(a.out, "eval30_per_sample.jsonl"), "w", encoding="utf-8") as f:
        for x in per_sample:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    per_by_slug = {x["slug"]: x for x in per_sample}
    unseen_rows = [r for r in rows if r["group"] == "unseen"]
    seen_rows = [r for r in rows if r["group"] == "seen"]
    draw_group_sheet(
        "15 Unseen Held-Out Categories",
        a.ckpt_label,
        summary["mode_tag"],
        unseen_rows,
        per_by_slug,
        agg_unseen,
        gt_dirs,
        gen_dirs,
        os.path.join(a.out, "compare_sheet_unseen15.png"),
    )
    draw_group_sheet(
        "15 Seen Train Samples (5 Sources)",
        a.ckpt_label,
        summary["mode_tag"],
        seen_rows,
        per_by_slug,
        agg_seen,
        gt_dirs,
        gen_dirs,
        os.path.join(a.out, "compare_sheet_seen15.png"),
    )
    log(f"SUMMARY={json.dumps(summary)}")


def main() -> None:
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--adapter", default="/content/t2a/results/sft_gpu/final")
    ap.add_argument("--ckpt-label", default="sft_v2_final")
    ap.add_argument("--eval15", default="/content/t2a/eval30_in/eval15_tasks.parquet")
    ap.add_argument("--train15", default="/content/t2a/eval30_in/train15_tasks.parquet")
    ap.add_argument("--prompt", default="/content/t2a/eval30_in/image_to_3d_system_prompt.txt")
    ap.add_argument("--out", default="/content/t2a/results/eval30_final")
    ap.add_argument("--blender", default="/content/blender/blender")
    ap.add_argument("--max-new-tokens", type=int, default=8192)
    ap.add_argument("--batch-size", type=int, default=6)
    a = ap.parse_args()

    t_start = time.time()
    os.makedirs(a.out, exist_ok=True)
    bl_proc = start_blender_bg_install(a.blender, os.path.join(a.out, "blender_install.log"))

    sys_prompt = open(a.prompt, encoding="utf-8").read()
    rows_unseen = pd.read_parquet(a.eval15).to_dict("records")
    for idx, r in enumerate(rows_unseen, 1):
        r["group"] = "unseen"
        r["source"] = "3dcodebench"
        r["slug"] = safe_slug("unseen", r["factory"], idx)

    rows_seen = pd.read_parquet(a.train15).to_dict("records")
    for idx, r in enumerate(rows_seen, 1):
        r["group"] = "seen"
        r["slug"] = safe_slug("seen", r["factory"], idx)

    rows = rows_unseen + rows_seen
    log(f"Loaded {len(rows_unseen)} unseen + {len(rows_seen)} seen = {len(rows)} tasks for ckpt={a.ckpt_label}")

    recs = generate_all(a, rows, sys_prompt)
    finish_blender_bg_install(bl_proc, a.blender)

    blender_exec_py = os.path.join(HERE, "blender_exec.py")
    gt_code_dir = "/tmp/eval30_a100/gt_code"
    gen_code_dir = "/tmp/eval30_a100/gen_code"
    os.makedirs(gt_code_dir, exist_ok=True)
    os.makedirs(gen_code_dir, exist_ok=True)

    gt_dirs, gen_dirs = {}, {}
    jobs = []
    rec_by_slug = {r["slug"]: r for r in recs}
    for row in rows:
        slug = row["slug"]
        gt_cp = os.path.join(gt_code_dir, f"{slug}.py")
        with open(gt_cp, "w", encoding="utf-8") as f:
            f.write(row["code_clean"])
        gt_out = os.path.join(a.out, "render", "gt", slug)
        gt_dirs[slug] = gt_out
        jobs.append((a.blender, blender_exec_py, gt_cp, gt_out, 180))

        gen_cp = os.path.join(gen_code_dir, f"{slug}.py")
        with open(gen_cp, "w", encoding="utf-8") as f:
            f.write(rec_by_slug[slug]["code"])
        gen_out = os.path.join(a.out, "render", "gen", slug)
        gen_dirs[slug] = gen_out
        jobs.append((a.blender, blender_exec_py, gen_cp, gen_out, 180))

    log(f"Rendering {len(jobs)} Blender 5.0 jobs with 6 workers...")
    with ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(render_pair_worker, jobs))

    score_and_draw(a, rows, recs, gt_dirs, gen_dirs)
    log(f"EVAL30_DONE in {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback

        traceback.print_exc()
        print(f"[eval30_a100] EVAL30_FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
        raise SystemExit(1)
