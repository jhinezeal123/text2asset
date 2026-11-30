"""Điều phối pilot trên Kaggle (T4 x2): cài gói → sinh ảnh từng mô hình nền → Idol song song 2 GPU → báo cáo.

python remote_main.py --cfg cfg.json --out /kaggle/working/out
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from config import GENS, IDOL_DINOV3, build_items  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), "[main]", *a, flush=True)


def sh(cmd, check=False, env=None):
    log(">>", cmd if isinstance(cmd, str) else " ".join(cmd))
    r = subprocess.run(cmd, shell=isinstance(cmd, str), executable="/bin/bash" if isinstance(cmd, str) else None,
                       env=env)
    if check and r.returncode:
        sys.exit(f"lỗi rc={r.returncode}")
    return r.returncode


def hf_token():
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as e:
        log(f"không lấy được Kaggle secret HF_TOKEN: {type(e).__name__}: {e}")
        return None


def drop_hf_cache(repo: str):
    from huggingface_hub.constants import HF_HUB_CACHE
    p = os.path.join(HF_HUB_CACHE, "models--" + repo.replace("/", "--"))
    if os.path.isdir(p):
        shutil.rmtree(p, ignore_errors=True)
        log(f"xóa cache {repo}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = json.load(open(a.cfg))
    out = a.out
    os.makedirs(out, exist_ok=True)
    t_all = time.time()

    sh("nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv; free -g | head -2; df -h / /kaggle/working | tail -2")
    if not cfg.get("skip_install"):
        sh("pip install -q -U 'diffusers>=0.40' 'transformers>=4.56' 'accelerate>=1.0' peft bitsandbytes "
           "tensordict plyfile 'huggingface_hub>=0.34' safetensors 'timm>=1.0.20' 2>&1 | tail -3")
        sh("pip install -q --no-deps 'git+https://github.com/speridlabs/idol-sdk.git' 2>&1 | tail -3")
    sh(f"{sys.executable} -c \"import torch, diffusers, transformers; print('torch', torch.__version__, 'cuda', "
       f"torch.version.cuda, '| diffusers', diffusers.__version__, '| transformers', transformers.__version__)\"")

    tok = hf_token()
    env = dict(os.environ, PYTHONUNBUFFERED="1", HF_HUB_ENABLE_HF_TRANSFER="0")
    if tok:
        env["HF_TOKEN"] = tok
        os.environ["HF_TOKEN"] = tok

    items = build_items(cfg["n_subjects"], cfg.get("combos"))
    # hỏi nvidia-smi thay vì torch để tiến trình điều phối không giữ CUDA context (~0.3 GB) trên GPU0
    q = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                       capture_output=True, text=True).stdout.split()
    n_gpu = len(q)
    if q and float(q[0]) < 8 and not cfg.get("force_t4_skip"):
        skip = {g for g, v in GENS.items() if v.get("t4_skip")}
        if any(it["gen"] in skip for it in items):
            log(f"GPU không có bf16 gốc → bỏ các mô hình {sorted(skip)} (quá chậm/không chạy LoRA trên T4)")
        items = [it for it in items if it["gen"] not in skip]
    json.dump(items, open(f"{out}/items.json", "w"), indent=1, ensure_ascii=False)
    log(f"{len(items)} ảnh cần sinh, {len({i['combo'] for i in items})} tổ hợp")

    # ---- 1) sinh ảnh: mỗi mô hình nền một tiến trình, xong thì xóa cache để đủ đĩa
    gens = []
    for it in items:
        if it["gen"] not in gens:
            gens.append(it["gen"])
    for gen in gens:
        t0 = time.time()
        base = [sys.executable, "-u", f"{HERE}/remote_gen.py", "--gen", gen, "--items", f"{out}/items.json",
                "--out", out, "--combo-budget", str(cfg.get("combo_budget_s", 1800))]
        if GENS[gen].get("parallel_gpus") and n_gpu > 1:
            # mô hình vừa 1 GPU → mỗi GPU một tiến trình, chia đôi danh sách theo idx
            procs = []
            for k in range(n_gpu):
                cmd = base + ["--shard-k", str(k), "--shard-n", str(n_gpu)]
                log(">>", " ".join(cmd), f"(GPU {k})")
                procs.append(subprocess.Popen(cmd, env=dict(env, CUDA_VISIBLE_DEVICES=str(k))))
                if k == 0:
                    time.sleep(120)  # tiến trình đầu tải weights trước
            for p in procs:
                p.wait()
        else:
            sh(base, env=env)
        log(f"mô hình {gen}: {time.time() - t0:.0f}s")
        drop_hf_cache(GENS[gen]["repo"])
        sh("df -h / | tail -1")

    meta = [json.loads(l) for l in open(f"{out}/images/meta.jsonl")] if os.path.exists(f"{out}/images/meta.jsonl") else []
    good = [m for m in meta if m.get("ok")]
    log(f"sinh xong: {len(good)}/{len(meta)} ảnh dùng được")

    # ---- 2) Idol: DINOv3 bản timm (không gated) hoặc bản HF (gated, cần HF_TOKEN được duyệt)
    idol_ok = False
    dsrc = cfg.get("dinov3", "comfy")
    if cfg.get("skip_idol"):
        log("bỏ Idol theo cấu hình")
    elif dsrc in ("timm", "comfy"):
        idol_ok = True
    elif not tok:
        log("KHÔNG có HF_TOKEN → bỏ bước Idol (DINOv3 bị gated). Xem hướng dẫn trong game_data/pilot/README.md")
    else:
        try:
            from huggingface_hub import auth_check
            auth_check(IDOL_DINOV3, token=tok)
            idol_ok = True
        except Exception as e:
            log(f"token chưa có quyền {IDOL_DINOV3}: {type(e).__name__}: {e} → bỏ Idol")
    if idol_ok and good:
        os.makedirs(f"{out}/idol", exist_ok=True)
        nb = cfg.get("idol_base_n", 2)
        for m in good:
            m["run_base"] = m["idx"] < nb
        shards = [good[k::max(1, n_gpu)] for k in range(max(1, n_gpu))]
        procs = []
        t0 = time.time()
        for k, sd in enumerate(shards):
            json.dump(sd, open(f"{out}/idol/shard_{k}.json", "w"), ensure_ascii=False)
            e = dict(env, CUDA_VISIBLE_DEVICES=str(k))
            cmd = [sys.executable, "-u", f"{HERE}/remote_idol.py", "--shard", f"{out}/idol/shard_{k}.json",
                   "--out", out, "--tag", f"gpu{k}", "--save-ply-n", str(cfg.get("save_ply_n", 3)),
                   "--dinov3", dsrc]
            if cfg.get("idol_no_optimize"):
                cmd.append("--no-optimize")
            if k == 0 and cfg.get("check_dino", True):
                cmd.append("--check-dino")
            log(">>", " ".join(cmd))
            procs.append(subprocess.Popen(cmd, env=e))
            if k == 0 and n_gpu > 1:
                time.sleep(90)  # để tiến trình đầu tải weights vào cache trước, tránh hai tiến trình cùng tải
        for p in procs:
            p.wait()
        log(f"Idol xong trong {time.time() - t0:.0f}s")

    # ---- 3) báo cáo
    sh([sys.executable, "-u", f"{HERE}/report.py", "--out", out], env=env)
    log(f"PILOT_DONE tổng {time.time() - t_all:.0f}s")


if __name__ == "__main__":
    main()
