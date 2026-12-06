"""Run full-length inference demo comparing Base Molmo3-4B vs checkpoint-316 on Kaggle 2x T4."""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parent.parent
PT = ROOT / "posttrain"
KBASE = PT / "out" / "_kaggle_kernels"
OUT_LOCAL = ROOT / "results" / "demo_molmo3_ckpt316"

DATASET_SLUG = "t2a-forma-sft-data"
TRAIN_KERNEL_SLUG = "t2a-sft-forma-molmo3-t4x2"
KERNEL_SLUG = "t2a-demo-forma-molmo3-t4x2"
SKIP_PARTS = {"__pycache__", "datasets", "_forma", "_hullyeah", "out", ".pytest_cache", ".git"}


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    r.stdout = (r.stdout or "") + (r.stderr or "")
    return r


def kaggle_user() -> str:
    m = re.search(r"username:\s*(\S+)", _run(["kaggle", "config", "view"]).stdout)
    if m:
        return m.group(1)
    return json.loads((Path.home() / ".kaggle" / "kaggle.json").read_text(encoding="utf-8"))["username"]


def _build_code_payload() -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for f in sorted(PT.rglob("*")):
            if not f.is_file():
                continue
            rel = f.relative_to(PT)
            if SKIP_PARTS & set(rel.parts):
                continue
            if f.suffix not in (".py", ".json", ".txt", ".md"):
                continue
            data = f.read_bytes().replace(b"\r\n", b"\n")
            ti = tarfile.TarInfo(rel.as_posix())
            ti.size = len(data)
            ti.mode = 0o644
            tf.addfile(ti, io.BytesIO(data))
    return base64.b64encode(buf.getvalue()).decode()


REMOTE_SCRIPT = r'''
import base64, glob, importlib.util, io, json, os, re, subprocess, sys, tarfile, time

P = "/tmp/pt"
OUT = "/kaggle/working"
os.makedirs(P, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD))).extractall(P)
print("EXTRACTED posttrain to", P, "entries=", len(os.listdir(P)), flush=True)

def sh(cmd, check=True):
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, cwd=P)
    if check and r.returncode != 0:
        raise RuntimeError(f"Command failed rc={r.returncode}: {cmd}")
    return r.returncode

sh("nvidia-smi", check=False)
sh(f"{sys.executable} -c 'import torch; print(\"torch\", torch.__version__, \"gpus\", torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]); assert torch.cuda.device_count() >= 2'")

try:
    from kaggle_secrets import UserSecretsClient
    tok = UserSecretsClient().get_secret("HF_TOKEN")
    if tok:
        os.environ["HF_TOKEN"] = tok
        print("HF_TOKEN loaded from Kaggle Secrets", flush=True)
except Exception as e:
    print(f"HF_TOKEN secret not present ({type(e).__name__}); public models still work", flush=True)

sh(f'{sys.executable} -m pip install -q -U "transformers>=5.2" "peft>=0.18.0" "accelerate>=1.0.0"')
if importlib.util.find_spec("torchvision") is None:
    sh(f'{sys.executable} -m pip install -q --no-deps torchvision')

sys.path.insert(0, P)

import pyarrow.parquet as pq
import torch
from algo.prompting import render_template
from models.molmo3 import DEFAULT_MODEL, load_vlm, prepare_processor_inputs
from sft.pipe_2gpu import TwoStageMolmo3
from sft.sft_replay import _check_replay_reply, prepare_turn_images

# 1. Discover dataset and adapter directory
data_hits = sorted(glob.glob("/kaggle/input/**/corpus_forma_part_000.parquet", recursive=True))
assert data_hits, "Cannot find corpus_forma_part_000.parquet in /kaggle/input"
DATA_DIR = os.path.dirname(data_hits[0])
print("DATA_DIR =", DATA_DIR, "files =", sorted(os.listdir(DATA_DIR)), flush=True)

cfg_hits = sorted(glob.glob("/kaggle/input/**/adapter_config.json", recursive=True))
assert cfg_hits, "Cannot find adapter_config.json in /kaggle/input"
adapter_dirs = [os.path.dirname(p) for p in cfg_hits]
print("Discovered adapter_dirs =", adapter_dirs, flush=True)

def _pick_adapter(dirs):
    if PREFER_CKPT:
        for d in dirs:
            if os.path.basename(d) == PREFER_CKPT:
                return d
    ckpts = [d for d in dirs if re.fullmatch(r"checkpoint-\d+", os.path.basename(d))]
    if ckpts:
        return sorted(ckpts, key=lambda p: int(re.sub(r"\D", "", os.path.basename(p))))[-1]
    return dirs[0]

ADAPTER_DIR = _pick_adapter(adapter_dirs)
print("SELECTED ADAPTER_DIR =", ADAPTER_DIR, flush=True)

# 2. Load 8 val rows + 2 custom OOD text-to-3D prompts
VAL_IDS = [
    "bn_eb8c4235-9b30-41aa-9e6f-51bd0eda9108",
    "bn_019939f3-0266-48c8-b9cf-a7c6d253e76f",
    "bn_dcb01e9e-a447-4444-b853-4324f7187df8",
    "rg_v2_06f779acdb4c4ee1_36b59b",
    "3dc_Monitor_009",
    "barrel_00003_t00",
    "car_00008_t01",
    "chair_00019_t04",
]
want_set = set(VAL_IDS)
rows_by_id = {}
for pf in sorted(glob.glob(os.path.join(DATA_DIR, "*.parquet"))):
    tbl = pq.read_table(pf)
    for row in tbl.to_pylist():
        rid = str(row["id"])
        if rid in want_set and rid not in rows_by_id:
            rows_by_id[rid] = row

missing = [rid for rid in VAL_IDS if rid not in rows_by_id]
assert not missing, f"Missing val IDs in {DATA_DIR}: {missing}"

fallback_sys = ""
sys_file = os.path.join(DATA_DIR, "system.txt")
if os.path.isfile(sys_file):
    fallback_sys = open(sys_file, encoding="utf-8").read().strip()

pizza_sys = rows_by_id["bn_eb8c4235-9b30-41aa-9e6f-51bd0eda9108"].get("system") or fallback_sys

samples = []
for rid in VAL_IDS:
    r = rows_by_id[rid]
    samples.append({
        "id": rid,
        "task": r.get("task", ""),
        "category": r.get("category", ""),
        "kind": r.get("kind", ""),
        "turn": int(r.get("turn", 0)),
        "system": r.get("system") or fallback_sys,
        "obs_text": r["obs_text"],
        "target": r["target"],
        "raw_imgs": [bytes(b) for b in (r.get("img_bytes") or [])],
    })

samples.append({
    "id": "custom_pine_tree",
    "task": "custom_pine_tree",
    "category": "custom",
    "kind": "custom_text",
    "turn": 0,
    "system": pizza_sys,
    "obs_text": (
        "Write a Forma-Pipe program that builds the object described in the following task:\n\n"
        "Create a stylized 3D pine tree with a brown cylindrical trunk and three stacked green cones "
        "forming the foliage, getting smaller toward the top."
    ),
    "target": "",
    "raw_imgs": [],
})
samples.append({
    "id": "custom_lantern",
    "task": "custom_lantern",
    "category": "custom",
    "kind": "custom_text",
    "turn": 0,
    "system": pizza_sys,
    "obs_text": (
        "Write a Forma-Pipe program that builds the object described in the following task:\n\n"
        "Design a garden lamp post with a dark metal base, a tall vertical pole, a glowing warm lantern "
        "cage on top, and a small pointed roof cap."
    ),
    "target": "",
    "raw_imgs": [],
})

# 3. Load Molmo3-4B + adapter onto 2 GPUs in fp16
hf_token = os.environ.get("HF_TOKEN") or None
t_load = time.time()
model, processor = load_vlm(
    DEFAULT_MODEL,
    dtype="float16",
    attn_implementation="sdpa",
    device_map=None,
    quant_4bit=False,
    token=hf_token,
    adapter_path=ADAPTER_DIR,
    patch_for_train=False,
    max_crops=1,
)
pipe = TwoStageMolmo3(
    model,
    split=18,
    dev0="cuda:0",
    dev1="cuda:1",
    use_gc=False,
    compute_dtype=torch.float16,
)
pipe.install_two_stage_inference_forward()
model.eval()
model.config.use_cache = True
processor.tokenizer.padding_side = "left"

lora_modules = sorted({n.rsplit(".lora_A.", 1)[0] for n, _ in model.named_modules() if ".lora_A." in n})
lora_param_count = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)
print(f"Loaded model+adapter in {time.time() - t_load:.1f}s | lora_modules={len(lora_modules)} | lora_params={lora_param_count:,}", flush=True)

# 4. Adapter toggle sanity check
sanity_msgs = [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}]
sanity_prompt = render_template(processor, sanity_msgs, add_generation_prompt=True)
sanity_enc = prepare_processor_inputs(processor, [sanity_prompt], None, padding=True, return_tensors="pt").to(pipe.dev0)
with torch.no_grad():
    with model.disable_adapter():
        logits_base = model(**sanity_enc, use_cache=False).logits.float()
    logits_ckpt = model(**sanity_enc, use_cache=False).logits.float()
adapter_logit_diff_max = float((logits_ckpt - logits_base).abs().max().item())
print(f"SANITY adapter_logit_diff_max={adapter_logit_diff_max:.6f}", flush=True)
assert adapter_logit_diff_max > 1e-4, f"Adapter toggle sanity check failed: diff={adapter_logit_diff_max}"

# 5. Run greedy inference for Base vs Checkpoint-316
pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id
out_json = os.path.join(OUT, "demo_gen.json")

def _generate_one(enc, *, use_adapter: bool):
    t0 = time.time()
    with torch.no_grad():
        if use_adapter:
            out = model.generate(
                **enc,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_id,
            )
        else:
            with model.disable_adapter():
                out = model.generate(
                    **enc,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=pad_id,
                )
    gen_s = round(time.time() - t0, 2)
    seqs = out.sequences if hasattr(out, "sequences") else out
    p_len = enc["input_ids"].shape[1]
    gen_ids = seqs[0, p_len:]
    gen_tok = int(gen_ids.shape[0])
    reply = processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return {
        "raw_reply": reply,
        "gen_s": gen_s,
        "gen_tokens": gen_tok,
        "truncated": bool(gen_tok >= MAX_NEW_TOKENS),
        "valid_directive": bool(_check_replay_reply(reply)),
    }

def _write_state(results_list):
    peak_vram = [round(torch.cuda.max_memory_allocated(d) / 2**30, 2) for d in range(torch.cuda.device_count())]
    payload = {
        "model": DEFAULT_MODEL,
        "adapter_dir": ADAPTER_DIR,
        "ckpt_key": CKPT_KEY,
        "adapter_logit_diff_max": round(adapter_logit_diff_max, 6),
        "lora_module_count": len(lora_modules),
        "lora_param_count": lora_param_count,
        "peak_vram_per_gpu_gb": peak_vram,
        "max_new_tokens": MAX_NEW_TOKENS,
        "samples": results_list,
    }
    tmp = out_json + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp, out_json)

results = []
for idx, row in enumerate(samples, start=1):
    sid = row["id"]
    raw_imgs = row["raw_imgs"]
    imgs = (
        prepare_turn_images(raw_imgs, is_train=False, img_size=378, seed_key=sid, ref_bg="white")
        if raw_imgs
        else []
    )
    msgs = [
        {"role": "system", "content": [{"type": "text", "text": row["system"]}]},
        {"role": "user", "content": [{"type": "image"}] * len(imgs) + [{"type": "text", "text": row["obs_text"]}]},
    ]
    prompt = render_template(processor, msgs, add_generation_prompt=True)
    enc = prepare_processor_inputs(processor, [prompt], [imgs] if imgs else None, padding=True, return_tensors="pt").to(pipe.dev0)
    print(f"[{idx}/{len(samples)}] {sid} (kind={row['kind']}, imgs={len(imgs)}, prompt_toks={enc['input_ids'].shape[1]})", flush=True)

    base_res = _generate_one(enc, use_adapter=False)
    ckpt_res = _generate_one(enc, use_adapter=True)
    print(
        f"  -> Base: tok={base_res['gen_tokens']} ({base_res['gen_s']}s, dir={base_res['valid_directive']}) | "
        f"{CKPT_KEY}: tok={ckpt_res['gen_tokens']} ({ckpt_res['gen_s']}s, dir={ckpt_res['valid_directive']})",
        flush=True,
    )
    results.append({
        "id": sid,
        "task": row["task"],
        "category": row["category"],
        "kind": row["kind"],
        "turn": row["turn"],
        "n_images": len(raw_imgs),
        "obs_text": row["obs_text"],
        "target": row["target"],
        "base": base_res,
        CKPT_KEY: ckpt_res,
    })
    _write_state(results)

print("DEMO_GEN_DONE", out_json, flush=True)
'''


def _status(kid: str) -> tuple[str, str]:
    r = _run(["kaggle", "kernels", "status", kid])
    s = r.stdout.strip()
    m = re.search(r'status\s*"?([A-Za-z_.]+)', s)
    st = (m.group(1) if m else s.split()[-1] if s else "").lower().replace("kernelworkerstatus.", "")
    return st, s


def cmd_push(a) -> int:
    user = kaggle_user()
    slug = a.slug
    kid = f"{user}/{slug}"
    train_kernel = a.train_kernel.strip()
    if "/" not in train_kernel:
        train_kernel = f"{user}/{train_kernel}"
    kdir = KBASE / slug
    kdir.mkdir(parents=True, exist_ok=True)
    payload_b64 = _build_code_payload()
    head = (
        f"PAYLOAD = {payload_b64!r}\n"
        f"MAX_NEW_TOKENS = {int(a.max_new_tokens)!r}\n"
        f"PREFER_CKPT = {str(a.prefer_ckpt)!r}\n"
        f"CKPT_KEY = {str(a.ckpt_key)!r}\n"
    )
    (kdir / "script.py").write_text(head + REMOTE_SCRIPT, encoding="utf-8")
    (kdir / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": kid,
                "title": slug,
                "code_file": "script.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": True,
                "enable_gpu": True,
                "enable_tpu": False,
                "enable_internet": True,
                "dataset_sources": [f"{user}/{DATASET_SLUG}"],
                "competition_sources": [],
                "kernel_sources": [train_kernel],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    for attempt in range(4):
        r = _run(["kaggle", "kernels", "push", "-p", str(kdir), "--accelerator", "NvidiaTeslaT4"])
        print(r.stdout.strip()[-1000:], flush=True)
        if r.returncode == 0 and "successfully" in r.stdout.lower():
            break
        time.sleep(15 * (attempt + 1))
    else:
        return 1
    print(f"PUSHED https://www.kaggle.com/code/{kid} (NvidiaTeslaT4 x2)", flush=True)
    if a.wait:
        return cmd_wait(a)
    return 0


def cmd_status(a) -> int:
    user = kaggle_user()
    _, s = _status(f"{user}/{a.slug}")
    print(s, flush=True)
    return 0


def cmd_wait(a) -> int:
    user = kaggle_user()
    kid = f"{user}/{a.slug}"
    t0 = time.time()
    st = ""
    while time.time() - t0 < a.timeout_min * 60:
        time.sleep(20)
        st, raw = _status(kid)
        print(f"[{time.time() - t0:5.0f}s] {raw[-100:]}", flush=True)
        if any(k in st for k in ("complete", "error", "cancel")):
            break
    rc = cmd_fetch(a)
    print(f"KAGGLE_DEMO_STATUS {st}", flush=True)
    if "complete" not in st:
        return 1
    return rc


def cmd_fetch(a) -> int:
    user = kaggle_user()
    kid = f"{user}/{a.slug}"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    r = _run(["kaggle", "kernels", "output", kid, "-p", str(out), "-o", "--page-size", "200"])
    print(r.stdout.strip()[-1200:], flush=True)
    logs = _run(["kaggle", "kernels", "logs", kid])
    (out / "kernel_log.txt").write_text(logs.stdout, encoding="utf-8")
    print(f"Saved logs + outputs -> {out}", flush=True)
    return r.returncode


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_push = sub.add_parser("push", help="Push & run Kaggle 2x T4 demo kernel")
    p_push.add_argument("--slug", default=KERNEL_SLUG)
    p_push.add_argument("--train-kernel", default=TRAIN_KERNEL_SLUG)
    p_push.add_argument("--prefer-ckpt", default="")
    p_push.add_argument("--ckpt-key", default="ckpt316")
    p_push.add_argument("--wait", action="store_true")
    p_push.add_argument("--max-new-tokens", type=int, default=768)
    p_push.add_argument("--timeout-min", type=float, default=40.0)
    p_push.add_argument("--out", default=str(OUT_LOCAL))

    p_st = sub.add_parser("status")
    p_st.add_argument("--slug", default=KERNEL_SLUG)

    p_wait = sub.add_parser("wait")
    p_wait.add_argument("--slug", default=KERNEL_SLUG)
    p_wait.add_argument("--timeout-min", type=float, default=40.0)
    p_wait.add_argument("--out", default=str(OUT_LOCAL))

    p_fetch = sub.add_parser("fetch")
    p_fetch.add_argument("--slug", default=KERNEL_SLUG)
    p_fetch.add_argument("--out", default=str(OUT_LOCAL))

    a = ap.parse_args()
    return {
        "push": cmd_push,
        "status": cmd_status,
        "wait": cmd_wait,
        "fetch": cmd_fetch,
    }[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
