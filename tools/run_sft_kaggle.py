"""Upload Forma SFT dataset to Kaggle and launch 2-stage 1F1B Molmo3-4B SFT on Kaggle 2x T4."""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parent.parent
PT = ROOT / "posttrain"
KBASE = PT / "out" / "_kaggle_kernels"
DATA_DIR = PT / "data" / "datasets" / "forma"
OUT_LOCAL = ROOT / "results" / "sft_kaggle_molmo3"

DATASET_SLUG = "t2a-forma-sft-data"
KERNEL_SLUG = "t2a-sft-forma-molmo3-t4x2"
DRIVE_FOLDER = "text2asset_sft_forma_molmo3_ckpt"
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


def cmd_upload(a) -> int:
    user = kaggle_user()
    ddir = KBASE / f"ds_{DATASET_SLUG}"
    shutil.rmtree(ddir, ignore_errors=True)
    ddir.mkdir(parents=True, exist_ok=True)

    parquets = sorted(DATA_DIR.glob("*.parquet"))
    if not parquets:
        raise FileNotFoundError(f"No .parquet files in {DATA_DIR}")
    for pf in parquets:
        shutil.copy2(pf, ddir / pf.name)
    for name in ("system.txt", "system_corpus.txt"):
        p = DATA_DIR / name
        if p.is_file():
            shutil.copy2(p, ddir / p.name)

    meta = {"title": DATASET_SLUG, "id": f"{user}/{DATASET_SLUG}", "licenses": [{"name": "other"}]}
    (ddir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    exists = _run(["kaggle", "datasets", "status", f"{user}/{DATASET_SLUG}"]).returncode == 0
    cmd = (
        ["kaggle", "datasets", "version", "-p", str(ddir), "-m", "update forma dataset", "-r", "skip"]
        if exists
        else ["kaggle", "datasets", "create", "-p", str(ddir), "-r", "skip"]
    )
    for attempt in range(4):
        r = _run(cmd)
        print(r.stdout.strip()[-1000:], flush=True)
        if r.returncode == 0:
            break
        time.sleep(15 * (attempt + 1))
    else:
        return 1
    total_mb = sum(f.stat().st_size for f in ddir.iterdir() if f.is_file()) / 1e6
    print(f"UPLOADED private dataset {user}/{DATASET_SLUG} ({total_mb:.1f} MB total)", flush=True)
    return 0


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
import base64, glob, io, os, re, shutil, subprocess, sys, tarfile, time

P = "/tmp/pt"
OUT = "/kaggle/working/sft_forma_out"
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
sh(
    f"{sys.executable} -c 'import importlib.util, subprocess, sys; "
    f"importlib.util.find_spec(\"torchvision\") or subprocess.check_call([sys.executable, \"-m\", \"pip\", \"install\", \"-q\", \"--no-deps\", \"torchvision\"]); "
    f"import torch, torchvision, transformers, peft, accelerate; "
    f"print(\"versions:\", torch.__version__, torchvision.__version__, transformers.__version__, peft.__version__, accelerate.__version__)'"
)
sh(f"{sys.executable} -m pytest -q {P}/tests/test_molmo3.py {P}/tests/test_pipe_2gpu.py")
subprocess.run(
    [
        sys.executable,
        "-c",
        (
            "import sys, types, torch\n"
            "from torch.nn.attention import SDPBackend, sdpa_kernel\n"
            f"sys.path.insert(0, {P!r})\n"
            "from sft.pipe_2gpu import _t2a_sdpa_attention_forward\n"
            "mod = types.SimpleNamespace(num_key_value_groups=4)\n"
            "q = torch.randn(1, 32, 131, 128, device='cuda:0', dtype=torch.float16)\n"
            "k = torch.randn(1, 8, 131, 128, device='cuda:0', dtype=torch.float16)\n"
            "v = torch.randn(1, 8, 131, 128, device='cuda:0', dtype=torch.float16)\n"
            "m = torch.tril(torch.ones(1, 1, 131, 131, dtype=torch.bool, device='cuda:0'))\n"
            "with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):\n"
            "    out, _ = _t2a_sdpa_attention_forward(mod, q, k, v, m, scaling=128**-0.5)\n"
            "print('T4_EFFICIENT_SDPA_GQA_OK', tuple(out.shape), flush=True)\n"
        ),
    ],
    cwd=P,
    check=True,
)
subprocess.run(
    [
        sys.executable,
        "-c",
        (
            "import tempfile, torch\n"
            "p0 = torch.nn.Parameter(torch.randn(16, 16, device='cuda:0', dtype=torch.float32))\n"
            "p1 = torch.nn.Parameter(torch.randn(16, 16, device='cuda:1', dtype=torch.float32))\n"
            "try:\n"
            "    opt1 = torch.optim.AdamW([p0, p1], lr=6e-5, fused=True)\n"
            "    used_fused = True\n"
            "except Exception:\n"
            "    opt1 = torch.optim.AdamW([p0, p1], lr=6e-5)\n"
            "    used_fused = False\n"
            "sc1 = torch.amp.GradScaler('cuda', enabled=True)\n"
            "sc1.scale((p0.float().sum() + p1.float().sum().to('cuda:0'))).backward()\n"
            "sc1.unscale_(opt1); sc1.step(opt1); sc1.update()\n"
            "with tempfile.NamedTemporaryFile() as tf:\n"
            "    torch.save({'opt': opt1.state_dict(), 'sc': sc1.state_dict()}, tf.name)\n"
            "    opt2 = torch.optim.AdamW([p0, p1], lr=6e-5, fused=used_fused)\n"
            "    sc2 = torch.amp.GradScaler('cuda', enabled=True)\n"
            "    st = torch.load(tf.name, map_location='cpu', weights_only=False)\n"
            "    opt2.load_state_dict(st['opt']); sc2.load_state_dict(st['sc'])\n"
            "opt2.zero_grad(set_to_none=True)\n"
            "sc2.scale((p0.float().sum() + p1.float().sum().to('cuda:0'))).backward()\n"
            "sc2.unscale_(opt2); sc2.step(opt2); sc2.update()\n"
            "print('T4_2GPU_FUSED_ADAMW_RESUME_OK', 'fused=' + str(used_fused), flush=True)\n"
        ),
    ],
    cwd=P,
    check=True,
)

hits = sorted(glob.glob("/kaggle/input/**/corpus_forma_part_000.parquet", recursive=True))
assert hits, "Cannot find corpus_forma_part_000.parquet in /kaggle/input"
DATA_DIR = os.path.dirname(hits[0])
print("DATA_DIR =", DATA_DIR, "files =", sorted(os.listdir(DATA_DIR)), flush=True)

if DRY_RUN_ONLY or not SKIP_DRY_RUN:
    sh(
        f"{sys.executable} -u {P}/sft/sft_replay.py "
        f"--data {DATA_DIR} --model allenai/Molmo3-4B --out /tmp/sft_dryrun --work /tmp/sft_dry_work "
        f"--img-size 378 --max-crops 1 --attn-impl sdpa "
        f"--pipe-2gpu --pipe-split 18 --pipe-in-flight 2 "
        f"--lr 6e-5 --rank 64 --alpha 64 --dynamic-batch "
        f"--max-batch-tokens 4600 --max-batch-size 2 --max-batch-images 10 --eff-batch-size 16 "
        f"--ce-chunk 256 --num-workers 2 --eval-gen 1 --dry-run"
    )
    shutil.rmtree("/tmp/sft_dryrun", ignore_errors=True)
    shutil.rmtree("/tmp/sft_dry_work", ignore_errors=True)

if not DRY_RUN_ONLY:
    cand_cks = glob.glob(os.path.join(OUT, "checkpoint-*")) + glob.glob("/kaggle/input/**/checkpoint-*", recursive=True)
    res_cks = sorted(
        [
            p
            for p in cand_cks
            if os.path.isdir(p)
            and os.path.exists(os.path.join(p, "pipe_state.pt"))
            and os.path.exists(os.path.join(p, "adapter_config.json"))
        ],
        key=lambda p: (int(re.sub(r"\D", "", os.path.basename(p)) or 0), p),
    )
    resume_arg = ""
    if res_cks:
        ckpt_dir = res_cks[-1]
        print("RESUMING_FROM =", ckpt_dir, flush=True)
        resume_arg = f"--resume {ckpt_dir}"
    elif EXPECT_RESUME:
        raise RuntimeError(
            f"EXPECT_RESUME=True but no checkpoint-* with pipe_state.pt and adapter_config.json found (cands={cand_cks})"
        )
    sh(
        f"{sys.executable} -u {P}/sft/sft_replay.py "
        f"--data {DATA_DIR} --model allenai/Molmo3-4B --out {OUT} --work /tmp/sft_work "
        f"--img-size 378 --max-crops 1 --attn-impl sdpa "
        f"--pipe-2gpu --pipe-split 18 --pipe-in-flight 2 "
        f"--lr 6e-5 --rank 64 --alpha 64 --lr-scheduler wsd --dynamic-batch "
        f"--max-batch-tokens 4600 --max-batch-size 2 --max-batch-images 10 --eff-batch-size 16 "
        f"--ce-chunk 256 --num-workers 2 --save-min 25 --eval-steps 100 --save-steps 100 "
        f"--max-wall-min {MAX_WALL_MIN} {resume_arg}"
    )
print("KAGGLE_SFT_DONE", flush=True)
'''


def cmd_push(a) -> int:
    user = kaggle_user()
    slug = a.slug
    kid = f"{user}/{slug}"
    kernel_sources: list[str] = []
    if a.resume_from_kernel:
        src = a.resume_from_kernel.strip()
        if "/" not in src:
            src = f"{user}/{src}"
        if src == kid:
            raise ValueError(
                f"Refusing to push over source kernel '{kid}'. Use a new --slug (e.g. {KERNEL_SLUG}-r2) so the checkpoint kernel stays intact."
            )
        kernel_sources.append(src)

    kdir = KBASE / slug
    kdir.mkdir(parents=True, exist_ok=True)
    payload_b64 = _build_code_payload()
    expect_resume = bool(a.resume_from_kernel)
    skip_dry_run = bool(a.skip_dry_run or a.resume_from_kernel)
    head = (
        f"PAYLOAD = {payload_b64!r}\n"
        f"DRY_RUN_ONLY = {bool(a.dry_run_only)!r}\n"
        f"MAX_WALL_MIN = {float(a.max_wall_min)!r}\n"
        f"EXPECT_RESUME = {expect_resume!r}\n"
        f"SKIP_DRY_RUN = {skip_dry_run!r}\n"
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
                "kernel_sources": kernel_sources,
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
    return 0


def cmd_status(a) -> int:
    user = kaggle_user()
    r = _run(["kaggle", "kernels", "status", f"{user}/{a.slug}"])
    print(r.stdout.strip(), flush=True)
    return r.returncode


def cmd_logs(a) -> int:
    user = kaggle_user()
    r = _run(["kaggle", "kernels", "logs", f"{user}/{a.slug}"])
    print(r.stdout[-4000:], flush=True)
    return r.returncode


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

    sub.add_parser("upload", help="Upload private Forma dataset to Kaggle")

    p_push = sub.add_parser("push", help="Push & run Kaggle 2x T4 SFT kernel")
    p_push.add_argument("--slug", default=KERNEL_SLUG)
    p_push.add_argument("--resume-from-kernel", default="", help="Previous Kaggle kernel slug holding checkpoint-*")
    p_push.add_argument("--skip-dry-run", action="store_true")
    p_push.add_argument("--dry-run-only", action="store_true")
    p_push.add_argument("--max-wall-min", type=float, default=680.0)

    p_st = sub.add_parser("status")
    p_st.add_argument("--slug", default=KERNEL_SLUG)
    p_lg = sub.add_parser("logs")
    p_lg.add_argument("--slug", default=KERNEL_SLUG)
    p_fetch = sub.add_parser("fetch")
    p_fetch.add_argument("--slug", default=KERNEL_SLUG)
    p_fetch.add_argument("--out", default=str(OUT_LOCAL))

    a = ap.parse_args()
    return {
        "upload": cmd_upload,
        "push": cmd_push,
        "status": cmd_status,
        "logs": cmd_logs,
        "fetch": cmd_fetch,
    }[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
