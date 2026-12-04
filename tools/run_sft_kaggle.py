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


def _download_ckpt36_from_drive(cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    sess, token = gd.get_creds()
    folder_id = gd.ensure_folder(sess, DRIVE_FOLDER)
    items = gd.list_ckpts(sess, folder_id)
    if not items:
        raise RuntimeError(f"No checkpoint-*.tar found in Drive folder {DRIVE_FOLDER}")
    target = next((it for it in items if it["name"] == "checkpoint-36.tar"), items[-1])
    tar_path = cache_dir / target["name"]
    expected_sz = int(target["size"])
    if not (tar_path.exists() and tar_path.stat().st_size == expected_sz):
        print(f"Downloading {target['name']} ({expected_sz / 1e6:.1f} MB) from Google Drive...", flush=True)
        with sess.get(
            f"https://www.googleapis.com/drive/v3/files/{target['id']}",
            params={"alt": "media"},
            headers={"Authorization": f"Bearer {token}", "X-Goog-User-Project": gd.QUOTA_PROJECT},
            stream=True,
            timeout=300,
        ) as r:
            r.raise_for_status()
            with open(tar_path, "wb") as f:
                for ch in r.iter_content(chunk_size=16 << 20):
                    if ch:
                        f.write(ch)
        if tar_path.stat().st_size != expected_sz:
            raise RuntimeError(f"Size mismatch for {tar_path}: {tar_path.stat().st_size} != {expected_sz}")
    else:
        print(f"Reusing cached {tar_path} ({expected_sz / 1e6:.1f} MB)", flush=True)
    return tar_path


def _pack_slim_adapter_tar(src_tar: Path, dst_tar: Path) -> None:
    wanted_names = {"adapter_model.safetensors", "adapter_model.bin", "adapter_config.json", "trainer_state.json"}
    kept = []
    with tarfile.open(src_tar, "r:*") as tin, tarfile.open(dst_tar, "w") as tout:
        for mem in tin.getmembers():
            if not mem.isfile():
                continue
            bname = os.path.basename(mem.name)
            if bname not in wanted_names:
                continue
            fobj = tin.extractfile(mem)
            if fobj is None:
                continue
            data = fobj.read()
            ti = tarfile.TarInfo(bname)
            ti.size = len(data)
            ti.mode = 0o644
            tout.addfile(ti, io.BytesIO(data))
            kept.append(bname)
    if "adapter_config.json" not in kept or not (
        "adapter_model.safetensors" in kept or "adapter_model.bin" in kept
    ):
        raise RuntimeError(f"Incomplete adapter files extracted from {src_tar}: {kept}")
    print(f"Packed slim init_ckpt36.tar ({dst_tar.stat().st_size / 1e6:.1f} MB): {kept}", flush=True)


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

sh(f'{sys.executable} -m pip install -q -U "transformers>=5.2" "peft>=0.18.0" "accelerate>=1.0.0" torchvision')
sh(f"{sys.executable} -m pytest -q {P}/tests/test_molmo3.py {P}/tests/test_pipe_2gpu.py")

hits = sorted(glob.glob("/kaggle/input/**/corpus_forma_part_000.parquet", recursive=True))
assert hits, "Cannot find corpus_forma_part_000.parquet in /kaggle/input"
DATA_DIR = os.path.dirname(hits[0])
print("DATA_DIR =", DATA_DIR, "files =", sorted(os.listdir(DATA_DIR)), flush=True)

sh(
    f"{sys.executable} -u {P}/sft/sft_replay.py "
    f"--data {DATA_DIR} --model allenai/Molmo3-4B --out /tmp/sft_dryrun --work /tmp/sft_dry_work "
    f"--img-size 378 --max-crops 1 --attn-impl sdpa "
    f"--pipe-2gpu --pipe-split 18 --pipe-in-flight 2 "
    f"--lr 6e-5 --rank 64 --alpha 64 --dynamic-batch "
    f"--max-batch-tokens 4600 --max-batch-size 2 --max-batch-images 10 --eff-batch-size 16 "
    f"--ce-chunk 256 --num-workers 2 --eval-gen 0 --dry-run"
)
shutil.rmtree("/tmp/sft_dryrun", ignore_errors=True)
shutil.rmtree("/tmp/sft_dry_work", ignore_errors=True)

if not DRY_RUN_ONLY:
    res_cks = sorted(
        glob.glob(os.path.join(OUT, "checkpoint-*")),
        key=lambda p: int(re.sub(r"\D", "", os.path.basename(p)) or 0),
    )
    resume_arg = ""
    if res_cks and os.path.exists(os.path.join(res_cks[-1], "pipe_state.pt")):
        resume_arg = f"--resume {res_cks[-1]}"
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
    kdir = KBASE / KERNEL_SLUG
    kdir.mkdir(parents=True, exist_ok=True)
    payload_b64 = _build_code_payload()
    head = (
        f"PAYLOAD = {payload_b64!r}\n"
        f"DRY_RUN_ONLY = {bool(a.dry_run_only)!r}\n"
        f"MAX_WALL_MIN = {float(a.max_wall_min)!r}\n"
    )
    (kdir / "script.py").write_text(head + REMOTE_SCRIPT, encoding="utf-8")
    (kdir / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": f"{user}/{KERNEL_SLUG}",
                "title": KERNEL_SLUG,
                "code_file": "script.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": True,
                "enable_gpu": True,
                "enable_tpu": False,
                "enable_internet": True,
                "dataset_sources": [f"{user}/{DATASET_SLUG}"],
                "competition_sources": [],
                "kernel_sources": [],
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
    print(f"PUSHED https://www.kaggle.com/code/{user}/{KERNEL_SLUG} (NvidiaTeslaT4 x2)", flush=True)
    return 0


def cmd_status(_a) -> int:
    user = kaggle_user()
    r = _run(["kaggle", "kernels", "status", f"{user}/{KERNEL_SLUG}"])
    print(r.stdout.strip(), flush=True)
    return r.returncode


def cmd_logs(_a) -> int:
    user = kaggle_user()
    r = _run(["kaggle", "kernels", "logs", f"{user}/{KERNEL_SLUG}"])
    print(r.stdout[-4000:], flush=True)
    return r.returncode


def cmd_fetch(a) -> int:
    user = kaggle_user()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    r = _run(["kaggle", "kernels", "output", f"{user}/{KERNEL_SLUG}", "-p", str(out), "-o", "--page-size", "200"])
    print(r.stdout.strip()[-1200:], flush=True)
    logs = _run(["kaggle", "kernels", "logs", f"{user}/{KERNEL_SLUG}"])
    (out / "kernel_log.txt").write_text(logs.stdout, encoding="utf-8")
    print(f"Saved logs + outputs -> {out}", flush=True)
    return r.returncode


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("upload", help="Upload private Forma dataset to Kaggle")

    p_push = sub.add_parser("push", help="Push & run Kaggle 2x T4 SFT kernel")
    p_push.add_argument("--dry-run-only", action="store_true")
    p_push.add_argument("--max-wall-min", type=float, default=680.0)

    sub.add_parser("status")
    sub.add_parser("logs")
    p_fetch = sub.add_parser("fetch")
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
