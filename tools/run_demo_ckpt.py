"""Pack 3 held-out Forma val samples, run latest Molmo3 checkpoint vs Base 4B on Colab, fetch artifacts, and release GPU."""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import os
import subprocess
import sys
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import colab_job as cj  # noqa: E402
import run_sft_forma as rsf  # noqa: E402
import watch_gpu_api as wg  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "posttrain" / "data" / "datasets" / "forma"
OUT_DIR = ROOT / "results" / "demo_molmo3"
SAMPLES_PARQUET = OUT_DIR / "demo_samples.parquet"
DRIVE_FOLDER = "text2asset_sft_forma_molmo3_ckpt"
DEFAULT_RUNTIME = "t2a-demo"
DEFAULT_HF_TOKEN_FILE = r"D:\Documents\secrets\HF_TOKEN.txt"

DEMO_IDS = [
    "rg_v2_06f779acdb4c4ee1_36b59b",
    "bn_eb8c4235-9b30-41aa-9e6f-51bd0eda9108",
    "car_00008_t01",
]


def say(msg: str) -> None:
    print(f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def pack_demo_samples(data_dir: Path, out_parquet: Path, ids: list[str]) -> Path:
    tables = []
    found_ids: set[str] = set()
    id_set = pa.array(ids)
    for pf in sorted(data_dir.glob("*.parquet")):
        tbl = pq.read_table(pf)
        mask = pc.is_in(tbl["id"], value_set=id_set)
        sub = tbl.filter(mask)
        if sub.num_rows > 0:
            tables.append(sub)
            for val in sub["id"].to_pylist():
                found_ids.add(str(val))
    missing = [i for i in ids if i not in found_ids]
    if missing:
        raise RuntimeError(f"Missing demo sample ID(s) in {data_dir}: {missing}")
    merged = pa.concat_tables(tables)
    # Preserve deterministic order matching DEMO_IDS
    rows_by_id = {r["id"]: idx for idx, r in enumerate(merged.select(["id"]).to_pylist())}
    order = [rows_by_id[i] for i in ids]
    ordered = merged.take(order)
    if ordered.num_rows != len(ids):
        raise RuntimeError(f"Expected {len(ids)} demo rows, got {ordered.num_rows}")
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(ordered, out_parquet)
    say(f"PACKED {ordered.num_rows} val rows -> {out_parquet} ({out_parquet.stat().st_size / 1e6:.2f} MB)")
    return out_parquet


def acquire_demo_gpu(runtime_name: str, gpu_spec: str, interval_min: float, max_hours: float) -> bool:
    s = wg.session(None)
    existing = wg.get_runtime(s, runtime_name)
    if existing:
        wanted = {n for n, _ in wg.parse_candidates(gpu_spec, False)}
        acc = str(existing.get("runtimeSpec", {}).get("accelerator", "")).upper()
        if acc in wanted:
            wg.save_conn(existing)
            say(f"STATUS=ACQUIRED runtime {existing.get('name')} — {existing.get('runtimeSpec')} (reused)")
            return True
        raise RuntimeError(f"Runtime '{runtime_name}' already exists with {existing.get('runtimeSpec')}")

    cmd = [
        sys.executable,
        "-I",
        "-X",
        "utf8",
        str(ROOT / "tools" / "watch_gpu_api.py"),
        "--gpu",
        gpu_spec,
        "--name",
        runtime_name,
        "--interval",
        str(interval_min),
        "--max-hours",
        str(max_hours),
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.stdout is not None
    for raw in proc.stdout:
        line = raw.strip()
        if line:
            say(line)
    rc = proc.wait()
    if rc == 0 and wg.CONN_FILE.exists():
        time.sleep(15)
        return True
    return False


def release_demo_gpu(runtime_name: str) -> None:
    out = subprocess.run(
        [sys.executable, "-I", "-X", "utf8", str(ROOT / "tools" / "watch_gpu_api.py"), "--release", "--name", runtime_name],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    say(f"RELEASE {runtime_name}: {(out.stdout or out.stderr).strip()}")
    wg.CONN_FILE.unlink(missing_ok=True)
    rem = wg.get_runtime(wg.session(None), runtime_name)
    say(f"VERIFY_RELEASED {runtime_name}: {'OK (None)' if rem is None else rem}")


def push_samples_parquet(rt: cj.Runtime, local_path: Path, remote_path: str) -> None:
    b64 = base64.b64encode(local_path.read_bytes()).decode()
    out = rt.run(
        f"""
import base64, os
os.makedirs(os.path.dirname({remote_path!r}), exist_ok=True)
data = base64.b64decode({b64!r})
with open({remote_path!r}, 'wb') as f:
    f.write(data)
print('PUSHED_SAMPLES', len(data))
""",
        timeout=180,
    ).strip()
    say(out)
    if "PUSHED_SAMPLES" not in out:
        raise RuntimeError(f"Failed to upload demo samples: {out[:300]}")


def restore_ckpt_from_drive(runtime_name: str, folder: str, dst: str) -> None:
    cmd = [
        sys.executable,
        "-I",
        "-X",
        "utf8",
        str(ROOT / "tools" / "gdrive_ckpt.py"),
        "restore",
        "--runtime",
        runtime_name,
        "--folder",
        folder,
        "--dst",
        dst,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = (proc.stdout or "") + (proc.stderr or "")
    say(out.strip())
    if proc.returncode != 0 or "GDRIVE_RESTORED" not in out:
        raise RuntimeError(f"Drive restore failed rc={proc.returncode}: {out[:400]}")


def run_remote_demo(rt: cj.Runtime, hf_token: str, *, max_new_tokens: int, poll_s: float = 15.0) -> None:
    remote_log = f"{cj.REMOTE}/demo_out/demo.log"
    remote_sh = f"{cj.REMOTE}/run_demo.sh"
    sh_body = f"""#!/usr/bin/env bash
set -euo pipefail
export PYTHONUNBUFFERED=1
echo "STAGE_DEMO_START $(date)"
pip install -q -U "transformers>=5.2" "peft>=0.18.0" accelerate bitsandbytes pillow scipy torchvision wasmtime numba pyarrow
echo "STAGE_FORMA_FETCH $(date)"
python3 {cj.REMOTE}/pt/env/forma.py --fetch
python3 {cj.REMOTE}/pt/env/hullyeah.py --fetch
echo "STAGE_DEMO_INFER $(date)"
CKPT_DIR="$(ls -d {cj.REMOTE}/resume_demo/checkpoint-* 2>/dev/null | sort -V | tail -1 || true)"
if [ -z "$CKPT_DIR" ]; then
  CKPT_DIR="{cj.REMOTE}/resume_demo"
fi
python3 {cj.REMOTE}/pt/sft/demo_ckpt.py \\
  --samples {cj.REMOTE}/demo_in/demo_samples.parquet \\
  --adapter "$CKPT_DIR" \\
  --out {cj.REMOTE}/demo_out \\
  --img-size 378 \\
  --max-crops 1 \\
  --max-new-tokens {max_new_tokens}
echo "DEMO_DONE $(date)"
"""
    rt.run(
        f"""
import os
os.makedirs({cj.REMOTE + '/demo_out'!r}, exist_ok=True)
if os.path.exists({remote_log!r}):
    os.remove({remote_log!r})
with open({remote_sh!r}, 'wb') as f:
    f.write({sh_body!r}.encode('utf-8'))
os.chmod({remote_sh!r}, 0o755)
print('WROTE_SH')
""",
        timeout=60,
    )

    idle = [k["id"] for k in rt.kernels() if k.get("execution_state") == "idle"]
    kid = idle[0] if idle else rt.new_kernel()
    env_dict = {"PYTHONUNBUFFERED": "1"}
    if hf_token:
        env_dict["HF_TOKEN"] = hf_token
    rt.send(
        kid,
        f"""
import os, subprocess
env = dict(os.environ, **{env_dict!r})
rc = subprocess.run('bash {remote_sh} >> {remote_log} 2>&1', shell=True, env=env).returncode
log = open({remote_log!r}, encoding='utf-8', errors='replace').read() if os.path.exists({remote_log!r}) else ''
if rc != 0 and 'DEMO_FAILED' not in log and 'DEMO_DONE' not in log:
    with open({remote_log!r}, 'a', encoding='utf-8') as f:
        f.write(f'DEMO_FAILED rc={{rc}}\\n')
""",
    )
    say(f"REMOTE_DEMO_STARTED kernel={kid} log={remote_log}")

    seen = 0
    deadline = time.time() + 25 * 60
    while time.time() < deadline:
        txt = rt.read_file(remote_log)
        if isinstance(txt, str) and len(txt) > seen:
            chunk = txt[seen:]
            seen = len(txt)
            for line in chunk.splitlines():
                if line.strip():
                    print(f"[remote] {line}", flush=True)
            if "DEMO_DONE" in txt:
                return
            if "DEMO_FAILED" in txt:
                raise RuntimeError("Remote demo reported DEMO_FAILED (check demo.log)")
        time.sleep(poll_s)
    raise TimeoutError("Remote demo timed out after 25 minutes")


def fetch_demo_outputs(rt: cj.Runtime, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, binary in (
        ("demo_result.json", False),
        ("demo_grid.png", True),
        ("demo.log", False),
    ):
        remote_p = f"{cj.REMOTE}/demo_out/{fname}"
        data = rt.read_file(remote_p, binary=binary)
        if data is None:
            raise FileNotFoundError(f"Missing remote output file: {remote_p}")
        dst = out_dir / fname
        if binary:
            dst.write_bytes(data)  # type: ignore[arg-type]
        else:
            dst.write_text(data, encoding="utf-8")  # type: ignore[arg-type]
        say(f"FETCHED {dst} ({dst.stat().st_size} bytes)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runtime", default=DEFAULT_RUNTIME)
    ap.add_argument("--gpu", default="L4,G4,T4:hm,T4")
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--max-hours", type=float, default=0.5)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--hf-token-file", default=DEFAULT_HF_TOKEN_FILE)
    a = ap.parse_args()

    pack_demo_samples(DATA_DIR, SAMPLES_PARQUET, DEMO_IDS)
    hf_token = rsf._load_hf_token(a.hf_token_file)
    if not hf_token:
        raise RuntimeError(f"HF_TOKEN not found in env or {a.hf_token_file}")

    if not acquire_demo_gpu(a.runtime, a.gpu, a.interval, a.max_hours):
        raise RuntimeError(f"Could not acquire Colab GPU ({a.gpu}) within {a.max_hours}h")

    try:
        rt = cj.Runtime(a.runtime)
        rsf.push_posttrain_code(rt)
        push_samples_parquet(rt, SAMPLES_PARQUET, f"{cj.REMOTE}/demo_in/demo_samples.parquet")
        restore_ckpt_from_drive(a.runtime, DRIVE_FOLDER, "resume_demo")
        run_remote_demo(rt, hf_token, max_new_tokens=a.max_new_tokens)
        fetch_demo_outputs(rt, OUT_DIR)
    finally:
        release_demo_gpu(a.runtime)
    return 0


if __name__ == "__main__":
    sys.exit(main())
