"""Acquire a Colab L4 runtime, stage Forma Parquet data + posttrain code, run preflight & SFT, and back up to Drive."""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import colab_job as cj  # noqa: E402
import gdrive_ckpt as gd  # noqa: E402
import watch_gpu_api as wg  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "results" / "sft_forma_molmo3_runs"
LAUNCHER_LOG = RUNS_DIR / "launcher.log"
DRYRUN_DIR = ROOT / "results" / "sft_forma_molmo3_dryrun"
SMOKE_DIR = ROOT / "results" / "sft_forma_molmo3_smoke"
FINAL_DIR = ROOT / "results" / "sft_forma_molmo3_final"

EVENT_RE = re.compile(
    r"STAGE|WARN|PHASE0_|SFT_|CKPT_READY|step=|eval_loss=|VRAM=|VRAM đỉnh|bước |trainable params|"
    r"dataset:|TOKENS:|SMOKE_|eval_gen:|LIGER|ATTN=|dynamic batch|Traceback|CUDA out of memory|OOM|ValueError|RuntimeError"
)
CKPT_READY_RE = re.compile(r"CKPT_READY checkpoint-(\d+)")
BACKED_STEP_RE = re.compile(r"GDRIVE_PUSHED checkpoint-(\d+)")

_EXCLUDE_CODE_PARTS = {"datasets", "out", "__pycache__", ".pytest_cache", ".git"}


def say(msg: str) -> None:
    line = f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    LAUNCHER_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LAUNCHER_LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def _load_hf_token(token_file: str) -> str:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        return tok
    p = Path(token_file)
    if p.is_file():
        return p.read_text(encoding="utf-8").strip()
    return ""


def _release_runtime(runtime_name: str) -> None:
    out = subprocess.run(
        [sys.executable, "-I", "-X", "utf8", str(ROOT / "tools" / "watch_gpu_api.py"), "--release", "--name", runtime_name],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    msg = (out.stdout or out.stderr or "").strip().splitlines()
    say(f"RELEASE {runtime_name}: {msg[-1] if msg else f'rc={out.returncode}'}")
    wg.CONN_FILE.unlink(missing_ok=True)


def _acquire_l4(a) -> bool:
    s = wg.session(None)
    existing = wg.get_runtime(s, a.runtime)
    if existing:
        spec = existing.get("runtimeSpec", {})
        acc = str(spec.get("accelerator", "")).upper()
        if acc == a.gpu.upper():
            wg.save_conn(existing)
            say(f"STATUS=ACQUIRED runtime {existing.get('name')} — {spec} (reused existing)")
            return True
        say(f"FATAL runtime '{a.runtime}' already exists with {spec}, expected {a.gpu}")
        return False

    say(f"WAIT requesting Colab {a.gpu} (runtime={a.runtime}, every {a.interval} min, max {a.max_hours}h)")
    cmd = [
        sys.executable,
        "-I",
        "-X",
        "utf8",
        str(ROOT / "tools" / "watch_gpu_api.py"),
        "--gpu",
        a.gpu,
        "--name",
        a.runtime,
        "--interval",
        str(a.interval),
        "--max-hours",
        str(a.max_hours),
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
    say(f"ACQUIRE_FAILED rc={rc}")
    return False


def _should_skip_code_path(rel: Path) -> bool:
    if any(part in _EXCLUDE_CODE_PARTS for part in rel.parts):
        return True
    if len(rel.parts) >= 2 and rel.parts[0] == "data" and rel.parts[1] == "datasets":
        return True
    if rel.suffix in (".pyc", ".pyo", ".parquet", ".tar", ".gz"):
        return True
    return False


def push_posttrain_code(rt: cj.Runtime) -> None:
    src = ROOT / "posttrain"
    if not src.is_dir():
        raise RuntimeError(f"Missing posttrain directory: {src}")
    buf = io.BytesIO()
    count = 0
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for f in sorted(src.rglob("*")):
            if not f.is_file():
                continue
            rel = f.relative_to(src)
            if _should_skip_code_path(rel):
                continue
            data = f.read_bytes()
            if f.suffix == ".sh":
                data = data.replace(b"\r\n", b"\n")
            ti = tarfile.TarInfo(rel.as_posix())
            ti.size = len(data)
            ti.mode = 0o755 if f.suffix == ".sh" else 0o644
            ti.mtime = int(time.time())
            tf.addfile(ti, io.BytesIO(data))
            count += 1
    b64 = base64.b64encode(buf.getvalue()).decode()
    dst = f"{cj.REMOTE}/pt"
    out = rt.run(
        f"""
import base64, io, os, shutil, tarfile
shutil.rmtree({dst!r}, ignore_errors=True)
os.makedirs({dst!r}, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode({b64!r}))).extractall({dst!r}, filter='data')
print('PUSHED_CODE', len(os.listdir({dst!r})))
""",
        timeout=600,
    ).strip()
    say(f"CODE_UPLOADED files={count} gz_mb={len(buf.getvalue()) / 1e6:.2f} -> {out}")
    if "PUSHED_CODE" not in out:
        raise RuntimeError(f"Failed to push posttrain code: {out[:300]}")


def _collect_forma_files(data_dir: Path) -> list[Path]:
    files = sorted(data_dir.glob("*.parquet"))
    for name in ("system.txt", "system_corpus.txt"):
        p = data_dir / name
        if p.is_file():
            files.append(p)
    if not any(f.suffix == ".parquet" for f in files):
        raise RuntimeError(f"No .parquet files found in {data_dir}")
    return files


def push_forma_dataset(rt: cj.Runtime, data_dir: Path) -> None:
    files = _collect_forma_files(data_dir)
    expected = {f.name: f.stat().st_size for f in files}
    dst = f"{cj.REMOTE}/datasets_forma"

    probe = rt.run(
        f"""
import json, os
dst = {dst!r}
if not os.path.isdir(dst):
    print('MISSING')
else:
    got = {{fn: os.path.getsize(os.path.join(dst, fn)) for fn in os.listdir(dst) if os.path.isfile(os.path.join(dst, fn))}}
    print(json.dumps(got, sort_keys=True))
""",
        timeout=120,
    ).strip()
    if probe.startswith("{"):
        try:
            if json.loads(probe) == expected:
                say(f"DATASET_SKIP remote {dst} already matches {len(files)} files ({sum(expected.values()) / 1e6:.1f} MB)")
                return
        except Exception:
            pass

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for f in files:
            tf.add(f, arcname=f.name)
    data = buf.getvalue()
    part = f"/tmp/t2a_forma_{uuid.uuid4().hex[:8]}.tar"
    say(f"DATASET_PUSH uploading {len(files)} files ({len(data) / 1e6:.1f} MB) -> {dst}")

    def upload_via_run(raw_bytes: bytes) -> int:
        step = 4 << 20
        chunks = [raw_bytes[i : i + step] for i in range(0, len(raw_bytes), step)]
        for idx, ch in enumerate(chunks):
            cpath = f"{part}.{idx:04d}"
            b64 = base64.b64encode(ch).decode()
            last_err = ""
            for _ in range(3):
                try:
                    out = rt.run(
                        f"open({cpath!r}, 'wb').write(__import__('base64').b64decode({b64!r}))",
                        timeout=600,
                    )
                    if not out.strip():
                        last_err = ""
                        break
                    last_err = out.strip()[:300]
                except Exception as e:
                    last_err = f"{type(e).__name__}: {str(e)[:250]}"
                time.sleep(10)
            if last_err:
                rt.run(f"import glob, os\nfor p in glob.glob({part!r} + '*'): os.remove(p)", timeout=120)
                raise RuntimeError(f"DATASET_PUSH chunk {idx}/{len(chunks)}: {last_err}")
        return len(chunks)

    n_chunks = 0
    step_http = 16 << 20
    http_chunks = [data[i : i + step_http] for i in range(0, len(data), step_http)]
    use_http = True
    for idx, ch in enumerate(http_chunks):
        cpath = f"{part}.{idx:04d}"
        b64 = base64.b64encode(ch).decode()
        ok = False
        last_err = ""
        for _ in range(3):
            try:
                rt.http("PUT", f"/api/contents{cpath}", json={"type": "file", "format": "base64", "content": b64})
                ok = True
                break
            except Exception as e:
                last_err = f"{type(e).__name__}: {str(e)[:250]}"
                if idx == 0:
                    use_http = False
                    break
                time.sleep(10)
        if not use_http:
            rt.run(f"import glob, os\nfor p in glob.glob({part!r} + '*'): os.remove(p)", timeout=120)
            n_chunks = upload_via_run(data)
            break
        if not ok:
            rt.run(f"import glob, os\nfor p in glob.glob({part!r} + '*'): os.remove(p)", timeout=120)
            raise RuntimeError(f"DATASET_PUSH HTTP chunk {idx}/{len(http_chunks)}: {last_err}")
    else:
        n_chunks = len(http_chunks)

    out = rt.run(
        f"""
import os, shutil, tarfile
with open({part!r}, 'wb') as fout:
    for idx in range({n_chunks}):
        cp = f"{part}.{{idx:04d}}"
        fout.write(open(cp, 'rb').read())
        os.remove(cp)
shutil.rmtree({dst!r}, ignore_errors=True)
os.makedirs({dst!r}, exist_ok=True)
assert os.path.getsize({part!r}) == {len(data)}, 'size mismatch'
tarfile.open({part!r}).extractall({dst!r}, filter='data')
os.remove({part!r})
print('PUSHED_DATASET', sorted(os.listdir({dst!r})))
""",
        timeout=600,
    ).strip()
    say(out)
    if "PUSHED_DATASET" not in out:
        raise RuntimeError(f"Failed to extract forma dataset: {out[:300]}")


def _drive_ckpts(folder_name: str) -> list[dict]:
    sess, _ = gd.get_creds()
    folder_id = gd.ensure_folder(sess, folder_name)
    return gd.list_ckpts(sess, folder_id)


def start_remote_script(rt: cj.Runtime, env_dict: dict[str, str], log_path: str = cj.LOG) -> str:
    rt.run(
        f"""
import os
os.makedirs(os.path.dirname({log_path!r}), exist_ok=True)
if os.path.exists({log_path!r}):
    os.remove({log_path!r})
""",
        timeout=300,  # the Colab proxy sometimes stalls >60s even on a trivial command
    )
    idle =[k["id"] for k in rt.kernels() if k.get("execution_state") == "idle"]
    kid = idle[0] if idle else rt.new_kernel()
    cj.STATE.write_text(json.dumps({"runtime": rt.id, "kernel": kid, "started": time.time()}), encoding="utf-8")
    rt.send(
        kid,
        f"""
import os, subprocess
env = dict(os.environ, **{env_dict!r})
rc = subprocess.run('bash {cj.REMOTE}/pt/sft/run_sft_replay_colab.sh >> {log_path} 2>&1', shell=True, env=env).returncode
log = open({log_path!r}, encoding='utf-8', errors='replace').read() if os.path.exists({log_path!r}) else ''
if rc != 0 and 'PHASE0_FAILED' not in log and 'PHASE0_DONE' not in log[-2000:]:
    with open({log_path!r}, 'a', encoding='utf-8') as f:
        f.write(f'PHASE0_FAILED script thoát bất thường rc={{rc}}\\n')
""",
    )
    say(f"JOB_STARTED kernel={kid} log={log_path}")
    return kid


def _stop_proc(proc: subprocess.Popen | None, fh) -> None:
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    if fh is not None:
        try:
            fh.close()
        except Exception:
            pass


def monitor_run(
    rt: cj.Runtime,
    runtime_name: str,
    live_log_path: Path,
    *,
    enable_drive_backup: bool,
    drive_folder: str,
    remote_ckpt_src: str,
    poll_interval: float,
) -> int:
    live_log_path.parent.mkdir(parents=True, exist_ok=True)
    pull_log = RUNS_DIR / "last_pull.log"
    seen = 0
    max_seen = 0
    last_backed_step = 0
    want_push = False
    target_step = 0
    push_after = 0.0
    last_push_try = 0.0
    last_safety_push = time.time()
    last_keepalive = time.time()
    errors = 0

    push_proc: subprocess.Popen | None = None
    push_fh = None
    push_started = 0.0
    push_timeout = 1800.0

    try:
        while True:
            try:
                if push_proc is not None:
                    rc = push_proc.poll()
                    now = time.time()
                    if rc is not None:
                        if push_fh is not None:
                            push_fh.close()
                            push_fh = None
                        out = pull_log.read_text(encoding="utf-8", errors="replace").strip() if pull_log.exists() else ""
                        if out:
                            say(f"[gdrive rc={rc}] {out}")
                        for m_bk in BACKED_STEP_RE.finditer(out):
                            last_backed_step = max(last_backed_step, int(m_bk.group(1)))
                        if rc == 0 and any(mk in out for mk in ("GDRIVE_PUSHED ", "GDRIVE_SKIP")):
                            if last_backed_step >= target_step or "GDRIVE_SKIP" in out:
                                want_push = False
                                last_safety_push = time.time()
                        elif "GDRIVE_NONE" in out:
                            want_push = True
                            push_after = time.time() + 60.0
                            last_push_try = 0.0
                        else:
                            want_push = True
                        push_proc = None
                    elif now - push_started > push_timeout:
                        _stop_proc(push_proc, push_fh)
                        push_proc, push_fh = None, None
                        say(f"[gdrive timeout {int(push_timeout)}s]")
                        want_push = True

                text = rt.read_file(cj.LOG)
                errors = 0
                lines = text.splitlines() if text else []

                if max_seen >= 5 and (text is None or len(lines) == 0):
                    time.sleep(5)
                    text2 = rt.read_file(cj.LOG)
                    lines2 = text2.splitlines() if text2 else []
                    if text2 is None or len(lines2) == 0:
                        _stop_proc(push_proc, push_fh)
                        push_proc, push_fh = None, None
                        say(f"VM_RESET run.log vanished (had {max_seen} lines)")
                        return 4
                    text, lines = text2, lines2

                if text and len(lines) >= max_seen:
                    live_log_path.write_text(text, encoding="utf-8")

                if len(lines) > max_seen:
                    max_seen = len(lines)

                for line in lines[seen:]:
                    if EVENT_RE.search(line):
                        say(line[:300])
                    m_ck = CKPT_READY_RE.search(line)
                    if enable_drive_backup and m_ck:
                        step = int(m_ck.group(1))
                        if step > last_backed_step:
                            want_push = True
                            target_step = max(target_step, step)
                            push_after = time.time()
                    if "PHASE0_DONE" in line:
                        seen = len(lines)
                        if push_proc is not None and push_proc.poll() is None:
                            try:
                                push_proc.wait(timeout=300)
                            except Exception:
                                pass
                        _stop_proc(push_proc, push_fh)
                        return 0
                    if "PHASE0_FAILED" in line:
                        seen = len(lines)
                        _stop_proc(push_proc, push_fh)
                        return 1

                seen = len(lines)

                now = time.time()
                if enable_drive_backup:
                    if max_seen > 15 and not want_push and push_proc is None and (now - last_safety_push >= 1500.0):
                        want_push = True
                        push_after = now
                        last_safety_push = now
                    if push_proc is None and want_push and now >= push_after and (now - last_push_try >= 120.0):
                        last_push_try = now
                        cmd = [
                            sys.executable,
                            "-I",
                            "-X",
                            "utf8",
                            str(ROOT / "tools" / "gdrive_ckpt.py"),
                            "push",
                            "--runtime",
                            runtime_name,
                            "--src",
                            remote_ckpt_src,
                            "--folder",
                            drive_folder,
                            "--keep",
                            "2",
                        ]
                        try:
                            push_fh = open(pull_log, "w", encoding="utf-8")
                            push_proc = subprocess.Popen(cmd, stdout=push_fh, stderr=subprocess.STDOUT)
                            push_started = time.time()
                        except Exception as ex:
                            say(f"[gdrive spawn err] {type(ex).__name__}: {str(ex)[:200]}")
                            _stop_proc(push_proc, push_fh)
                            push_proc, push_fh = None, None
                            want_push = True

                now = time.time()
                if now - last_keepalive >= 300.0:
                    last_keepalive = now
                    try:
                        rt.run("print('ok')", timeout=60)
                    except SystemExit as e:
                        say(str(e))
                        _stop_proc(push_proc, push_fh)
                        return 4
                    except Exception as e:
                        say(f"MONITOR_KEEPALIVE_ERR {type(e).__name__}: {str(e)[:150]}")
                        try:
                            rt.refresh()
                        except SystemExit as e2:
                            say(str(e2))
                            _stop_proc(push_proc, push_fh)
                            return 4
                        except Exception:
                            pass

            except wg.Fatal as e:
                say(f"MONITOR_FATAL {e}")
                _stop_proc(push_proc, push_fh)
                return 5
            except SystemExit as e:
                say(str(e))
                _stop_proc(push_proc, push_fh)
                return 4
            except Exception as e:
                errors += 1
                if errors in (1, 5) or errors % 20 == 0:
                    say(f"MONITOR_ERR #{errors}: {type(e).__name__}: {str(e)[:200]}")
                try:
                    rt.refresh()
                except SystemExit as e2:
                    say(str(e2))
                    _stop_proc(push_proc, push_fh)
                    return 4
                except Exception:
                    pass

            time.sleep(poll_interval)
    finally:
        _stop_proc(push_proc, push_fh)


def _fetch_small_files(rt: cj.Runtime, rels: list[str], dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for rel in rels:
        remote_p = f"{cj.REMOTE}/{rel.lstrip('/')}"
        raw = rt.read_file(remote_p, binary=True)
        if raw is None:
            continue
        out_p = dest / Path(rel).name
        out_p.write_bytes(raw)


def fetch_final_adapter(rt: cj.Runtime, runtime_name: str, drive_folder: str) -> None:
    remote_src = f"{cj.REMOTE}/results/sft_forma"
    remote_final = f"{cj.REMOTE}/results/sft_forma_final"
    tag = uuid.uuid4().hex[:8]
    out = rt.run(
        f"""
import json, os, shutil, tarfile
src = {remote_src!r}
dst = {remote_final!r}
shutil.rmtree(dst, ignore_errors=True)
os.makedirs(dst, exist_ok=True)
for fn in sorted(os.listdir(src)):
    p = os.path.join(src, fn)
    if os.path.isfile(p):
        shutil.copy2(p, os.path.join(dst, fn))
if os.path.isfile({cj.LOG!r}):
    shutil.copy2({cj.LOG!r}, os.path.join(dst, 'run.log'))

tar_path = '/tmp/t2a_final_{tag}.tar'
with tarfile.open(tar_path, 'w') as tf:
    tf.add(dst, arcname='sft_forma_final')
n, i = 0, 0
with open(tar_path, 'rb') as f:
    while True:
        b = f.read(32 << 20)
        if not b:
            break
        open(tar_path + '.%04d' % i, 'wb').write(b)
        i += 1
        n += len(b)
os.remove(tar_path)
print(json.dumps({{'parts': i, 'size': n, 'files': sorted(os.listdir(dst))}}))
""",
        timeout=900,
    ).strip()
    info = json.loads(out.splitlines()[-1])
    say(f"FINAL_PACKED size={info['size'] / 1e6:.1f} MB parts={info['parts']} files={info['files']}")

    # Back up final adapter directory to Google Drive as well.
    gd_res = subprocess.run(
        [
            sys.executable,
            "-I",
            "-X",
            "utf8",
            str(ROOT / "tools" / "gdrive_ckpt.py"),
            "push-dir",
            "--runtime",
            runtime_name,
            "--src",
            "results/sft_forma_final",
            "--folder",
            drive_folder,
            "--name",
            "sft_forma_final",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    say(f"FINAL_DRIVE rc={gd_res.returncode} {(gd_res.stdout or gd_res.stderr or '').strip()}")

    FINAL_DIR.parent.mkdir(parents=True, exist_ok=True)
    tar_local = FINAL_DIR.parent / f".final_{tag}.tar"
    tls = threading.local()
    rt_lock = threading.Lock()

    def get_sess():
        s = getattr(tls, "s", None)
        if s is None:
            s = wg.session(None)
            tls.s = s
        return s

    def fetch_part(i: int):
        part = f"/tmp/t2a_final_{tag}.tar.{i:04d}"
        out_part = FINAL_DIR.parent / f".final_part_{tag}_{i:04d}"
        s = get_sess()
        last_err = None
        for attempt in range(3):
            try:
                with rt_lock:
                    rt.ensure_fresh()
                    base, hdr, token = rt.base, dict(rt.hdr), rt.token
                r = s.request(
                    "GET",
                    f"{base}/api/contents{part}",
                    headers=hdr,
                    params={"content": 1, "type": "file", "format": "base64", "colab-runtime-proxy-token": token},
                    timeout=120,
                )
                r.raise_for_status()
                out_part.write_bytes(base64.b64decode(r.json()["content"]))
                try:
                    s.request(
                        "DELETE",
                        f"{base}/api/contents{part}",
                        headers=hdr,
                        params={"colab-runtime-proxy-token": token},
                        timeout=60,
                    )
                except Exception:
                    pass
                return
            except Exception as e:
                last_err = e
                if attempt < 2:
                    time.sleep(5)
                    with rt_lock:
                        try:
                            rt.refresh()
                        except Exception:
                            pass
        raise RuntimeError(f"FINAL_PULL chunk {i}: {last_err}")

    try:
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(fetch_part, i) for i in range(info["parts"])]
            for fut in futs:
                fut.result()
        with open(tar_local, "wb") as f:
            for i in range(info["parts"]):
                op = FINAL_DIR.parent / f".final_part_{tag}_{i:04d}"
                f.write(op.read_bytes())
                op.unlink(missing_ok=True)
        if tar_local.stat().st_size != info["size"]:
            raise RuntimeError(f"FINAL_PULL size mismatch {tar_local.stat().st_size} != {info['size']}")
        tmp = FINAL_DIR.parent / f".final_extract_{tag}"
        shutil.rmtree(tmp, ignore_errors=True)
        with tarfile.open(tar_local) as tf:
            tf.extractall(tmp, filter="data")
        if FINAL_DIR.exists():
            shutil.rmtree(FINAL_DIR)
        (tmp / "sft_forma_final").rename(FINAL_DIR)
        shutil.rmtree(tmp, ignore_errors=True)
        say(f"FINAL_PULLED -> {FINAL_DIR}")
    finally:
        tar_local.unlink(missing_ok=True)
        for op in FINAL_DIR.parent.glob(f".final_part_{tag}_*"):
            op.unlink(missing_ok=True)
        try:
            rt.run(f"import glob, os\nfor p in glob.glob('/tmp/t2a_final_{tag}.tar*'): os.remove(p)", timeout=120)
        except Exception:
            pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runtime", default="t2a-sft-forma")
    ap.add_argument("--gpu", default="L4")
    ap.add_argument("--interval", type=float, default=5.0, help="minutes between L4 acquire retries")
    ap.add_argument("--max-hours", type=float, default=12.0)
    ap.add_argument("--model", default="allenai/Molmo3-4B")
    ap.add_argument("--img-size", type=int, default=378)
    ap.add_argument("--max-crops", type=int, default=1)
    ap.add_argument("--data-dir", default="posttrain/data/datasets/forma")
    ap.add_argument("--drive-folder", default="text2asset_sft_forma_molmo3_ckpt")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--max-val", type=int, default=200)
    ap.add_argument("--eval-steps", type=int, default=100)
    ap.add_argument("--save-steps", type=int, default=100)
    ap.add_argument("--eval-gen", type=int, default=12)
    ap.add_argument("--quant", choices=["auto", "none", "4bit"], default="none")
    ap.add_argument("--dynamic-batch", dest="dynamic_batch", action="store_true")
    ap.add_argument("--no-dynamic-batch", dest="dynamic_batch", action="store_false")
    ap.set_defaults(dynamic_batch=True)
    ap.add_argument("--max-batch-tokens", type=int, default=6144)
    ap.add_argument("--max-batch-size", type=int, default=4)
    ap.add_argument("--max-batch-images", type=int, default=10)
    ap.add_argument("--eff-batch-size", type=int, default=16)
    ap.add_argument("--use-liger", dest="use_liger", action="store_true")
    ap.add_argument("--no-liger", dest="use_liger", action="store_false")
    ap.set_defaults(use_liger=True)
    ap.add_argument("--attn-impl", choices=["auto", "sdpa", "flex_attention", "eager"], default="sdpa")
    ap.add_argument("--lr-scheduler", choices=["wsd", "cosine"], default="wsd")
    ap.add_argument("--save-min", type=float, default=20.0)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--smoke-only", action="store_true",
                    help="run posttrain/tests/smoke_molmo3_gpu.py on the GPU (SMOKE_ONLY=1), fetch results, keep runtime")
    ap.add_argument("--poll-interval", type=float, default=30.0)
    ap.add_argument("--hf-token-file", default=r"D:\Documents\secrets\HF_TOKEN.txt")
    a = ap.parse_args()

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    data_dir = (ROOT / a.data_dir).resolve()
    hf_token = _load_hf_token(a.hf_token_file)
    if not hf_token:
        say("WARN HF_TOKEN not found; public model download only")

    preflight_done = bool(a.skip_preflight)

    while True:
        if not _acquire_l4(a):
            return 1

        if a.smoke_only:
            try:
                rt = cj.Runtime(a.runtime)
                push_posttrain_code(rt)
                say("STAGE_SMOKE starting smoke_molmo3_gpu on " + a.gpu)
                env = {
                    "PT": f"{cj.REMOTE}/pt",
                    "OUT": f"{cj.REMOTE}/results/sft_forma_smoke",
                    "MODEL": a.model,
                    "SMOKE_ONLY": "1",
                }
                if hf_token:
                    env["HF_TOKEN"] = hf_token
                start_remote_script(rt, env)
                rc = monitor_run(
                    rt, a.runtime, SMOKE_DIR / "smoke.log", enable_drive_backup=False,
                    drive_folder=a.drive_folder, remote_ckpt_src="results/sft_forma_smoke", poll_interval=15.0,
                )
            except SystemExit as e:
                say(f"SMOKE_RUNTIME_LOST: {e}")
                _release_runtime(a.runtime)
                continue
            if rc == 4:
                say("SMOKE_RUNTIME_LOST -> releasing and retrying")
                _release_runtime(a.runtime)
                continue
            _fetch_small_files(rt, ["results/sft_forma_smoke/smoke/smoke_result.json", "run.log"], SMOKE_DIR)
            say(f"{'SMOKE_DONE' if rc == 0 else 'SMOKE_FAILED'} rc={rc} (keeping runtime {a.runtime})")
            return 0 if rc == 0 else 2

        try:
            rt = cj.Runtime(a.runtime)
            push_posttrain_code(rt)
            push_forma_dataset(rt, data_dir)
            drive_items = _drive_ckpts(a.drive_folder)
        except SystemExit as e:
            say(f"SETUP_RUNTIME_LOST: {e}")
            _release_runtime(a.runtime)
            continue
        except Exception as e:
            say(f"SETUP_ERR: {type(e).__name__}: {e} (keeping runtime {a.runtime})")
            return 2

        if drive_items:
            say(f"DRIVE_CKPT found {drive_items[-1]['name']} in {a.drive_folder}; skipping preflight")
            preflight_done = True

        if not preflight_done:
            say("STAGE_PREFLIGHT starting dry-run on L4")
            dry_env = {
                "PT": f"{cj.REMOTE}/pt",
                "DATA": f"{cj.REMOTE}/datasets_forma",
                "OUT": f"{cj.REMOTE}/results/sft_forma_dryrun",
                "MODEL": a.model,
                "IMG_SIZE": str(a.img_size),
                "MAX_CROPS": str(a.max_crops),
                "DRY_RUN": "1",
                "MAX_TRAIN": "24",
                "MAX_VAL": "6",
                "BATCH_SIZE": "1",
                "GRAD_ACCUM": "2",
                "LR": str(a.lr),
                "RANK": str(a.rank),
                "ALPHA": str(a.alpha),
                "EVAL_GEN": "4",
                "QUANT": a.quant,
                "DYNAMIC_BATCH": "1" if a.dynamic_batch else "0",
                "MAX_BATCH_TOKENS": str(a.max_batch_tokens),
                "MAX_BATCH_SIZE": str(a.max_batch_size),
                "MAX_BATCH_IMAGES": str(a.max_batch_images),
                "USE_LIGER": "1" if a.use_liger else "0",
                "ATTN_IMPL": a.attn_impl,
                "NUM_WORKERS": str(a.num_workers),
            }
            if hf_token:
                dry_env["HF_TOKEN"] = hf_token
            try:
                start_remote_script(rt, dry_env)
                rc = monitor_run(
                    rt,
                    a.runtime,
                    DRYRUN_DIR / "dryrun.log",
                    enable_drive_backup=False,
                    drive_folder=a.drive_folder,
                    remote_ckpt_src="results/sft_forma_dryrun",
                    poll_interval=15.0,
                )
            except SystemExit as e:
                say(f"PREFLIGHT_RUNTIME_LOST: {e}")
                _release_runtime(a.runtime)
                continue

            if rc == 4:
                say("PREFLIGHT_RUNTIME_LOST -> releasing and retrying L4")
                _release_runtime(a.runtime)
                continue

            _fetch_small_files(
                rt,
                ["results/sft_forma_dryrun/run_result.json", "results/sft_forma_dryrun/eval_gen.jsonl", "run.log"],
                DRYRUN_DIR,
            )
            if rc != 0:
                log_p = DRYRUN_DIR / "dryrun.log"
                tail = log_p.read_text(encoding="utf-8", errors="replace").splitlines()[-40:] if log_p.exists() else []
                say(f"PREFLIGHT_FAILED rc={rc} (keeping runtime {a.runtime})")
                for ln in tail:
                    say(f"  | {ln}")
                return 2

            res_p = DRYRUN_DIR / "run_result.json"
            if not res_p.is_file():
                say(f"PREFLIGHT_FAILED missing {res_p} (keeping runtime {a.runtime})")
                return 2
            res = json.loads(res_p.read_text(encoding="utf-8"))
            say(f"PREFLIGHT_OK {json.dumps(res)}")
            preflight_done = True
            if a.preflight_only:
                say(f"PREFLIGHT_ONLY done (keeping runtime {a.runtime})")
                return 0

        if drive_items:
            say(f"RESTORE_DRIVE restoring {drive_items[-1]['name']} from {a.drive_folder}")
            res_cmd = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-X",
                    "utf8",
                    str(ROOT / "tools" / "gdrive_ckpt.py"),
                    "restore",
                    "--runtime",
                    a.runtime,
                    "--folder",
                    a.drive_folder,
                    "--dst",
                    "resume",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            say(f"RESTORE_DRIVE rc={res_cmd.returncode} {(res_cmd.stdout or res_cmd.stderr or '').strip()}")
            if res_cmd.returncode != 0:
                say(f"RESTORE_FAILED (keeping runtime {a.runtime})")
                return 2

        say("STAGE_FULL_SFT starting training on L4")
        train_env = {
            "PT": f"{cj.REMOTE}/pt",
            "DATA": f"{cj.REMOTE}/datasets_forma",
            "OUT": f"{cj.REMOTE}/results/sft_forma",
            "MODEL": a.model,
            "IMG_SIZE": str(a.img_size),
            "MAX_CROPS": str(a.max_crops),
            "BATCH_SIZE": str(a.batch_size),
            "GRAD_ACCUM": str(a.grad_accum),
            "EPOCHS": str(a.epochs),
            "LR": str(a.lr),
            "RANK": str(a.rank),
            "ALPHA": str(a.alpha),
            "MAX_LEN": str(a.max_len),
            "MAX_VAL": str(a.max_val),
            "EVAL_STEPS": str(a.eval_steps),
            "SAVE_STEPS": str(a.save_steps),
            "EVAL_GEN": str(a.eval_gen),
            "QUANT": a.quant,
            "DYNAMIC_BATCH": "1" if a.dynamic_batch else "0",
            "MAX_BATCH_TOKENS": str(a.max_batch_tokens),
            "MAX_BATCH_SIZE": str(a.max_batch_size),
            "MAX_BATCH_IMAGES": str(a.max_batch_images),
            "EFF_BATCH_SIZE": str(a.eff_batch_size),
            "USE_LIGER": "1" if a.use_liger else "0",
            "ATTN_IMPL": a.attn_impl,
            "LR_SCHEDULER": a.lr_scheduler,
            "SAVE_MIN": str(a.save_min),
            "NUM_WORKERS": str(a.num_workers),
            "AUTO_RESUME": "1",
        }
        if hf_token:
            train_env["HF_TOKEN"] = hf_token

        try:
            start_remote_script(rt, train_env)
            rc = monitor_run(
                rt,
                a.runtime,
                RUNS_DIR / "live_run.log",
                enable_drive_backup=True,
                drive_folder=a.drive_folder,
                remote_ckpt_src="results/sft_forma",
                poll_interval=a.poll_interval,
            )
        except SystemExit as e:
            say(f"TRAIN_RUNTIME_LOST: {e}")
            _release_runtime(a.runtime)
            continue

        if rc == 4:
            say("TRAIN_RUNTIME_LOST -> releasing and re-acquiring L4 to resume from Drive")
            _release_runtime(a.runtime)
            continue

        if rc != 0:
            _fetch_small_files(rt, ["run.log"], RUNS_DIR)
            if (RUNS_DIR / "run.log").exists():
                (RUNS_DIR / "failed_run.log").write_bytes((RUNS_DIR / "run.log").read_bytes())
            tail = (RUNS_DIR / "live_run.log").read_text(encoding="utf-8", errors="replace").splitlines()[-40:] if (RUNS_DIR / "live_run.log").exists() else []
            say(f"TRAIN_FAILED rc={rc} (keeping runtime {a.runtime})")
            for ln in tail:
                say(f"  | {ln}")
            return 2

        fetch_final_adapter(rt, a.runtime, a.drive_folder)
        _release_runtime(a.runtime)
        say(f"SFT_FORMA_ALL_DONE final adapter at {FINAL_DIR}")
        return 0


if __name__ == "__main__":
    sys.exit(main())
