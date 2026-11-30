"""Dedicated local monitor and checkpoint-backup daemon for SFT V2 on Colab."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import colab_job as cj  # noqa: E402
import watch_gpu_api as wg  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REMOTE_LOG = f"{cj.REMOTE}/run.log"
EVENT_RE = re.compile(
    r"STAGE|WARN|PHASE0_|SFT_|CKPT_READY|step=|bước |HUB_KERNELS|LIGER|dynamic batch|LoRA r=|Traceback|CUDA out of memory|OOM"
)
CKPT_READY_RE = re.compile(r"CKPT_READY checkpoint-(\d+)")
EVAL_STEP_RE = re.compile(r"step=(\d+)\s+eval_loss=")
BACKED_STEP_RE = re.compile(r"(?:PULLED|GDRIVE_PUSHED) checkpoint-(\d+)")


def max_local_ckpt_step(ckpt_dest: Path) -> int:
    if not ckpt_dest.exists():
        return 0
    steps = [int(re.sub(r"\D", "", d.name) or 0) for d in ckpt_dest.glob("checkpoint-*") if d.is_dir()]
    return max(steps) if steps else 0


def stop_pull_proc(pull_proc: subprocess.Popen | None, pull_fh):
    if pull_proc is not None and pull_proc.poll() is None:
        try:
            pull_proc.terminate()
            pull_proc.wait(timeout=5)
        except Exception:
            try:
                pull_proc.kill()
            except Exception:
                pass
    if pull_fh is not None:
        try:
            pull_fh.close()
        except Exception:
            pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runtime", default="t2a-sft-v2")
    ap.add_argument("--interval", type=float, default=30.0)
    ap.add_argument("--ckpt-dest", default="results/sft_v2_ckpt")
    ap.add_argument("--log-dest", default="results/sft_v2_runs/live_run.log")
    ap.add_argument("--backend", choices=["gdrive", "local"], default="gdrive")
    a = ap.parse_args()

    ckpt_dest = ROOT / a.ckpt_dest
    log_dest = ROOT / a.log_dest
    ckpt_dest.mkdir(parents=True, exist_ok=True)
    log_dest.parent.mkdir(parents=True, exist_ok=True)
    pull_log = log_dest.parent / "last_pull.log"

    rt = cj.Runtime(a.runtime)
    seen = 0
    max_seen = 0
    last_pulled_step = max_local_ckpt_step(ckpt_dest) if a.backend == "local" else 0
    want_pull = False
    target_step = last_pulled_step
    pull_after = 0.0
    last_pull_try = 0.0
    last_safety_pull = time.time()
    last_keepalive = time.time()
    errors = 0

    pull_proc: subprocess.Popen | None = None
    pull_fh = None
    pull_started = 0.0
    pull_timeout = 1800.0

    try:
        while True:
            try:
                # 1. Poll non-blocking pull/push process
                if pull_proc is not None:
                    rc = pull_proc.poll()
                    now = time.time()
                    if rc is not None:
                        if pull_fh is not None:
                            pull_fh.close()
                            pull_fh = None
                        out = pull_log.read_text(encoding="utf-8", errors="replace").strip() if pull_log.exists() else ""
                        if out:
                            print(f"[{a.backend} rc={rc}] {out}", flush=True)
                        for m_bk in BACKED_STEP_RE.finditer(out):
                            last_pulled_step = max(last_pulled_step, int(m_bk.group(1)))
                        if a.backend == "local":
                            last_pulled_step = max(last_pulled_step, max_local_ckpt_step(ckpt_dest))
                        ok_markers = ("PULLED ", "PULL_SKIP", "GDRIVE_PUSHED ", "GDRIVE_SKIP")
                        none_markers = ("PULL_NONE", "GDRIVE_NONE")
                        if rc == 0 and any(mk in out for mk in ok_markers) and (
                            last_pulled_step >= target_step or "GDRIVE_SKIP" in out or "PULL_SKIP" in out
                        ):
                            want_pull = False
                            last_safety_pull = time.time()
                        elif any(mk in out for mk in none_markers):
                            want_pull = True
                            pull_after = time.time() + 60.0
                            last_pull_try = 0.0
                        else:
                            want_pull = True
                        pull_proc = None
                    elif now - pull_started > pull_timeout:
                        stop_pull_proc(pull_proc, pull_fh)
                        pull_proc = None
                        pull_fh = None
                        print(f"[{a.backend} timeout {int(pull_timeout)}s]", flush=True)
                        want_pull = True

                # 2. Poll remote run.log
                text = rt.read_file(REMOTE_LOG)
                errors = 0
                lines = text.splitlines() if text else []

                if max_seen >= 5 and (text is None or len(lines) == 0):
                    time.sleep(5)
                    text2 = rt.read_file(REMOTE_LOG)
                    lines2 = text2.splitlines() if text2 else []
                    if text2 is None or len(lines2) == 0:
                        stop_pull_proc(pull_proc, pull_fh)
                        pull_proc, pull_fh = None, None
                        print(f"VM_RESET run.log vanished (had {max_seen} lines)", flush=True)
                        return 4
                    text, lines = text2, lines2

                if text and len(lines) >= max_seen:
                    log_dest.write_text(text, encoding="utf-8")

                if len(lines) > max_seen:
                    max_seen = len(lines)

                for line in lines[seen:]:
                    if EVENT_RE.search(line):
                        print(line[:300], flush=True)

                    m_ck = CKPT_READY_RE.search(line)
                    if m_ck:
                        step = int(m_ck.group(1))
                        if step > last_pulled_step:
                            want_pull = True
                            target_step = max(target_step, step)
                            pull_after = time.time()

                    m_ev = EVAL_STEP_RE.search(line)
                    if m_ev:
                        step = int(m_ev.group(1))
                        if step > 0 and step > last_pulled_step:
                            want_pull = True
                            target_step = max(target_step, step)
                            if not m_ck and pull_after <= last_pull_try:
                                pull_after = time.time() + 30.0

                    if "PHASE0_DONE" in line:
                        seen = len(lines)
                        if pull_proc is not None and pull_proc.poll() is None:
                            try:
                                pull_proc.wait(timeout=300)
                            except Exception:
                                pass
                        stop_pull_proc(pull_proc, pull_fh)
                        return 0
                    if "PHASE0_FAILED" in line:
                        seen = len(lines)
                        stop_pull_proc(pull_proc, pull_fh)
                        return 1

                seen = len(lines)

                # 3. Launch non-blocking pull if needed
                now = time.time()
                if max_seen > 15 and not want_pull and pull_proc is None and (now - last_safety_pull >= 1500.0):
                    want_pull = True
                    pull_after = now
                    last_safety_pull = now

                if pull_proc is None and want_pull and now >= pull_after and (now - last_pull_try >= 120.0):
                    last_pull_try = now
                    if a.backend == "gdrive":
                        cmd = [
                            sys.executable,
                            "-I",
                            "-X",
                            "utf8",
                            str(ROOT / "tools" / "gdrive_ckpt.py"),
                            "push",
                            "--runtime",
                            a.runtime,
                            "--src",
                            "results/sft_gpu/ckpt",
                        ]
                    else:
                        cmd = [
                            sys.executable,
                            "-I",
                            "-X",
                            "utf8",
                            str(ROOT / "tools" / "colab_job.py"),
                            "pull",
                            "--runtime",
                            a.runtime,
                            "--src",
                            "results/sft_gpu/ckpt",
                            "--dest",
                            a.ckpt_dest,
                        ]
                    try:
                        pull_fh = open(pull_log, "w", encoding="utf-8")
                        pull_proc = subprocess.Popen(cmd, stdout=pull_fh, stderr=subprocess.STDOUT)
                        pull_started = time.time()
                    except Exception as ex:
                        print(f"[pull spawn err] {type(ex).__name__}: {str(ex)[:200]}", flush=True)
                        stop_pull_proc(pull_proc, pull_fh)
                        pull_proc, pull_fh = None, None
                        want_pull = True

                # 4. Keepalive
                now = time.time()
                if now - last_keepalive >= 300.0:
                    last_keepalive = now
                    try:
                        rt.run("print('ok')", timeout=60)
                    except SystemExit as e:
                        print(str(e), flush=True)
                        stop_pull_proc(pull_proc, pull_fh)
                        return 4
                    except Exception as e:
                        print(f"MONITOR_KEEPALIVE_ERR {type(e).__name__}: {str(e)[:150]}", flush=True)
                        try:
                            rt.refresh()
                        except SystemExit as e2:
                            print(str(e2), flush=True)
                            stop_pull_proc(pull_proc, pull_fh)
                            return 4
                        except Exception:
                            pass

            except wg.Fatal as e:
                print(f"MONITOR_FATAL {e}", flush=True)
                stop_pull_proc(pull_proc, pull_fh)
                return 5
            except SystemExit as e:
                print(str(e), flush=True)
                stop_pull_proc(pull_proc, pull_fh)
                return 4
            except Exception as e:
                errors += 1
                if errors in (1, 5) or errors % 20 == 0:
                    print(f"MONITOR_ERR lần {errors}: {type(e).__name__}: {str(e)[:200]}", flush=True)
                try:
                    rt.refresh()
                except SystemExit as e2:
                    print(str(e2), flush=True)
                    stop_pull_proc(pull_proc, pull_fh)
                    return 4
                except Exception:
                    pass

            time.sleep(a.interval)
    finally:
        stop_pull_proc(pull_proc, pull_fh)


if __name__ == "__main__":
    sys.exit(main())
