"""Đẩy pilot (sinh ảnh × LoRA → Idol) lên Kaggle GPU T4 x2 qua Kaggle CLI, theo dõi, tải kết quả.

  python -I -X utf8 game_data/tools/kaggle_pilot.py push   [--n-subjects 16] [--combos zit_base,klein4b_base] [--wait]
  python -I -X utf8 game_data/tools/kaggle_pilot.py status
  python -I -X utf8 game_data/tools/kaggle_pilot.py fetch  [--out game_data/out/pilot]

Code trong game_data/pilot/ được nhúng (base64) vào script kernel. Kernel riêng tư, bật Internet.
Idol cần HF_TOKEN (DINOv3 gated): thêm Kaggle Secret tên HF_TOKEN và gắn vào kernel (xem game_data/pilot/README.md).
"""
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

GD = Path(__file__).resolve().parent.parent          # game_data/
PILOT = GD / "pilot"
KDIR = GD / ".kaggle_kernel_pilot"                    # tách khỏi .kaggle_kernel của pipeline chính
CODE = ["config.py", "remote_gen.py", "remote_idol.py", "remote_main.py", "report.py"]

BOOT = r'''
import base64, io, os, subprocess, sys, tarfile
P = "/tmp/gd_pilot"; OUT = "/kaggle/working/out"
os.makedirs(P, exist_ok=True); os.makedirs(OUT, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD))).extractall(P)
try:  # Kaggle Secret → env cho tiến trình con
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    print("HF_TOKEN: có (Kaggle secret)", flush=True)
except Exception as e:
    print(f"HF_TOKEN: không có ({type(e).__name__}) → chỉ chạy bước sinh ảnh", flush=True)
rc = subprocess.run([sys.executable, "-u", f"{P}/remote_main.py", "--cfg", f"{P}/cfg.json", "--out", OUT]).returncode
print("REMOTE_RC", rc, flush=True)
'''


def run(cmd):
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    r.stdout = (r.stdout or "") + (r.stderr or "")
    return r


def kaggle_user():
    # CLI 2.x ưu tiên ~/.kaggle/access_token, có thể khác username trong kaggle.json → hỏi thẳng CLI
    m = re.search(r"username:\s*(\S+)", run(["kaggle", "config", "view"]).stdout)
    return m.group(1) if m else json.load(open(Path.home() / ".kaggle" / "kaggle.json"))["username"]


def kid(a):
    return f"{kaggle_user()}/{a.slug}"


def status(k):
    s = run(["kaggle", "kernels", "status", k]).stdout.strip()
    m = re.search(r'status\s*"?([A-Za-z_.]+)', s)
    return (m.group(1) if m else s.split()[-1] if s else "").lower().replace("kernelworkerstatus.", ""), s


def cmd_push(a):
    cfg = {"n_subjects": a.n_subjects, "combos": [c for c in a.combos.split(",") if c] or None,
           "combo_budget_s": a.combo_budget, "idol_base_n": a.idol_base_n, "save_ply_n": a.save_ply_n,
           "skip_idol": a.skip_idol, "idol_no_optimize": a.idol_no_optimize, "dinov3": a.dinov3}
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        def add(name, data):
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
        for f in CODE:
            add(f, (PILOT / f).read_bytes().replace(b"\r\n", b"\n"))
        add("cfg.json", json.dumps(cfg, ensure_ascii=False).encode())
    payload = base64.b64encode(buf.getvalue()).decode()
    k = kid(a)
    KDIR.mkdir(exist_ok=True)
    (KDIR / "script.py").write_text(f"PAYLOAD = {payload!r}\n" + BOOT, encoding="utf-8")
    (KDIR / "kernel-metadata.json").write_text(json.dumps({
        "id": k, "title": a.slug, "code_file": "script.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
        "machine_shape": a.accelerator, "dataset_sources": [], "competition_sources": [], "kernel_sources": []},
        indent=2), encoding="utf-8")
    print(f"cfg: {cfg}")
    r = run(["kaggle", "kernels", "push", "-p", str(KDIR), "--accelerator", a.accelerator])
    print(r.stdout.strip())
    if r.returncode:
        sys.exit(1)
    print(f"đã đẩy {k} trên {a.accelerator}: https://www.kaggle.com/code/{k}")
    if a.wait:
        cmd_wait(a)


def cmd_status(a):
    st, raw = status(kid(a))
    print(raw)


def cmd_wait(a):
    k = kid(a)
    t0 = time.time()
    st = ""
    while time.time() - t0 < a.timeout_min * 60:
        time.sleep(60)
        st, raw = status(k)
        print(f"[{time.time() - t0:6.0f}s] {st}", flush=True)
        if any(x in st for x in ("complete", "error", "cancel")):
            break
    cmd_fetch(a)
    print(f"KAGGLE_STATUS {st}")


def cmd_fetch(a):
    out = Path(a.out)
    if not out.is_absolute():
        out = GD.parent / out
    out.mkdir(parents=True, exist_ok=True)
    r = run(["kaggle", "kernels", "output", kid(a), "-p", str(out), "-o"])
    print(r.stdout.strip()[-2000:])
    sm = out / "out" / "report" / "summary.md"
    if sm.exists():
        print(sm.read_text(encoding="utf-8"))
    print(f"kết quả: {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["push", "status", "wait", "fetch"])
    p.add_argument("--slug", default="t2a-gamedata-pilot")
    p.add_argument("--accelerator", default="NvidiaTeslaT4", help="NvidiaTeslaT4 = GPU T4 x2")
    p.add_argument("--n-subjects", type=int, default=16)
    p.add_argument("--combos", default="", help="tên tổ hợp, cách nhau dấu phẩy (mặc định: tất cả)")
    p.add_argument("--combo-budget", type=float, default=1800, help="giây tối đa sinh ảnh mỗi tổ hợp")
    p.add_argument("--idol-base-n", type=int, default=2, help="số ảnh đầu mỗi tổ hợp chạy thêm Idol gốc 50 bước")
    p.add_argument("--save-ply-n", type=int, default=3)
    p.add_argument("--skip-idol", action="store_true")
    p.add_argument("--idol-no-optimize", action="store_true")
    p.add_argument("--dinov3", choices=["comfy", "timm", "hf"], default="comfy",
                   help="comfy: DINOv3 định dạng transformers từ Comfy-Org/Idol, không gated (mặc định); "
                        "timm: bản timm qua lớp bọc; hf: bản Meta gated, cần Kaggle Secret HF_TOKEN đã được duyệt")
    p.add_argument("--wait", action="store_true", help="push xong thì chờ và tải kết quả")
    p.add_argument("--timeout-min", type=float, default=600)
    p.add_argument("--out", default="game_data/out/pilot")
    a = p.parse_args()
    {"push": cmd_push, "status": cmd_status, "wait": cmd_wait, "fetch": cmd_fetch}[a.cmd](a)


if __name__ == "__main__":
    main()
