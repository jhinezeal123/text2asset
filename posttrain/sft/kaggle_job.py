"""Chạy các giai đoạn CPU của eval/data posttrain trên Kaggle CPU kernel (miễn phí) qua Kaggle CLI.

  python -I -X utf8 posttrain/sft/kaggle_job.py push  --stage build  [--n 60] [--wait]
  python -I -X utf8 posttrain/sft/kaggle_job.py push  --stage score  --gen posttrain/out/bg_eval/gen_v2.jsonl [--wait]
  python -I -X utf8 posttrain/sft/kaggle_job.py status --stage build
  python -I -X utf8 posttrain/sft/kaggle_job.py fetch  --stage build  [--out posttrain/out/kaggle]
  python -I -X utf8 posttrain/sft/kaggle_job.py push  --stage pilot --pilot-n 50 --wait  # pilot dữ liệu replay
  python -I -X utf8 posttrain/sft/kaggle_job.py upload --stage forma_export       # corpus bpy → dataset Kaggle riêng tư
  python -I -X utf8 posttrain/sft/kaggle_job.py push  --stage forma_export --wait  # xuất corpus + pilot sang Forma

Code posttrain (env/ algo/ lib/ sft/ compile/ data/ ...) được nén base64 vào script kernel; kernel riêng tư, bật Internet,
KHÔNG bật GPU. Lõi Forma: chỉ cài wasmtime (--no-deps) + tải forma.wasm lúc chạy; không cài gì khác vào Python của
Kaggle (tránh lỗi nhị phân pyarrow).
Giai đoạn score đọc output của kernel build (kernel_sources) và file gen.jsonl nhúng kèm.
HF_TOKEN (tuỳ chọn): Kaggle Secret tên HF_TOKEN.
"""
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

PT = Path(__file__).resolve().parent.parent           # posttrain/
ROOT = PT.parent
KBASE = PT / "out" / "_kaggle_kernels"                # thư mục kernel (đã gitignore qua out/)
DIRS = ["env", "algo", "lib", "models", "sft", "agent", "tests", "search", "data", "compile"]
SKIP_PARTS = {"__pycache__", "datasets", "_forma", "_hullyeah"}  # data/datasets = dataset thành phẩm, env/_forma|_hullyeah = wasm
SLUGS = {"build": "t2a-pt-bgeval-build", "variants": "t2a-pt-bgeval-variants", "score": "t2a-pt-bgeval-score",
         "pilot": "t2a-pt-data-pilot",
         "forma_export": "t2a-pt-forma-export"}
# dataset Kaggle riêng tư chứa input (tải lên bằng `upload`)
DATASETS = {"forma_export": ("t2a-bpy-corpus-v2", "data/datasets/bpy_v2", "bpy_corpus_v2_part_*.parquet")}
# giai đoạn nào đọc output của giai đoạn nào (kernel_sources)
SOURCES = {"variants": ["build"], "score": ["variants", "build"]}
# file nhỏ cần tải về máy (mạng tới Kaggle chập chờn → không tải cả target)
FETCH_PATTERN = r"(trajectories\.jsonl|best\.jsonl|gen_bundle\.tar\.gz|build_meta\.json|probe_alpha\.json|sheet_bg\.png|bg_preview\.png|summary\.(md|json)|per_sample\.jsonl|metric_report\.json|sheet_.*\.png|gallery_.*\.png|dataset_sample\.jsonl|programs\.jsonl|bpy_corpus_v2_part_\d+\.parquet|(corpus|pilot)_forma_part_\d+\.parquet|\w+_report\.json|corpus_forma_rejected\.csv|system(_corpus)?\.txt)$"

BOOT = r'''
import base64, glob, io, os, subprocess, sys, tarfile, time
P = "/tmp/pt"; OUT = "/kaggle/working"
os.makedirs(P, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD))).extractall(P)
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    print("HF_TOKEN: có", flush=True)
except Exception as e:
    print(f"HF_TOKEN: không có ({type(e).__name__}) — dữ liệu công khai vẫn tải được", flush=True)
def sh(cmd):
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True, cwd=P).returncode
t0 = time.time()
# lõi Forma: chỉ cần wasmtime (wheel tự chứa, --no-deps: không đụng numpy/pyarrow của Kaggle) + forma.wasm và
# hullyeah.wasm (kiểm tra lỗi hình học) tải lúc chạy
r0 = (sh(f"{sys.executable} -m pip install -q --no-deps wasmtime") | sh(f"{sys.executable} -u env/forma.py --fetch")
      | sh(f"{sys.executable} -u env/hullyeah.py --fetch"))
print("FORMA_SETUP rc", r0, f"{time.time()-t0:.0f}s", flush=True)
if r0:
    print("STAGE_RC 1 (không cài được wasmtime / không tải được forma.wasm, hullyeah.wasm)", flush=True); sys.exit(1)
NCPU = os.cpu_count() or 4
print("CPU", NCPU, flush=True)
rc = 0
def bundle(root):
    """Gói nhỏ cho giai đoạn GPU: ảnh biến thể (webp) + danh sách task (không gồm target)."""
    with tarfile.open(f"{OUT}/gen_bundle.tar.gz", "w:gz") as tf:
        for name in ("variants", "tasks_bg.jsonl", "gt.jsonl", "build_meta.json", "sheet_bg.png"):
            if os.path.exists(f"{root}/{name}"):
                tf.add(f"{root}/{name}", arcname=f"bg_eval/{name}")
    print("BUNDLE", os.path.getsize(f"{OUT}/gen_bundle.tar.gz") // 1024, "KB", flush=True)
def find_input(name):
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    print(name, "→", hits[:3], flush=True)
    return os.path.dirname(hits[0]) if hits else None
'''

STAGE_BUILD = r'''
rc |= sh(f"{sys.executable} -u sft/build_eval.py probe --out {OUT}/bg_eval --k 8")
rc |= sh(f"{sys.executable} -u sft/build_eval.py bgrobust --out {OUT}/bg_eval --n {N} --per-cat {PER_CAT} "
         f"--workers {NCPU} --res 448 --samples {SAMPLES}")
sh(f"rm -rf {OUT}/bg_eval/_work")
if rc == 0:
    bundle(f"{OUT}/bg_eval")
print("STAGE_RC", rc, f"{time.time()-t0:.0f}s", flush=True)
'''

STAGE_VARIANTS = r'''
src = find_input("gt_candidates.jsonl")
if not src:
    print("STAGE_RC 1 (không thấy output kernel build)", flush=True); sys.exit(1)
root = f"{OUT}/bg_eval"
sh(f"mkdir -p {root} && cp -r {src}/targets {src}/gt_candidates.jsonl {root}/ && "
   f"cp {src}/../probe_alpha.json {src}/probe_alpha.json {root}/ 2>/dev/null; true")
rc |= sh(f"{sys.executable} -u sft/build_eval.py variants --root {root} --n {N} --per-cat {PER_CAT}")
if rc == 0:
    bundle(root)
print("STAGE_RC", rc, f"{time.time()-t0:.0f}s", flush=True)
'''

STAGE_SCORE = r'''
src = find_input("tasks_bg.jsonl")
if not src:
    print("STAGE_RC 1 (không thấy output kernel variants/build trong /kaggle/input)", flush=True); sys.exit(1)
root = f"{OUT}/bg_eval"
sh(f"mkdir -p {root} && cp -r {src}/targets {src}/variants {src}/tasks_bg.jsonl {root}/")
sh(f"cp {src}/gt.jsonl {root}/ 2>/dev/null; true")
geo = f"--target-geo {root}/gt.jsonl" if os.path.exists(f"{root}/gt.jsonl") else ""
print("target-geo:", geo or "KHÔNG có gt.jsonl → bỏ normal consistency", flush=True)
rc |= sh(f"{sys.executable} -u sft/eval_bg.py score --root {root} --gen {P}/gen.jsonl "
         f"--out {OUT}/score_{TAG} --workers {NCPU} --res 256 --samples 8 {geo}")
sh(f"rm -rf {root}/targets {root}/variants {OUT}/score_{TAG}/_work")
print("STAGE_RC", rc, f"{time.time()-t0:.0f}s", flush=True)
'''

# pilot dữ liệu replay (data/replay.py): render tạm ở /tmp; dữ liệu đầy đủ gói vào pilot_data.tar (tải bằng --all-files)
STAGE_PILOT = r'''
rc |= sh(f"{sys.executable} -u data/replay.py --no-sem --out {OUT}/pilot --work /tmp/pilot_work "
         f"--workers {NCPU} --n-per-cat {PILOT_N}")
names = [n for n in ("dataset.jsonl", "images", "system.txt", "programs.jsonl") if os.path.exists(f"{OUT}/pilot/{n}")]
sh(f"cd {OUT}/pilot && tar cf {OUT}/pilot_data.tar {' '.join(names)} && rm -rf images dataset.jsonl")
print("PILOT_TAR", os.path.getsize(f"{OUT}/pilot_data.tar") // 1024 if os.path.exists(f"{OUT}/pilot_data.tar") else -1,
      "KB", flush=True)
print("STAGE_RC", rc, f"{time.time()-t0:.0f}s", flush=True)
'''


# bộ SFT đã xử lý (bpy / t2a_lib / creature_lib) → Forma (data/export_forma.py). Corpus từ dataset riêng tư (upload),
# nhãn pilot nhúng trong payload (pilot_src/). Chỉ cài wasmtime (wheel tự chứa, --no-deps: không đụng numpy/pyarrow).
STAGE_FORMA_EXPORT = r'''
sh(f"{sys.executable} -c 'import numba; print(\"numba\", numba.__version__)' || echo 'không có numba → raster numpy'")
src = find_input("bpy_corpus_v2_part_000.parquet")
if not src:
    print("STAGE_RC 1 (không thấy dataset corpus trong /kaggle/input)", flush=True); sys.exit(1)
if rc == 0 and DO_CORPUS:
    rc |= sh(f"{sys.executable} -u -X utf8 data/export_forma.py corpus --src {src} --out {OUT}/forma --workers {NCPU}")
if rc == 0 and DO_PILOT:
    rc |= sh(f"{sys.executable} -u -X utf8 data/export_forma.py pilot --src {P}/pilot_src --out {OUT}/forma "
             f"--work /tmp/pilot_replay --workers {NCPU}")
    sh(f"cp /tmp/pilot_replay/summary.md {OUT}/forma/pilot_summary.md 2>/dev/null; "
       f"cp /tmp/pilot_replay/system.txt {OUT}/forma/system.txt 2>/dev/null; "
       f"cp /tmp/pilot_replay/sheet_*.png /tmp/pilot_replay/gallery_*.png {OUT}/forma/ 2>/dev/null; true")
print("FORMA_EXPORT", sorted(os.listdir(f"{OUT}/forma")) if os.path.isdir(f"{OUT}/forma") else [], flush=True)
print("STAGE_RC", rc, f"{time.time()-t0:.0f}s", flush=True)
'''


def pilot_labels_parquet(src_dir: Path) -> bytes:
    """Chỉ cột nhãn của pilot_v2 (không ảnh) — đủ cho replay --from-parquet, nhỏ để nhúng vào payload."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    files = sorted(src_dir.glob("pilot_v2_part_*.parquet"))
    if not files:
        sys.exit(f"không thấy pilot_v2_part_*.parquet trong {src_dir}")
    cols = ["task", "turn", "kind", "target", "category", "license"]
    t = pa.concat_tables([pq.read_table(f, columns=cols) for f in files])
    buf = io.BytesIO()
    pq.write_table(t, buf, compression="zstd")
    return buf.getvalue()


def cmd_upload(a):
    """Tạo (hoặc thêm phiên bản) dataset Kaggle RIÊNG TƯ chứa input của stage."""
    if a.stage not in DATASETS:
        sys.exit(f"stage {a.stage} không cần dataset")
    import shutil
    name, rel, pat = DATASETS[a.stage]
    user = kaggle_user()
    files = sorted((PT / rel).glob(pat))
    if not files:
        sys.exit(f"không thấy {pat} trong {PT / rel}")
    ddir = KBASE / f"ds_{name}"
    shutil.rmtree(ddir, ignore_errors=True)
    ddir.mkdir(parents=True)
    for f in files:
        shutil.copy2(f, ddir / f.name)
    (ddir / "dataset-metadata.json").write_text(json.dumps(
        {"title": name, "id": f"{user}/{name}", "licenses": [{"name": "other"}]}, indent=2), encoding="utf-8")
    exists = run(["kaggle", "datasets", "status", f"{user}/{name}"]).returncode == 0
    cmd = (["kaggle", "datasets", "version", "-p", str(ddir), "-m", "cập nhật", "-r", "skip"] if exists else
           ["kaggle", "datasets", "create", "-p", str(ddir), "-r", "skip"])   # mặc định riêng tư (không --public)
    for attempt in range(4):
        r = run(cmd)
        print(r.stdout.strip()[-800:])
        if r.returncode == 0:
            break
        time.sleep(20 * (attempt + 1))
    else:
        sys.exit(1)
    print(f"dataset riêng tư {user}/{name}: {len(files)} file, {sum(f.stat().st_size for f in files) // 2**20} MB")


def run(cmd):
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    r.stdout = (r.stdout or "") + (r.stderr or "")
    return r


def kaggle_user():
    m = re.search(r"username:\s*(\S+)", run(["kaggle", "config", "view"]).stdout)
    return m.group(1) if m else json.load(open(Path.home() / ".kaggle" / "kaggle.json"))["username"]


def payload(extra: dict[str, bytes]) -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        def add(name, data):
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
        for d in DIRS:
            for f in sorted((PT / d).rglob("*")):
                if f.is_file() and not SKIP_PARTS & set(f.parts) and f.suffix in (".py", ".json", ".txt", ".md"):
                    add(f.relative_to(PT).as_posix(), f.read_bytes().replace(b"\r\n", b"\n"))
        for k, v in extra.items():
            add(k, v)
    return base64.b64encode(buf.getvalue()).decode()


def cmd_push(a):
    user = kaggle_user()
    slug = SLUGS[a.stage]
    extra = {}
    srcs = [f"{user}/{SLUGS[s]}" for s in (a.sources.split(",") if a.sources else SOURCES.get(a.stage, []))]
    if a.stage == "build":
        body = f"N = {a.n}\nPER_CAT = {a.per_cat}\nSAMPLES = {a.samples}\n" + STAGE_BUILD
    elif a.stage == "pilot":
        body = f"PILOT_N = {a.pilot_n}\n" + STAGE_PILOT
    elif a.stage == "forma_export":
        extra["pilot_src/pilot_v2_part_000.parquet"] = pilot_labels_parquet(PT / DATASETS[a.stage][1])
        body = f"DO_CORPUS = {a.what in ('corpus', 'all')}\nDO_PILOT = {a.what in ('pilot', 'all')}\n" + STAGE_FORMA_EXPORT
    elif a.stage == "variants":
        body = f"N = {a.n}\nPER_CAT = {a.per_cat}\n" + STAGE_VARIANTS
    else:
        if not a.gen or not os.path.exists(a.gen):
            sys.exit("--gen <gen.jsonl> bắt buộc cho stage score")
        extra["gen.jsonl"] = Path(a.gen).read_bytes()
        tag = a.tag or Path(a.gen).stem
        body = f"TAG = {tag!r}\n" + STAGE_SCORE
    ds = [f"{user}/{DATASETS[a.stage][0]}"] if a.stage in DATASETS else []
    kdir = KBASE / slug
    kdir.mkdir(parents=True, exist_ok=True)
    head = f"PAYLOAD = {payload(extra)!r}\n"
    (kdir / "script.py").write_text(head + BOOT + body, encoding="utf-8")
    (kdir / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/{slug}", "title": slug, "code_file": "script.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False,
        "enable_internet": True, "dataset_sources": ds, "competition_sources": [], "kernel_sources": srcs},
        indent=2), encoding="utf-8")
    for attempt in range(4):  # mạng tới api.kaggle.com hay timeout → thử lại
        r = run(["kaggle", "kernels", "push", "-p", str(kdir)])
        print(r.stdout.strip()[-600:])
        if r.returncode == 0 and "successfully" in r.stdout:
            break
        time.sleep(20 * (attempt + 1))
    else:
        sys.exit(1)
    print(f"đã đẩy {user}/{slug} (CPU): https://www.kaggle.com/code/{user}/{slug}")
    if a.wait:
        cmd_wait(a)


def status(k):
    s = run(["kaggle", "kernels", "status", k]).stdout.strip()
    m = re.search(r'status\s*"?([A-Za-z_.]+)', s)
    return (m.group(1) if m else s.split()[-1] if s else "").lower().replace("kernelworkerstatus.", ""), s


def cmd_status(a):
    print(status(f"{kaggle_user()}/{SLUGS[a.stage]}")[1])


def cmd_wait(a):
    k = f"{kaggle_user()}/{SLUGS[a.stage]}"
    t0, st = time.time(), ""
    while time.time() - t0 < a.timeout_min * 60:
        time.sleep(60)
        st, _ = status(k)
        print(f"[{time.time() - t0:6.0f}s] {st}", flush=True)
        if any(x in st for x in ("complete", "error", "cancel")):
            break
    cmd_fetch(a)
    print(f"KAGGLE_STATUS {st}")


def cmd_fetch(a):
    out = Path(a.out) / a.stage
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    # --page-size 200: output có ~1.500 file target; trang mặc định 20 → ~75 request, một cái timeout là hỏng cả lượt
    cmd = ["kaggle", "kernels", "output", f"{kaggle_user()}/{SLUGS[a.stage]}", "-p", str(out), "-o",
           "--page-size", "200"]
    if not a.all_files:
        cmd += ["--file-pattern", FETCH_PATTERN]
    for attempt in range(4):
        r = run(cmd)
        print(r.stdout.strip()[-800:])
        if r.returncode == 0 and "Error" not in r.stdout and "Max retries" not in r.stdout:
            break
        time.sleep(20 * (attempt + 1))
    logs = run(["kaggle", "kernels", "logs", f"{kaggle_user()}/{SLUGS[a.stage]}"])
    (out / "kernel_log.txt").write_text(logs.stdout, encoding="utf-8")
    tail = [ln for ln in logs.stdout.splitlines() if any(k in ln for k in ("STAGE_RC", "BUILD_DONE", "BUNDLE", "PROBE",
                                                                             "SCORE_DONE", "PILOT", "BPY_CORPUS", "FORMA", "Error", "WARN"))]
    print("\n".join(tail[-15:]))
    for sm in list(out.rglob("summary.md")) + list(out.rglob("build_meta.json")) + list(out.rglob("probe_alpha.json")):
        print(f"--- {sm.relative_to(out)}\n{sm.read_text(encoding='utf-8')[:3000]}")
    print(f"kết quả: {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["push", "status", "wait", "fetch", "upload"])
    p.add_argument("--stage", choices=list(SLUGS), required=True)
    p.add_argument("--sources", default="", help="ghi đè kernel_sources, vd 'build' (tên stage, cách nhau dấu phẩy)")
    p.add_argument("--all-files", action="store_true", help="fetch: tải toàn bộ output (mặc định chỉ file nhỏ)")
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--per-cat", type=int, default=3)
    p.add_argument("--pilot-n", type=int, default=50, help="pilot: số chương trình mỗi loại vật")
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--gen", default="")
    p.add_argument("--tag", default="")
    p.add_argument("--wait", action="store_true")
    p.add_argument("--what", choices=["corpus", "pilot", "all"], default="all", help="forma_export: phần cần xuất")
    p.add_argument("--timeout-min", type=float, default=720)
    p.add_argument("--out", default="posttrain/out/kaggle")
    a = p.parse_args()
    {"push": cmd_push, "status": cmd_status, "wait": cmd_wait, "fetch": cmd_fetch, "upload": cmd_upload}[a.cmd](a)


if __name__ == "__main__":
    main()
