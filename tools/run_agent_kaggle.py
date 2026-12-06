"""Run closed-loop multi-turn Forma agent evaluation (raw vs auto) with checkpoint-556 on Kaggle 2x T4."""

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

ROOT = Path(__file__).resolve().parent.parent
PT = ROOT / "posttrain"
KBASE = PT / "out" / "_kaggle_kernels"
OUT_LOCAL = ROOT / "results" / "agent_eval_ckpt556"

DATASET_SLUG = "t2a-forma-sft-data"
TRAIN_KERNEL_SLUG = "t2a-sft-forma-molmo3-t4x2-r2"
KERNEL_SLUG = "t2a-agent-eval-molmo3-ckpt556"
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
import base64, glob, importlib.util, io, json, os, re, shutil, subprocess, sys, tarfile, time

P = "/tmp/pt"
OUT = "/kaggle/working/agent_out"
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
if importlib.util.find_spec("wasmtime") is None:
    sh(f'{sys.executable} -m pip install -q --no-deps wasmtime')

sh(f"{sys.executable} env/forma.py --fetch")
sh(f"{sys.executable} env/hullyeah.py --fetch")

sys.path.insert(0, P)
import pyarrow.parquet as pq
from agent.program import Program

# 1. Discover dataset and adapter directory
data_hits = sorted(glob.glob("/kaggle/input/**/corpus_forma_part_000.parquet", recursive=True))
assert data_hits, "Cannot find corpus_forma_part_000.parquet in /kaggle/input"
DATA_DIR = os.path.dirname(data_hits[0])
SYS_PATH = os.path.join(DATA_DIR, "system.txt")
assert os.path.isfile(SYS_PATH), f"Missing system.txt in {DATA_DIR}"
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

# 2. Extract 10 held-out val GT tasks (6 in_dist pilot_forma + 4 ood_hard corpus_forma)
PILOT_TASKS = [
    "barrel_00013",
    "chair_00019",
    "lamp_00007",
    "chest_00004",
    "house_00023",
    "car_00008",
]
CORPUS_IDS = [
    "3dc_Monitor_009",
    "3dc_SimpleBookcase_031",
    "bn_e93b4cb0-d000-4045-b3cc-f10aa2da1403",
    "cr_00019",
]

pilot_rows = []
for pf in sorted(glob.glob(os.path.join(DATA_DIR, "pilot_forma*.parquet"))):
    pilot_rows.extend(pq.read_table(pf).to_pylist())
corpus_rows = []
for pf in sorted(glob.glob(os.path.join(DATA_DIR, "corpus_forma*.parquet"))):
    corpus_rows.extend(pq.read_table(pf).to_pylist())

pilot_by_task = {}
for r in pilot_rows:
    pilot_by_task.setdefault(str(r.get("task", "")), []).append(r)
corpus_by_id = {str(r.get("id", "")): r for r in corpus_rows}

gt_tasks = []
for tid in PILOT_TASKS:
    rows = pilot_by_task.get(tid, [])
    assert rows, f"Missing pilot task {tid}"
    splits = {str(r.get("split", "")) for r in rows}
    assert splits == {"val"}, f"Pilot task {tid} splits={splits} != val"
    done_rows = [r for r in rows if r.get("kind") == "done"]
    assert done_rows, f"Missing done row for {tid}"
    m = re.search(r"```forma\n(.*?)```", done_rows[0]["obs_text"], re.S)
    assert m, f"Missing ```forma``` block in done obs for {tid}"
    code = m.group(1).strip() + "\n"
    prog = Program.parse(code)
    gt_tasks.append({
        "id": tid,
        "code": code,
        "group": "in_dist",
        "category": str(rows[0].get("category", "")),
        "gt_parts": len(prog.parts),
        "gt_chars": len(code),
    })

for cid in CORPUS_IDS:
    r = corpus_by_id.get(cid)
    assert r is not None, f"Missing corpus task {cid}"
    assert str(r.get("split", "")) == "val", f"Corpus task {cid} split={r.get('split')} != val"
    raw_code = str(r.get("target", "")).strip()
    code = re.sub(r"^```[a-zA-Z0-9_-]*\n|\n```$", "", raw_code, flags=re.S).strip() + "\n"
    prog = Program.parse(code)
    gt_tasks.append({
        "id": cid,
        "code": code,
        "group": "ood_hard",
        "category": str(r.get("category", "")),
        "gt_parts": len(prog.parts),
        "gt_chars": len(code),
    })

GT_JSONL = "/tmp/gt_tasks.jsonl"
with open(GT_JSONL, "w", encoding="utf-8") as f:
    for item in gt_tasks:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
shutil.copy2(GT_JSONL, os.path.join(OUT, "gt_tasks.jsonl"))
meta_by_id = {it["id"]: it for it in gt_tasks}
print("Prepared gt_tasks:", [(it["id"], it["group"], it["gt_parts"], it["gt_chars"]) for it in gt_tasks], flush=True)

# 3. Build Forma reference targets
TARGETS_DIR = "/tmp/targets"
sh(f"{sys.executable} env/targets.py --from-code {GT_JSONL} --out {TARGETS_DIR} --res 384 --workers 4")
tasks_jsonl = os.path.join(TARGETS_DIR, "tasks.jsonl")
built_tasks = [json.loads(l) for l in open(tasks_jsonl, encoding="utf-8") if l.strip()]
built_ids = {t["id"] for t in built_tasks}
missing_built = [it["id"] for it in gt_tasks if it["id"] not in built_ids]
assert not missing_built, f"Targets failed to build for: {missing_built}"
print(f"Built {len(built_tasks)}/{len(gt_tasks)} targets cleanly", flush=True)

# Copy compact target ref renders
out_targets = os.path.join(OUT, "targets")
for it in gt_tasks:
    tid = it["id"]
    src_d = os.path.join(TARGETS_DIR, tid)
    dst_d = os.path.join(out_targets, tid)
    os.makedirs(dst_d, exist_ok=True)
    for fn in ("color_045.png", "color_135.png", "color_225.png", "color_315.png", "result.json"):
        sp = os.path.join(src_d, fn)
        if os.path.exists(sp):
            shutil.copy2(sp, os.path.join(dst_d, fn))

# 4. Run multi-turn agent eval for each requested mode (raw / auto)
def _copy_best_renders(traj_path, best_rows, out_mode_dir):
    by_id = {}
    for line in open(traj_path, encoding="utf-8"):
        if not line.strip():
            continue
        rec = json.loads(line)
        by_id.setdefault(str(rec["id"]), []).append(rec)
    renders_root = os.path.join(out_mode_dir, "best_renders")
    os.makedirs(renders_root, exist_ok=True)
    for b in best_rows:
        tid = str(b["id"])
        best_od = (b.get("score") or {}).get("out_dir")
        if not (best_od and os.path.isdir(best_od)):
            best_od = None
            best_tot = -1e9
            for rec in by_id.get(tid, []):
                t_raw = rec.get("total")
                od_raw = rec.get("out_dir")
                if isinstance(t_raw, (int, float)) and od_raw and os.path.isdir(od_raw) and t_raw > best_tot:
                    best_tot = t_raw
                    best_od = od_raw
                auto = rec.get("auto") or {}
                t_auto = auto.get("total")
                od_auto = auto.get("out_dir")
                if auto.get("accepted") and isinstance(t_auto, (int, float)) and od_auto and os.path.isdir(od_auto) and t_auto >= best_tot - 1e-6:
                    best_tot = t_auto
                    best_od = od_auto
        if not best_od:
            continue
        dst = os.path.join(renders_root, tid)
        os.makedirs(dst, exist_ok=True)
        for fn in ("color_045.png", "color_135.png", "color_225.png", "color_315.png", "overlay.png", "result.json", "program.forma"):
            sp = os.path.join(best_od, fn)
            if os.path.exists(sp):
                shutil.copy2(sp, os.path.join(dst, fn))

def _summarize_run(mode, traj_path, best_path, out_mode_dir, wall_s):
    best_rows = [json.loads(l) for l in open(best_path, encoding="utf-8") if l.strip()]
    trajs = [json.loads(l) for l in open(traj_path, encoding="utf-8") if l.strip()]
    trajs_by_id = {}
    for rec in trajs:
        trajs_by_id.setdefault(str(rec["id"]), []).append(rec)

    per_task = []
    for b in best_rows:
        tid = str(b["id"])
        tlist = trajs_by_id.get(tid, [])
        t1_recs = [r for r in tlist if r.get("turn") == 0 and r.get("stage") != "polish"]
        t1_raw = t1_recs[0].get("total") if t1_recs else None
        t1_auto = (t1_recs[0].get("auto") or {}) if t1_recs else {}
        t1_tot = t1_auto.get("total") if (t1_auto.get("accepted") and isinstance(t1_auto.get("total"), (int, float))) else t1_raw
        reward = b.get("reward")
        sc = b.get("score") or {}
        wt_val = sc.get("watertight")
        res_json_path = os.path.join(out_mode_dir, "best_renders", tid, "result.json")
        if wt_val is None and os.path.isfile(res_json_path):
            try:
                rj = json.load(open(res_json_path, encoding="utf-8"))
                wt_val = rj.get("watertight")
            except Exception:
                pass
        delta = (reward - t1_tot) if (isinstance(reward, (int, float)) and isinstance(t1_tot, (int, float)) and reward > -1 and t1_tot > -1) else None
        delta_raw = (reward - t1_raw) if (isinstance(reward, (int, float)) and isinstance(t1_raw, (int, float)) and reward > -1 and t1_raw > -1) else None
        done_turns = sum(1 for r in tlist if r.get("done"))
        err_turns = sum(1 for r in tlist if r.get("error"))
        fix_turns = sum(1 for r in tlist if any(k == "edit" for k, _ in (r.get("changes") or [])))
        add_turns = sum(1 for r in tlist if any(k == "add" for k, _ in (r.get("changes") or [])))
        del_turns = sum(1 for r in tlist if any(k == "delete" for k, _ in (r.get("changes") or [])))
        meta = meta_by_id.get(tid, {})
        per_task.append({
            "id": tid,
            "group": meta.get("group", ""),
            "category": meta.get("category", ""),
            "gt_parts": meta.get("gt_parts"),
            "pred_parts": len(b.get("parts") or []),
            "ok": bool(sc.get("ok")),
            "reward": reward,
            "turn1_reward": t1_tot,
            "turn1_raw_reward": t1_raw,
            "delta_t1_to_best": delta,
            "delta_t1_raw_to_best": delta_raw,
            "iou": sc.get("iou"),
            "f_5": sc.get("f_5"),
            "nrm": sc.get("nrm"),
            "edge": sc.get("edge"),
            "tris": sc.get("tris"),
            "watertight": wt_val,
            "floating_parts": sc.get("floating_parts"),
            "turns": b.get("turns"),
            "best_turn": (b.get("best_turn", -1) + 1) if isinstance(b.get("best_turn"), int) and b.get("best_turn") >= 0 else None,
            "used_done": done_turns > 0,
            "err_turns": err_turns,
            "add_turns": add_turns,
            "fix_turns": fix_turns,
            "del_turns": del_turns,
        })

    def _agg(subset):
        n = len(subset)
        if n == 0:
            return {}
        def _mean(vals):
            v = [float(x) for x in vals if isinstance(x, (int, float)) and x > -1]
            return round(sum(v) / len(v), 4) if v else None
        wt = [bool(x["watertight"]) for x in subset if x["ok"] and x["watertight"] is not None]
        deltas = [float(x["delta_t1_to_best"]) for x in subset if x["delta_t1_to_best"] is not None]
        return {
            "n": n,
            "n_ok": sum(1 for x in subset if x["ok"]),
            "mean_reward": _mean([x["reward"] for x in subset]),
            "mean_turn1_reward": _mean([x["turn1_reward"] for x in subset]),
            "mean_delta_t1_to_best": round(sum(deltas) / len(deltas), 4) if deltas else None,
            "mean_iou": _mean([x["iou"] for x in subset if x["ok"]]),
            "mean_f_5": _mean([x["f_5"] for x in subset if x["ok"]]),
            "mean_nrm": _mean([x["nrm"] for x in subset if x["ok"]]),
            "watertight_rate": round(sum(wt) / len(wt), 4) if wt else None,
            "mean_floating_parts": _mean([x["floating_parts"] for x in subset if x["ok"]]),
            "mean_turns": round(sum(x["turns"] or 0 for x in subset) / n, 2),
            "mean_best_turn": _mean([x["best_turn"] for x in subset]),
            "done_rate": round(sum(1 for x in subset if x["used_done"]) / n, 4),
            "total_err_turns": sum(x["err_turns"] for x in subset),
            "total_add_turns": sum(x["add_turns"] for x in subset),
            "total_fix_turns": sum(x["fix_turns"] for x in subset),
            "total_del_turns": sum(x["del_turns"] for x in subset),
        }

    return {
        "mode": mode,
        "wall_s": round(wall_s, 1),
        "overall": _agg(per_task),
        "in_dist": _agg([x for x in per_task if x["group"] == "in_dist"]),
        "ood_hard": _agg([x for x in per_task if x["group"] == "ood_hard"]),
        "tasks": per_task,
    }

run_summaries = {}
for mode in RUNS:
    tmp_out = f"/tmp/agent_out/{mode}"
    if os.path.exists(tmp_out):
        shutil.rmtree(tmp_out)
    os.makedirs(tmp_out, exist_ok=True)
    cmd = [
        sys.executable, "agent/run.py",
        "--tasks", tasks_jsonl,
        "--out", tmp_out,
        "--policy", "hf",
        "--model", "allenai/Molmo3-4B",
        "--adapter", ADAPTER_DIR,
        "--pipe-2gpu",
        "--dtype", "float16",
        "--batch-gen", "1",
        "--mode", "one_part",
        "--system-prompt", SYS_PATH,
        "--ref-bg", "white",
        "--turns", str(TURNS),
        "--stages", f"shape:{TURNS}",
        "--plateau", "3",
        "--temperature", "0.0",
        "--max-tokens", str(MAX_TOKENS),
        "--no-sem",
        "--workers", "4",
        "--res", "256",
    ]
    if mode == "raw":
        cmd.append("--no-auto")
    elif mode == "auto":
        cmd.extend([
            "--fit-evals", str(FIT_EVALS),
            "--fit-parts", "2",
            "--fit-res", "128",
            "--polish-evals", str(POLISH_EVALS),
        ])
    else:
        raise ValueError(f"Unsupported run mode: {mode}")

    print(f"\n=== RUNNING AGENT MODE={mode} ===", flush=True)
    print("$", " ".join(cmd), flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, cwd=P)
    wall_s = time.time() - t0
    if r.returncode != 0:
        raise RuntimeError(f"agent/run.py failed for mode={mode} rc={r.returncode}")

    out_mode = os.path.join(OUT, mode)
    os.makedirs(out_mode, exist_ok=True)
    shutil.copy2(os.path.join(tmp_out, "best.jsonl"), os.path.join(out_mode, "best.jsonl"))
    shutil.copy2(os.path.join(tmp_out, "trajectories.jsonl"), os.path.join(out_mode, "trajectories.jsonl"))
    if os.path.isdir(os.path.join(tmp_out, "sheets")):
        shutil.copytree(os.path.join(tmp_out, "sheets"), os.path.join(out_mode, "sheets"), dirs_exist_ok=True)

    best_rows = [json.loads(l) for l in open(os.path.join(tmp_out, "best.jsonl"), encoding="utf-8") if l.strip()]
    _copy_best_renders(os.path.join(tmp_out, "trajectories.jsonl"), best_rows, out_mode)
    run_summaries[mode] = _summarize_run(
        mode,
        os.path.join(tmp_out, "trajectories.jsonl"),
        os.path.join(tmp_out, "best.jsonl"),
        out_mode,
        wall_s,
    )
    print(f"=== FINISHED MODE={mode} in {wall_s:.1f}s ===", flush=True)
    print(json.dumps(run_summaries[mode]["overall"], indent=2), flush=True)

summary_payload = {
    "adapter_dir": ADAPTER_DIR,
    "prefer_ckpt": PREFER_CKPT,
    "runs": RUNS,
    "turns": TURNS,
    "max_tokens": MAX_TOKENS,
    "fit_evals": FIT_EVALS,
    "polish_evals": POLISH_EVALS,
    "summaries": run_summaries,
}
with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary_payload, f, indent=2, ensure_ascii=False)

print("\n=== PER-TASK SUMMARY ===", flush=True)
for it in gt_tasks:
    tid = it["id"]
    row_str = f"{tid:40s} [{it['group']:8s}]"
    for mode in RUNS:
        t = next((x for x in run_summaries[mode]["tasks"] if x["id"] == tid), None)
        if t:
            rw = f"{t['reward']:.3f}" if isinstance(t["reward"], (int, float)) else "None"
            t1 = f"{t['turn1_reward']:.3f}" if isinstance(t["turn1_reward"], (int, float)) else "None"
            iou = f"{t['iou']:.3f}" if isinstance(t["iou"], (int, float)) else "None"
            row_str += f" | {mode}: {t1}->{rw} (IoU={iou}, p={t['pred_parts']}/{it['gt_parts']}, bt={t['best_turn']}/{t['turns']})"
    print(row_str, flush=True)

print("AGENT_EVAL_DONE", os.path.join(OUT, "summary.json"), flush=True)
'''


def _status(kid: str) -> tuple[str, str]:
    r = _run(["kaggle", "kernels", "status", kid])
    s = r.stdout.strip()
    m = re.search(r'status\s*"?([A-Za-z_.]+)', s)
    st = (m.group(1) if m else s.split()[-1] if s else "").lower().replace("kernelworkerstatus.", "")
    return st, s


def do_push(a) -> int:
    if a.slug.startswith("t2a-sft-forma-molmo3-t4x2"):
        raise SystemExit(f"REFUSED: --slug '{a.slug}' would overwrite a protected SFT checkpoint kernel!")
    runs = [x.strip() for x in a.runs.split(",") if x.strip()]
    for x in runs:
        if x not in ("raw", "auto"):
            raise SystemExit(f"Unsupported run mode {x!r}; expected raw and/or auto")

    user = kaggle_user()
    kid = f"{user}/{a.slug}"
    train_kernel = a.train_kernel.strip()
    if "/" not in train_kernel:
        train_kernel = f"{user}/{train_kernel}"

    kdir = KBASE / a.slug
    kdir.mkdir(parents=True, exist_ok=True)
    payload_b64 = _build_code_payload()
    head = (
        f"PAYLOAD = {payload_b64!r}\n"
        f"PREFER_CKPT = {str(a.prefer_ckpt)!r}\n"
        f"RUNS = {runs!r}\n"
        f"TURNS = {int(a.turns)!r}\n"
        f"MAX_TOKENS = {int(a.max_tokens)!r}\n"
        f"FIT_EVALS = {int(a.fit_evals)!r}\n"
        f"POLISH_EVALS = {int(a.polish_evals)!r}\n"
    )
    (kdir / "script.py").write_text(head + REMOTE_SCRIPT, encoding="utf-8")
    (kdir / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": kid,
                "title": a.slug,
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
    return 0


def do_fetch(a) -> int:
    user = kaggle_user()
    kid = f"{user}/{a.slug}"
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    r = _run(["kaggle", "kernels", "output", kid, "-p", str(out), "-o", "--page-size", "200"])
    print(r.stdout.strip()[-1500:], flush=True)
    logs = _run(["kaggle", "kernels", "logs", kid])
    (out / "kernel_log.txt").write_text(logs.stdout, encoding="utf-8")
    print(f"Saved logs + outputs -> {out}", flush=True)
    return r.returncode


def do_wait(a) -> int:
    user = kaggle_user()
    kid = f"{user}/{a.slug}"
    t0 = time.time()
    st = ""
    while time.time() - t0 < a.timeout_min * 60:
        time.sleep(20)
        st, raw = _status(kid)
        print(f"[{time.time() - t0:5.0f}s] {raw[-120:]}", flush=True)
        if any(k in st for k in ("complete", "error", "cancel")):
            break
    rc = do_fetch(a)
    print(f"KAGGLE_AGENT_STATUS {st}", flush=True)
    if "complete" not in st:
        return 1
    return rc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--slug", default=KERNEL_SLUG)
    ap.add_argument("--train-kernel", default=TRAIN_KERNEL_SLUG)
    ap.add_argument("--prefer-ckpt", default="checkpoint-556")
    ap.add_argument("--out-dir", default=str(OUT_LOCAL))
    ap.add_argument("--runs", default="raw,auto")
    ap.add_argument("--turns", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--fit-evals", type=int, default=16)
    ap.add_argument("--polish-evals", type=int, default=16)
    ap.add_argument("--timeout-min", type=float, default=90.0)
    ap.add_argument("--push-only", action="store_true")
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--fetch", action="store_true")
    a = ap.parse_args()

    if a.fetch:
        return do_fetch(a)
    rc = do_push(a)
    if rc != 0:
        return rc
    if a.push_only:
        return 0
    if a.wait:
        return do_wait(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
