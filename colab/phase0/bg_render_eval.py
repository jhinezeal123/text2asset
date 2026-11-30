"""Render + chấm điểm + ghép ảnh so sánh chạy nền trên CPU của runtime GPU song song với eval_adapter.py."""

import argparse
import collections
import glob
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import traceback

CODE_DIR = "/content/t2a/code/phase0"


def log(msg: str) -> None:
    print(f"[bg {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_cmd(cmd: list[str] | str, shell: bool = False, check: bool = True) -> int:
    r = subprocess.run(cmd, shell=shell, executable="/bin/bash" if shell else None)
    if check and r.returncode != 0:
        raise RuntimeError(f"cmd failed rc={r.returncode}: {cmd}")
    return r.returncode


def install_blender(bl_path: str) -> None:
    if os.path.exists(bl_path) and os.access(bl_path, os.X_OK):
        log(f"Blender đã có sẵn: {bl_path}")
        return
    bl_dir = os.path.dirname(bl_path)
    log("bắt đầu cài Blender 5.0 trên CPU...")
    run_cmd(
        "DEBIAN_FRONTEND=noninteractive apt-get -qq update >/dev/null 2>&1 || true; "
        "DEBIAN_FRONTEND=noninteractive apt-get -qq install -y libxi6 libxkbcommon0 libsm6 libxrender1 "
        "libxxf86vm1 libxfixes3 libgl1 libegl1 >/dev/null 2>&1 || true",
        shell=True,
        check=False,
    )
    run_cmd(
        f"set -e; V=$(curl -s https://download.blender.org/release/Blender5.0/ | "
        f"grep -oE 'blender-5\\.0\\.[0-9]+-linux-x64\\.tar\\.xz' | sort -uV | tail -1); "
        f"[ -n \"$V\" ]; curl -sL \"https://download.blender.org/release/Blender5.0/$V\" -o /tmp/blender_bg.tar.xz; "
        f"mkdir -p '{bl_dir}' && tar -xf /tmp/blender_bg.tar.xz -C '{bl_dir}' --strip-components=1 && rm -f /tmp/blender_bg.tar.xz",
        shell=True,
        check=True,
    )
    run_cmd(
        f"BPY=$(ls '{bl_dir}'/*/python/bin/python3.* 2>/dev/null | grep -v config | head -1); "
        f"if [ -n \"$BPY\" ] && ! \"$BPY\" -c 'import scipy' 2>/dev/null; then "
        f"SP=$(\"$BPY\" -c 'import site; print(site.getsitepackages()[0])'); "
        f"PV=$(\"$BPY\" -c 'import sys; print(f\"{{sys.version_info[0]}}.{{sys.version_info[1]}}\")'); "
        f"pip install -q --no-deps --only-binary=:all: --python-version $PV --target $SP 'scipy<1.16' 2>&1 | tail -2 || "
        f"{{ \"$BPY\" -m ensurepip -q && \"$BPY\" -m pip install -q scipy; }} >/dev/null 2>&1 || true; fi",
        shell=True,
        check=False,
    )
    ver = subprocess.check_output([bl_path, "-b", "--factory-startup", "--version"], text=True, errors="replace")
    log(f"cài Blender xong: {ver.splitlines()[0]}")


def _cat(tid: str) -> str:
    return re.sub(r"Factory$", "", tid.rsplit("_seed", 1)[0])


def render_missing_from_jsonl(jsonl_paths: list[str], work: str, manifest_path: str, blender: str, workers: int, threads: int, timeout: int, label: str) -> int:
    jobs = []
    for jp in jsonl_paths:
        if not os.path.exists(jp):
            continue
        with open(jp, encoding="utf-8", errors="replace") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    r = json.loads(s)
                except ValueError:
                    continue
                grp = f"{r['setting']}_{r['thinking']}"
                out_dir = os.path.join(work, "render", r["tag"], grp, r["task"])
                if os.path.exists(os.path.join(out_dir, "result.json")):
                    continue
                cp = os.path.join(work, "gencode", r["tag"], grp, f"{r['task']}.py")
                os.makedirs(os.path.dirname(cp), exist_ok=True)
                with open(cp, "w", encoding="utf-8") as gf:
                    gf.write(r["code"])
                jobs.append({"code_path": cp, "out_dir": out_dir})
    if not jobs:
        return 0
    with open(manifest_path, "w", encoding="utf-8") as mf:
        for j in jobs:
            mf.write(json.dumps(j) + "\n")
    run_cmd(
        [
            sys.executable,
            os.path.join(CODE_DIR, "exec_runner.py"),
            "--blender",
            blender,
            "--manifest",
            manifest_path,
            "--render",
            "--timeout",
            str(timeout),
            "--threads",
            str(threads),
            "--workers",
            str(workers),
            "--label",
            label,
        ],
        check=False,
    )
    return len(jobs)


def write_sheets_and_breakdown(work: str, baselines_dir: str) -> None:
    from PIL import Image, ImageDraw, ImageFont

    split_p = os.path.join(baselines_dir, "split.json")
    held_set = set(json.load(open(split_p, encoding="utf-8")).get("heldout_categories", [])) if os.path.exists(split_p) else set()
    tasks = sorted(
        (json.loads(l)["id"] for l in open(os.path.join(work, "tasks.jsonl"), encoding="utf-8") if l.strip()),
        key=lambda t: (_cat(t) not in held_set, t),
    )
    rows = {}
    pj = os.path.join(work, "results", "per_sample.jsonl")
    for l in open(pj, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            rows[(r["tag"], r["group"], r["task"])] = r

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
    except Exception:
        font = ImageFont.load_default()

    def draw_sheet(cols_cfg: list[tuple[str, str, str]], out_png: str) -> None:
        cell, lab, head = 150, 210, 44
        views = ["view_045.png", "view_225.png"]
        cols = [("GT", os.path.join(work, "render", "gt"), None)] + [
            (lbl, os.path.join(work, "render", tag, grp), (tag, grp)) for lbl, tag, grp in cols_cfg
        ]
        sheet = Image.new("RGB", (lab + cell * 2 * len(cols), head + cell * len(tasks)), "white")
        d = ImageDraw.Draw(sheet)
        for ci, (name, _, key) in enumerate(cols):
            x = lab + ci * 2 * cell
            d.text((x + 6, 6), name[:34], fill="black", font=font)
            if key:
                sel = [r for (t, g, _), r in rows.items() if (t, g) == key]
                if sel:
                    ok = sum(r["ok"] for r in sel)
                    iou = sum((r.get("iou") or 0.0) for r in sel) / len(sel)
                    d.text((x + 6, 24), f"ok {ok}/{len(sel)}  IoU {iou:.2f}", fill="black", font=font)
            d.line((x, 0, x, sheet.height), fill=(200, 200, 200))
        for ri, t in enumerate(tasks):
            y = head + ri * cell
            d.line((0, y, sheet.width, y), fill=(220, 220, 220))
            is_h = _cat(t) in held_set
            d.text((6, y + cell // 2 - 8), (("[H] " if is_h else "") + t.replace("_seed0", ""))[:26], fill="blue" if is_h else "black", font=font)
            for ci, (_, base, key) in enumerate(cols):
                x = lab + ci * 2 * cell
                r = rows.get((*key, t)) if key else None
                for vi, v in enumerate(views):
                    p = os.path.join(base, t, v)
                    if os.path.exists(p):
                        im = Image.open(p).convert("RGBA")
                        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
                        sheet.paste(Image.alpha_composite(bg, im).convert("RGB").resize((cell, cell)), (x + vi * cell, y))
                    elif vi == 0:
                        d.text((x + 10, y + cell // 2 - 8), "FAIL" if key else "GT FAIL", fill="red", font=font)
                if r is not None:
                    txt = f"IoU {r['iou']:.2f}" if r.get("iou") is not None else ("OK" if r["ok"] else (r.get("error") or "")[:34])
                    d.text((x + 4, y + cell - 18), txt, fill="black" if r["ok"] else "red", font=font)
        sheet.save(out_png)

    col_groups = [
        ("image", [
            ("Qwen3.5-9B Base (img)", "qwen35_9b", "image_off"),
            ("Qwen3.5-9B SFT (img)", "qwen35_9b_sft", "image_off"),
            ("Gemma4-26B Base (img)", "gemma4_26b", "image_off"),
        ]),
        ("text", [
            ("Qwen3.5-9B Base (txt)", "qwen35_9b", "text_off"),
            ("Qwen3.5-9B SFT (txt)", "qwen35_9b_sft", "text_off"),
            ("Gemma4-26B Base (txt)", "gemma4_26b", "text_off"),
        ]),
    ]
    res_dir = os.path.join(work, "results")
    for st, cols_cfg in col_groups:
        draw_sheet(cols_cfg, os.path.join(res_dir, f"compare_sheet_{st}.png"))

    def _agg(lst):
        if not lst:
            return None
        def _mean(k, fail_zero):
            vs = [(x.get(k) if x.get(k) is not None else (0.0 if fail_zero else None)) for x in lst]
            vs = [v for v in vs if v is not None]
            return round(float(sum(vs) / len(vs)), 3) if vs else None
        ch = [x["chamfer"] for x in lst if x.get("chamfer") is not None]
        return {
            "n": len(lst),
            "exec_rate": round(float(sum(x["ok"] for x in lst) / len(lst)), 3),
            "iou_all": _mean("iou", True),
            "dino_all": _mean("dino", True),
            "iou_ok": _mean("iou", False),
            "dino_ok": _mean("dino", False),
            "chamfer_ok_median": round(float(statistics.median(ch)), 4) if ch else None,
            "mean_out_tokens": int(sum(x["out_tokens"] for x in lst) / len(lst)),
            "truncated_rate": round(float(sum(x["truncated"] for x in lst) / len(lst)), 3),
        }

    bk = []
    for _, cols_cfg in col_groups:
        for lbl, tag, grp in cols_cfg:
            sel = [rows[(tag, grp, t)] for t in tasks if (tag, grp, t) in rows]
            h_sel = [r for r in sel if _cat(r["task"]) in held_set]
            s_sel = [r for r in sel if _cat(r["task"]) not in held_set]
            bk.append({"label": lbl, "tag": tag, "group": grp, "all": _agg(sel), "heldout": _agg(h_sel), "seen_cat": _agg(s_sel)})

    json.dump(bk, open(os.path.join(res_dir, "breakdown.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    lines = [
        "# Breakdown All / Held-out / Seen Category",
        "",
        "| Model | Split | n | exec | IoU(all) | DINO(all) | IoU(ok) | DINO(ok) | Chamfer(ok) | out_tok | trunc |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in bk:
        for sp_k, sp_name in (("all", "All"), ("heldout", "Held-out"), ("seen_cat", "Seen-cat")):
            v = item.get(sp_k)
            if v:
                lines.append(
                    f"| {item['label']} | {sp_name} | {v['n']} | {v['exec_rate']} | {v['iou_all']} | {v['dino_all']} | "
                    f"{v['iou_ok']} | {v['dino_ok']} | {v['chamfer_ok_median']} | {v['mean_out_tokens']} | {v['truncated_rate']} |"
                )
    md = "\n".join(lines) + "\n"
    open(os.path.join(res_dir, "breakdown.md"), "w", encoding="utf-8").write(md)
    print(md, flush=True)


def wait_eval_exit(timeout_s: int = 45) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        alive = False
        for pid in os.listdir("/proc"):
            if not pid.isdigit():
                continue
            try:
                cmd = open(f"/proc/{pid}/cmdline", "rb").read().decode("utf-8", errors="ignore")
                if "eval_adapter.py" in cmd:
                    alive = True
                    break
            except Exception:
                pass
        if not alive:
            return
        time.sleep(2)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--work", default="/content/t2a/eval")
    p.add_argument("--baselines", default="/content/t2a/eval/baselines")
    p.add_argument("--run-log", default="/content/t2a/run.log")
    p.add_argument("--blender", default="/content/blender/blender")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()

    os.makedirs(os.path.join(a.work, "gen"), exist_ok=True)
    os.makedirs(os.path.join(a.work, "results"), exist_ok=True)

    install_blender(a.blender)

    for fn in ("qwen35_9b.jsonl", "gemma4_26b.jsonl"):
        src = os.path.join(a.baselines, fn)
        dst = os.path.join(a.work, "gen", fn)
        if os.path.exists(src):
            shutil.copy(src, dst)
    log("chờ tasks.jsonl...")
    while not os.path.exists(os.path.join(a.work, "tasks.jsonl")):
        time.sleep(2)

    run_cmd([sys.executable, os.path.join(CODE_DIR, "score.py"), "--work", a.work, "--gt-manifest"], check=True)
    run_cmd(
        [
            sys.executable,
            os.path.join(CODE_DIR, "exec_runner.py"),
            "--blender",
            a.blender,
            "--manifest",
            os.path.join(a.work, "manifest_gt.jsonl"),
            "--render",
            "--timeout",
            "300",
            "--threads",
            str(a.threads),
            "--workers",
            str(a.workers),
            "--label",
            "gt",
        ],
        check=False,
    )

    base_files = [os.path.join(a.work, "gen", fn) for fn in ("qwen35_9b.jsonl", "gemma4_26b.jsonl")]
    n_base = render_missing_from_jsonl(
        base_files, a.work, os.path.join(a.work, "manifest_base.jsonl"), a.blender, a.workers, a.threads, 180, "base"
    )
    log(f"render xong GT + {n_base} baseline scripts")

    sft_jsonl = os.path.join(a.work, "gen", "qwen35_9b_sft.jsonl")
    while True:
        txt = open(a.run_log, encoding="utf-8", errors="replace").read() if os.path.exists(a.run_log) else ""
        done = ("PHASE0_DONE" in txt) or ("PHASE0_FAILED" in txt)
        n_new = render_missing_from_jsonl(
            [sft_jsonl], a.work, os.path.join(a.work, "manifest_live.jsonl"), a.blender, a.workers, a.threads, 240, "sft_live"
        )
        if done:
            time.sleep(5)
            render_missing_from_jsonl(
                [sft_jsonl], a.work, os.path.join(a.work, "manifest_live.jsonl"), a.blender, a.workers, a.threads, 240, "sft_live"
            )
            break
        if n_new == 0:
            time.sleep(20)

    log("GPU eval xong -> chờ eval_adapter thoát để chạy score.py (DINOv2)")
    wait_eval_exit(45)
    run_cmd([sys.executable, os.path.join(CODE_DIR, "score.py"), "--work", a.work, "--score"], check=True)
    write_sheets_and_breakdown(a.work, a.baselines)
    print("BG_RENDER_DONE", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        print("BG_RENDER_FAILED", flush=True)
        sys.exit(1)
