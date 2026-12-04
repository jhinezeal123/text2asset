"""Chuyển các bộ SFT đã xử lý (data/datasets/bpy_v2, mã bpy / t2a_lib / creature_lib) sang Forma, cùng định dạng parquet.

  python data/export_forma.py corpus --src data/datasets/bpy_v2 --out data/datasets/forma [--min-iou 0.85] [--workers 8]
  python data/export_forma.py pilot  --src data/datasets/bpy_v2 --out data/datasets/forma [--workers 8]
  python data/export_forma.py all    --src data/datasets/bpy_v2 --out data/datasets/forma
  python data/export_forma.py retext --out data/datasets/forma      # chỉ sửa lại đề bài dạng chữ (Blender → Forma)

corpus (bpy_corpus_v2_part_*.parquet → corpus_forma_part_*.parquet), mỗi dòng:
  - dịch mã đáp án sang Forma (compile/driver.compile_program: bpy → bpy_forma, creature_lib, t2a_lib);
  - chạy lại strict (kín nước, không lỗi), bỏ mẫu quá --max-tris tam giác;
  - dòng có ảnh: render mã Forma từ đúng 4 camera rồi so bóng với ảnh tham chiếu (IoU sau khi cắt theo bbox, trung
    bình 4 góc); bỏ mẫu < --min-iou. Ảnh tham chiếu (render Blender, RGBA) giữ nguyên;
  - system = sft/prompts/image_to_forma_system_prompt.txt; obs_text viết lại cho Forma; target = mã Forma.
  Dòng hỏng ghi vào corpus_forma_rejected.csv (id, nguồn, lý do); thống kê ở corpus_forma_report.json.

pilot (pilot_v2_part_*.parquet → pilot_forma_part_*.parquet): quan sát của các lượt sau (render của chương trình hiện
  tại + overlay) phụ thuộc mã đã gửi vào harness, nên không dịch từng dòng được → phát lại đúng các task đó bằng
  data/replay.py --from-parquet (đáp án Forma, harness Forma), rồi đóng gói bằng data/pack_parquet.py.

Dataset thành phẩm nằm ở data/datasets/ (gitignore, không commit); thư mục làm việc tạm của pilot ở out/_work/.
"""
from __future__ import annotations

import argparse
import collections
import glob
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
PT = os.path.join(HERE, "..")
sys.path.insert(0, PT)
sys.path.insert(0, HERE)

SYS_PROMPT = os.path.join(PT, "sft", "prompts", "image_to_forma_system_prompt.txt")
QA_HEAD = re.compile(r"^Write a clean Blender 5\.0 Python script to solve the following task:", re.M)
QA_FORMA = "Write a Forma-Pipe program that builds the object described in the following task:"
# câu hỏi dạng chữ (regezen, blendnet...) hay tự nhắc "Blender Python" trong đề → đổi sang Forma cho khớp đáp án
TASK_SUBS = [
    (r"\b[Uu]sing Python Blender code\b", lambda m: ("Using" if m.group(0)[0] == "U" else "using") + " a Forma-Pipe program"),
    (r"\bPython Blender code\b", "a Forma-Pipe program"),
    (r"\b(?:a |an )?Blender Python \(bpy\) script\b", "a Forma-Pipe program"),
    (r"\b(?:a |an )?(?:Blender Python|Python Blender|Blender|bpy) (?:script|code)\b", "a Forma-Pipe program"),
    (r"\b(?:in Blender using Python|using Blender Python|with Blender Python|in Blender with Python|"
     r"using Blender's Python API|in Blender)\b", "with Forma-Pipe"),
    (r"\bBlender Python\b", "Forma-Pipe"),
    (r"\bForma-Pipe (?:\(bpy\)|Python)", "Forma-Pipe"),
    (r"\ba a Forma", "a Forma"),
]


def forma_task_text(s: str) -> str:
    """Đề bài bpy → đề bài Forma: câu mở đầu QA_HEAD và các cụm "Blender Python/bpy script" trong nội dung đề."""
    s = QA_HEAD.sub(QA_FORMA, s, count=1)
    for p, r in TASK_SUBS:
        s = re.sub(p, r, s)
    return s


# ---------------------------------------------------------------------------------------------- so bóng
def _mask(rgba) -> "np.ndarray":
    import numpy as np
    return np.asarray(rgba.convert("RGBA"))[..., 3] > 127


def _norm(m, s: int = 128):
    """Cắt theo bbox, đặt giữa khung vuông, thu về s×s (bỏ khác biệt khung hình/lề)."""
    import numpy as np
    from PIL import Image
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return np.zeros((s, s), bool)
    m = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = m.shape
    L = max(h, w)
    c = np.zeros((L, L), bool)
    c[(L - h) // 2:(L - h) // 2 + h, (L - w) // 2:(L - w) // 2 + w] = m
    return np.asarray(Image.fromarray(c.astype(np.uint8) * 255).resize((s, s), Image.BILINEAR)) > 127


def sil_iou(render_paths: list, ref_bytes: list) -> float:
    """IoU bóng trung bình (đã chuẩn hoá bbox) giữa ảnh render và ảnh tham chiếu cùng thứ tự góc."""
    from PIL import Image
    vals = []
    for p, b in zip(render_paths, ref_bytes):
        a, r = _norm(_mask(Image.open(p))), _norm(_mask(Image.open(io.BytesIO(b))))
        vals.append((a & r).sum() / max(1, (a | r).sum()))
    return float(sum(vals) / max(1, len(vals)))


# ---------------------------------------------------------------------------------------------- một dòng corpus
def convert_row(row: dict, sys_text: str, min_iou: float, max_tris: int, res: int = 256) -> dict:
    """→ {"id", "ok", "reason", "row" (dòng Forma nếu ok), "iou", "tris"}."""
    from compile.driver import check, compile_program
    out = {"id": row["id"], "source": row["source"], "kind": row["kind"], "ok": False, "reason": None,
           "iou": None, "tris": None}
    try:
        c = compile_program(row["target"])
    except Exception as e:  # noqa: BLE001 — mã nguồn tuỳ ý, không để một dòng làm hỏng cả lượt
        c = {"ok": False, "error": f"crash {type(e).__name__}: {e}"}
    if not c["ok"]:
        out["reason"] = "compile: " + (c.get("error") or "")[:160]
        return out
    code = c["code"]
    ch = check(code)
    out["tris"] = ch.get("tris")
    if not ch["ok"]:
        out["reason"] = "check: " + (ch.get("error") or "rỗng / không hợp lệ")[:160]
        return out
    if max_tris and (ch.get("tris") or 0) > max_tris:
        out["reason"] = f"tris: {ch.get('tris')} > {max_tris}"
        return out
    refs = list(row.get("img_bytes") or [])
    if refs:
        from env.harness import run_job
        with tempfile.TemporaryDirectory() as td:
            r = run_job({"code": code, "out_dir": td, "render": True, "shading": "color", "res": res, "timeout": 60})
            if not r.get("ok"):
                out["reason"] = "render: " + str(r.get("error"))[:160]
                return out
            out["iou"] = round(sil_iou([os.path.join(td, f) for f in r["views"]], refs), 4)
        if out["iou"] < min_iou:
            out["reason"] = f"iou: {out['iou']} < {min_iou}"
            return out
    if refs:
        from algo.prompting import build_user_prompt
        obs = build_user_prompt(list(row["img_names"]), "forma")
    else:
        if not QA_HEAD.search(row["obs_text"]):
            out["reason"] = "obs_text: không nhận ra mẫu câu hỏi bpy"
            return out
        obs = forma_task_text(row["obs_text"])
    out["row"] = dict(row, system=sys_text, obs_text=obs, target=code, tris=int(ch.get("tris") or 0))
    out["ok"] = True
    return out


def _work(args):
    return convert_row(*args)


def run_corpus(a) -> dict:
    import pyarrow.parquet as pq

    from pack_parquet import write_parquet_shards
    files = sorted(glob.glob(os.path.join(a.src, "bpy_corpus_v2_part_*.parquet")))
    if not files:
        raise SystemExit(f"không thấy bpy_corpus_v2_part_*.parquet trong {a.src}")
    rows = [r for f in files for r in pq.read_table(f).to_pylist()]
    if a.limit:
        rows = rows[:: max(1, len(rows) // a.limit)][: a.limit]
    sys_text = open(SYS_PROMPT, encoding="utf-8").read().strip()
    print(f"corpus: {len(rows)} dòng từ {len(files)} file, {a.workers} tiến trình", flush=True)
    t0, done, results = time.time(), 0, []
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(_work, (r, sys_text, a.min_iou, a.max_tris)): r for r in rows}
        for f in as_completed(futs):
            r = futs[f]
            try:
                results.append(f.result())
            except Exception as e:  # noqa: BLE001 — tiến trình con chết (wasm trap, hết bộ nhớ...)
                results.append({"id": r["id"], "source": r["source"], "kind": r["kind"], "ok": False,
                                "reason": f"worker: {type(e).__name__}: {e}"[:160], "iou": None, "tris": None})
            done += 1
            if done % 500 == 0:
                print(f"  {done}/{len(rows)} ({time.time() - t0:.0f}s), ok {sum(x['ok'] for x in results)}", flush=True)
    order = {r["id"]: i for i, r in enumerate(rows)}
    results.sort(key=lambda x: order[x["id"]])
    good = [x["row"] for x in results if x["ok"]]
    os.makedirs(a.out, exist_ok=True)
    for old in glob.glob(os.path.join(a.out, "corpus_forma_part_*.parquet")):
        os.remove(old)
    shards = write_parquet_shards(good, a.out, "corpus_forma", shard_rows=a.shard_rows)
    with open(os.path.join(a.out, "corpus_forma_rejected.csv"), "w", encoding="utf-8", newline="") as f:
        import csv
        w = csv.writer(f)
        w.writerow(["id", "source", "kind", "reason", "iou", "tris"])
        for x in results:
            if not x["ok"]:
                w.writerow([x["id"], x["source"], x["kind"], x["reason"], x["iou"], x["tris"]])
    by = collections.defaultdict(lambda: {"in": 0, "ok": 0})
    reasons = collections.Counter()
    for x in results:
        k = f"{x['source']}/{x['kind']}"
        by[k]["in"] += 1
        by[k]["ok"] += x["ok"]
        if not x["ok"]:
            reasons[x["reason"].split(":")[0]] += 1
    ious = sorted(x["iou"] for x in results if x["iou"] is not None)
    rep = {"rows_in": len(rows), "rows_out": len(good), "with_images": sum(bool(r["img_bytes"]) for r in good),
           "text_only": sum(not r["img_bytes"] for r in good), "min_iou": a.min_iou, "max_tris": a.max_tris,
           "by_source_kind": dict(sorted(by.items())), "reject_reasons": dict(reasons.most_common()),
           "iou_measured": len(ious), "iou_median": ious[len(ious) // 2] if ious else None,
           "seconds": round(time.time() - t0), "shards": [os.path.basename(s) for s in shards]}
    with open(os.path.join(a.out, "corpus_forma_report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    with open(os.path.join(a.out, "system_corpus.txt"), "w", encoding="utf-8") as f:
        f.write(sys_text + "\n")
    print(json.dumps(rep, ensure_ascii=False, indent=1), flush=True)
    return rep


# ---------------------------------------------------------------------------------------------- pilot
def run_pilot(a) -> dict:
    from pack_parquet import convert_tar_or_dir
    files = sorted(glob.glob(os.path.join(a.src, "pilot_v2_part_*.parquet")))
    if not files:
        raise SystemExit(f"không thấy pilot_v2_part_*.parquet trong {a.src}")
    work = a.work or os.path.join(PT, "out", "_work", "pilot_replay")
    cmd = [sys.executable, "-X", "utf8", os.path.join(HERE, "replay.py"), "--out", work, "--from-parquet",
           ",".join(files), "--workers", str(a.workers), "--no-sem", "--sheets", "1"]
    if a.limit:
        print("WARN --limit không áp dụng cho pilot (phát lại cả các task trong parquet)", flush=True)
    print("pilot:", " ".join(cmd), flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True)
    for old in glob.glob(os.path.join(a.out, "pilot_forma_part_*.parquet")):
        os.remove(old)
    rep = convert_tar_or_dir(work, a.out, prefix="pilot_forma", shard_rows=a.shard_rows)
    rep["seconds"] = round(time.time() - t0)
    rep["replay_dir"] = work
    with open(os.path.join(a.out, "pilot_forma_report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False), flush=True)
    return rep


def run_retext(a) -> dict:
    """Sửa đề bài của corpus_forma đã xuất (chỉ cột obs_text của dòng chỉ có chữ), ghi đè tại chỗ — không cần dịch lại."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    changed = 0
    for path in sorted(glob.glob(os.path.join(a.out, "corpus_forma_part_*.parquet"))):
        t = pq.read_table(path)
        obs = t.column("obs_text").to_pylist()
        noimg = [len(x) == 0 for x in t.column("img_bytes").to_pylist()]
        new = [forma_task_text(o) if q else o for o, q in zip(obs, noimg)]
        n = sum(x != y for x, y in zip(obs, new))
        if n:
            t = t.set_column(t.schema.get_field_index("obs_text"), "obs_text", pa.array(new, pa.string()))
            tmp = path + ".tmp"
            pq.write_table(t, tmp, compression="zstd")
            os.replace(tmp, path)
        changed += n
        print(f"{os.path.basename(path)}: sửa {n}/{len(obs)} đề bài", flush=True)
    return {"changed": changed}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=["corpus", "pilot", "all", "retext"])
    ap.add_argument("--src", default=os.path.join(PT, "data", "datasets", "bpy_v2"))
    ap.add_argument("--out", default=os.path.join(PT, "data", "datasets", "forma"))
    ap.add_argument("--work", default="", help="thư mục phát lại pilot (mặc định out/_work/pilot_replay)")
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--min-iou", type=float, default=0.85, help="ngưỡng IoU bóng với ảnh tham chiếu (dòng có ảnh)")
    ap.add_argument("--max-tris", type=int, default=20000, help="0 = không giới hạn")
    ap.add_argument("--shard-rows", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=0, help="chỉ lấy N dòng corpus rải đều (chạy thử)")
    a = ap.parse_args()
    if a.what == "retext":
        run_retext(a)
        return
    if a.what in ("corpus", "all"):
        run_corpus(a)
    if a.what in ("pilot", "all"):
        run_pilot(a)


if __name__ == "__main__":
    main()
