"""Dựng bộ eval cho SFT v3 — giai đoạn CPU (chạy trên Kaggle CPU kernel, xem sft/kaggle_job.py).

Lệnh con hiện có:
  bgrobust   Bài kiểm tra độ bền theo nền: N object từ category 3DCodeBench GIỮ LẠI (chưa từng train ở v2),
             render target bằng harness (RGBA), rồi tạo 5 biến thể ảnh ref chỉ khác NỀN:
             black (đúng cách v2, bỏ alpha) / white / grey / gradient_shadow / texture.
  variants   Tạo lại biến thể nền từ target đã render (không cần Blender): --root <out>
  probe      Kiểm tra ảnh render gốc của 3DCodeData trên HF có kênh alpha không (quyết định: tải lại hay render lại).

python sft/build_eval.py bgrobust --out out/bg_eval --n 60
python sft/build_eval.py probe --out out/bg_eval --k 8

Đầu ra (mọi đường dẫn trong jsonl là TƯƠNG ĐỐI với --out để mang sang máy khác):
  <out>/gt.jsonl                  code GT đã chọn
  <out>/targets/<id>/...          render target (view_/color_ RGBA, points.npy, result.json)
  <out>/variants/<bg>/<id>/ref_XXX.webp  (WEBP q88 = định dạng ảnh ref lúc SFT)
  <out>/tasks_bg.jsonl            {"id": "<id>__<bg>", "base_id", "bg", "category", "target_rel", "images_rel"}
  <out>/sheet_bg.png              lưới xem nhanh: mỗi hàng một object, mỗi cột một nền
  <out>/build_meta.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from env.reward import STD_AZ  # noqa: E402
from sft import bg_aug  # noqa: E402

HF_REPO = "YipengGao/3DCodeBench"
HF_PARQUET = "3DCodeData/data/train.parquet"
HELDOUT = os.path.join(HERE, "heldout_v2.json")


def log(*a):
    print(time.strftime("[build %H:%M:%S]"), *a, flush=True)


def parse_factory(name: str):
    """Giống colab/phase0/sft_gpu.parse_factory: 'TreeFactory_005' -> ('Tree', 5)."""
    m = re.match(r"^(.*?)_(?:seed)?(\d+)$", str(name))
    base, seed = (m.group(1), int(m.group(2))) if m else (str(name), None)
    return re.sub(r"Factory$", "", base), seed


def norm_code(code: str) -> str:
    return str(code).replace("\r\n", "\n").strip() + "\n"


def load_3dcodedata(path: str | None):
    import pandas as pd
    if not path:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(HF_REPO, HF_PARQUET, repo_type="dataset", token=os.environ.get("HF_TOKEN") or None)
    df = pd.read_parquet(path, columns=["factory", "code_geo"]).dropna()
    return df


def pick_heldout(df, n_cand: int, per_cat: int, seed: int, exclude: set[str]) -> list[dict]:
    held = set(json.load(open(HELDOUT, encoding="utf-8"))["heldout_categories"])
    by_cat: dict[str, list[dict]] = {}
    seen_hash = set()
    for r in df.itertuples():
        cat, s = parse_factory(r.factory)
        if cat not in held or s is None or r.factory in exclude:
            continue
        code = norm_code(r.code_geo)
        h = hashlib.sha256(code.encode()).hexdigest()
        if h in seen_hash:
            continue
        seen_hash.add(h)
        by_cat.setdefault(cat, []).append({"id": r.factory, "code": code, "category": cat})
    rng = random.Random(seed)
    for v in by_cat.values():
        rng.shuffle(v)
    cats = sorted(by_cat)
    rng.shuffle(cats)
    out, k = [], 0
    while len(out) < n_cand and k < per_cat:  # vòng tròn qua category → cân bằng loại vật thể
        for c in cats:
            if k < len(by_cat[c]) and len(out) < n_cand:
                out.append(by_cat[c][k])
        k += 1
    log(f"category giữ lại có dữ liệu: {len(cats)}; chọn {len(out)} ứng viên (tối đa {per_cat}/category)")
    return out


def save_variants(task_dir: str, out_root: str, tid: str) -> dict[str, list[str]]:
    views = [os.path.join(task_dir, f"color_{a:03d}.png") for a in STD_AZ]
    if not all(os.path.exists(p) for p in views):
        views = [os.path.join(task_dir, f"view_{a:03d}.png") for a in STD_AZ]
    seed = int(hashlib.md5(tid.encode()).hexdigest()[:8], 16)
    res = {}
    for kind in bg_aug.EVAL_KINDS:
        d = os.path.join(out_root, "variants", kind, tid)
        os.makedirs(d, exist_ok=True)
        rels = []
        for a, im in zip(STD_AZ, bg_aug.fixed_variant(views, kind, seed)):
            p = os.path.join(d, f"ref_{a:03d}.webp")
            im.save(p, format="WEBP", quality=88)  # đúng định dạng ảnh ref lúc SFT (prep_sft_v2.encode_webp_pil)
            rels.append(os.path.relpath(p, out_root).replace("\\", "/"))
        res[kind] = rels
    return res


def contact_sheet(rows: list[tuple[str, dict]], out_root: str, path: str, cell=160, max_rows=12):
    from PIL import Image, ImageDraw
    rows = rows[:max_rows]
    kinds = list(bg_aug.EVAL_KINDS)
    sheet = Image.new("RGB", (cell * len(kinds), (cell + 16) * len(rows) + 16), "white")
    dr = ImageDraw.Draw(sheet)
    for j, k in enumerate(kinds):
        dr.text((j * cell + 4, 2), k, fill=(0, 0, 0))
    for i, (tid, var) in enumerate(rows):
        y = 16 + i * (cell + 16)
        dr.text((4, y), tid, fill=(0, 0, 0))
        for j, k in enumerate(kinds):
            with Image.open(os.path.join(out_root, var[k][0])) as im:
                sheet.paste(im.convert("RGB").resize((cell, cell)), (j * cell, y + 14))
    sheet.save(path)


def cmd_bgrobust(a):
    from env.pool import HarnessPool
    from env.targets import build

    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    v2 = json.load(open(HELDOUT, encoding="utf-8"))
    exclude = set(v2["v2_train_3dcodebench_ids"])  # an toàn kép: không lấy mẫu nào đã train ở v2
    df = load_3dcodedata(a.parquet)
    cands = pick_heldout(df, a.n * 2, a.per_cat * 2, a.seed, exclude)
    with open(os.path.join(out, "gt_candidates.jsonl"), "w", encoding="utf-8") as f:
        for c in cands:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    t0 = time.time()
    with HarnessPool(workers=a.workers, threads=a.threads, work_dir=os.path.join(out, "_work")) as pool:
        tasks = build(pool, cands, os.path.join(out, "targets"), a.res, a.samples, a.points, a.max_floating)
    log(f"render target: {len(tasks)}/{len(cands)} OK trong {time.time() - t0:.0f}s")
    make_variants(out, cands, a.n, a.per_cat, extra_meta={"res": a.res, "samples": a.samples, "seed": a.seed,
                                                           "render_ok": f"{len(tasks)}/{len(cands)}",
                                                           "render_s": round(time.time() - t0)})


def _target_ok(out: str, tid: str) -> bool:
    d = os.path.join(out, "targets", tid)
    rj = os.path.join(d, "result.json")
    if not os.path.exists(rj) or not all(os.path.exists(os.path.join(d, f"color_{a:03d}.png")) for a in STD_AZ):
        return False
    r = json.load(open(rj, encoding="utf-8"))
    return bool(r.get("ok")) and (r.get("tris") or 0) > 0


def make_variants(out: str, cands: list[dict], n: int, per_cat: int, extra_meta: dict | None = None):
    """Từ target đã render (out/targets/<id>) → chọn n object (≤ per_cat/category, theo thứ tự vòng tròn) → biến thể nền."""
    t0 = time.time()
    per, chosen = {}, []
    for c in cands:
        if not _target_ok(out, c["id"]):
            continue
        if per.get(c["category"], 0) >= per_cat:
            continue
        per[c["category"]] = per.get(c["category"], 0) + 1
        chosen.append(c)
        if len(chosen) >= n:
            break

    rows, sheet_rows = [], []
    with open(os.path.join(out, "gt.jsonl"), "w", encoding="utf-8") as fg:
        for c in chosen:
            fg.write(json.dumps(c, ensure_ascii=False) + "\n")
            tdir = os.path.join(out, "targets", c["id"])
            var = save_variants(tdir, out, c["id"])
            sheet_rows.append((c["id"], var))
            for kind, rels in var.items():
                rows.append({"id": f"{c['id']}__{kind}", "base_id": c["id"], "bg": kind, "category": c["category"],
                             "target_rel": f"targets/{c['id']}", "images_rel": rels, "with_lib": False})
    with open(os.path.join(out, "tasks_bg.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    contact_sheet(sheet_rows, out, os.path.join(out, "sheet_bg.png"))
    meta = {"n_objects": len(chosen), "n_tasks": len(rows), "kinds": list(bg_aug.EVAL_KINDS),
            "per_category": per, "variants_s": round(time.time() - t0), **(extra_meta or {})}
    json.dump(meta, open(os.path.join(out, "build_meta.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    log(f"BUILD_DONE {len(chosen)} object × {len(bg_aug.EVAL_KINDS)} nền = {len(rows)} task → {out}/tasks_bg.jsonl")
    if len(chosen) < n:
        log(f"WARN chỉ có {len(chosen)}/{n} object (tăng --per-cat hoặc kiểm tra lỗi render)")


def cmd_variants(a):
    """Tạo lại biến thể nền từ target ĐÃ render (không cần Blender): --root chứa targets/ và gt_candidates.jsonl."""
    out = os.path.abspath(a.root)
    cands = [json.loads(line) for line in open(os.path.join(out, "gt_candidates.jsonl"), encoding="utf-8")
             if line.strip()]
    make_variants(out, cands, a.n, a.per_cat)


def cmd_probe(a):
    """Ảnh render gốc 3DCodeData (webp) có alpha không? → v3 tải lại được hay phải render lại."""
    import numpy as np
    from huggingface_hub import hf_hub_download
    from PIL import Image

    df = load_3dcodedata(a.parquet)
    rng = random.Random(a.seed)
    facs = rng.sample(sorted(df["factory"].tolist()), a.k)
    res = []
    for fac in facs:
        try:
            p = hf_hub_download(HF_REPO, f"3DCodeData/{fac}/renders/Image_005.webp", repo_type="dataset",
                                token=os.environ.get("HF_TOKEN") or None)
            with Image.open(p) as im:
                mode, size = im.mode, im.size
                arr = np.asarray(im.convert("RGBA"))
            al = arr[..., 3]
            res.append({"factory": fac, "mode": mode, "size": size, "alpha_min": int(al.min()),
                        "transparent_frac": round(float((al < 8).mean()), 3),
                        "corner_rgb": arr[2, 2, :3].tolist()})
        except Exception as e:
            res.append({"factory": fac, "error": f"{type(e).__name__}: {str(e)[:160]}"})
        log(json.dumps(res[-1]))
    has_alpha = [r for r in res if r.get("mode") in ("RGBA", "LA") and r.get("transparent_frac", 0) > 0.05]
    verdict = ("ALPHA_OK: tải lại ảnh gốc 3DCodeData và ghép nền mới" if len(has_alpha) == len(res)
               else "NO_ALPHA: cần render lại 3DCodeBench bằng harness" if not has_alpha
               else "MIXED: kiểm tra từng ảnh")
    os.makedirs(a.out, exist_ok=True)
    json.dump({"verdict": verdict, "samples": res}, open(os.path.join(a.out, "probe_alpha.json"), "w",
                                                          encoding="utf-8"), indent=1)
    log("PROBE", verdict)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bgrobust")
    b.add_argument("--blender", default=None, help="bỏ qua (lõi Forma không cần Blender)")
    b.add_argument("--out", required=True)
    b.add_argument("--parquet", default="", help="train.parquet 3DCodeData có sẵn (mặc định tải từ HF)")
    b.add_argument("--n", type=int, default=60)
    b.add_argument("--per-cat", type=int, default=3)
    b.add_argument("--res", type=int, default=448, help="= kích thước ảnh ref lúc SFT")
    b.add_argument("--samples", type=int, default=16)
    b.add_argument("--points", type=int, default=8192)
    b.add_argument("--max-floating", type=int, default=None)
    b.add_argument("--workers", type=int, default=4)
    b.add_argument("--threads", type=int, default=1)
    b.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("probe")
    p.add_argument("--out", required=True)
    p.add_argument("--parquet", default="")
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    v = sub.add_parser("variants")
    v.add_argument("--root", required=True)
    v.add_argument("--n", type=int, default=60)
    v.add_argument("--per-cat", type=int, default=3)
    a = ap.parse_args()
    {"bgrobust": cmd_bgrobust, "probe": cmd_probe, "variants": cmd_variants}[a.cmd](a)


if __name__ == "__main__":
    main()
