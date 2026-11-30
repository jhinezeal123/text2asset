"""Tạo báo cáo pilot: lưới ảnh sinh (đối tượng × tổ hợp), lưới Idol từng tổ hợp, summary.md/json.

python report.py --out OUT
"""
import argparse
import json
import os
import statistics as st
from collections import defaultdict

from PIL import Image, ImageDraw, ImageFont


def font(sz=14):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def jl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")] if os.path.exists(path) else []


def thumb(path, size):
    im = Image.open(path)
    if im.mode == "RGBA":
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    im = im.convert("RGB")
    im.thumbnail((size, size))
    return im


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(st.mean(xs), 3) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = a.out
    rep = f"{out}/report"
    os.makedirs(rep, exist_ok=True)
    items = json.load(open(f"{out}/items.json"))
    meta = {m["id"]: m for m in jl(f"{out}/images/meta.jsonl")}
    cstats = {c["combo"]: c for c in jl(f"{out}/images/combo_stats.jsonl")}
    idol = {}
    for f in sorted(os.listdir(f"{out}/idol")) if os.path.isdir(f"{out}/idol") else []:
        if f.startswith("results_"):
            for r in jl(f"{out}/idol/{f}"):
                idol[r["id"]] = r
    combos = []
    for it in items:
        if it["combo"] not in combos:
            combos.append(it["combo"])
    n_sub = max(it["idx"] for it in items) + 1
    F, Fs = font(14), font(12)

    # ---- lưới ảnh sinh: hàng = đối tượng, cột = tổ hợp
    cell, lab, head = 200, 190, 30
    S = Image.new("RGB", (lab + cell * len(combos), head + cell * n_sub), "white")
    d = ImageDraw.Draw(S)
    for ci, c in enumerate(combos):
        d.text((lab + ci * cell + 4, 8), c, fill="black", font=F)
    for i in range(n_sub):
        it0 = next(it for it in items if it["idx"] == i)
        y = head + i * cell
        d.text((4, y + cell // 2 - 16), f"{it0['subject']}\n[{it0['style']}]", fill="black", font=Fs)
        for ci, c in enumerate(combos):
            m = meta.get(f"{c}_{i:02d}")
            x = lab + ci * cell
            if m and m.get("path") and os.path.exists(m["path"]):
                S.paste(thumb(m["path"], cell - 4), (x + 2, y + 2))
                if m.get("degenerate"):
                    d.text((x + 6, y + 6), "BAD", fill="red", font=F)
            else:
                d.text((x + 6, y + cell // 2), ((m or {}).get("error") or "missing")[:26], fill="red", font=Fs)
    S.save(f"{rep}/images_grid.jpg", quality=88)

    # ---- lưới Idol cho từng tổ hợp: [ảnh sinh | rgba Idol thấy | turbo 4 góc | base 4 góc]
    sc = 160
    for c in combos:
        rows = [i for i in range(n_sub) if f"{c}_{i:02d}" in idol]
        if not rows:
            continue
        W = sc * 2 + sc * 4 * 2
        G = Image.new("RGB", (W, head + sc * len(rows)), "white")
        d = ImageDraw.Draw(G)
        for x, t in ((0, "generated"), (sc, "Idol input"), (sc * 2, "Idol turbo 5 steps: input view, +90, +180, +270"),
                     (sc * 6, "Idol base 50 steps (if run)")):
            d.text((x + 4, 8), t, fill="black", font=F)
        for ri, i in enumerate(rows):
            y = head + ri * sc
            r = idol[f"{c}_{i:02d}"]
            m = meta.get(f"{c}_{i:02d}", {})
            if m.get("path") and os.path.exists(m["path"]):
                G.paste(thumb(m["path"], sc - 2), (0, y))
            p = f"{out}/idol/{c}/{i:02d}_rgba.png"
            if os.path.exists(p):
                G.paste(thumb(p, sc - 2), (sc, y))
            for k, mode in enumerate(("turbo", "base")):
                p = f"{out}/idol/{c}/{i:02d}_{mode}.png"
                if os.path.exists(p):
                    G.paste(Image.open(p).convert("RGB").resize((sc * 4, sc)), (sc * 2 + k * sc * 4, y))
                    info = r.get(mode) or {}
                    d.text((sc * 2 + k * sc * 4 + 4, y + 4), f"{info.get('s', '?')}s IoU {info.get('iou_bbox', '?')}",
                           fill="blue", font=Fs)
            if not r.get("ok"):
                d.text((sc * 2 + 4, y + sc // 2), (r.get("error") or "")[:60], fill="red", font=Fs)
        G.save(f"{rep}/idol_{c}.jpg", quality=88)

    # ---- tổng hợp số liệu
    rows = []
    conv = defaultdict(int)
    for c in combos:
        ms = [m for m in meta.values() if m["combo"] == c]
        rs = [r for r in idol.values() if r["combo"] == c]
        for r in rs:
            for mode in ("turbo", "base"):
                if r.get(mode):
                    conv[r[mode]["conv"]] += 1
        rows.append({
            "combo": c, "n": len(ms), "ok": sum(bool(m.get("ok")) for m in ms),
            "degenerate": sum(bool(m.get("degenerate")) for m in ms),
            "errors": sorted({(m.get("error") or "")[:80] for m in ms if m.get("error")}),
            "dtype": cstats.get(c, {}).get("dtype"), "peak_gib": cstats.get(c, {}).get("peak_gib"),
            "gen_s_mean": mean([m.get("gen_s") for m in ms]),
            "idol_ok": sum(bool(r.get("ok")) for r in rs),
            "turbo_s_mean": mean([(r.get("turbo") or {}).get("s") for r in rs]),
            "base_s_mean": mean([(r.get("base") or {}).get("s") for r in rs]),
            "turbo_iou_bbox": mean([(r.get("turbo") or {}).get("iou_bbox") for r in rs]),
            "base_iou_bbox": mean([(r.get("base") or {}).get("iou_bbox") for r in rs]),
            "alpha_frac": mean([r.get("alpha_frac") for r in rs]),
        })
    json.dump({"combos": rows, "camera_convention_votes": dict(conv)}, open(f"{rep}/summary.json", "w"),
              indent=2, ensure_ascii=False)
    md = ["# Pilot sinh ảnh → Idol (Kaggle T4 x2)", "",
          "| Tổ hợp | ảnh ok/n | hỏng | dtype | VRAM đỉnh GiB | sinh s/ảnh | Idol ok | turbo s | gốc s | IoU turbo | IoU gốc |",
          "|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        md.append(f"| {r['combo']} | {r['ok']}/{r['n']} | {r['degenerate']} | {r['dtype']} | {r['peak_gib']} | "
                  f"{r['gen_s_mean']} | {r['idol_ok']} | {r['turbo_s_mean']} | {r['base_s_mean']} | "
                  f"{r['turbo_iou_bbox']} | {r['base_iou_bbox']} |")
    md += ["", f"Quy ước camera Idol (phiếu theo IoU tốt nhất): {dict(conv)}",
           "IoU = silhouette splat render ở camera Idol dự đoán so với alpha ảnh input, sau khi căn bbox.", ""]
    for r in rows:
        if r["errors"]:
            md.append(f"- {r['combo']} lỗi: {r['errors']}")
    open(f"{rep}/summary.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
