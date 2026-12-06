"""Append-friendly per-sample verified pair store (`dataset/sample/`).

Canonical layout:
  dataset/sample/<sample_id>/
    program.forma      # clean Forma-Pipe 0.4.5 code (# @part ...)
    meta.json          # source, family/subtype, prompt, parts, Hullyeah audit, relative image list
    ref_045.webp       # 320x320 RGBA WebP (transparent background for R-03 bg_aug)
    ref_135.webp
    ref_225.webp
    ref_315.webp

Usage:
  python posttrain/data/sample_store.py ingest --src teacher_outputs.jsonl --out dataset/sample --source teacher_qwen
  python posttrain/data/sample_store.py verify --dir dataset/sample --workers 8
  python posttrain/data/sample_store.py stats  --dir dataset/sample --gallery results/dataset_sample_gallery.png
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
PT = os.path.dirname(HERE)
if PT not in sys.path:
    sys.path.insert(0, PT)

from agent.program import Program  # noqa: E402
from env.pool import HarnessPool  # noqa: E402
from env.reward import STD_AZ  # noqa: E402

REF_VIEWS = tuple(f"ref_{az:03d}.webp" for az in STD_AZ)


def _safe_id(raw: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(raw).strip()).strip("._")
    return s[:96] or "sample"


def is_complete_sample(sample_dir: str | Path) -> bool:
    """Return True iff `<sample_dir>` has program.forma, meta.json, all 4 ref_*.webp, and passed Forma+Hullyeah audit."""
    d = Path(sample_dir)
    if not d.is_dir():
        return False
    if not (d / "program.forma").is_file() or not (d / "meta.json").is_file():
        return False
    if not all((d / v).is_file() for v in REF_VIEWS):
        return False
    try:
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        au = meta.get("audit") or {}
        return bool(au.get("watertight") is True and int(au.get("floating_parts") or 0) == 0)
    except Exception:
        return False


def existing_ids(root: str | Path) -> set[str]:
    r = Path(root)
    if not r.is_dir():
        return set()
    return {p.name for p in r.iterdir() if p.is_dir() and not p.name.startswith("_")}


def next_seed_offsets(root: str | Path, families: tuple[str, ...]) -> dict[str, int]:
    """Scan `<root>/*/meta.json` and folder names `ag_<fam[:6]>_<seed>` to return `max_seed + 1` per family."""
    max_seed: dict[str, int] = {f: -1 for f in families}
    r = Path(root)
    if not r.is_dir():
        return {f: 0 for f in families}
    prefix_map = {f[:6]: f for f in families}
    pat = re.compile(r"^ag_([a-z0-9_]+?)_(\d+)$")
    for sub in r.iterdir():
        if not sub.is_dir() or sub.name.startswith("_"):
            continue
        m = pat.match(sub.name)
        if m and m.group(1) in prefix_map:
            fam = prefix_map[m.group(1)]
            max_seed[fam] = max(max_seed[fam], int(m.group(2)))
        mp = sub / "meta.json"
        if mp.is_file():
            try:
                meta = json.loads(mp.read_text(encoding="utf-8"))
                fam = str(meta.get("family") or meta.get("category") or "")
                sd = meta.get("seed")
                if fam in max_seed and isinstance(sd, int):
                    max_seed[fam] = max(max_seed[fam], sd)
            except Exception:
                pass
    return {f: max_seed[f] + 1 for f in families}


def _save_sample_folder(dst: Path, cand: dict[str, Any], meta: dict[str, Any], render_dir: str) -> None:
    tmp_dst = dst.parent / f"_writing_{dst.name}_{os.getpid()}"
    shutil.rmtree(tmp_dst, ignore_errors=True)
    tmp_dst.mkdir(parents=True, exist_ok=True)
    try:
        code_txt = cand["code"].rstrip() + "\n"
        (tmp_dst / "program.forma").write_text(code_txt, encoding="utf-8")
        for az, rel_name in zip(STD_AZ, REF_VIEWS):
            src_png = Path(render_dir) / f"color_{az:03d}.png"
            if not src_png.is_file():
                raise FileNotFoundError(f"Missing render {src_png}")
            with Image.open(src_png) as im:
                rgba = im.convert("RGBA")
                rgba.save(tmp_dst / rel_name, "WEBP", quality=90, method=4)
        (tmp_dst / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if dst.exists():
            shutil.rmtree(dst, ignore_errors=True)
        tmp_dst.replace(dst)
    except Exception:
        shutil.rmtree(tmp_dst, ignore_errors=True)
        raise


def verify_and_save_candidates(
    candidates: list[dict[str, Any]],
    out_dir: str | Path,
    *,
    workers: int = 4,
    res: int = 320,
    check_prefixes: bool = True,
    skip_existing: bool = True,
    default_source: str = "autogen_forma_v2",
    min_parts: int = 3,
    max_parts: int = 20,
    min_tris: int = 120,
    max_tris: int = 18000,
    pool: HarnessPool | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Verify candidates via Forma 0.4.5 + Hullyeah 0.3.0, render 4 RGBA views, and save complete folders into `out_dir`."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    drop_reasons: Counter[str] = Counter()
    skipped_existing = 0

    existing = existing_ids(root) if skip_existing else set()
    to_run: list[dict[str, Any]] = []
    parsed_map: dict[str, Program] = {}
    for idx, raw in enumerate(candidates):
        sid = _safe_id(raw.get("id") or f"{default_source}_{idx:05d}")
        if skip_existing and sid in existing and is_complete_sample(root / sid):
            skipped_existing += 1
            continue
        code = str(raw.get("code") or "").strip()
        if not code:
            drop_reasons["empty_code"] += 1
            continue
        try:
            prog = Program.parse(code)
        except Exception:
            drop_reasons["parse_err"] += 1
            continue
        if not (min_parts <= len(prog.parts) <= max_parts) or not all(b.strip() for _, b in prog.parts):
            drop_reasons["parts_bounds"] += 1
            continue
        c = dict(raw)
        c["id"] = sid
        c["parts"] = prog.names
        c["n_parts"] = len(prog.parts)
        to_run.append(c)
        parsed_map[sid] = prog

    if not to_run:
        return [], {"saved": 0, "skipped_existing": skipped_existing, "dropped": dict(drop_reasons)}

    own_pool = pool is None
    tmp_dir = tempfile.mkdtemp(prefix="t2a_store_") if own_pool else None
    saved: list[dict[str, Any]] = []
    try:
        active_pool = pool or HarnessPool(workers=workers, work_dir=tmp_dir)
        jobs = [
            {
                "key": c["id"],
                "kind": "code",
                "code": c["code"],
                "render": True,
                "shading": "color",
                "res": res,
                "samples": 1,
                "maps": False,
                "parts": True,
                "timeout": 45,
            }
            for c in to_run
        ]
        res_map = active_pool.run(jobs, label="store:verify")

        passing: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for c in to_run:
            r = res_map.get(c["id"]) or {}
            if not r.get("ok"):
                drop_reasons["forma_err"] += 1
                continue
            if not r.get("watertight"):
                drop_reasons["not_watertight"] += 1
                continue
            if int(r.get("floating_parts") or 0) > 0:
                drop_reasons["floating"] += 1
                continue
            tris = int(r.get("tris") or 0)
            if not (min_tris <= tris <= max_tris):
                drop_reasons["tris_bounds"] += 1
                continue
            passing.append((c, r))

        if check_prefixes and passing:
            pref_jobs = []
            for c, _ in passing:
                prog = parsed_map[c["id"]]
                for k in range(1, len(prog.parts)):
                    pcode = Program(setup=prog.setup, parts=prog.parts[:k]).to_code()
                    pref_jobs.append({"key": f"{c['id']}__p{k}", "kind": "code", "code": pcode, "render": False, "timeout": 30})
            pres = active_pool.run(pref_jobs, label="store:prefix") if pref_jobs else {}
            clean_passing = []
            for c, r in passing:
                if all((pres.get(f"{c['id']}__p{k}") or {}).get("ok") for k in range(1, c["n_parts"])):
                    clean_passing.append((c, r))
                else:
                    drop_reasons["prefix_err"] += 1
            passing = clean_passing

        for c, r in passing:
            sid = c["id"]
            od = r.get("out_dir") or ""
            fam = str(c.get("family") or c.get("category") or "custom")
            audit = {
                "tris": int(r.get("tris") or 0),
                "watertight": bool(r.get("watertight")),
                "floating_parts": int(r.get("floating_parts") or 0),
                "n_islands": int(r.get("n_islands") or 1),
                "bbox": r.get("bbox"),
                "prefix_ok": bool(check_prefixes),
            }
            meta = {
                "id": sid,
                "source": str(c.get("source") or default_source),
                "family": fam,
                "subtype": str(c.get("subtype") or fam),
                "seed": c.get("seed"),
                "prompt": str(c.get("prompt") or ""),
                "parts": c["parts"],
                "n_parts": c["n_parts"],
                "license": str(c.get("license") or "CC0-1.0"),
                "images": list(REF_VIEWS),
                "audit": audit,
            }
            dst = root / sid
            try:
                _save_sample_folder(dst, c, meta, od)
            except Exception:
                drop_reasons["save_err"] += 1
                continue
            out_rec = dict(meta)
            out_rec["code"] = c["code"]
            out_rec["images_abs"] = [str(dst / v) for v in REF_VIEWS]
            saved.append(out_rec)
    finally:
        if own_pool:
            active_pool.close()
            if tmp_dir:
                shutil.rmtree(tmp_dir, ignore_errors=True)

    return saved, {
        "saved": len(saved),
        "skipped_existing": skipped_existing,
        "dropped": dict(drop_reasons),
    }


def load_sample_dir(root: str | Path) -> list[dict[str, Any]]:
    """Load all complete verified samples from `<root>/<id>/` folders."""
    r = Path(root)
    if not r.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for sub in sorted(r.iterdir()):
        if not sub.is_dir() or sub.name.startswith("_") or not is_complete_sample(sub):
            continue
        meta = json.loads((sub / "meta.json").read_text(encoding="utf-8"))
        code = (sub / "program.forma").read_text(encoding="utf-8")
        fam = str(meta.get("family") or meta.get("category") or "custom")
        out.append({
            "id": str(meta.get("id") or sub.name),
            "category": fam,
            "family": fam,
            "subtype": str(meta.get("subtype") or fam),
            "source": str(meta.get("source") or "sample_store"),
            "style": "forma",
            "prompt": str(meta.get("prompt") or ""),
            "code": code,
            "parts": list(meta.get("parts") or Program.parse(code).names),
            "images": [str(sub / v) for v in (meta.get("images") or REF_VIEWS)],
            "license": str(meta.get("license") or "CC0-1.0"),
            "audit": meta.get("audit") or {},
        })
    return out


def ingest_jsonl(
    src_path: str | Path,
    out_dir: str | Path,
    *,
    source: str = "teacher",
    workers: int = 4,
    res: int = 320,
    check_prefixes: bool = True,
    skip_existing: bool = True,
) -> dict[str, Any]:
    """Ingest external Forma programs from a `.jsonl` file or a directory of `.forma` files into `out_dir`."""
    sp = Path(src_path)
    cands: list[dict[str, Any]] = []
    if sp.is_dir():
        for i, fp in enumerate(sorted(sp.rglob("*.forma"))):
            code = fp.read_text(encoding="utf-8")
            mfile = fp.with_name("meta.json")
            meta = json.loads(mfile.read_text(encoding="utf-8")) if mfile.is_file() else {}
            sid = meta.get("id") or (fp.parent.name if fp.name == "program.forma" else fp.stem) or f"{source}_{i:05d}"
            cands.append({
                "id": sid,
                "code": code,
                "source": meta.get("source") or source,
                "family": meta.get("family") or meta.get("category") or source,
                "subtype": meta.get("subtype") or meta.get("category") or source,
                "prompt": meta.get("prompt") or "",
                "license": meta.get("license") or "CC0-1.0",
            })
    elif sp.is_file():
        for i, line in enumerate(sp.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            r = json.loads(line)
            cands.append({
                "id": r.get("id") or f"{_safe_id(source)}_{i:05d}",
                "code": r.get("code") or "",
                "source": r.get("source") or source,
                "family": r.get("family") or r.get("category") or source,
                "subtype": r.get("subtype") or r.get("category") or source,
                "prompt": r.get("prompt") or "",
                "license": r.get("license") or "CC0-1.0",
            })
    else:
        raise FileNotFoundError(f"Source not found: {src_path}")

    _, stats = verify_and_save_candidates(
        cands,
        out_dir,
        workers=workers,
        res=res,
        check_prefixes=check_prefixes,
        skip_existing=skip_existing,
        default_source=source,
    )
    return stats


def verify_dir(
    root: str | Path,
    *,
    workers: int = 4,
    res: int = 320,
    check_prefixes: bool = True,
) -> dict[str, Any]:
    """Scan `<root>/*/` and verify/render any subfolder with `program.forma` that lacks `meta.json` or `ref_*.webp`."""
    r = Path(root)
    if not r.is_dir():
        return {"saved": 0, "skipped_existing": 0, "dropped": {}}
    pending: list[dict[str, Any]] = []
    already_ok = 0
    for sub in sorted(r.iterdir()):
        if not sub.is_dir() or sub.name.startswith("_"):
            continue
        if is_complete_sample(sub):
            already_ok += 1
            continue
        fp = sub / "program.forma"
        if not fp.is_file():
            continue
        meta = {}
        mp = sub / "meta.json"
        if mp.is_file():
            try:
                meta = json.loads(mp.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        pending.append({
            "id": sub.name,
            "code": fp.read_text(encoding="utf-8"),
            "source": meta.get("source") or "manual",
            "family": meta.get("family") or meta.get("category") or "custom",
            "subtype": meta.get("subtype") or "custom",
            "seed": meta.get("seed"),
            "prompt": meta.get("prompt") or "",
            "license": meta.get("license") or "CC0-1.0",
        })
    _, st = verify_and_save_candidates(
        pending,
        r,
        workers=workers,
        res=res,
        check_prefixes=check_prefixes,
        skip_existing=False,
        default_source="manual",
    )
    st["already_complete"] = already_ok
    return st


def summarize_dir(root: str | Path) -> dict[str, Any]:
    r = Path(root)
    samples = load_sample_dir(r)
    by_source = Counter(s["source"] for s in samples)
    by_family = Counter(s["family"] for s in samples)
    by_subtype = Counter(f"{s['family']}/{s['subtype']}" for s in samples)
    total_bytes = sum(f.stat().st_size for f in r.rglob("*") if f.is_file()) if r.is_dir() else 0
    tris_list = [int((s.get("audit") or {}).get("tris") or 0) for s in samples]
    parts_list = [len(s.get("parts") or []) for s in samples]
    return {
        "dir": str(r),
        "total_complete": len(samples),
        "disk_mb": round(total_bytes / 1e6, 2),
        "avg_parts": round(sum(parts_list) / max(1, len(parts_list)), 2),
        "avg_tris": round(sum(tris_list) / max(1, len(tris_list)), 1),
        "by_source": dict(sorted(by_source.items())),
        "by_family": dict(sorted(by_family.items())),
        "n_subtypes": len(by_subtype),
        "by_subtype": dict(sorted(by_subtype.items())),
    }


def _font(size: int):
    for fp in ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"):
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _composite(path: str, size: int, bg=(226, 229, 233)) -> Image.Image:
    with Image.open(path) as im:
        rgba = im.convert("RGBA")
        out = Image.new("RGB", rgba.size, bg)
        out.paste(rgba, mask=rgba.getchannel("A"))
        return out.resize((size, size), Image.Resampling.LANCZOS)


def render_gallery(root: str | Path, out_png: str | Path, *, per_subtype: int = 1, cols: int = 8, tile: int = 200) -> str:
    """Render 1 representative front-right view (`ref_315.webp`) per subtype into a compact visual contact sheet."""
    samples = load_sample_dir(root)
    if not samples:
        raise RuntimeError(f"No verified samples found in {root}")
    picked: list[dict[str, Any]] = []
    seen: Counter[tuple[str, str]] = Counter()
    for s in samples:
        key = (s["family"], s["subtype"])
        if seen[key] < per_subtype:
            seen[key] += 1
            picked.append(s)
    picked.sort(key=lambda x: (x["family"], x["subtype"], x["id"]))
    if len(picked) > 48 and cols == 8 and tile == 200:
        cols, tile = 10, 168

    pad = 10
    lbl_h = 38
    hdr_h = 44
    rows = math.ceil(len(picked) / cols)
    w = cols * (tile + pad) + pad
    h = hdr_h + rows * (tile + lbl_h + pad) + pad
    canvas = Image.new("RGB", (w, h), (242, 245, 249))
    dr = ImageDraw.Draw(canvas)
    f_hdr = _font(17)
    f_sub = _font(11)
    dr.rectangle([0, 0, w, hdr_h - 4], fill=(24, 34, 48))
    dr.text(
        (pad, 10),
        f"Forma-Pipe Sample Store ({len(samples)} total pairs, {len(picked)} archetype tiles shown)",
        fill=(255, 255, 255),
        font=f_hdr,
    )
    for i, s in enumerate(picked):
        r, c = divmod(i, cols)
        x = pad + c * (tile + pad)
        y = hdr_h + r * (tile + lbl_h + pad)
        view_p = s["images"][3] if len(s["images"]) >= 4 else s["images"][0]
        im = _composite(view_p, tile)
        canvas.paste(im, (x, y))
        dr.rectangle([x, y + tile, x + tile, y + tile + lbl_h - 4], fill=(255, 255, 255))
        au = s.get("audit") or {}
        dr.text((x + 4, y + tile + 3), f"{s['subtype']} ({s['family'][:4]})"[:28], fill=(25, 30, 40), font=f_sub)
        dr.text((x + 4, y + tile + 17), f"{len(s['parts'])}p | {au.get('tris', 0)}t | {s['id'][:16]}", fill=(85, 95, 110), font=f_sub)

    out_p = Path(out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_p)
    return str(out_p)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest", help="Verify and append JSONL or .forma directory into sample store")
    p_ing.add_argument("--src", required=True)
    p_ing.add_argument("--out", default=os.path.join(PT, "..", "dataset", "sample"))
    p_ing.add_argument("--source", default="teacher")
    p_ing.add_argument("--workers", type=int, default=8)
    p_ing.add_argument("--res", type=int, default=320)
    p_ing.add_argument("--no-prefix-check", action="store_true")

    p_ver = sub.add_parser("verify", help="Verify & render incomplete `<id>/program.forma` folders inside sample store")
    p_ver.add_argument("--dir", default=os.path.join(PT, "..", "dataset", "sample"))
    p_ver.add_argument("--workers", type=int, default=8)
    p_ver.add_argument("--res", type=int, default=320)
    p_ver.add_argument("--no-prefix-check", action="store_true")

    p_st = sub.add_parser("stats", help="Summarize verified sample store and optionally render gallery")
    p_st.add_argument("--dir", default=os.path.join(PT, "..", "dataset", "sample"))
    p_st.add_argument("--gallery", default="")

    a = ap.parse_args()
    if a.cmd == "ingest":
        st = ingest_jsonl(a.src, a.out, source=a.source, workers=a.workers, res=a.res, check_prefixes=not a.no_prefix_check)
        print(json.dumps(st, indent=2))
        return 0
    if a.cmd == "verify":
        st = verify_dir(a.dir, workers=a.workers, res=a.res, check_prefixes=not a.no_prefix_check)
        print(json.dumps(st, indent=2))
        return 0
    if a.cmd == "stats":
        st = summarize_dir(a.dir)
        print(json.dumps(st, indent=2))
        if a.gallery:
            gp = render_gallery(a.dir, a.gallery)
            print("Gallery ->", gp)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
