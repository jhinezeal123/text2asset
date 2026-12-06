"""Execute and render Kaggle demo_gen.json locally with Forma 0.4.5 + Hullyeah 0.3.0 and build previews."""

from __future__ import annotations

import argparse
import base64
import glob
import html
import io
import json
import os
import re
import sys
import textwrap
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
PT = ROOT / "posttrain"
if str(PT) not in sys.path:
    sys.path.insert(0, str(PT))

from agent.program import Program, apply_action, parse_action  # noqa: E402
from algo.prompting import clean_code  # noqa: E402
from env.harness import STD_VIEWS, run_job, view_name  # noqa: E402

CELL_BG = (240, 242, 245)
EDIT_KINDS = frozenset({"add", "fix", "delete", "done"})


def _load_font(size: int = 14, *, mono: bool = False, bold: bool = False) -> ImageFont.ImageFont:
    if mono:
        cands = [
            "C:/Windows/Fonts/consolab.ttf" if bold else "C:/Windows/Fonts/consola.ttf",
            "C:/Windows/Fonts/lucon.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        ]
    else:
        cands = [
            "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    for p in cands:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _extract_current_program(obs_text: str) -> str:
    m = re.search(r"Current program:\s*```(?:forma|python|py)?\s*\n(.*?)```", obs_text, flags=re.S)
    return m.group(1) if m else ""


def _build_exec_program(row: dict[str, Any], reply_text: str) -> tuple[str, dict[str, Any]]:
    kind = str(row.get("kind") or "")
    if kind in EDIT_KINDS:
        cur_code = _extract_current_program(row.get("obs_text") or "")
        cur_prog = Program.parse(cur_code)
        act = parse_action(reply_text, first_turn=False)
        new_prog, changes = apply_action(cur_prog, act)
        meta = {
            "changes": [list(c) for c in changes],
            "done": bool(act.done),
            "revert": bool(act.revert),
            "empty_action": bool(act.empty),
            "action_warnings": list(act.warnings),
        }
        return new_prog.to_code(), meta
    return clean_code(reply_text), {}


def _open_bytes_or_path(src: Any) -> Image.Image:
    if isinstance(src, (bytes, bytearray, memoryview)):
        with Image.open(io.BytesIO(src)) as im:
            im.load()
            return im.copy()
    with Image.open(src) as im:
        im.load()
        return im.copy()


def _mask_from_img(src: Any, size: int) -> np.ndarray:
    im = _open_bytes_or_path(src)
    if im.size != (size, size):
        im = im.resize((size, size), Image.Resampling.BILINEAR)
    if im.mode in ("RGBA", "LA"):
        rgba = im.convert("RGBA")
        alpha = np.asarray(rgba)[:, :, 3]
        if int(alpha.min()) < 250:
            return alpha > 127
    rgb = np.asarray(im.convert("RGB"), dtype=np.int16)
    corner = rgb[0, 0]
    return np.abs(rgb - corner).max(axis=-1) > 12


def _compute_4view_iou(out_dir: str, ref_srcs: list[Any], size: int) -> float | None:
    if len(ref_srcs) < 4:
        return None
    ious: list[float] = []
    for (az, el), ref_src in zip(STD_VIEWS, ref_srcs[:4]):
        pred_path = os.path.join(out_dir, view_name("color", az, el))
        if not os.path.exists(pred_path):
            return None
        pm = _mask_from_img(pred_path, size)
        rm = _mask_from_img(ref_src, size)
        inter = float(np.logical_and(pm, rm).sum())
        union = float(np.logical_or(pm, rm).sum())
        ious.append(inter / union if union > 0 else (1.0 if inter == 0 else 0.0))
    return round(sum(ious) / len(ious), 4) if ious else None


def _run_and_measure(
    *,
    key: str,
    code: str,
    out_dir: str,
    render_res: int,
    ref_imgs: list[Any] | None = None,
) -> dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    if not code.strip():
        return {
            "ok": False,
            "error": "EMPTY_OUTPUT",
            "error_part": None,
            "tris": 0,
            "n_objects": 0,
            "exec_s": None,
            "render_s": None,
            "sil_iou": None,
            "watertight": None,
            "n_components": None,
            "floating_parts": None,
            "self_intersections": None,
            "audit_error": None,
            "out_dir": out_dir,
            "exec_code": code,
        }
    res = run_job(
        {
            "key": key,
            "kind": "code",
            "code": code,
            "out_dir": out_dir,
            "render": True,
            "shading": "color",
            "res": render_res,
            "ss": 2,
            "timeout": 30,
            "views": STD_VIEWS,
        }
    )
    iou = None
    if res.get("ok") and ref_imgs:
        iou = _compute_4view_iou(out_dir, ref_imgs, render_res)
    return {
        "ok": bool(res.get("ok")),
        "error": res.get("error"),
        "error_part": res.get("error_part"),
        "tris": int(res.get("tris") or 0),
        "n_objects": int(res.get("n_objects") or 0),
        "exec_s": res.get("exec_s"),
        "render_s": res.get("render_s"),
        "sil_iou": iou,
        "watertight": res.get("watertight"),
        "n_components": res.get("n_components"),
        "floating_parts": res.get("floating_parts"),
        "self_intersections": res.get("self_intersections"),
        "audit_error": res.get("audit_error"),
        "out_dir": out_dir,
        "exec_code": code,
    }


def _composite_card(src: Any, size: int, bg: tuple[int, int, int] = CELL_BG) -> Image.Image:
    im = _open_bytes_or_path(src)
    if im.mode in ("RGBA", "LA", "P"):
        rgba = im.convert("RGBA")
        out = Image.new("RGB", rgba.size, bg)
        out.paste(rgba, mask=rgba.getchannel("A"))
    else:
        out = im.convert("RGB")
    if out.size != (size, size):
        out = out.resize((size, size), Image.Resampling.LANCZOS)
    return out


def _draw_cell(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    *,
    cx: int,
    ry: int,
    cell_w: int,
    view_px: int,
    pair_gap: int,
    cell_hdr_h: int,
    top_line: str,
    sub_line: str,
    top_color: tuple[int, int, int],
    info: dict[str, Any] | None,
    empty_label: str,
    font_sm: ImageFont.ImageFont,
    font_bold: ImageFont.ImageFont,
) -> None:
    draw.text((cx + 2, ry + 2), top_line[:50], fill=top_color, font=font_bold)
    draw.text((cx + 2, ry + 20), sub_line[:52], fill=(82, 92, 108), font=font_sm)
    vy = ry + cell_hdr_h
    if info and info.get("ok"):
        v1 = os.path.join(info["out_dir"], view_name("color", 45, 25))
        v2 = os.path.join(info["out_dir"], view_name("color", 225, 25))
        if os.path.exists(v1) and os.path.exists(v2):
            canvas.paste(_composite_card(v1, view_px, CELL_BG), (cx, vy))
            canvas.paste(_composite_card(v2, view_px, CELL_BG), (cx + view_px + pair_gap, vy))
            return
    fill_bg = (243, 245, 248) if info is None else (254, 242, 242)
    outline_c = (210, 216, 224) if info is None else (239, 180, 180)
    txt_c = (100, 110, 125) if info is None else (153, 27, 27)
    draw.rectangle([cx, vy, cx + cell_w, vy + view_px], fill=fill_bg, outline=outline_c)
    msg = empty_label if info is None else str(info.get("error") or "no rendered output")
    for li, line in enumerate(textwrap.wrap(msg, width=46)[:8]):
        draw.text((cx + 10, vy + 12 + li * 18), line, fill=txt_c, font=font_sm)


def _format_cell_lines(key: str, info: dict[str, Any] | None) -> tuple[str, str, tuple[int, int, int]]:
    if info is None:
        return "N/A (OOD custom prompt)", "No ground truth reference", (100, 110, 125)
    ok = bool(info.get("ok"))
    color = (22, 120, 62) if ok else (185, 28, 28)
    iou_str = f" | IoU={info['sil_iou']:.2f}" if info.get("sil_iou") is not None else ""
    wt_str = ""
    if info.get("watertight") is True:
        wt_str = " | WT"
    elif info.get("watertight") is False:
        wt_str = " | !WT"
    top = f"{'OK' if ok else 'FAIL'} | tris={info.get('tris', 0)}{iou_str}{wt_str}"
    if key == "base" or key == "prev" or key == "ckpt" or key.startswith("ckpt"):
        trunc = " [TRUNC]" if info.get("truncated") else ""
        sub = f"dir={'Y' if info.get('valid_directive') else 'N'} | {info.get('gen_s', 0):.1f}s ({info.get('gen_tokens', 0)} tok){trunc}"
        if info.get("changes"):
            sub += " | " + ",".join(f"{c[0]}:{c[1]}" for c in info["changes"])
    else:
        sub = f"objs={info.get('n_objects', 0)} | exec={info.get('exec_s', 0)}s"
    return top, sub, color


def _make_grid(
    records: list[dict[str, Any]],
    out_path: str,
    *,
    ckpt_label: str = "Checkpoint",
    compare_label: str = "Previous",
    has_prev: bool = False,
    view_px: int = 180,
) -> None:
    font_hdr = _load_font(15, bold=True)
    font_bold = _load_font(12, bold=True)
    font_sm = _load_font(12)

    pad = 14
    header_h = 36
    cell_hdr_h = 40
    pair_gap = 6
    cell_w = view_px * 2 + pair_gap
    col_gap = 16
    row_gap = 18
    row_h = cell_hdr_h + view_px + 8
    cols = ["Reference / Prompt", "Ground Truth", "Base Molmo3-4B"]
    col_keys = ["gt", "base"]
    if has_prev:
        cols.append(compare_label)
        col_keys.append("prev")
    cols.append(ckpt_label)
    col_keys.append("ckpt")

    total_w = pad * 2 + len(cols) * cell_w + (len(cols) - 1) * col_gap
    total_h = pad * 2 + header_h + len(records) * row_h + max(0, len(records) - 1) * row_gap
    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    for ci, title in enumerate(cols):
        cx = pad + ci * (cell_w + col_gap)
        fill = (219, 234, 254) if title == ckpt_label else (232, 236, 242)
        draw.rectangle([cx, pad, cx + cell_w, pad + header_h - 4], fill=fill, outline=(205, 212, 222))
        draw.text((cx + 10, pad + 7), title, fill=(25, 32, 44), font=font_hdr)

    for ri, rec in enumerate(records):
        ry = pad + header_h + ri * (row_h + row_gap)
        draw.rectangle([pad - 4, ry - 4, total_w - pad + 4, ry + row_h], fill=(250, 251, 253), outline=(220, 225, 232))

        # Col 0: Reference / Prompt
        cx0 = pad
        label0 = f"{ri + 1:02d}. {rec['id'][:28]} ({rec['kind']})"
        draw.text((cx0 + 2, ry + 2), label0, fill=(30, 41, 59), font=font_bold)
        ref_bytes = rec.get("_ref_bytes") or []
        if len(ref_bytes) >= 3:
            draw.text((cx0 + 2, ry + 20), f"ref az=45 / az=225 ({rec['category']})", fill=(82, 92, 108), font=font_sm)
            im_a = _composite_card(ref_bytes[0], view_px, CELL_BG)
            im_b = _composite_card(ref_bytes[2], view_px, CELL_BG)
            canvas.paste(im_a, (cx0, ry + cell_hdr_h))
            canvas.paste(im_b, (cx0 + view_px + pair_gap, ry + cell_hdr_h))
        else:
            draw.text((cx0 + 2, ry + 20), f"text prompt ({rec['category']})", fill=(82, 92, 108), font=font_sm)
            box_y = ry + cell_hdr_h
            draw.rectangle([cx0, box_y, cx0 + cell_w, box_y + view_px], fill=CELL_BG, outline=(205, 212, 222))
            prompt_body = (rec.get("obs_text") or "").strip().splitlines()[-1]
            for li, line in enumerate(textwrap.wrap(prompt_body, width=48)[:8]):
                draw.text((cx0 + 10, box_y + 12 + li * 18), line, fill=(30, 41, 59), font=font_sm)

        for ci, key in enumerate(col_keys, start=1):
            cx = pad + ci * (cell_w + col_gap)
            info = rec.get(key)
            top, sub, col = _format_cell_lines(key, info)
            _draw_cell(
                canvas,
                draw,
                cx=cx,
                ry=ry,
                cell_w=cell_w,
                view_px=view_px,
                pair_gap=pair_gap,
                cell_hdr_h=cell_hdr_h,
                top_line=top,
                sub_line=sub,
                top_color=col,
                info=info,
                empty_label="No Ground Truth (custom OOD prompt)" if key == "gt" else "Missing comparison entry",
                font_sm=font_sm,
                font_bold=font_bold,
            )

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    canvas.save(out_path)
    print(f"[preview] saved grid -> {out_path}", flush=True)


def _make_card(
    idx: int,
    rec: dict[str, Any],
    out_path: str,
    *,
    ckpt_label: str = "Checkpoint",
    compare_label: str = "Previous",
    has_prev: bool = False,
    view_px: int = 192,
) -> None:
    font_hdr = _load_font(15, bold=True)
    font_bold = _load_font(13, bold=True)
    font_sm = _load_font(12)

    has_before = rec.get("before") is not None
    cols: list[tuple[str, str]] = [("Reference / Prompt", "ref")]
    if has_before:
        cols.append(("Before Turn", "before"))
    cols.extend([("Ground Truth", "gt"), ("Base Molmo3-4B", "base")])
    if has_prev:
        cols.append((compare_label, "prev"))
    cols.append((ckpt_label, "ckpt"))

    pad = 14
    title_h = 30
    header_h = 34
    cell_hdr_h = 40
    pair_gap = 6
    cell_w = view_px * 2 + pair_gap
    col_gap = 14
    row_h = cell_hdr_h + view_px + 8

    total_w = pad * 2 + len(cols) * cell_w + (len(cols) - 1) * col_gap
    total_h = pad * 2 + title_h + header_h + row_h
    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    banner = f"[{idx:02d}] {rec['id']}  |  kind={rec['kind']}  |  category={rec['category']}  |  turn={rec['turn']}"
    draw.text((pad, pad + 2), banner, fill=(15, 23, 42), font=font_hdr)

    hy = pad + title_h
    for ci, (title, _) in enumerate(cols):
        cx = pad + ci * (cell_w + col_gap)
        fill = (219, 234, 254) if title == ckpt_label else (232, 236, 242)
        draw.rectangle([cx, hy, cx + cell_w, hy + header_h - 4], fill=fill, outline=(205, 212, 222))
        draw.text((cx + 10, hy + 6), title, fill=(25, 32, 44), font=font_hdr)

    ry = hy + header_h
    draw.rectangle([pad - 4, ry - 4, total_w - pad + 4, ry + row_h], fill=(250, 251, 253), outline=(220, 225, 232))

    for ci, (_, key) in enumerate(cols):
        cx = pad + ci * (cell_w + col_gap)
        if key == "ref":
            ref_bytes = rec.get("_ref_bytes") or []
            if len(ref_bytes) >= 3:
                draw.text((cx + 2, ry + 2), "Target reference views", fill=(30, 41, 59), font=font_bold)
                draw.text((cx + 2, ry + 20), "az=45 deg / az=225 deg", fill=(82, 92, 108), font=font_sm)
                canvas.paste(_composite_card(ref_bytes[0], view_px, CELL_BG), (cx, ry + cell_hdr_h))
                canvas.paste(_composite_card(ref_bytes[2], view_px, CELL_BG), (cx + view_px + pair_gap, ry + cell_hdr_h))
            else:
                draw.text((cx + 2, ry + 2), "Text-only task prompt", fill=(30, 41, 59), font=font_bold)
                draw.text((cx + 2, ry + 20), f"category={rec['category']}", fill=(82, 92, 108), font=font_sm)
                box_y = ry + cell_hdr_h
                draw.rectangle([cx, box_y, cx + cell_w, box_y + view_px], fill=CELL_BG, outline=(205, 212, 222))
                prompt_body = (rec.get("obs_text") or "").strip().splitlines()[-1]
                for li, line in enumerate(textwrap.wrap(prompt_body, width=50)[:9]):
                    draw.text((cx + 10, box_y + 12 + li * 18), line, fill=(30, 41, 59), font=font_sm)
        else:
            info = rec.get(key)
            top, sub, col = _format_cell_lines(key, info)
            _draw_cell(
                canvas,
                draw,
                cx=cx,
                ry=ry,
                cell_w=cell_w,
                view_px=view_px,
                pair_gap=pair_gap,
                cell_hdr_h=cell_hdr_h,
                top_line=top,
                sub_line=sub,
                top_color=col,
                info=info,
                empty_label="No Ground Truth (custom OOD prompt)" if key == "gt" else "Missing comparison entry",
                font_sm=font_sm,
                font_bold=font_bold,
            )

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    canvas.save(out_path)


def _to_webp_b64(src: Any, size: int = 320) -> str:
    im = _open_bytes_or_path(src)
    if im.mode not in ("RGBA", "RGB"):
        im = im.convert("RGBA")
    if im.size != (size, size):
        im = im.resize((size, size), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="WEBP", quality=90)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _views_b64(info: dict[str, Any] | None) -> dict[str, str]:
    if not info or not info.get("ok"):
        return {}
    out: dict[str, str] = {}
    for az, el in STD_VIEWS:
        p = os.path.join(info["out_dir"], view_name("color", az, el))
        if os.path.exists(p):
            out[str(az)] = _to_webp_b64(p)
    return out


def _build_html_preview(meta: dict[str, Any], records: list[dict[str, Any]], out_html: Path) -> None:
    payload_samples = []
    for idx, rec in enumerate(records, start=1):
        ref_bytes = rec.get("_ref_bytes") or []
        ref_views: dict[str, str] = {}
        for vi, (az, _) in enumerate(STD_VIEWS):
            if vi < len(ref_bytes):
                ref_views[str(az)] = _to_webp_b64(ref_bytes[vi])
        cur_code = _extract_current_program(rec.get("obs_text") or "")

        def _pack_col(info: dict[str, Any] | None) -> dict[str, Any] | None:
            if info is None:
                return None
            return {
                "ok": bool(info.get("ok")),
                "error": info.get("error"),
                "tris": info.get("tris", 0),
                "n_objects": info.get("n_objects", 0),
                "sil_iou": info.get("sil_iou"),
                "watertight": info.get("watertight"),
                "n_components": info.get("n_components"),
                "floating_parts": info.get("floating_parts"),
                "self_intersections": info.get("self_intersections"),
                "gen_s": info.get("gen_s"),
                "gen_tokens": info.get("gen_tokens"),
                "truncated": info.get("truncated"),
                "valid_directive": info.get("valid_directive"),
                "changes": info.get("changes"),
                "exec_code": info.get("exec_code") or "",
                "raw_reply": info.get("raw_reply") or "",
                "views": _views_b64(info),
            }

        payload_samples.append({
            "index": idx,
            "id": rec["id"],
            "kind": rec["kind"],
            "category": rec["category"],
            "turn": rec["turn"],
            "n_images": rec["n_images"],
            "prompt_tail": (rec.get("obs_text") or "").strip().splitlines()[-1],
            "obs_text": rec.get("obs_text") or "",
            "cur_code": cur_code,
            "target": rec.get("target") or "",
            "ref_views": ref_views,
            "before": _pack_col(rec.get("before")),
            "gt": _pack_col(rec.get("gt")),
            "base": _pack_col(rec.get("base")),
            "prev": _pack_col(rec.get("prev")),
            "ckpt": _pack_col(rec.get("ckpt")),
        })

    data_json = json.dumps({"meta": meta, "samples": payload_samples}, ensure_ascii=False)
    safe_json = data_json.replace("</", "<\\/")
    page_title = html.escape(f"Molmo3-4B {meta.get('ckpt_label', 'Checkpoint')} — Forma Demo Preview")

    html_doc = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{page_title}</title>
<style>
  :root {{
    --bg: #0f172a;
    --panel: #1e293b;
    --panel-2: #162032;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --ok: #22c55e;
    --fail: #ef4444;
    --warn: #f59e0b;
    --render-bg: #e2e5e9;
  }}
  body.light {{
    --bg: #f8fafc;
    --panel: #ffffff;
    --panel-2: #f1f5f9;
    --border: #cbd5e1;
    --text: #0f172a;
    --muted: #475569;
    --accent: #0284c7;
    --render-bg: #e2e5e9;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }}
  .layout {{
    display: grid;
    grid-template-columns: 290px minmax(0, 1fr);
    min-height: 100vh;
  }}
  @media (max-width: 900px) {{
    .layout {{ grid-template-columns: 1fr; }}
  }}
  aside {{
    border-right: 1px solid var(--border);
    background: var(--panel-2);
    padding: 16px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }}
  .brand {{ font-size: 16px; font-weight: 700; }}
  .submeta {{ font-size: 12px; color: var(--muted); }}
  .sample-list {{ display: flex; flex-direction: column; gap: 6px; }}
  .sample-btn {{
    text-align: left;
    background: var(--panel);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
    cursor: pointer;
    font-size: 13px;
    transition: border-color .15s, background .15s;
  }}
  .sample-btn.active {{
    border-color: var(--accent);
    box-shadow: 0 0 0 1px var(--accent);
  }}
  .sample-btn .row1 {{ display: flex; justify-content: space-between; align-items: center; gap: 6px; font-weight: 600; }}
  .sample-btn .row2 {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
  .dot {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; flex-shrink: 0; }}
  .dot.ok {{ background: var(--ok); }}
  .dot.fail {{ background: var(--fail); }}
  main {{ padding: 20px 24px; max-width: 1480px; }}
  .topbar {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 12px; margin-bottom: 16px; padding-bottom: 12px; border-bottom: 1px solid var(--border);
  }}
  .btn-group {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .pill {{
    background: var(--panel); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 10px; font-size: 12px; cursor: pointer;
  }}
  .pill.active {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
  .prompt-box {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px 14px; margin-bottom: 16px; font-size: 13px;
  }}
  .cards {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 14px;
    margin-bottom: 18px;
  }}
  .card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }}
  .card.ckpt {{ border-color: var(--accent); }}
  .card-title {{ display: flex; justify-content: space-between; align-items: center; font-weight: 700; font-size: 14px; }}
  .badges {{ display: flex; flex-wrap: wrap; gap: 5px; font-size: 11px; }}
  .badge {{
    padding: 2px 7px; border-radius: 999px; border: 1px solid var(--border);
    background: var(--panel-2); color: var(--text);
  }}
  .badge.ok {{ border-color: rgba(34,197,94,.5); color: var(--ok); }}
  .badge.fail {{ border-color: rgba(239,68,68,.5); color: var(--fail); }}
  .render-grid {{
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 6px;
  }}
  .render-grid.single {{ grid-template-columns: 1fr; }}
  .render-tile {{
    background: var(--render-bg);
    border-radius: 6px;
    overflow: hidden;
    position: relative;
    aspect-ratio: 1 / 1;
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  .render-tile img {{ width: 100%; height: 100%; object-fit: contain; display: block; }}
  .angle-lbl {{
    position: absolute; bottom: 4px; right: 6px;
    background: rgba(15,23,42,.65); color: #fff; font-size: 10px;
    padding: 1px 5px; border-radius: 4px;
  }}
  .err-box {{
    background: rgba(239,68,68,.08); border: 1px solid rgba(239,68,68,.35);
    color: var(--fail); border-radius: 6px; padding: 10px; font-size: 12px;
    font-family: Consolas, monospace; white-space: pre-wrap; word-break: break-word;
  }}
  .code-panel {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; overflow: hidden;
  }}
  .code-tabs {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 8px; padding: 10px 12px; background: var(--panel-2); border-bottom: 1px solid var(--border);
  }}
  pre {{
    margin: 0; padding: 14px; overflow-x: auto;
    font-family: Consolas, "Courier New", monospace; font-size: 13px; line-height: 1.5;
    white-space: pre-wrap; word-break: break-word;
  }}
</style>
</head>
<body>
<div class="layout">
  <aside>
    <div class="brand" id="brandTitle">Molmo3-4B Demo</div>
    <div class="submeta" id="metaBox"></div>
    <div class="sample-list" id="sampleList"></div>
  </aside>
  <main>
    <div class="topbar">
      <div>
        <h2 id="sampleTitle" style="margin:0; font-size:18px;"></h2>
        <div id="sampleSub" class="submeta"></div>
      </div>
      <div style="display:flex; flex-wrap:wrap; gap:10px; align-items:center;">
        <div class="btn-group" id="angleBtns"></div>
        <button class="pill" id="themeBtn">Light / Dark</button>
      </div>
    </div>
    <div class="prompt-box" id="promptBox"></div>
    <div class="cards" id="cards"></div>
    <div class="code-panel">
      <div class="code-tabs">
        <div class="btn-group" id="codeTabs"></div>
        <button class="pill" id="copyBtn">Copy code</button>
      </div>
      <pre id="codeView"></pre>
    </div>
  </main>
</div>
<script>
const DATA = {safe_json};
let curIdx = 0;
let curAngle = "all";
let curCodeTab = "ckpt_raw";

const ckptLabel = DATA.meta.ckpt_label || "Checkpoint";
const cmpLabel = DATA.meta.compare_label || "Previous";
const hasPrev = Boolean(DATA.meta.has_prev);

const angles = [
  ["all", "All 4 views"],
  ["45", "45°"],
  ["135", "135°"],
  ["225", "225°"],
  ["315", "315°"],
];
const codeTabDefs = [
  ["ckpt_raw", `${{ckptLabel}} Raw`],
  ["ckpt_exec", `${{ckptLabel}} Exec`],
  ...(hasPrev ? [["prev_raw", `${{cmpLabel}} Raw`]] : []),
  ["target", "Ground Truth"],
  ["base_raw", "Base 4B Raw"],
];

function esc(s) {{
  return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}}

function renderSidebar() {{
  const m = DATA.meta;
  const s = m.summary || {{}};
  document.getElementById("brandTitle").textContent = `Molmo3-4B • ${{ckptLabel}}`;
  let metaHtml =
    `Adapter diff: <b>${{m.adapter_logit_diff_max}}</b><br>` +
    `<b>${{esc(ckptLabel)}}</b> OK: <b>${{s.ckpt_ok_count}}/${{s.n_total}}</b> | IoU: <b>${{s.ckpt_mean_iou_ok ?? "n/a"}}</b><br>`;
  if (hasPrev) {{
    metaHtml += `<b>${{esc(cmpLabel)}}</b> OK: <b>${{s.prev_ok_count}}/${{s.n_total}}</b> | IoU: <b>${{s.prev_mean_iou_ok ?? "n/a"}}</b><br>`;
  }}
  metaHtml += `Base OK: <b>${{s.base_ok_count}}/${{s.n_total}}</b> | IoU: <b>${{s.base_mean_iou_ok ?? "n/a"}}</b>`;
  document.getElementById("metaBox").innerHTML = metaHtml;
  const box = document.getElementById("sampleList");
  box.innerHTML = "";
  DATA.samples.forEach((smp, i) => {{
    const btn = document.createElement("button");
    btn.className = "sample-btn" + (i === curIdx ? " active" : "");
    const ok = smp.ckpt && smp.ckpt.ok;
    const iou = smp.ckpt && smp.ckpt.sil_iou != null ? `IoU ${{smp.ckpt.sil_iou.toFixed(2)}}` : (ok ? "OK" : "FAIL");
    const prevStr = hasPrev && smp.prev ? ` (trước: ${{smp.prev.sil_iou != null ? smp.prev.sil_iou.toFixed(2) : (smp.prev.ok ? "OK" : "FAIL")}})` : "";
    btn.innerHTML =
      `<div class="row1"><span>${{String(smp.index).padStart(2,"0")}}. ${{esc(smp.id)}}</span><span class="dot ${{ok ? "ok" : "fail"}}"></span></div>` +
      `<div class="row2">${{esc(smp.kind)}} • ${{esc(smp.category)}} • ${{iou}}${{prevStr}}</div>`;
    btn.onclick = () => {{ curIdx = i; renderAll(); }};
    box.appendChild(btn);
  }});
}}

function renderAngles() {{
  const box = document.getElementById("angleBtns");
  box.innerHTML = "";
  angles.forEach(([k, lbl]) => {{
    const b = document.createElement("button");
    b.className = "pill" + (curAngle === k ? " active" : "");
    b.textContent = lbl;
    b.onclick = () => {{ curAngle = k; renderMain(); }};
    box.appendChild(b);
  }});
}}

function viewsHtml(views) {{
  const keys = curAngle === "all" ? ["45", "135", "225", "315"] : [curAngle];
  const single = keys.length === 1 ? " single" : "";
  const tiles = keys.map(k => views && views[k]
    ? `<div class="render-tile"><img src="${{views[k]}}" alt="az=${{k}}" /><span class="angle-lbl">${{k}}°</span></div>`
    : `<div class="render-tile"><span class="submeta">n/a</span><span class="angle-lbl">${{k}}°</span></div>`
  ).join("");
  return `<div class="render-grid${{single}}">${{tiles}}</div>`;
}}

function renderColCard(title, col, isCkpt) {{
  if (!col) return "";
  const badges = [];
  badges.push(`<span class="badge ${{col.ok ? "ok" : "fail"}}">${{col.ok ? "OK" : "FAIL"}}</span>`);
  if (col.tris != null) badges.push(`<span class="badge">tris: ${{col.tris}}</span>`);
  if (col.n_objects != null) badges.push(`<span class="badge">parts: ${{col.n_objects}}</span>`);
  if (col.sil_iou != null) badges.push(`<span class="badge ok">IoU: ${{col.sil_iou.toFixed(3)}}</span>`);
  if (col.watertight === true) badges.push(`<span class="badge ok">Watertight</span>`);
  if (col.watertight === false) badges.push(`<span class="badge">Non-WT (comp=${{col.n_components ?? "?"}}, float=${{col.floating_parts ?? "?"}})</span>`);
  if (col.self_intersections > 0) badges.push(`<span class="badge">self-int: ${{col.self_intersections}}</span>`);
  if (col.gen_tokens != null) badges.push(`<span class="badge">${{col.gen_tokens}} tok (${{col.gen_s}}s)${{col.truncated ? " TRUNC" : ""}}</span>`);
  const body = col.ok ? viewsHtml(col.views) : `<div class="err-box">${{esc(col.error || "Render/Execution failed")}}</div>`;
  return `<div class="card${{isCkpt ? " ckpt" : ""}}"><div class="card-title"><span>${{esc(title)}}</span></div><div class="badges">${{badges.join("")}}</div>${{body}}</div>`;
}}

function renderCode() {{
  const smp = DATA.samples[curIdx];
  const tabs = document.getElementById("codeTabs");
  tabs.innerHTML = "";
  codeTabDefs.forEach(([k, lbl]) => {{
    const b = document.createElement("button");
    b.className = "pill" + (curCodeTab === k ? " active" : "");
    b.textContent = lbl;
    b.onclick = () => {{ curCodeTab = k; renderCode(); }};
    tabs.appendChild(b);
  }});
  let txt = "";
  if (curCodeTab === "ckpt_raw") txt = smp.ckpt?.raw_reply || "";
  else if (curCodeTab === "ckpt_exec") txt = smp.ckpt?.exec_code || "";
  else if (curCodeTab === "prev_raw") txt = smp.prev?.raw_reply || "";
  else if (curCodeTab === "target") txt = smp.target || "(No Ground Truth for OOD custom prompt)";
  else txt = smp.base?.raw_reply || "";
  document.getElementById("codeView").textContent = txt;
}}

function renderMain() {{
  renderAngles();
  const smp = DATA.samples[curIdx];
  document.getElementById("sampleTitle").textContent = `${{String(smp.index).padStart(2,"0")}}. ${{smp.id}}`;
  document.getElementById("sampleSub").textContent = `kind=${{smp.kind}} • category=${{smp.category}} • turn=${{smp.turn}} • input_images=${{smp.n_images}}`;
  document.getElementById("promptBox").innerHTML = `<b>Prompt / Task:</b> ${{esc(smp.prompt_tail)}}`;

  let htmlCards = "";
  if (Object.keys(smp.ref_views || {{}}).length > 0) {{
    htmlCards += `<div class="card"><div class="card-title"><span>Reference Views</span></div><div class="badges"><span class="badge">${{smp.n_images}} input imgs</span></div>${{viewsHtml(smp.ref_views)}}</div>`;
  }}
  if (smp.before) htmlCards += renderColCard("Before Turn (Current Program)", smp.before, false);
  if (smp.gt) htmlCards += renderColCard("Ground Truth", smp.gt, false);
  htmlCards += renderColCard("Base Molmo3-4B (Untrained)", smp.base, false);
  if (hasPrev && smp.prev) htmlCards += renderColCard(`${{cmpLabel}}`, smp.prev, false);
  htmlCards += renderColCard(`${{ckptLabel}} (LoRA SFT)`, smp.ckpt, true);
  document.getElementById("cards").innerHTML = htmlCards;
  renderCode();
}}

function renderAll() {{
  renderSidebar();
  renderMain();
}}

document.getElementById("themeBtn").onclick = () => document.body.classList.toggle("light");
document.getElementById("copyBtn").onclick = () => {{
  navigator.clipboard?.writeText(document.getElementById("codeView").textContent || "");
}};
renderAll();
</script>
</body>
</html>"""
    out_html.write_text(html_doc, encoding="utf-8")
    print(f"[preview] saved interactive HTML -> {out_html}", flush=True)


def _detect_ckpt_key(gen_data: dict[str, Any]) -> str:
    if gen_data.get("ckpt_key"):
        return str(gen_data["ckpt_key"])
    samples = gen_data.get("samples") or []
    if samples:
        for k in samples[0]:
            if k.startswith("ckpt"):
                return k
    return "ckpt316"


def _derive_ckpt_label(gen_data: dict[str, Any], ckpt_key: str) -> str:
    ad = str(gen_data.get("adapter_dir") or "").rstrip("/\\")
    base = os.path.basename(ad)
    m = re.fullmatch(r"checkpoint-(\d+)", base)
    if m:
        return f"Checkpoint-{m.group(1)}"
    m2 = re.fullmatch(r"ckpt(\d+)", ckpt_key)
    if m2:
        return f"Checkpoint-{m2.group(1)}"
    return ckpt_key


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gen-json", default=str(ROOT / "results" / "demo_molmo3_ckpt316" / "demo_gen.json"))
    ap.add_argument("--data-dir", default=str(PT / "data" / "datasets" / "forma"))
    ap.add_argument("--out", default=str(ROOT / "results" / "demo_molmo3_ckpt316"))
    ap.add_argument("--render-res", type=int, default=384)
    ap.add_argument("--ckpt-key", default="")
    ap.add_argument("--ckpt-label", default="")
    ap.add_argument("--compare-json", default="")
    ap.add_argument("--compare-label", default="Checkpoint-316")
    a = ap.parse_args()

    import pyarrow.parquet as pq

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    gen_data = json.loads(Path(a.gen_json).read_text(encoding="utf-8"))
    gen_samples = gen_data["samples"]
    ckpt_key = a.ckpt_key or _detect_ckpt_key(gen_data)
    ckpt_label = a.ckpt_label or _derive_ckpt_label(gen_data, ckpt_key)

    prev_by_id: dict[str, dict[str, Any]] = {}
    has_prev = bool(a.compare_json)
    if a.compare_json:
        cmp_data = json.loads(Path(a.compare_json).read_text(encoding="utf-8"))
        cmp_key = (cmp_data.get("meta") or {}).get("ckpt_key")
        for ps in cmp_data.get("samples") or []:
            k = cmp_key if (cmp_key and cmp_key in ps) else (
                "ckpt" if "ckpt" in ps else next((x for x in ps if x.startswith("ckpt")), "")
            )
            if k and ps.get(k):
                prev_by_id[str(ps["id"])] = ps[k]

    # Load raw image bytes for held-out val rows
    want_ids = {s["id"] for s in gen_samples}
    img_map: dict[str, list[bytes]] = {}
    for pf in sorted(glob.glob(os.path.join(a.data_dir, "*.parquet"))):
        tbl = pq.read_table(pf, columns=["id", "img_bytes"])
        for r in tbl.to_pylist():
            rid = str(r["id"])
            if rid in want_ids and rid not in img_map:
                img_map[rid] = [bytes(b) for b in (r.get("img_bytes") or [])]

    records: list[dict[str, Any]] = []
    for idx, s in enumerate(gen_samples, start=1):
        sid = str(s["id"])
        kind = str(s.get("kind") or "")
        raw_imgs = img_map.get(sid, [])
        sample_dir = out_dir / "renders" / re.sub(r"[^A-Za-z0-9_.-]", "_", sid)
        ref_views = raw_imgs[:4] if len(raw_imgs) >= 4 else None

        before_info = None
        if kind in ("add", "fix"):
            cur_code = _extract_current_program(s.get("obs_text") or "")
            before_info = _run_and_measure(
                key=f"{sid}_before",
                code=cur_code,
                out_dir=str(sample_dir / "before"),
                render_res=a.render_res,
                ref_imgs=ref_views,
            )

        gt_info = None
        if kind != "custom_text" and (s.get("target") or "").strip():
            gt_code, gt_meta = _build_exec_program(s, s["target"])
            gt_info = _run_and_measure(
                key=f"{sid}_gt",
                code=gt_code,
                out_dir=str(sample_dir / "gt"),
                render_res=a.render_res,
                ref_imgs=ref_views,
            )
            gt_info.update(gt_meta)

        if ref_views is None and gt_info and gt_info.get("ok"):
            eval_refs = [os.path.join(gt_info["out_dir"], view_name("color", az, el)) for az, el in STD_VIEWS]
            iou_target = "sil_iou_vs_gt"
            gt_info["sil_iou"] = 1.0
        elif ref_views is not None:
            eval_refs = ref_views
            iou_target = "sil_iou_vs_ref"
        else:
            eval_refs = None
            iou_target = "none"

        base_raw = s["base"]["raw_reply"]
        base_code, base_meta = _build_exec_program(s, base_raw)
        base_info = _run_and_measure(
            key=f"{sid}_base",
            code=base_code,
            out_dir=str(sample_dir / "base"),
            render_res=a.render_res,
            ref_imgs=eval_refs,
        )
        base_info.update(base_meta)
        base_info.update(
            {
                "raw_reply": base_raw,
                "gen_s": s["base"]["gen_s"],
                "gen_tokens": s["base"]["gen_tokens"],
                "truncated": s["base"].get("truncated", False),
                "valid_directive": s["base"]["valid_directive"],
            }
        )

        ckpt_entry = s.get(ckpt_key) or s.get("ckpt316") or next(
            (v for k, v in s.items() if k.startswith("ckpt") and isinstance(v, dict)), None
        )
        if ckpt_entry is None:
            raise KeyError(f"Missing checkpoint generation entry (expected '{ckpt_key}') in sample {sid}")
        ckpt_raw = ckpt_entry["raw_reply"]
        ckpt_code, ckpt_meta = _build_exec_program(s, ckpt_raw)
        ckpt_info = _run_and_measure(
            key=f"{sid}_{ckpt_key}",
            code=ckpt_code,
            out_dir=str(sample_dir / ckpt_key),
            render_res=a.render_res,
            ref_imgs=eval_refs,
        )
        ckpt_info.update(ckpt_meta)
        ckpt_info.update(
            {
                "raw_reply": ckpt_raw,
                "gen_s": ckpt_entry["gen_s"],
                "gen_tokens": ckpt_entry["gen_tokens"],
                "truncated": ckpt_entry.get("truncated", False),
                "valid_directive": ckpt_entry["valid_directive"],
            }
        )

        print(
            f"[{idx:02d}/{len(gen_samples)}] {sid} ({kind}): "
            f"GT={gt_info['ok'] if gt_info else 'none'} | "
            f"Base(ok={base_info['ok']}, tris={base_info['tris']}, iou={base_info['sil_iou']}) | "
            f"{ckpt_label}(ok={ckpt_info['ok']}, tris={ckpt_info['tris']}, iou={ckpt_info['sil_iou']}, wt={ckpt_info['watertight']})",
            flush=True,
        )

        rec = {
            "index": idx,
            "id": sid,
            "task": s.get("task", ""),
            "category": s.get("category", ""),
            "kind": kind,
            "turn": int(s.get("turn", 0)),
            "n_images": len(raw_imgs),
            "iou_target": iou_target,
            "obs_text": s.get("obs_text") or "",
            "target": s.get("target") or "",
            "before": before_info,
            "gt": gt_info,
            "base": base_info,
            "prev": prev_by_id.get(sid) if has_prev else None,
            "ckpt": ckpt_info,
            "_ref_bytes": raw_imgs,
        }
        records.append(rec)

    cards_dir = out_dir / "cards"
    cards_dir.mkdir(parents=True, exist_ok=True)
    for rec in records:
        safe_id = re.sub(r"[^A-Za-z0-9_.-]", "_", rec["id"])
        card_path = cards_dir / f"{rec['index']:02d}_{safe_id}.png"
        _make_card(
            rec["index"],
            rec,
            str(card_path),
            ckpt_label=ckpt_label,
            compare_label=a.compare_label,
            has_prev=has_prev,
        )

    _make_grid(
        records,
        str(out_dir / "demo_grid.png"),
        ckpt_label=ckpt_label,
        compare_label=a.compare_label,
        has_prev=has_prev,
    )

    def _agg(col: str) -> dict[str, Any]:
        vals = [r[col] for r in records if r.get(col) is not None]
        ok_n = sum(1 for v in vals if v.get("ok"))
        dir_n = sum(1 for v in vals if v.get("valid_directive"))
        wt_n = sum(1 for v in vals if v.get("watertight") is True)
        ious = [v["sil_iou"] for v in vals if v.get("sil_iou") is not None]
        toks = [v["gen_tokens"] for v in vals if v.get("gen_tokens") is not None]
        return {
            "ok_count": ok_n,
            "valid_directive_count": dir_n,
            "watertight_count": wt_n,
            "mean_iou_ok": round(sum(ious) / len(ious), 4) if ious else None,
            "avg_tokens": round(sum(toks) / max(1, len(toks)), 1),
        }

    b_agg = _agg("base")
    c_agg = _agg("ckpt")
    summary_stats = {
        "n_total": len(records),
        "gt_ok_count": sum(1 for r in records if r["gt"] and r["gt"]["ok"]),
        "gt_eval_count": sum(1 for r in records if r["gt"] is not None),
        "base_ok_count": b_agg["ok_count"],
        "base_valid_directive_count": b_agg["valid_directive_count"],
        "base_watertight_count": b_agg["watertight_count"],
        "base_mean_iou_ok": b_agg["mean_iou_ok"],
        "base_avg_tokens": b_agg["avg_tokens"],
        "ckpt_ok_count": c_agg["ok_count"],
        "ckpt_valid_directive_count": c_agg["valid_directive_count"],
        "ckpt_watertight_count": c_agg["watertight_count"],
        "ckpt_mean_iou_ok": c_agg["mean_iou_ok"],
        "ckpt_avg_tokens": c_agg["avg_tokens"],
    }
    if has_prev:
        p_agg = _agg("prev")
        summary_stats.update(
            {
                "prev_ok_count": p_agg["ok_count"],
                "prev_valid_directive_count": p_agg["valid_directive_count"],
                "prev_watertight_count": p_agg["watertight_count"],
                "prev_mean_iou_ok": p_agg["mean_iou_ok"],
                "prev_avg_tokens": p_agg["avg_tokens"],
            }
        )

    meta = {
        "model": gen_data["model"],
        "adapter_dir": gen_data["adapter_dir"],
        "ckpt_key": ckpt_key,
        "ckpt_label": ckpt_label,
        "compare_label": a.compare_label if has_prev else "",
        "has_prev": has_prev,
        "adapter_logit_diff_max": gen_data["adapter_logit_diff_max"],
        "lora_module_count": gen_data["lora_module_count"],
        "lora_param_count": gen_data["lora_param_count"],
        "peak_vram_per_gpu_gb": gen_data["peak_vram_per_gpu_gb"],
        "max_new_tokens": gen_data["max_new_tokens"],
        "summary": summary_stats,
    }

    _build_html_preview(meta, records, out_dir / "preview.html")

    for rec in records:
        rec.pop("_ref_bytes", None)
    res_json = out_dir / "demo_result.json"
    res_json.write_text(json.dumps({"meta": meta, "samples": records}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[preview] saved demo_result.json -> {res_json}", flush=True)
    print(json.dumps(summary_stats, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
