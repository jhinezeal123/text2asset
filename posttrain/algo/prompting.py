"""Định dạng prompt, tải ảnh và trích mã Forma-Pipe sạch cho Molmo3 SFT / RL / inference."""
from __future__ import annotations

import re

from PIL import Image

from models.molmo3 import (  # noqa: E402
    DEFAULT_IMG_SIZE,
    _is_molmo3_processor,
    normalize_messages_for_molmo3,
    turn_end_token,
)

IMG_SIZE = DEFAULT_IMG_SIZE


# SFT (sft_gpu.SFTCollator) LUÔN ghi tên ảnh theo IMG_NAMES của 3DCodeData, bất kể nguồn ảnh thật → giữ nguyên ở đây
SFT_VIEW_NAMES = ["Image_005.png", "Image_015.png", "Image_025.png", "Image_035.png"]


def build_user_prompt(view_names: list[str], lang: str = "forma") -> str:
    """Tạo user prompt chuẩn từ số lượng/tên ảnh tham chiếu cho Forma-Pipe."""
    n = len(view_names)
    names = SFT_VIEW_NAMES[:n] if n <= len(SFT_VIEW_NAMES) else [v.replace(".webp", ".png") for v in view_names]
    vlist = ", ".join(names)
    return ("Reconstruct the object shown in the following reference image(s) as a Forma-Pipe program. "
            f"Treat all images as views of the SAME object.\n\n[reference images: {vlist}]")


def system_prompt(base: str, with_lib: bool = False) -> str:
    return base


def make_msgs(sys_text: str, view_names: list[str], n_images: int, extra_user: str = "", lang: str = "forma"):
    u = [{"type": "image"}] * n_images + [{"type": "text", "text": build_user_prompt(view_names, lang) + extra_user}]
    return [{"role": "system", "content": [{"type": "text", "text": sys_text}]}, {"role": "user", "content": u}]


def render_template(processor, msgs, add_generation_prompt=True) -> str:
    if _is_molmo3_processor(processor):
        norm_msgs = normalize_messages_for_molmo3(msgs)
        s = processor.apply_chat_template(norm_msgs, add_generation_prompt=add_generation_prompt, tokenize=False)
        if not add_generation_prompt and norm_msgs and norm_msgs[-1].get("role") == "assistant":
            # Upstream omits the closing token of the last assistant turn; always end with the turn terminator
            # (`<|im_end|>`), not `eos_token`, which may equal pad and would then be masked out of the labels.
            end_tok = turn_end_token(processor.tokenizer)
            s = s.rstrip()
            if not s.endswith(end_tok):
                s = s + end_tok
        return s
    try:
        s = processor.apply_chat_template(msgs, add_generation_prompt=add_generation_prompt, enable_thinking=False,
                                          tokenize=False)
    except TypeError:
        s = processor.apply_chat_template(msgs, add_generation_prompt=add_generation_prompt, tokenize=False)
    return s if add_generation_prompt else s.strip()


def configure_vision_processor(processor, img_tokens: int = 280, max_crops: int | None = None):
    if _is_molmo3_processor(processor):
        processor.max_crops = int(max_crops) if max_crops is not None else (1 if int(img_tokens) <= 450 else 4)
        return
    ip = getattr(processor, "image_processor", None)
    if ip is None:
        return
    if hasattr(ip, "max_soft_tokens"):
        ip.max_soft_tokens = img_tokens
        return
    min_px, max_px = 128 * 32 * 32, 256 * 32 * 32
    sz = getattr(ip, "size", None)
    if isinstance(sz, dict):
        ip.size = {"shortest_edge": min_px, "longest_edge": max_px}
    elif sz is not None and hasattr(sz, "longest_edge"):
        sz.shortest_edge, sz.longest_edge = min_px, max_px
    if getattr(ip, "min_pixels", None) is not None:
        ip.min_pixels = min_px
    if getattr(ip, "max_pixels", None) is not None:
        ip.max_pixels = max_px


def load_images(paths: list[str], size: int = IMG_SIZE, bg=None) -> list[Image.Image]:
    """Mặc định GIỐNG HỆT SFT/eval (prep_sft_v2.encode_webp_pil, eval_adapter): im.convert("RGB") rồi resize 448.
    Với PNG RGBA của Blender (film_transparent) thao tác này bỏ kênh alpha → nền ĐEN; ảnh ref lúc SFT phần lớn là
    nền đen như vậy. Chỉ truyền bg=(r,g,b) khi cố ý ghép nền khác (sẽ lệch phân phối SFT)."""
    out = []
    for p in paths:
        with Image.open(p) as im:
            if bg is not None and im.mode in ("RGBA", "LA"):
                rgba = im.convert("RGBA")
                rgb = Image.new("RGB", im.size, bg)
                rgb.paste(rgba, mask=rgba.split()[-1])
            else:
                rgb = im.convert("RGB")
        out.append(rgb.resize((size, size), Image.Resampling.LANCZOS) if rgb.size != (size, size) else rgb)
    return out


def clean_code(text: str) -> str:
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    if "<channel|>" in text:
        text = text.rsplit("<channel|>", 1)[1]
    blocks = re.findall(r"```(?:python|py|forma)?\s*\n(.*?)```", text, flags=re.S)
    if blocks:
        return max(blocks, key=len).strip() + "\n"
    text = re.sub(r"^\s*```(?:python|py|forma)?\s*\n", "", text)
    text = re.sub(r"\n```\s*$", "", text)
    return text.strip() + "\n"
