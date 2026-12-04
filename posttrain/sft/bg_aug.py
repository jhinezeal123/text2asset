"""Đổi nền + biến đổi ảnh tham chiếu (SFT v3, RL, eval độ bền theo nền). Chỉ cần PIL + numpy.

Vấn đề ở v2: ảnh render RGBA (film_transparent) bị `convert("RGB")` → mất alpha → gần như toàn bộ ảnh ref là nền ĐEN.
Ảnh do mô hình sinh ảnh tạo (đầu vào thật) thường nền trắng/xám có bóng đổ → model bị lệch theo nền.

API chính:
  legacy_rgb(rgba)                     tái tạo ĐÚNG cách v2 (bỏ alpha) — dùng làm mốc "black" khi đo độ lệch
  composite(rgba, bg)                  ghép alpha thẳng (straight alpha của PNG Blender) lên nền
  make_background(kind, size, rng)     nền theo loại: black/white/grey/gradient_shadow/solid_color/texture
  fixed_variant(views, kind, seed)     eval: cùng object, chỉ đổi nền (không biến đổi gì khác)
  augment_views(views, rng, ...)       train: nền ngẫu nhiên theo phân bố + khung hình + quang học
`views` là list ảnh PIL RGBA (hoặc đường dẫn) của cùng một object (thường 4 góc).
"""
from __future__ import annotations

import colorsys
import io
import random
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

OUT_SIZE = 448
BG_KINDS = ("black", "white", "grey", "gradient_shadow", "solid_color", "texture")
# Phân bố nền khi train (nghiêng về đầu vào thật: ảnh AI sinh nền sáng). Giữ 10% đen để không lệch ngược.
TRAIN_MIX = {"white": 0.30, "grey": 0.20, "gradient_shadow": 0.20, "solid_color": 0.10, "texture": 0.10,
             "black": 0.10}
# Các nền dùng khi đo độ bền (eval)
EVAL_KINDS = ("black", "white", "grey", "gradient_shadow", "texture")


# ------------------------------------------------------------------------------------------------ cơ bản
def to_rgba(x) -> Image.Image:
    if isinstance(x, Image.Image):
        return x.convert("RGBA")
    if isinstance(x, (bytes, bytearray, memoryview)):
        with Image.open(io.BytesIO(x)) as im:
            return im.convert("RGBA")
    with Image.open(x) as im:
        return im.convert("RGBA")


def legacy_rgb(rgba: Image.Image) -> Image.Image:
    """Đúng như prep_sft_v2.encode_webp_pil / eval_adapter: bỏ alpha (pixel trong suốt của Blender = đen)."""
    return rgba.convert("RGB")


def composite(rgba: Image.Image, bg: Image.Image) -> Image.Image:
    """out = fg·a + bg·(1−a). PNG của Blender lưu straight alpha nên viền khử răng cưa hoà đúng vào nền."""
    if bg.size != rgba.size:
        bg = bg.resize(rgba.size, Image.Resampling.BILINEAR)
    fg = np.asarray(rgba, dtype=np.float32) / 255.0
    b = np.asarray(bg.convert("RGB"), dtype=np.float32) / 255.0
    a = fg[..., 3:4]
    out = fg[..., :3] * a + b * (1.0 - a)
    return Image.fromarray(np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB")


def _alpha(rgba: Image.Image) -> np.ndarray:
    return np.asarray(rgba.getchannel("A"), dtype=np.float32) / 255.0


# ------------------------------------------------------------------------------------------------ nền
def _solid(size, rgb):
    return Image.new("RGB", (size, size), tuple(int(c) for c in rgb))


def _grey_level(rng, lo, hi):
    v = rng.uniform(lo, hi)
    tint = [rng.uniform(-4, 4) for _ in range(3)]  # ám màu rất nhẹ như ảnh thật
    return [min(255, max(0, v + t)) for t in tint]


def _vertical_gradient(size, top, bottom):
    t = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None, None]
    img = np.asarray(top, np.float32)[None, None] * (1 - t) + np.asarray(bottom, np.float32)[None, None] * t
    return np.repeat(img, size, axis=1)


def _vignette(arr, strength):
    s = arr.shape[0]
    y, x = np.mgrid[0:s, 0:s].astype(np.float32) / (s - 1) - 0.5
    r = np.sqrt(x * x + y * y) / 0.7071
    return arr * (1.0 - strength * r[..., None] ** 2)


def _value_noise(size, rng, cells):
    g = np.asarray([[rng.random() for _ in range(cells + 1)] for _ in range(cells + 1)], np.float32)
    im = Image.fromarray((g * 255).astype(np.uint8), "L").resize((size, size), Image.Resampling.BICUBIC)
    return np.asarray(im, np.float32) / 255.0


def make_background(kind: str, size: int, rng: random.Random) -> Image.Image:
    if kind == "black":
        return _solid(size, (0, 0, 0))
    if kind == "white":
        return _solid(size, _grey_level(rng, 240, 255))
    if kind == "grey":
        return _solid(size, _grey_level(rng, 120, 225))
    if kind == "gradient_shadow":  # bóng đổ thêm sau, khi đã biết vị trí object
        top = _grey_level(rng, 215, 252)
        bottom = [c - rng.uniform(15, 55) for c in top]
        arr = _vignette(_vertical_gradient(size, top, bottom), rng.uniform(0.0, 0.25))
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    if kind == "solid_color":
        h, s, v = rng.random(), rng.uniform(0.1, 0.6), rng.uniform(0.3, 0.95)
        return _solid(size, [c * 255 for c in colorsys.hsv_to_rgb(h, s, v)])
    if kind == "texture":
        base = np.asarray(_grey_level(rng, 120, 230), np.float32)
        h, s = rng.random(), rng.uniform(0.0, 0.35)
        tint = np.asarray(colorsys.hsv_to_rgb(h, s, 1.0), np.float32)
        n = 0.6 * _value_noise(size, rng, rng.choice([3, 5, 8])) + 0.4 * _value_noise(size, rng, rng.choice([16, 32]))
        amp = rng.uniform(25, 60)
        arr = base[None, None] * tint[None, None] + (n[..., None] - 0.5) * amp
        if rng.random() < 0.3:  # ô gạch mờ
            cell = rng.choice([32, 48, 64])
            yy, xx = np.mgrid[0:size, 0:size]
            chk = (((yy // cell) + (xx // cell)) % 2).astype(np.float32)[..., None]
            arr = arr + (chk - 0.5) * rng.uniform(8, 20)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
        return img.filter(ImageFilter.GaussianBlur(rng.uniform(0.0, 1.5)))
    raise ValueError(f"loại nền không hợp lệ: {kind}")


def add_ground_shadow(bg: Image.Image, rgba: Image.Image, rng: random.Random, opacity=None) -> Image.Image:
    """Bóng mờ hình elip dưới đáy object (kiểu ảnh sản phẩm / ảnh AI sinh)."""
    a = _alpha(rgba)
    ys, xs = np.nonzero(a > 0.5)
    if len(ys) == 0:
        return bg
    s = bg.size[0]
    x0, x1, y1 = int(xs.min()), int(xs.max()), int(ys.max())  # số Python thuần: PIL mới từ chối scalar numpy
    cx, w = (x0 + x1) / 2.0, max(8.0, (x1 - x0) * rng.uniform(0.55, 0.9))
    h = float(max(4.0, w * rng.uniform(0.12, 0.25)))
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    d = ((xx - cx) / (w / 2)) ** 2 + ((yy - (y1 - h * 0.15)) / (h / 2)) ** 2
    m = np.clip(1.0 - d, 0.0, 1.0)
    m_img = Image.fromarray((m * 255).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(float(max(2.0, h * 0.4))))
    m = np.asarray(m_img, np.float32)[..., None] / 255.0
    op = rng.uniform(0.25, 0.55) if opacity is None else opacity
    arr = np.asarray(bg, np.float32) * (1.0 - op * m)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


# ------------------------------------------------------------------------------------------------ khung hình & quang học
def reframe(rgba: Image.Image, scale: float, dx: float, dy: float, size: int) -> Image.Image:
    """Thu nhỏ object (scale ≤ 1) và dịch tâm (dx, dy theo tỉ lệ khung). Không bao giờ cắt object."""
    src = rgba.resize((size, size), Image.Resampling.LANCZOS) if rgba.size != (size, size) else rgba
    if scale >= 0.999 and abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return src
    n = max(8, int(round(size * scale)))
    small = src.resize((n, n), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    free = size - n
    x = int(round(free / 2 + dx * free / 2))
    y = int(round(free / 2 + dy * free / 2))
    canvas.paste(small, (max(0, min(free, x)), max(0, min(free, y))))
    return canvas


def photometric(img: Image.Image, rng: random.Random) -> Image.Image:
    if rng.random() < 0.5:
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.9, 1.1))
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.9, 1.1))
        img = ImageEnhance.Color(img).enhance(rng.uniform(0.85, 1.15))
    if rng.random() < 0.15:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
    if rng.random() < 0.2:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=rng.randint(60, 90))
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
    return img


# ------------------------------------------------------------------------------------------------ API mức cao
@dataclass
class AugConfig:
    mix: dict = field(default_factory=lambda: dict(TRAIN_MIX))
    shared_bg_prob: float = 0.8        # cùng một nền cho cả 4 góc (giống ảnh multi-view AI sinh)
    shadow_prob_gradient: float = 0.85  # nền gradient thường có bóng đổ
    shadow_prob_other: float = 0.15     # trắng/xám thỉnh thoảng có bóng
    scale_range: tuple = (0.7, 1.0)
    max_offset: float = 0.6             # tỉ lệ khoảng trống còn lại được phép dịch
    reframe_prob: float = 0.7
    photometric: bool = True
    size: int = OUT_SIZE


def _pick(mix: dict, rng: random.Random) -> str:
    kinds, w = zip(*mix.items())
    return rng.choices(kinds, weights=w)[0]


def _shadow_prob(kind, cfg):
    if kind == "gradient_shadow":
        return cfg.shadow_prob_gradient
    if kind in ("white", "grey", "texture"):
        return cfg.shadow_prob_other
    return 0.0


def augment_views(views, rng: random.Random, cfg: AugConfig | None = None) -> tuple[list[Image.Image], dict]:
    """Train: trả về (ảnh RGB size×size, thông tin đã áp dụng). Nền đen ở đây ghép alpha chuẩn (không phải legacy)."""
    cfg = cfg or AugConfig()
    rgbas = [to_rgba(v) for v in views]
    shared = rng.random() < cfg.shared_bg_prob
    kind0 = _pick(cfg.mix, rng)
    bg0 = make_background(kind0, cfg.size, rng)
    if rng.random() < cfg.reframe_prob:
        sc = rng.uniform(*cfg.scale_range)
        off = (rng.uniform(-cfg.max_offset, cfg.max_offset), rng.uniform(-cfg.max_offset, cfg.max_offset))
    else:
        sc, off = 1.0, (0.0, 0.0)
    shadow = rng.random() < _shadow_prob(kind0, cfg)
    out, kinds = [], []
    for rgba in rgbas:
        kind, bg, sh = kind0, bg0, shadow
        if not shared:
            kind = _pick(cfg.mix, rng)
            bg = make_background(kind, cfg.size, rng)
            sh = rng.random() < _shadow_prob(kind, cfg)
        fr = reframe(rgba, sc, off[0], off[1], cfg.size)
        if sh:
            bg = add_ground_shadow(bg, fr, rng)
        img = composite(fr, bg)
        if cfg.photometric:
            img = photometric(img, rng)
        out.append(img)
        kinds.append(kind)
    return out, {"bg": kinds, "shared": shared, "scale": round(sc, 3), "offset": [round(o, 3) for o in off],
                 "shadow": shadow}


def fixed_variant(views, kind: str, seed: int, size: int = OUT_SIZE) -> list[Image.Image]:
    """Eval độ bền: cùng object/góc/khung, CHỈ đổi nền. 'black' = đúng cách v2 (legacy_rgb) để làm mốc."""
    rng = random.Random(seed)
    rgbas = [to_rgba(v) for v in views]
    rgbas = [r.resize((size, size), Image.Resampling.LANCZOS) if r.size != (size, size) else r for r in rgbas]
    if kind == "black":
        return [legacy_rgb(r) for r in rgbas]
    bg = make_background(kind, size, rng)
    out = []
    for r in rgbas:
        b = add_ground_shadow(bg, r, random.Random(seed), opacity=0.4) if kind == "gradient_shadow" else bg
        out.append(composite(r, b))
    return out
