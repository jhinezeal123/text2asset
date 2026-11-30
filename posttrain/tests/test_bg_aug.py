"""Kiểm tra bg_aug (chỉ cần PIL + numpy).  python -m pytest -q posttrain/tests/test_bg_aug.py"""
import os
import random
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from sft import bg_aug  # noqa: E402


def _obj(size=448, color=(200, 60, 40)):
    """Object đặc ở giữa, viền nửa trong suốt (giống khử răng cưa của Blender), nền trong suốt RGB=0."""
    arr = np.zeros((size, size, 4), np.uint8)
    lo, hi = size // 4, 3 * size // 4
    arr[lo:hi, lo:hi, :3] = color
    arr[lo:hi, lo:hi, 3] = 255
    arr[lo - 1, lo:hi, :3] = color
    arr[lo - 1, lo:hi, 3] = 128
    return Image.fromarray(arr, "RGBA")


def test_legacy_is_black_and_matches_v2():
    im = _obj()
    out = bg_aug.legacy_rgb(im)
    assert out.getpixel((2, 2)) == (0, 0, 0)
    assert out.getpixel((224, 224)) == (200, 60, 40)
    assert out.getpixel((224, 111)) == (200, 60, 40)  # v2 bỏ alpha → viền giữ nguyên màu


def test_composite_blends_alpha():
    im = _obj()
    out = bg_aug.composite(im, Image.new("RGB", im.size, (255, 255, 255)))
    assert out.getpixel((2, 2)) == (255, 255, 255)
    assert out.getpixel((224, 224)) == (200, 60, 40)
    r, g, b = out.getpixel((224, 111))  # viền alpha 0.5 → nửa màu object, nửa nền trắng
    assert abs(r - 228) <= 2 and abs(g - 158) <= 2 and abs(b - 148) <= 2


def test_backgrounds_all_kinds():
    rng = random.Random(0)
    for k in bg_aug.BG_KINDS:
        bg = bg_aug.make_background(k, 448, rng)
        assert bg.size == (448, 448) and bg.mode == "RGB", k
    assert np.asarray(bg_aug.make_background("white", 64, rng)).min() >= 236
    assert np.asarray(bg_aug.make_background("black", 64, rng)).max() == 0


def test_fixed_variant_only_changes_background():
    views = [_obj() for _ in range(4)]
    a = bg_aug.fixed_variant(views, "white", seed=1)
    b = bg_aug.fixed_variant(views, "gradient_shadow", seed=1)
    assert len(a) == 4 and all(x.size == (448, 448) for x in a)
    # object giữ nguyên, nền khác nhau
    assert a[0].getpixel((224, 224)) == b[0].getpixel((224, 224)) == (200, 60, 40)
    assert a[0].getpixel((2, 2)) != b[0].getpixel((2, 2))
    # tất định theo seed
    c = bg_aug.fixed_variant(views, "texture", seed=7)
    d = bg_aug.fixed_variant(views, "texture", seed=7)
    assert np.array_equal(np.asarray(c[0]), np.asarray(d[0]))


def test_gradient_shadow_darkens_below_object():
    views = [_obj()]
    out = bg_aug.fixed_variant(views, "gradient_shadow", seed=3)[0]
    plain = bg_aug.make_background("gradient_shadow", 448, random.Random(3))
    y = 3 * 448 // 4 + 6
    assert sum(out.getpixel((224, y))) < sum(plain.getpixel((224, y)))  # có bóng dưới đáy


def test_blur_radius_is_python_number(monkeypatch):
    """PIL bản mới (Kaggle) báo lỗi nếu bán kính blur là scalar numpy — lỗi đã gặp thật ở job build."""
    real = bg_aug.ImageFilter.GaussianBlur

    def strict(radius=2):
        assert type(radius) in (int, float), type(radius)
        return real(radius)
    monkeypatch.setattr(bg_aug.ImageFilter, "GaussianBlur", strict)
    views = [_obj() for _ in range(2)]
    for k in bg_aug.EVAL_KINDS:
        bg_aug.fixed_variant(views, k, seed=5)
    rng = random.Random(1)
    for _ in range(20):
        bg_aug.augment_views(views, rng)


def test_augment_never_crops_object():
    rng = random.Random(0)
    views = [_obj() for _ in range(4)]
    cfg = bg_aug.AugConfig(photometric=False)
    for _ in range(30):
        out, info = bg_aug.augment_views(views, rng, cfg)
        assert len(out) == 4 and all(o.size == (448, 448) for o in out)
        # object (đỏ) không chạm mép ảnh
        for o in out:
            arr = np.asarray(o).astype(int)
            red = (arr[..., 0] > 150) & (arr[..., 1] < 110) & (arr[..., 2] < 100)
            assert red.any()
            assert not (red[0].any() or red[-1].any() or red[:, 0].any() or red[:, -1].any())


def test_train_mix_distribution():
    rng = random.Random(0)
    cnt = {}
    for _ in range(4000):
        k = bg_aug._pick(bg_aug.TRAIN_MIX, rng)
        cnt[k] = cnt.get(k, 0) + 1
    assert abs(cnt["white"] / 4000 - 0.30) < 0.03
    assert abs(cnt["black"] / 4000 - 0.10) < 0.02
