"""Modular procedural Forma-Pipe 0.4.5 family packs and shared formatting/palette helpers."""

from __future__ import annotations

import random

# Curated multi-tone harmonious palettes: (primary, secondary, accent, metal/dark)
PALETTES = [
    ((0.20, 0.42, 0.68), (0.86, 0.88, 0.90), (0.88, 0.42, 0.18), (0.22, 0.24, 0.28)),  # cobalt + offwhite + orange + gunmetal
    ((0.62, 0.38, 0.22), (0.82, 0.68, 0.48), (0.20, 0.52, 0.46), (0.24, 0.20, 0.18)),  # walnut + oak + teal + dark bronze
    ((0.76, 0.32, 0.24), (0.90, 0.84, 0.74), (0.78, 0.62, 0.24), (0.25, 0.25, 0.28)),  # terracotta + limestone + brass + iron
    ((0.18, 0.50, 0.46), (0.85, 0.87, 0.84), (0.86, 0.66, 0.20), (0.18, 0.20, 0.24)),  # teal + ivory + gold + charcoal
    ((0.36, 0.40, 0.48), (0.74, 0.77, 0.80), (0.76, 0.22, 0.22), (0.16, 0.18, 0.22)),  # slate + brushed alu + crimson + dark steel
    ((0.50, 0.58, 0.34), (0.84, 0.78, 0.64), (0.82, 0.44, 0.18), (0.22, 0.23, 0.20)),  # olive + sand + amber + dark iron
    ((0.46, 0.28, 0.54), (0.88, 0.86, 0.90), (0.22, 0.72, 0.76), (0.20, 0.20, 0.26)),  # plum + pearl + cyan + obsidian
    ((0.72, 0.52, 0.30), (0.92, 0.88, 0.80), (0.24, 0.42, 0.62), (0.28, 0.24, 0.20)),  # cedar + cream + denim + bronze
]


def _f(v: float) -> str:
    r = round(float(v), 3)
    if abs(r) < 1e-4:
        r = 0.0
    s = f"{r:.3f}".rstrip("0").rstrip(".")
    return s if s and s != "-0" else "0"


def _c(rgb: tuple[float, float, float]) -> str:
    return f"color({_f(rgb[0])}, {_f(rgb[1])}, {_f(rgb[2])})"


def _m(name: str, rgb: tuple[float, float, float], metallic: float = 0.85, roughness: float = 0.3) -> str:
    return f'mat("{name}", color=({_f(rgb[0])}, {_f(rgb[1])}, {_f(rgb[2])}), metallic={_f(metallic)}, roughness={_f(roughness)})'


def _pick_pal(rng: random.Random):
    return rng.choice(PALETTES)
