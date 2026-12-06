"""Procedural Forma-Pipe 0.4.5 family pack: watercraft, aerospace_space, energy_machinery (3 families x 5 subtypes).

Conventions: metres, Z-up, object rests on z = 0, centred near XY (0, 0), front faces -Y, +X is the left side.
Every part after part 0 is sunk 0.02..0.06 m into an earlier part so Hullyeah reports `floating_parts == 0`.
`rot(...)` / `radial(...)` are always applied around the origin BEFORE `move(...)`. Hollow `pipe(...)` is only used with
both ends open (never plugged), so no sealed internal voids are produced.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable

from data.families import _c, _f, _m, _pick_pal

FAMILY_SUBTYPES: dict[str, tuple[str, ...]] = {
    "watercraft": ("sailing_sloop", "submarine", "tugboat", "catamaran", "cargo_barge"),
    "aerospace_space": ("orbital_rocket", "lunar_lander", "comms_satellite", "space_station_hub", "mars_probe"),
    "energy_machinery": ("wind_turbine", "tower_crane", "oil_pumpjack", "solar_tracker", "waterwheel_mill"),
}

Part = tuple[str, str]
WHITE = (0.93, 0.94, 0.95)
WATER = (0.16, 0.40, 0.62)


def _pts(points: list[tuple[float, float]]) -> str:
    return "[" + ", ".join(f"({_f(x)}, {_f(y)})" for x, y in points) + "]"


def _rect(hx: float, y0: float, y1: float, hx0: float | None = None) -> list[tuple[float, float]]:
    """Trapezoid section in (x, y): half-width `hx` at y1, `hx0` (default hx) at y0."""
    b = hx if hx0 is None else hx0
    return [(-b, y0), (b, y0), (hx, y1), (-hx, y1)]


def _hull_loft(sections: list[tuple[float, list[tuple[float, float]]]]) -> str:
    """loft along +z (stern -> bow); callers rotate it so the bow points to -Y."""
    inner = ", ".join(f"({_f(z)}, {_pts(p)})" for z, p in sections)
    return f"loft([{inner}])"


def _planar_yz(poly: list[tuple[float, float]], half_t: float) -> str:
    """extrude2d polygon given in (world y, world z), thin along x (rotations about the origin)."""
    return f"extrude2d({_pts(poly)}, {_f(-half_t)}, {_f(half_t)}) | rot(90, 0, 0) | rot(0, 0, 90)"


# ============================================================================================ 1. WATERCRAFT
def _gen_watercraft(rng: random.Random, subtype: str | None = None) -> tuple[str, list[Part]]:
    c1, c2, c3, c4 = _pick_pal(rng)
    parts: list[Part] = []
    style = subtype or rng.choice(FAMILY_SUBTYPES["watercraft"])

    if style == "sailing_sloop":
        L = rng.uniform(2.3, 2.9)
        w = rng.uniform(0.34, 0.44)  # half beam
        D = rng.uniform(0.38, 0.48)
        kh = rng.uniform(0.34, 0.46)  # keel depth below hull bottom
        secs = [
            (0.0, _rect(w * 0.78, 0.10, D, w * 0.40)),
            (L * 0.35, _rect(w, 0.0, D, w * 0.46)),
            (L * 0.70, _rect(w * 0.86, 0.02, D, w * 0.34)),
            (L * 0.93, _rect(w * 0.42, 0.10, D + 0.03, w * 0.18)),
            (L, _rect(0.05, 0.16, D + 0.07, 0.03)),
        ]
        parts.append(("hull", f"hull = {_hull_loft(secs)} | rot(90, 0, 0) | move(0, {_f(L * 0.5)}, {_f(kh)}) | {_c(c1)}"))
        deck = kh + D
        parts.append(("keel_fin", f"keel_fin = box(0.07, {_f(L * 0.30)}, {_f(kh + 0.06)}, at=(0, {_f(L * 0.06)}, {_f((kh + 0.06) * 0.5)})) | add(cyl(0.075, {_f(L * 0.18)}, segs=12, axis=y, at=(0, {_f(L * 0.06)}, 0.075))) | {_m('lead', c4, 0.7, 0.4)}"))
        cab_l = L * rng.uniform(0.24, 0.30)
        cab_y = L * 0.12
        parts.append(("cabin", f"cabin = box({_f(w * 1.05)}, {_f(cab_l)}, 0.15, at=(0, {_f(cab_y)}, {_f(deck - 0.03 + 0.075)})) | bevel(sharp, 0.02) | {_c(c2)}"))
        mh = rng.uniform(1.7, 2.2)
        my = -L * rng.uniform(0.08, 0.14)
        parts.append(("mast", f"mast = cyl(0.03, {_f(mh)}, segs=10, z0={_f(deck - 0.05)}) | move(0, {_f(my)}, 0) | {_m('alu', c4, 0.85, 0.3)}"))
        bz = deck + rng.uniform(0.28, 0.36)
        bl = rng.uniform(0.8, 1.05)
        parts.append(("boom", f"boom = cyl(0.022, {_f(bl + 0.04)}, segs=8, axis=y, at=(0, {_f(my + (bl + 0.04) * 0.5 - 0.02)}, {_f(bz)})) | {_m('alu', c4, 0.85, 0.3)}"))
        top = deck - 0.05 + mh - 0.04
        main = [(my, bz), (my + bl, bz), (my, top)]
        parts.append(("mainsail", f"mainsail = {_planar_yz(main, 0.012)} | {_c(WHITE)}"))
        yt = L * 0.5 - L * 0.88
        jib = [(my, top - 0.12), (my, deck + 0.16), (yt, deck - 0.03)]
        parts.append(("jib", f"jib = {_planar_yz(jib, 0.012)} | {_c(c3)}"))
        parts.append(("bowsprit_flag", f"bowsprit_flag = box(0.03, 0.2, 0.04, at=(0, {_f(-L * 0.5 + 0.20)}, {_f(deck + 0.0)})) | add(cyl(0.012, 0.3, segs=8, at=(0, {_f(-L * 0.5 + 0.28)}, {_f(deck + 0.12)}))) | {_m('brass', c3, 0.8, 0.3)}"))
        return style, parts

    if style == "submarine":
        R = rng.uniform(0.34, 0.46)
        Lh = rng.uniform(2.2, 2.8)
        ch = rng.uniform(0.10, 0.14)  # cradle height
        cz = ch + R
        prof = [
            (0.05, 0.0), (R * 0.62, Lh * 0.05), (R * 0.92, Lh * 0.16), (R, Lh * 0.34),
            (R, Lh * 0.72), (R * 0.84, Lh * 0.90), (R * 0.50, Lh * 0.98), (0.07, Lh),
        ]
        parts.append(("pressure_hull", f"pressure_hull = revolve({_pts(prof)}, segs=20) | rot(90, 0, 0) | move(0, {_f(Lh * 0.5)}, {_f(cz)}) | {_c(c1)}"))
        yc = Lh * 0.28 - Lh * 0.5  # cradle y offsets from centre
        parts.append(("cradle", f"cradle = box({_f(R * 0.9)}, 0.2, {_f(ch + 0.06)}, at=(0, {_f(-Lh * 0.22)}, {_f((ch + 0.06) * 0.5)})) | bevel(sharp, 0.015) | add(box({_f(R * 0.9)}, 0.2, {_f(ch + 0.06)}, at=(0, {_f(Lh * 0.22)}, {_f((ch + 0.06) * 0.5)}))) | add(box({_f(R * 0.5)}, {_f(Lh * 0.52)}, 0.05, at=(0, 0, 0.025))) | {_m('steel', c4, 0.8, 0.4)}"))
        sh = R * rng.uniform(0.95, 1.2)
        sy = -Lh * 0.10
        sec_a = [(-R * 0.26, sy - R * 0.85), (R * 0.26, sy - R * 0.85), (R * 0.26, sy + R * 0.85), (-R * 0.26, sy + R * 0.85)]
        sec_b = [(-R * 0.15, sy - R * 0.5), (R * 0.15, sy - R * 0.5), (R * 0.15, sy + R * 0.5), (-R * 0.15, sy + R * 0.5)]
        z_s0 = cz + R * 0.88
        parts.append(("conning_tower", f"conning_tower = loft([({_f(z_s0)}, {_pts(sec_a)}), ({_f(cz + R + sh)}, {_pts(sec_b)})]) | {_c(c2)}"))
        zt = cz + R + sh
        parts.append(("periscope", f"periscope = cyl(0.028, {_f(0.34)}, segs=10, at=(0, {_f(sy + R * 0.2)}, {_f(zt + 0.13)})) | add(cyl(0.035, 0.14, segs=10, axis=y, at=(0, {_f(sy + R * 0.2 - 0.05)}, {_f(zt + 0.28)}))) | {_m('alu', c4, 0.85, 0.3)}"))
        parts.append(("dive_planes", f"dive_planes = box({_f(R * 1.3)}, 0.18, 0.04, at=(0, {_f(sy - R * 0.1)}, {_f(zt - sh * 0.45)})) | bevel(sharp, 0.008) | {_c(c3)}"))
        fy = Lh * 0.5 - Lh * 0.12
        parts.append(("stern_fins", f"stern_fins = box({_f(R * 2.5)}, 0.14, 0.045, at=(0, {_f(fy)}, {_f(cz)})) | add(box(0.045, 0.14, {_f(R * 2.5)}, at=(0, {_f(fy)}, {_f(cz)}))) | {_c(c3)}"))
        nb = rng.choice([4, 5, 6])
        py = Lh * 0.5 + 0.04
        parts.append(("propeller", f"propeller = cyl(0.07, 0.2, segs=12, axis=y, at=(0, {_f(py)}, 0)) | add(box(0.05, 0.03, {_f(R * 0.8)}, at=(0, {_f(py + 0.06)}, {_f(R * 0.4 + 0.03)}), rot=(0, 0, 0)) | radial({nb}, axis=y)) | move(0, 0, {_f(cz)}) | {_m('brass', c3, 0.85, 0.3)}"))
        return style, parts

    if style == "tugboat":
        L = rng.uniform(1.7, 2.1)
        w = rng.uniform(0.42, 0.52)
        D = rng.uniform(0.34, 0.42)
        secs = [
            (0.0, _rect(w * 0.82, 0.0, D, w * 0.62)),
            (L * 0.30, _rect(w, 0.0, D, w * 0.76)),
            (L * 0.72, _rect(w * 0.94, 0.0, D, w * 0.66)),
            (L * 0.94, _rect(w * 0.48, 0.10, D + 0.04, w * 0.30)),
            (L, _rect(w * 0.34, 0.12, D + 0.05, w * 0.24)),
        ]
        parts.append(("hull", f"hull = {_hull_loft(secs)} | rot(90, 0, 0) | move(0, {_f(L * 0.5)}, 0) | {_c(c1)}"))
        dl = L * rng.uniform(0.32, 0.4)
        dy = L * 0.06
        dh = rng.uniform(0.28, 0.36)
        parts.append(("deckhouse", f"deckhouse = box({_f(w * 1.28)}, {_f(dl)}, {_f(dh)}, at=(0, {_f(dy)}, {_f(D - 0.03 + dh * 0.5)})) | bevel(sharp, 0.025) | {_c(c2)}"))
        wh = rng.uniform(0.22, 0.28)
        wz0 = D - 0.03 + dh - 0.03
        parts.append(("wheelhouse", f"wheelhouse = box({_f(w * 1.0)}, {_f(dl * 0.62)}, {_f(wh)}, at=(0, {_f(dy - dl * 0.1)}, {_f(wz0 + wh * 0.5)})) | bevel(sharp, 0.02) | add(box({_f(w * 1.14)}, {_f(dl * 0.74)}, 0.04, at=(0, {_f(dy - dl * 0.1)}, {_f(wz0 + wh + 0.01)}))) | {_c(c3)}"))
        fh = rng.uniform(0.34, 0.46)
        fy = dy + dl * 0.30
        parts.append(("funnel", f"funnel = cyl(0.095, {_f(fh)}, segs=14, z0={_f(D - 0.03 + dh - 0.04)}) | add(cyl(0.115, 0.06, segs=14, z0={_f(D - 0.03 + dh - 0.04 + fh - 0.03)})) | move(0, {_f(fy)}, 0) | {_c(c4)}"))
        parts.append(("bow_fender", f"bow_fender = cyl(0.085, {_f(w * 0.7)}, segs=12, axis=x, at=(0, {_f(-L * 0.5 - 0.06)}, {_f(D * 0.5 + 0.05)})) | {_m('rubber', (0.10, 0.10, 0.11), 0.0, 0.9)}"))
        rx = w * 0.7
        ay = L * 0.5 - L * 0.12
        parts.append(("towing_arch", f"towing_arch = arc_tube(center=(0, 0, 0), rx={_f(rx)}, rz={_f(rng.uniform(0.26, 0.34))}, start=0, end=180, r=0.03, segs=14) | move(0, {_f(ay)}, {_f(D - 0.03)}) | {_m('steel', c4, 0.85, 0.35)}"))
        parts.append(("bollards", f"bollards = cyl(0.045, 0.14, segs=10, z0={_f(D - 0.03)}) | add(cyl(0.065, 0.04, segs=10, z0={_f(D + 0.08)})) | move({_f(w * 0.55)}, {_f(-L * 0.28)}, 0) | mirror(x) | {_m('iron', c4, 0.8, 0.4)}"))
        parts.append(("mast_light", f"mast_light = cyl(0.022, 0.3, segs=8, at=(0, {_f(dy - dl * 0.1)}, {_f(wz0 + wh + 0.17)})) | add(sphere(0.04, segs=10, at=(0, {_f(dy - dl * 0.1)}, {_f(wz0 + wh + 0.34)}))) | {_c(c3)}"))
        return style, parts

    if style == "catamaran":
        L = rng.uniform(2.4, 3.0)
        hw = rng.uniform(0.11, 0.15)
        sep = rng.uniform(0.62, 0.78)
        D = rng.uniform(0.26, 0.34)
        secs = [
            (0.0, _rect(hw * 0.8, 0.0, D, hw * 0.55)),
            (L * 0.40, _rect(hw, 0.0, D, hw * 0.7)),
            (L * 0.80, _rect(hw * 0.7, 0.04, D, hw * 0.42)),
            (L, _rect(0.025, 0.12, D + 0.06, 0.02)),
        ]
        parts.append(("pontoon_hulls", f"pontoon_hulls = {_hull_loft(secs)} | rot(90, 0, 0) | move({_f(sep)}, {_f(L * 0.5)}, 0) | mirror(x) | {_c(c1)}"))
        dl = L * rng.uniform(0.6, 0.7)
        dyc = L * 0.02
        parts.append(("deck_platform", f"deck_platform = box({_f(2 * sep + hw * 0.7)}, {_f(dl)}, 0.07, at=(0, {_f(dyc)}, {_f(D)})) | bevel(top_rim, 0.012) | {_c(c2)}"))
        top_deck = D + 0.035
        cl = dl * 0.4
        ch = rng.uniform(0.2, 0.28)
        parts.append(("cabin_pod", f"cabin_pod = box({_f(sep * 1.0)}, {_f(cl)}, {_f(ch)}, at=(0, {_f(dyc + dl * 0.1)}, {_f(top_deck - 0.03 + ch * 0.5)})) | bevel(sharp, 0.03) | {_c(c3)}"))
        mh = rng.uniform(1.8, 2.3)
        my = dyc - dl * 0.18
        parts.append(("mast", f"mast = cyl(0.03, {_f(mh)}, segs=10, z0={_f(top_deck - 0.05)}) | move(0, {_f(my)}, 0) | {_m('alu', c4, 0.85, 0.3)}"))
        bz = top_deck + rng.uniform(0.3, 0.4)
        bl = rng.uniform(0.9, 1.2)
        parts.append(("boom", f"boom = cyl(0.022, {_f(bl + 0.04)}, segs=8, axis=y, at=(0, {_f(my + (bl + 0.04) * 0.5 - 0.02)}, {_f(bz)})) | {_m('alu', c4, 0.85, 0.3)}"))
        top = top_deck - 0.05 + mh - 0.04
        parts.append(("mainsail", f"mainsail = {_planar_yz([(my, bz), (my + bl, bz), (my, top)], 0.012)} | {_c(WHITE)}"))
        yb = dyc - dl * 0.5 + 0.12
        parts.append(("jib", f"jib = {_planar_yz([(my, top - 0.12), (my, top_deck + 0.2), (yb, top_deck - 0.03)], 0.012)} | {_c(c3)}"))
        parts.append(("rudder_posts", f"rudder_posts = box(0.05, 0.1, {_f(D * 0.9)}, at=({_f(sep)}, {_f(L * 0.5 + 0.02)}, {_f(D * 0.55)})) | mirror(x) | {_m('steel', c4, 0.8, 0.4)}"))
        return style, parts

    # cargo_barge
    L = rng.uniform(2.6, 3.2)
    w = rng.uniform(0.62, 0.76)
    D = rng.uniform(0.28, 0.36)
    secs = [
        (0.0, _rect(w * 0.94, 0.0, D, w * 0.88)),
        (L * 0.08, _rect(w, 0.0, D, w * 0.96)),
        (L * 0.90, _rect(w, 0.0, D, w * 0.96)),
        (L, _rect(w * 0.66, 0.10, D + 0.02, w * 0.58)),
    ]
    parts.append(("barge_hull", f"barge_hull = {_hull_loft(secs)} | rot(90, 0, 0) | move(0, {_f(L * 0.5)}, 0) | {_c(c4)}"))
    cw = w * 0.62
    cl = rng.uniform(0.44, 0.56)
    ch = rng.uniform(0.26, 0.34)
    n = rng.choice([3, 4, 4, 5])
    y_first = -L * 0.5 + 0.40 + cl * 0.5
    gap = 0.03
    parts.append(("container_row", f"container_row = box({_f(cw)}, {_f(cl)}, {_f(ch)}, at=(0, {_f(y_first)}, {_f(D - 0.03 + ch * 0.5)})) | bevel(sharp, 0.012) | array({n}, (0, {_f(cl + gap)}, 0)) | {_c(c1)}"))
    nb = rng.randint(1, n - 1)
    parts.append(("container_upper", f"container_upper = box({_f(cw)}, {_f(cl)}, {_f(ch)}, at=(0, {_f(y_first + (cl + gap) * 0.0)}, {_f(D - 0.03 + ch * 1.5 - 0.03)})) | bevel(sharp, 0.012) | array({nb}, (0, {_f(cl + gap)}, 0)) | {_c(c3)}"))
    hh = rng.uniform(0.34, 0.42)
    hy = L * 0.5 - 0.36
    parts.append(("deckhouse", f"deckhouse = box({_f(w * 1.1)}, 0.5, {_f(hh)}, at=(0, {_f(hy)}, {_f(D - 0.03 + hh * 0.5)})) | bevel(sharp, 0.02) | {_c(c2)}"))
    parts.append(("bridge_roof", f"bridge_roof = box({_f(w * 1.24)}, 0.58, 0.05, at=(0, {_f(hy)}, {_f(D - 0.03 + hh + 0.01)})) | add(cyl(0.02, 0.28, segs=8, at=(0, {_f(hy)}, {_f(D - 0.03 + hh + 0.15)}))) | {_c(c3)}"))
    parts.append(("deck_bollards", f"deck_bollards = cyl(0.05, 0.16, segs=10, z0={_f(D - 0.03)}) | move({_f(w * 0.86)}, {_f(-L * 0.38)}, 0) | mirror(x) | {_m('iron', c4, 0.8, 0.4)}"))
    cr = _f(0.07)
    parts.append(("crane_post", f"crane_post = cyl({cr}, 0.62, segs=12, z0={_f(D - 0.03)}) | add(tube([(0, 0, 0.58), (0.0, {_f(-0.55)}, 0.95)], r=0.03, segs=8) | move(0, 0, {_f(D - 0.03)})) | move({_f(w * 0.78)}, {_f(L * 0.5 - 0.95)}, 0) | {_c(c3)}"))
    parts.append(("bow_ramp", f"bow_ramp = box({_f(w * 1.0)}, 0.34, 0.05) | rot(-24, 0, 0) | move(0, {_f(-L * 0.5 - 0.1)}, {_f(D * 0.55)}) | {_c(c2)}"))
    return style, parts


# ============================================================================================ 2. AEROSPACE / SPACE
def _gen_aerospace_space(rng: random.Random, subtype: str | None = None) -> tuple[str, list[Part]]:
    c1, c2, c3, c4 = _pick_pal(rng)
    parts: list[Part] = []
    style = subtype or rng.choice(FAMILY_SUBTYPES["aerospace_space"])

    if style == "orbital_rocket":
        pr = rng.uniform(0.50, 0.62)  # pad radius
        parts.append(("launch_pad", f"launch_pad = cyl({_f(pr)}, 0.1, segs=18, z0=0) | bevel(top_rim, 0.012) | {_m('concrete', c4, 0.1, 0.8)}"))
        zb = 0.40  # booster bottom
        parts.append(("hold_stand", f"hold_stand = cyl(0.045, {_f(zb + 0.03 - 0.07)}, segs=10, at=({_f(pr * 0.62)}, 0, {_f((zb + 0.03 + 0.07) * 0.5)})) | radial(4) | {_m('steel', c4, 0.8, 0.4)}"))
        R = rng.uniform(0.20, 0.26)
        h1 = rng.uniform(1.4, 1.8)
        parts.append(("booster_stage", f"booster_stage = cyl({_f(R)}, {_f(h1)}, segs=18, z0={_f(zb)}) | {_c(c2)}"))
        ne = rng.choice([3, 4, 5])
        parts.append(("engine_bells", f"engine_bells = cone(0.075, 0.04, 0.2, segs=12, z0={_f(zb - 0.17)}) | add(cone(0.075, 0.04, 0.2, segs=12, at=({_f(R * 0.5)}, 0, {_f(zb - 0.07)})) | radial({ne})) | {_m('burnt', c4, 0.8, 0.35)}"))
        zi = zb + h1 - 0.03
        R2 = R * rng.uniform(0.74, 0.86)
        h2 = rng.uniform(0.5, 0.75)
        parts.append(("upper_stage", f"upper_stage = cone({_f(R)}, {_f(R2)}, 0.14, segs=18, z0={_f(zi)}) | add(cyl({_f(R2)}, {_f(h2)}, segs=18, z0={_f(zi + 0.11)})) | {_c(c1)}"))
        zf = zi + 0.11 + h2 - 0.03
        hf = rng.uniform(0.5, 0.7)
        prof = [(R2, 0.0), (R2 * 0.97, hf * 0.28), (R2 * 0.78, hf * 0.58), (R2 * 0.42, hf * 0.84), (0.03, hf)]
        parts.append(("payload_fairing", f"payload_fairing = revolve({_pts(prof)}, segs=18) | move(0, 0, {_f(zf)}) | {_c(c3)}"))
        fh = rng.uniform(0.42, 0.55)
        fw = rng.uniform(0.18, 0.26)
        fz = zb + 0.02
        fin = [(R - 0.03, fz + fh), (R + fw, fz), (R - 0.03, fz)]
        nf = rng.choice([3, 4, 4])
        parts.append(("tail_fins", f"tail_fins = extrude2d({_pts(fin)}, -0.02, 0.02) | rot(90, 0, 0) | radial({nf}) | {_c(c3)}"))
        if rng.random() < 0.6:
            rs = R * 0.42
            hs = h1 * rng.uniform(0.55, 0.7)
            prof_s = [(rs, 0.0), (rs, hs), (rs * 0.7, hs + 0.1), (0.03, hs + 0.2)]
            parts.append(("strap_on_boosters", f"strap_on_boosters = revolve({_pts(prof_s)}, segs=14) | move({_f(R + rs - 0.03)}, 0, {_f(zb + 0.04)}) | mirror(x) | {_c(c1)}"))
        else:
            parts.append(("umbilical_tower", f"umbilical_tower = box(0.07, 0.07, {_f(zb + h1 * 0.6)}, at=({_f(pr * 0.9)}, 0, {_f((zb + h1 * 0.6) * 0.5 + 0.07)})) | add(box({_f(pr * 0.9 - R + 0.04)}, 0.04, 0.04, at=({_f((pr * 0.9 + R) * 0.5 - 0.02)}, 0, {_f(zb + h1 * 0.55)}))) | {_c(c4)}"))
        return style, parts

    if style == "lunar_lander":
        R = rng.uniform(0.44, 0.56)
        lh = rng.uniform(0.50, 0.62)  # leg height (descent stage bottom)
        hd = rng.uniform(0.30, 0.38)
        parts.append(("descent_stage", f"descent_stage = cyl({_f(R)}, {_f(hd)}, segs=8, z0={_f(lh)}) | bevel(top_rim, 0.025) | {_m('foil', c3, 0.9, 0.3)}"))
        ha = rng.uniform(0.34, 0.44)
        za = lh + hd - 0.04
        secs = [
            (za, [(-R * 0.62, -R * 0.62), (R * 0.62, -R * 0.62), (R * 0.62, R * 0.62), (-R * 0.62, R * 0.62)]),
            (za + ha * 0.65, [(-R * 0.54, -R * 0.54), (R * 0.54, -R * 0.54), (R * 0.54, R * 0.54), (-R * 0.54, R * 0.54)]),
            (za + ha, [(-R * 0.34, -R * 0.4), (R * 0.34, -R * 0.4), (R * 0.34, R * 0.4), (-R * 0.34, R * 0.4)]),
        ]
        inner = ", ".join(f"({_f(z)}, {_pts(p)})" for z, p in secs)
        parts.append(("ascent_stage", f"ascent_stage = loft([{inner}]) | {_c(c2)}"))
        fp = R * rng.uniform(1.85, 2.15)
        zmid = lh + hd * 0.5
        leg = f"[({_f(R * 0.55)}, 0, {_f(zmid + 0.04)}), ({_f(fp * 0.78)}, 0, {_f(lh * 0.52)}), ({_f(fp)}, 0, 0.04)]"
        parts.append(("landing_legs", f"landing_legs = tube({leg}, r=0.032, segs=8) | radial(4) | {_c(c4)}"))
        strut = f"[({_f(R * 0.5)}, 0, {_f(lh + 0.04)}), ({_f(fp * 0.72)}, 0, {_f(lh * 0.52 + 0.01)})]"
        parts.append(("leg_braces", f"leg_braces = tube({strut}, r=0.022, segs=8) | radial(4) | {_c(c4)}"))
        parts.append(("foot_pads", f"foot_pads = cyl(0.12, 0.06, segs=14, at=({_f(fp)}, 0, 0.03)) | bevel(top_rim, 0.01) | radial(4) | {_m('foil', c3, 0.9, 0.3)}"))
        parts.append(("engine_bell", f"engine_bell = cone(0.2, 0.09, 0.3, segs=14, z0={_f(lh - 0.27)}) | {_m('burnt', c4, 0.8, 0.35)}"))
        parts.append(("dish_stalk", f"dish_stalk = cyl(0.02, 0.26, segs=8, at=({_f(R * 0.25)}, {_f(R * 0.1)}, {_f(za + ha + 0.09)})) | {_m('alu', c4, 0.85, 0.3)}"))
        parts.append(("dish_antenna", f"dish_antenna = cone(0.15, 0.03, 0.08, segs=14, at=({_f(R * 0.25)}, {_f(R * 0.1)}, {_f(za + ha + 0.25)})) | {_c(c3)}"))
        parts.append(("rcs_thrusters", f"rcs_thrusters = box(0.12, 0.1, 0.1, at=({_f(R * 0.5)}, {_f(-R * 0.66 + 0.02)}, {_f(za + ha * 0.4)})) | mirror(x) | {_c(c1)}"))
        return style, parts

    if style == "comms_satellite":
        pr = rng.uniform(0.40, 0.5)
        ph = rng.uniform(0.34, 0.46)
        bw, bd, bh = rng.uniform(0.62, 0.78), rng.uniform(0.62, 0.78), rng.uniform(0.62, 0.8)
        zb = ph + 0.28
        parts.append(("display_stand", f"display_stand = cyl({_f(pr)}, 0.06, segs=18, z0=0) | add(cyl(0.07, {_f(zb + 0.03 - 0.03)}, segs=12, z0=0.03)) | {_m('steel', c4, 0.8, 0.4)}"))
        parts.append(("bus_body", f"bus_body = box({_f(bw)}, {_f(bd)}, {_f(bh)}, at=(0, 0, {_f(zb + bh * 0.5 - 0.03)})) | bevel(sharp, 0.025) | {_m('foil', c3, 0.85, 0.3)}"))
        zc = zb - 0.03 + bh * 0.5
        bl = rng.uniform(0.8, 1.1)
        parts.append(("wing_booms", f"wing_booms = cyl(0.03, {_f(bl + bw * 0.5)}, segs=10, axis=x, at=({_f((bl + bw * 0.5) * 0.5 + bw * 0.5 - 0.04 - (bl + bw * 0.5) * 0.0)}, 0, {_f(zc)})) | mirror(x) | {_m('alu', c4, 0.85, 0.3)}"))
        pw = rng.uniform(0.38, 0.5)
        pl = rng.uniform(0.7, 0.9)
        np_ = rng.choice([2, 3])
        pitch = pw + 0.03
        x0 = bw * 0.5 + 0.1 + pw * 0.5
        parts.append(("solar_panels", f"solar_panels = box({_f(pw)}, {_f(pl)}, 0.03, at=({_f(x0)}, 0, {_f(zc)})) | array({np_}, ({_f(pitch)}, 0, 0)) | mirror(x) | {_c((0.12, 0.18, 0.38))}"))
        dr = rng.uniform(0.2, 0.28)
        dx = -bw * 0.22
        parts.append(("dish_mount", f"dish_mount = cyl(0.025, 0.3, segs=8, at=({_f(dx)}, {_f(-bd * 0.28)}, {_f(zb - 0.03 + bh + 0.12)})) | {_m('alu', c4, 0.85, 0.3)}"))
        parts.append(("comm_dish", f"comm_dish = revolve({_pts([(0.03, 0.0), (dr * 0.5, 0.025), (dr * 0.8, 0.07), (dr, 0.12)])}, segs=18) | rot(-25, 0, 0) | move({_f(dx)}, {_f(-bd * 0.28)}, {_f(zb - 0.03 + bh + 0.27)}) | {_c(c2)}"))
        parts.append(("horn_array", f"horn_array = cone(0.07, 0.035, 0.14, segs=10, at=({_f(bw * 0.2)}, {_f(-bd * 0.5 - 0.04)}, {_f(zc + bh * 0.2)}), rot=(90, 0, 0)) | add(cone(0.07, 0.035, 0.14, segs=10, at=({_f(-bw * 0.2)}, {_f(-bd * 0.5 - 0.04)}, {_f(zc - bh * 0.1)}), rot=(90, 0, 0))) | {_c(c1)}"))
        parts.append(("thruster_nozzle", f"thruster_nozzle = cone(0.1, 0.05, 0.14, segs=12, z0={_f(zb - 0.12)}) | {_m('burnt', c4, 0.8, 0.35)}"))
        return style, parts

    if style == "space_station_hub":
        pr = rng.uniform(0.45, 0.58)
        zc = rng.uniform(0.9, 1.05)
        cr = rng.uniform(0.18, 0.24)
        ch = rng.uniform(0.7, 0.9)
        parts.append(("display_stand", f"display_stand = cyl({_f(pr)}, 0.06, segs=18, z0=0) | add(cyl(0.07, {_f(zc - ch * 0.5 + 0.03 - 0.03)}, segs=12, z0=0.03)) | {_m('steel', c4, 0.8, 0.4)}"))
        parts.append(("core_module", f"core_module = cyl({_f(cr)}, {_f(ch)}, segs=16, z0={_f(zc - ch * 0.5)}) | bevel(outer_rim, 0.02) | {_c(c2)}"))
        Rr = rng.uniform(0.78, 1.0)
        rt = rng.uniform(0.07, 0.1)
        parts.append(("habitat_ring", f"habitat_ring = torus({_f(Rr)}, {_f(rt)}, segs=20) | move(0, 0, {_f(zc)}) | {_c(c1)}"))
        ns = rng.choice([4, 5, 6])
        parts.append(("ring_spokes", f"ring_spokes = cyl(0.04, {_f(Rr - cr + 0.08)}, segs=10, axis=x, at=({_f((Rr + cr - 0.04) * 0.5)}, 0, 0)) | radial({ns}) | move(0, 0, {_f(zc)}) | {_c(c3)}"))
        pz = zc + ch * 0.5
        parts.append(("docking_ports", f"docking_ports = cyl(0.12, 0.2, segs=14, z0={_f(pz - 0.03)}) | add(cyl(0.16, 0.05, segs=14, z0={_f(pz + 0.14)})) | add(cyl(0.12, 0.2, segs=14, z0={_f(zc - ch * 0.5 - 0.17)})) | {_m('alu', c4, 0.85, 0.3)}"))
        tl = rng.uniform(1.5, 1.9)
        tz = zc + ch * 0.3
        parts.append(("solar_truss", f"solar_truss = cyl(0.025, {_f(tl)}, segs=10, axis=x, at=(0, 0, {_f(tz)})) | {_m('alu', c4, 0.85, 0.3)}"))
        px = tl * 0.5 - 0.3
        parts.append(("solar_panels", f"solar_panels = box(0.5, 0.025, {_f(rng.uniform(0.5, 0.7))}, at=({_f(px)}, 0, {_f(tz)})) | add(box(0.5, 0.025, 0.5, at=({_f(px - 0.55)}, 0, {_f(tz)}))) | mirror(x) | {_c((0.12, 0.18, 0.38))}"))
        parts.append(("comm_mast", f"comm_mast = cyl(0.02, 0.28, segs=8, at=({_f(cr * 0.5)}, 0, {_f(pz + 0.14)})) | add(sphere(0.06, segs=10, at=({_f(cr * 0.5)}, 0, {_f(pz + 0.3)}))) | {_c(c3)}"))
        return style, parts

    # mars_probe (six-wheeled rover)
    cw = rng.uniform(0.55, 0.7)
    cl = rng.uniform(0.9, 1.1)
    wr = rng.uniform(0.15, 0.19)
    cz0 = wr * 1.7
    chh = rng.uniform(0.2, 0.26)
    parts.append(("chassis", f"chassis = box({_f(cw)}, {_f(cl)}, {_f(chh)}, at=(0, 0, {_f(cz0 + chh * 0.5)})) | bevel(sharp, 0.025) | {_c(c2)}"))
    wx = cw * 0.5 + 0.02
    dy = cl * 0.38
    leg_top = cz0 + 0.03
    parts.append(("suspension", f"suspension = box(0.06, 0.06, {_f(leg_top - wr)}, at=({_f(wx - 0.04)}, {_f(-dy)}, {_f((leg_top + wr) * 0.5)})) | array(3, (0, {_f(dy)}, 0)) | mirror(x) | {_m('alu', c4, 0.85, 0.3)}"))
    parts.append(("wheels", f"wheels = cyl({_f(wr)}, 0.14, segs=16, axis=x, at=({_f(wx)}, {_f(-dy)}, {_f(wr)})) | array(3, (0, {_f(dy)}, 0)) | mirror(x) | {_m('rubber', (0.14, 0.14, 0.15), 0.1, 0.8)}"))
    mh = rng.uniform(0.45, 0.6)
    top = cz0 + chh
    mx, my = -cw * 0.28, -cl * 0.3
    parts.append(("mast", f"mast = cyl(0.025, {_f(mh)}, segs=10, at=({_f(mx)}, {_f(my)}, {_f(top - 0.03 + mh * 0.5)})) | {_m('alu', c4, 0.85, 0.3)}"))
    parts.append(("camera_head", f"camera_head = box(0.24, 0.1, 0.08, at=({_f(mx)}, {_f(my)}, {_f(top - 0.03 + mh + 0.02)})) | bevel(sharp, 0.012) | add(cyl(0.025, 0.04, segs=10, axis=y, at=({_f(mx + 0.07)}, {_f(my - 0.07)}, {_f(top - 0.03 + mh + 0.02)}))) | {_c(c3)}"))
    hx = cw * 0.26
    hy = cl * 0.28
    parts.append(("hga_dish", f"hga_dish = cyl(0.02, 0.3, segs=8, at=({_f(hx)}, {_f(hy)}, {_f(top - 0.03 + 0.15)})) | add(cone(0.16, 0.03, 0.07, segs=14, at=({_f(hx)}, {_f(hy)}, {_f(top - 0.03 + 0.32)}))) | {_c(c1)}"))
    parts.append(("rtg_tail", f"rtg_tail = cyl(0.085, 0.34, segs=12, axis=y, at=(0, {_f(cl * 0.5 + 0.14)}, {_f(cz0 + chh * 0.55)})) | {_m('burnt', c4, 0.7, 0.45)}"))
    parts.append(("rtg_fins", f"rtg_fins = box(0.025, 0.26, 0.07, at=(0, {_f(cl * 0.5 + 0.17)}, 0.09)) | radial(6, axis=y) | move(0, 0, {_f(cz0 + chh * 0.55)}) | {_m('burnt', c4, 0.7, 0.45)}"))
    arm = f"[({_f(cw * 0.3)}, {_f(-cl * 0.5 + 0.04)}, {_f(cz0 + chh * 0.5)}), ({_f(cw * 0.36)}, {_f(-cl * 0.5 - 0.22)}, {_f(cz0 + chh * 0.55)}), ({_f(cw * 0.3)}, {_f(-cl * 0.5 - 0.40)}, {_f(cz0 + chh * 0.15)})]"
    parts.append(("sample_arm", f"sample_arm = tube({arm}, r=0.025, segs=8) | {_m('alu', c4, 0.85, 0.3)}"))
    return style, parts


# ============================================================================================ 3. ENERGY / MACHINERY
def _gen_energy_machinery(rng: random.Random, subtype: str | None = None) -> tuple[str, list[Part]]:
    c1, c2, c3, c4 = _pick_pal(rng)
    parts: list[Part] = []
    style = subtype or rng.choice(FAMILY_SUBTYPES["energy_machinery"])

    if style == "wind_turbine":
        H = rng.uniform(2.3, 2.9)
        rb = rng.uniform(0.15, 0.2)
        rt = rb * rng.uniform(0.5, 0.62)
        fr = rb * 2.4
        parts.append(("foundation", f"foundation = cyl({_f(fr)}, 0.09, segs=18, z0=0) | bevel(top_rim, 0.012) | {_m('concrete', c4, 0.1, 0.8)}"))
        parts.append(("tower_shaft", f"tower_shaft = cone({_f(rb)}, {_f(rt)}, {_f(H)}, segs=16, z0=0.06) | {_c(c2)}"))
        zt = 0.06 + H
        nl = rng.uniform(0.7, 0.9)
        nz = zt + 0.12
        parts.append(("nacelle", f"nacelle = box({_f(rt * 2.2 + 0.1)}, {_f(nl)}, 0.26, at=(0, {_f(nl * 0.1)}, {_f(nz)})) | bevel(sharp, 0.05) | {_c(c1)}"))
        yh = -nl * 0.4 - 0.06
        parts.append(("rotor_hub", f"rotor_hub = sphere(0.14, segs=14, at=(0, {_f(yh)}, {_f(nz)})) | add(cone(0.13, 0.03, 0.22, segs=14, at=(0, {_f(yh - 0.1)}, {_f(nz)}), rot=(90, 0, 0))) | {_c(c3)}"))
        Lb = rng.uniform(0.95, 1.2)
        blade = [(-0.09, 0.05), (0.11, 0.05), (0.06, Lb * 0.55), (0.012, Lb), (-0.04, Lb * 0.55)]
        nb = rng.choice([3, 3, 3, 2, 4])
        parts.append(("rotor_blades", f"rotor_blades = extrude2d({_pts(blade)}, -0.018, 0.018) | rot(90, 0, 0) | radial({nb}, axis=y) | move(0, {_f(yh)}, {_f(nz)}) | {_c(WHITE)}"))
        parts.append(("tower_door", f"tower_door = box(0.12, 0.07, 0.26, at=(0, {_f(-(rb - (rb - rt) * 0.2 / H) + 0.0)}, 0.24)) | {_c(c3)}"))
        parts.append(("anemometer", f"anemometer = cyl(0.015, 0.16, segs=8, at=(0, {_f(nl * 0.35)}, {_f(nz + 0.13 + 0.04)})) | add(box(0.2, 0.025, 0.025, at=(0, {_f(nl * 0.35)}, {_f(nz + 0.22 + 0.04)}))) | {_c(c4)}"))
        return style, parts

    if style == "tower_crane":
        s = rng.uniform(0.09, 0.12)
        Hm = rng.uniform(2.3, 2.8)
        bs = s * 4.2
        parts.append(("base_ballast", f"base_ballast = box({_f(bs)}, {_f(bs)}, 0.18, z0=0) | bevel(top_rim, 0.015) | {_m('concrete', c4, 0.1, 0.8)}"))
        parts.append(("mast_chords", f"mast_chords = cyl(0.025, {_f(Hm)}, segs=8, at=({_f(s)}, {_f(s)}, {_f(0.15 + Hm * 0.5)})) | mirror(x) | mirror(y) | {_c(c1)}"))
        nr = rng.choice([8, 9, 10])
        dz = (Hm - 0.1) / nr
        rung = f"box({_f(2 * s)}, 0.026, 0.026, at=(0, {_f(s)}, 0)) | mirror(y)"
        diags = " | add(".join(f"tube([({_f(-s)}, {_f(-s)}, {_f(0.19 + k * dz)}), ({_f(s)}, {_f(-s)}, {_f(0.19 + (k + 1) * dz)})], r=0.012, segs=6)" for k in range(nr))
        diags += ")" * (nr - 1)
        parts.append(("mast_rungs", f"mast_rungs = {rung} | array({nr}, (0, 0, {_f(dz)})) | move(0, 0, 0.19) | {_c(c1)}"))
        parts.append(("mast_braces", f"mast_braces = {diags} | radial(4) | {_c(c1)}"))
        zs = 0.15 + Hm - 0.04
        parts.append(("slewing_cab", f"slewing_cab = cyl({_f(s * 1.9)}, 0.1, segs=14, z0={_f(zs)}) | add(box(0.17, 0.22, 0.19, at=({_f(s * 2.0)}, {_f(-s * 1.2)}, {_f(zs + 0.12)}))) | {_c(c3)}"))
        Lj = rng.uniform(1.5, 1.9)
        zb = zs + 0.07
        zt = zb + 0.13
        nseg = rng.choice([6, 7, 8])
        d = Lj / nseg
        zz = "".join(f" | add(tube([(0, {_f(-0.02 - k * d)}, {_f(zt)}), (0.07, {_f(-0.02 - (k + 1) * d)}, {_f(zb)})], r=0.012, segs=6) | mirror(x))" for k in range(nseg))
        parts.append(("jib_truss", f"jib_truss = cyl(0.02, {_f(Lj)}, segs=8, axis=y, at=(0, {_f(-0.02 - Lj * 0.5)}, {_f(zt)})) | add(cyl(0.02, {_f(Lj)}, segs=8, axis=y, at=(0.07, {_f(-0.02 - Lj * 0.5)}, {_f(zb)})) | mirror(x)) {zz} | {_c(c1)}"))
        Lc = Lj * rng.uniform(0.28, 0.36)
        parts.append(("counter_jib", f"counter_jib = cyl(0.02, {_f(Lc)}, segs=8, axis=y, at=(0.07, {_f(0.02 + Lc * 0.5)}, {_f(zb)})) | mirror(x) | add(box(0.2, 0.14, 0.22, at=(0, {_f(Lc - 0.06)}, {_f(zb - 0.10)}))) | add(box(0.18, 0.12, 0.16, at=(0, {_f(Lc - 0.22)}, {_f(zb - 0.07)}))) | {_m('concrete', c4, 0.1, 0.8)}"))
        zap = zt + 0.34
        ytie = -0.02 - Lj * 0.6
        parts.append(("apex_ties", f"apex_ties = box(0.07, 0.07, 0.38, at=(0, 0, {_f(zt - 0.04 + 0.19)})) | add(tube([(0, 0.0, {_f(zap)}), (0, {_f(ytie)}, {_f(zt)})], r=0.012, segs=6)) | add(tube([(0, 0.0, {_f(zap)}), (0, {_f(Lc * 0.8)}, {_f(zb + 0.02)})], r=0.012, segs=6)) | {_c(c3)}"))
        yt = -0.02 - Lj * rng.uniform(0.5, 0.78)
        hang = rng.uniform(0.6, 0.95)
        parts.append(("trolley_hook", f"trolley_hook = box(0.1, 0.12, 0.06, at=(0, {_f(yt)}, {_f(zt - 0.03)})) | add(cyl(0.01, {_f(hang)}, segs=8, at=(0, {_f(yt)}, {_f(zt - 0.06 - hang * 0.5 + 0.02)}))) | add(box(0.09, 0.07, 0.1, at=(0, {_f(yt)}, {_f(zt - 0.06 - hang + 0.01)}))) | {_c(c2)}"))
        return style, parts

    if style == "oil_pumpjack":
        sl = rng.uniform(1.9, 2.2)
        sw = rng.uniform(0.62, 0.74)
        parts.append(("skid_base", f"skid_base = box({_f(sw)}, {_f(sl)}, 0.1, z0=0) | bevel(top_rim, 0.015) | {_m('steel', c4, 0.8, 0.4)}"))
        Hp = rng.uniform(0.95, 1.1)
        leg = f"[({_f(sw * 0.32)}, {_f(sl * 0.14)}, 0.07), (0.06, 0, {_f(Hp)})]"
        parts.append(("sampson_legs", f"sampson_legs = tube({leg}, r=0.04, segs=8) | mirror(x) | mirror(y) | {_c(c1)}"))
        tilt = rng.uniform(-8, 8)
        t = math.radians(tilt)
        Lf = rng.uniform(0.72, 0.85)
        Lr = rng.uniform(0.52, 0.6)
        beam = [(-Lf, 0.08), (Lr, 0.07), (Lr, -0.07), (-Lf + 0.26, -0.07), (-Lf, -0.26)]
        parts.append(("walking_beam", f"walking_beam = {_planar_yz(beam, 0.07)} | rot({_f(tilt)}, 0, 0) | move(0, 0, {_f(Hp)}) | {_c(c3)}"))
        ygb = sl * 0.5 - 0.42
        gz = 0.1 + 0.22
        parts.append(("gear_box", f"gear_box = box(0.22, 0.34, 0.3, at=(0, {_f(ygb)}, {_f(0.1 - 0.03 + 0.15)})) | bevel(sharp, 0.02) | add(cyl(0.08, 0.3, segs=12, axis=y, at=(0, {_f(ygb + 0.28)}, {_f(0.1 - 0.03 + 0.12)}))) | {_c(c2)}"))
        parts.append(("crank_discs", f"crank_discs = cyl(0.22, 0.06, segs=16, axis=x, at=(0.1, {_f(ygb)}, {_f(gz)})) | mirror(x) | {_m('iron', c4, 0.8, 0.4)}"))
        yr = Lr * math.cos(t)
        zr = Hp + Lr * math.sin(t)
        pit = f"[(0.1, {_f(ygb)}, {_f(gz + 0.16)}), (0.05, {_f(yr - 0.05)}, {_f(zr)})]"
        parts.append(("pitman_arms", f"pitman_arms = tube({pit}, r=0.022, segs=8) | mirror(x) | {_c(c1)}"))
        yf = -Lf * math.cos(t) + 0.24 * math.sin(t)
        zf = Hp - Lf * math.sin(t) - 0.24 * math.cos(t)
        ywell = yf
        wh = rng.uniform(0.42, 0.55)
        parts.append(("wellhead", f"wellhead = cyl(0.08, {_f(wh)}, segs=12, z0={_f(0.1 - 0.03)}) | add(cyl(0.05, 0.1, segs=10, axis=x, at=(0, 0, {_f(wh * 0.5)}))) | move(0, {_f(ywell)}, 0) | {_c(c3)}"))
        zt0 = 0.1 - 0.03 + wh - 0.03
        parts.append(("polished_rod", f"polished_rod = cyl(0.02, {_f(zf + 0.04 - zt0)}, segs=8, at=(0, {_f(ywell)}, {_f((zf + 0.04 + zt0) * 0.5)})) | {_m('chrome', WHITE, 0.9, 0.2)}"))
        return style, parts

    if style == "solar_tracker":
        pw = rng.uniform(0.9, 1.1)
        pl = rng.uniform(0.62, 0.8)
        n = rng.choice([2, 3, 4])
        gap = 0.03
        zt = rng.uniform(0.85, 1.05)
        pr = rng.uniform(0.3, 0.4)
        parts.append(("base_plinth", f"base_plinth = cyl({_f(pr)}, 0.1, segs=16, z0=0) | bevel(top_rim, 0.012) | {_m('concrete', c4, 0.1, 0.8)}"))
        parts.append(("pedestal_pole", f"pedestal_pole = cyl(0.06, {_f(zt - 0.12)}, segs=12, z0=0.07) | {_m('alu', c4, 0.85, 0.3)}"))
        parts.append(("drive_housing", f"drive_housing = box(0.24, 0.24, 0.22, at=(0, 0, {_f(zt)})) | bevel(sharp, 0.02) | {_c(c3)}"))
        total = n * pw + (n - 1) * gap
        parts.append(("torque_tube", f"torque_tube = cyl(0.04, {_f(total + 0.1)}, segs=10, axis=x, at=(0, 0, {_f(zt)})) | {_m('steel', c4, 0.85, 0.3)}"))
        tilt = rng.uniform(15, 40)
        x0 = -(n - 1) * (pw + gap) * 0.5
        parts.append(("panel_array", f"panel_array = box({_f(pw)}, {_f(pl)}, 0.04, at=({_f(x0)}, 0, 0)) | array({n}, ({_f(pw + gap)}, 0, 0)) | rot({_f(tilt)}, 0, 0) | move(0, 0, {_f(zt)}) | {_c((0.10, 0.16, 0.34))}"))
        t = math.radians(tilt)
        yl = pl * 0.32
        ya = yl * math.cos(t) + 0.01 * math.sin(t)
        za = zt + yl * math.sin(t) - 0.01 * math.cos(t)
        ax = x0 + ((n // 2) * (pw + gap))
        parts.append(("panel_frames", f"panel_frames = box(0.05, {_f(pl * 0.9)}, 0.05, at=({_f(x0)}, 0, 0)) | array({n}, ({_f(pw + gap)}, 0, 0)) | rot({_f(tilt)}, 0, 0) | move(0, 0, {_f(zt)}) | {_m('alu', c4, 0.85, 0.3)}"))
        parts.append(("actuator_arm", f"actuator_arm = tube([({_f(ax)}, {_f(pr * 0.5)}, 0.2), ({_f(ax)}, {_f(ya)}, {_f(za)})], r=0.025, segs=8) | {_c(c1)}"))
        parts.append(("controller_box", f"controller_box = box(0.16, 0.1, 0.22, at=(0, {_f(-0.1)}, {_f(0.35)})) | bevel(sharp, 0.012) | {_c(c2)}"))
        return style, parts

    # waterwheel_mill
    mw = rng.uniform(1.0, 1.25)
    md = rng.uniform(0.85, 1.05)
    mh = rng.uniform(0.7, 0.86)
    R = rng.uniform(0.5, 0.62)
    W = rng.uniform(0.3, 0.4)
    Rp = R + 0.05
    sb = 0.16
    zw = sb - 0.02 + Rp
    xw = mw * 0.5 + 0.14 + W * 0.5
    slab_x0 = -mw * 0.5 - 0.3
    slab_x1 = xw + W * 0.5 + 0.3
    parts.append(("base_slab", f"base_slab = box({_f(slab_x1 - slab_x0)}, {_f(md + 0.6)}, {_f(sb)}, at=({_f((slab_x0 + slab_x1) * 0.5)}, 0, {_f(sb * 0.5)})) | bevel(top_rim, 0.015) | {_m('stone', c4, 0.05, 0.9)}"))
    parts.append(("water_pool", f"water_pool = box({_f(W + 0.36)}, {_f(md * 0.8)}, 0.05, at=({_f(xw)}, 0, {_f(sb - 0.03 + 0.025)})) | {_m('water', WATER, 0.2, 0.15)}"))
    parts.append(("mill_walls", f"mill_walls = box({_f(mw)}, {_f(md)}, {_f(mh)}, at=(0, 0, {_f(sb - 0.03 + mh * 0.5)})) | bevel(vertical, 0.02) | {_c(c2)}"))
    rh = rng.uniform(0.38, 0.5)
    zr = sb - 0.03 + mh - 0.03
    roof = [(-mw * 0.5 - 0.1, zr), (mw * 0.5 + 0.1, zr), (0, zr + rh)]
    parts.append(("mill_roof", f"mill_roof = extrude2d({_pts(roof)}, {_f(-md * 0.5 - 0.08)}, {_f(md * 0.5 + 0.08)}) | rot(90, 0, 0) | {_c(c1)}"))
    ax0 = mw * 0.5 - 0.05
    ax1 = xw + W * 0.5 + 0.06
    parts.append(("wheel_axle", f"wheel_axle = cyl(0.06, {_f(ax1 - ax0)}, segs=12, axis=x, at=({_f((ax0 + ax1) * 0.5)}, 0, {_f(zw)})) | {_m('iron', c4, 0.8, 0.4)}"))
    ns = rng.choice([6, 8, 8])
    parts.append(("wheel_spokes", f"wheel_spokes = box(0.05, 0.05, {_f(R - 0.03)}, at=(0, 0, {_f((R - 0.03) * 0.5)})) | radial({ns}, axis=x) | add(cyl(0.1, {_f(W * 0.6)}, segs=12, axis=x)) | move({_f(xw)}, 0, {_f(zw)}) | {_c(c1)}"))
    parts.append(("wheel_rim", f"wheel_rim = torus({_f(R - 0.03)}, 0.035, segs=18) | rot(0, 90, 0) | add(torus({_f(R - 0.03)}, 0.035, segs=18) | rot(0, 90, 0) | move({_f(W * 0.5)}, 0, 0) | mirror(x)) | move({_f(xw)}, 0, {_f(zw)}) | {_c(c3)}"))
    npd = rng.choice([10, 12, 14])
    parts.append(("wheel_paddles", f"wheel_paddles = box({_f(W)}, 0.04, 0.12, at=(0, 0, {_f(R - 0.01)})) | radial({npd}, axis=x) | move({_f(xw)}, 0, {_f(zw)}) | {_c(c2)}"))
    fl = f"[({_f(mw * 0.5 - 0.1)}, 0, {_f(zr - 0.12)}), ({_f(xw)}, 0, {_f(zw + Rp + 0.04)})]"
    parts.append(("flume", f"flume = tube({fl}, r=0.06, segs=10) | {_c(c4)}"))
    parts.append(("mill_door", f"mill_door = box(0.28, 0.07, {_f(mh * 0.6)}, at=(0, {_f(-md * 0.5)}, {_f(sb - 0.03 + mh * 0.3)})) | {_c(c3)}"))
    return style, parts


GENERATORS: dict[str, Callable[[random.Random, str | None], tuple[str, list[tuple[str, str]]]]] = {
    "watercraft": _gen_watercraft,
    "aerospace_space": _gen_aerospace_space,
    "energy_machinery": _gen_energy_machinery,
}
