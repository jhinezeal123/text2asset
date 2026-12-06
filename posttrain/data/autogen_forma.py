"""Structured Procedural Forma-Pipe 0.4.5 Auto-Generator (8 families × 5 subtypes = 40 archetypes).

Generates clean, watertight, zero-floating, richly structured multi-part Forma-Pipe programs
across 8 geometric families (`cad_assembly`, `arch_structure`, `vehicle_mech`, `vessel_organic`,
`furniture_prop`, `abstract_sculpture`, `tool_instrument`, `creature_bot`) and writes verified
pairs directly into an append-friendly per-sample store (`dataset/sample/<id>/`).

Usage:
  python posttrain/data/autogen_forma.py --out dataset/sample --count-per-family 30 --workers 8 --res 320
  python posttrain/data/autogen_forma.py --preview --count-per-family 4 --out results/autogen_preview --workers 4
"""

from __future__ import annotations

import argparse
import base64
import html
import importlib
import io
import json
import os
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
PT = os.path.dirname(HERE)
if PT not in sys.path:
    sys.path.insert(0, PT)

from agent.program import Program  # noqa: E402
from data import sample_store  # noqa: E402
from data.families import PALETTES, _c, _f, _m, _pick_pal  # noqa: E402
from env.pool import HarnessPool  # noqa: E402
from env.reward import STD_AZ  # noqa: E402

FAMILIES = (
    "cad_assembly",
    "arch_structure",
    "vehicle_mech",
    "vessel_organic",
    "furniture_prop",
    "abstract_sculpture",
    "tool_instrument",
    "creature_bot",
)

FAMILY_SUBTYPES: dict[str, tuple[str, ...]] = {
    "cad_assembly": ("gearbox", "vertical_pump", "valve_manifold", "electric_motor", "hydraulic_press"),
    "arch_structure": ("pagoda_tower", "arched_pavilion", "gatehouse", "lighthouse", "bridge_arch"),
    "vehicle_mech": ("rover", "starfighter", "mech", "locomotive", "helicopter"),
    "vessel_organic": ("amphora_urn", "lantern_totem", "chalice_bloom", "teapot_kettle", "bonsai_crystal"),
    "furniture_prop": ("armchair", "slatted_cabinet", "console_desk", "bookshelf_unit", "floor_clock"),
    "abstract_sculpture": ("twisted_totem", "interlock_rings", "radial_turbine", "mobius_arch", "crystal_cluster"),
    "tool_instrument": ("microscope", "telescope", "camera_retro", "anvil_forge", "compass_astrolabe"),
    "creature_bot": ("quadruped_bot", "quad_drone", "owl_automaton", "turret_sentry", "crab_walker"),
}


# ---------------------------------------------------------------------------------------------- 1. CAD Assembly
def _gen_cad_assembly(rng: random.Random, subtype: str | None = None) -> tuple[str, list[tuple[str, str]]]:
    c1, c2, c3, c4 = _pick_pal(rng)
    parts: list[tuple[str, str]] = []
    style = subtype or rng.choice(FAMILY_SUBTYPES["cad_assembly"])

    if style == "vertical_pump":
        r0 = rng.uniform(0.55, 0.72)
        bh = 0.12
        parts.append(("base_flange", f"base_flange = cyl({_f(r0)}, {_f(bh)}, segs=18, z0=0) | bevel(top_rim, 0.018) | {_m('steel', c4, 0.85, 0.35)}"))
        parts.append(("flange_bolts", f"flange_bolts = cyl(0.055, {_f(bh + 0.06)}, segs=6, at=({_f(r0 * 0.80)}, 0, {_f((bh + 0.06) * 0.5)})) | radial(8) | {_m('brass', c3, 0.9, 0.28)}"))
        cr = r0 * 0.56
        ch = rng.uniform(0.75, 1.05)
        parts.append(("pump_barrel", f"pump_barrel = cyl({_f(cr)}, {_f(ch)}, segs=20, z0={_f(bh * 0.7)}) | add(cyl({_f(cr * 1.14)}, 0.08, segs=20, z0={_f(bh * 0.7 + ch * 0.88)})) | {_c(c1)}"))
        parts.append(("cooling_fins", f"cooling_fins = box({_f(cr * 0.36)}, 0.035, {_f(ch * 0.68)}, at=({_f(cr * 0.96)}, 0, {_f(bh * 0.7 + ch * 0.44)})) | radial(8) | {_m('alu', c2, 0.85, 0.3)}"))
        noz_z = bh + ch * 0.52
        parts.append(("side_nozzles", f"side_nozzles = cyl(0.13, 0.44, segs=16, axis=x) | add(cyl(0.20, 0.06, segs=14, axis=x, at=(0.20, 0, 0))) | move({_f(cr * 0.92)}, 0, {_f(noz_z)}) | mirror(x) | {_m('steel', c2, 0.88, 0.25)}"))
        parts.append(("top_motor_cap", f"top_motor_cap = cyl({_f(cr * 0.96)}, 0.18, segs=18, z0={_f(bh * 0.7 + ch - 0.02)}) | add(cone({_f(cr * 0.85)}, {_f(cr * 0.32)}, 0.16, segs=18, z0={_f(bh * 0.7 + ch + 0.14)})) | {_c(c3)}"))
        parts.append(("bypass_tube", f"bypass_tube = arc_tube(center=(0, 0, 0), rx=0.22, rz=0.28, start=-90, end=90, r=0.042, segs=10) | rot(0, 0, -90) | move(0, {_f(-cr * 0.80)}, {_f(bh + ch * 0.45)}) | {_m('copper', c3, 0.85, 0.3)}"))
        return style, parts

    if style == "valve_manifold":
        bw, bd, bh = rng.uniform(1.15, 1.45), rng.uniform(0.68, 0.86), rng.uniform(0.46, 0.58)
        parts.append(("base_skid", f"base_skid = box({_f(bw * 1.12)}, {_f(bd * 1.18)}, 0.11, z0=0) | bevel(top_rim, 0.02) | {_m('steel', c4, 0.85, 0.35)}"))
        parts.append(("manifold_block", f"manifold_block = box({_f(bw)}, {_f(bd)}, {_f(bh)}, z0=0.08) | bevel(sharp, 0.025) | cut(box({_f(bw * 0.26)}, {_f(bd + 0.08)}, {_f(bh * 0.40)}, at=(0, 0, {_f(0.08 + bh * 0.40)}))) | {_c(c1)}"))
        parts.append(("end_flanges", f"end_flanges = cyl(0.18, 0.24, segs=16, axis=x) | add(cyl(0.25, 0.06, segs=14, axis=x, at=(0.10, 0, 0))) | move({_f(bw * 0.46)}, 0, {_f(0.08 + bh * 0.52)}) | mirror(x) | {_m('alu', c2, 0.88, 0.25)}"))
        vx = bw * 0.30
        vz = 0.08 + bh - 0.03
        parts.append(("valve_bonnets", f"valve_bonnets = cyl(0.14, 0.24, segs=14, z0={_f(vz)}) | add(cyl(0.06, 0.22, segs=12, z0={_f(vz + 0.20)})) | move({_f(vx)}, 0, 0) | mirror(x) | {_m('brass', c3, 0.9, 0.28)}"))
        parts.append(("handwheels", f"handwheels = torus(0.20, 0.028, segs=16) | add(cyl(0.02, 0.38, segs=8, axis=x)) | add(cyl(0.02, 0.38, segs=8, axis=y)) | move({_f(vx)}, 0, {_f(vz + 0.40)}) | mirror(x) | {_c(c3)}"))
        parts.append(("front_gauge", f"front_gauge = cyl(0.045, 0.16, segs=10, axis=y, at=(0, {_f(-bd * 0.44)}, {_f(0.08 + bh * 0.80)})) | add(cyl(0.13, 0.06, segs=16, axis=y, at=(0, {_f(-bd * 0.53)}, {_f(0.08 + bh * 0.80)}))) | {_c(c2)}"))
        parts.append(("port_threads", f"port_threads = thread(0.06, 0.09, 0.038, 3) | rot(90, 0, 0) | move({_f(bw * 0.30)}, {_f(-bd * 0.44)}, {_f(0.08 + bh * 0.44)}) | mirror(x) | {_m('brass', c3, 0.88, 0.3)}"))
        return style, parts

    if style == "electric_motor":
        r = rng.uniform(0.32, 0.42)
        ln = rng.uniform(0.75, 0.98)
        cz = r + 0.14
        parts.append(("mount_feet", f"mount_feet = box({_f(r * 1.45)}, {_f(ln * 0.72)}, 0.10, z0=0) | bevel(sharp, 0.015) | add(box({_f(r * 0.45)}, {_f(ln * 0.62)}, 0.18, at=({_f(r * 0.45)}, 0, 0.14)) | mirror(x)) | {_m('iron', c4, 0.85, 0.35)}"))
        parts.append(("stator_barrel", f"stator_barrel = cyl({_f(r)}, {_f(ln)}, segs=20, axis=y, at=(0, 0, {_f(cz)})) | {_c(c1)}"))
        parts.append(("cooling_ribs", f"cooling_ribs = box(0.028, {_f(ln * 0.80)}, {_f(r * 0.30)}, at=(0, 0, {_f(cz * 0 + r * 0.98)})) | radial(12, axis=y) | move(0, 0, {_f(cz)}) | {_m('alu', c2, 0.85, 0.3)}"))
        parts.append(("end_bells", f"end_bells = cone({_f(r * 0.98)}, {_f(r * 0.62)}, 0.16, segs=18) | rot(90, 0, 0) | move(0, {_f(-ln * 0.48)}, {_f(cz)}) | mirror(y) | {_m('steel', c4, 0.88, 0.28)}"))
        parts.append(("motor_shaft", f"motor_shaft = cyl({_f(r * 0.24)}, {_f(ln * 0.42)}, segs=16, axis=y, at=(0, {_f(-ln * 0.64)}, {_f(cz)})) | add(cyl({_f(r * 0.34)}, 0.06, segs=14, axis=y, at=(0, {_f(-ln * 0.56)}, {_f(cz)}))) | {_m('chrome', c2, 0.92, 0.2)}"))
        parts.append(("terminal_box", f"terminal_box = box(0.24, 0.26, 0.18, at=(0, 0, {_f(cz + r + 0.05)})) | bevel(sharp, 0.015) | {_c(c3)}"))
        parts.append(("conduit_gland", f"conduit_gland = cyl(0.045, 0.14, segs=10, axis=x, at=(0.14, 0, {_f(cz + r + 0.06)})) | add(torus(0.055, 0.018, segs=10) | rot(0, 90, 0) | move(0.18, 0, {_f(cz + r + 0.06)})) | {_m('brass', c3, 0.9, 0.25)}"))
        return style, parts

    if style == "hydraulic_press":
        pw = rng.uniform(0.95, 1.25)
        pd = rng.uniform(0.62, 0.78)
        ph = rng.uniform(1.35, 1.65)
        parts.append(("base_platen", f"base_platen = box({_f(pw)}, {_f(pd)}, 0.18, z0=0) | bevel(top_rim, 0.02) | {_m('steel', c4, 0.85, 0.35)}"))
        cx = pw * 0.39
        parts.append(("twin_columns", f"twin_columns = cyl(0.085, {_f(ph)}, segs=14, z0=0.14) | move({_f(cx)}, 0, 0) | mirror(x) | {_m('chrome', c2, 0.92, 0.22)}"))
        parts.append(("crown_head", f"crown_head = box({_f(pw * 1.04)}, {_f(pd * 0.86)}, 0.24, z0={_f(ph)}) | bevel(sharp, 0.02) | {_c(c1)}"))
        parts.append(("main_ram", f"main_ram = cyl(0.16, 0.42, segs=16, at=(0, 0, {_f(ph - 0.12)})) | add(cyl(0.095, 0.36, segs=14, at=(0, 0, {_f(ph - 0.42)}))) | add(box({_f(pw * 0.56)}, {_f(pd * 0.64)}, 0.10, at=(0, 0, {_f(ph - 0.62)}))) | {_m('brass', c3, 0.88, 0.28)}"))
        parts.append(("work_bolster", f"work_bolster = box({_f(pw * 0.46)}, {_f(pd * 0.56)}, 0.14, z0=0.16) | bevel(top_rim, 0.015) | {_c(c2)}"))
        parts.append(("side_reservoir", f"side_reservoir = box(0.24, {_f(pd * 0.66)}, 0.48, at=({_f(cx + 0.14)}, 0, 0.48)) | bevel(sharp, 0.018) | {_c(c3)}"))
        parts.append(("top_gauge", f"top_gauge = cyl(0.04, 0.14, segs=10, axis=y, at=(0, {_f(-pd * 0.42)}, {_f(ph + 0.12)})) | add(cyl(0.11, 0.05, segs=14, axis=y, at=(0, {_f(-pd * 0.50)}, {_f(ph + 0.12)}))) | {_c(c2)}"))
        return style, parts

    # gearbox (default)
    bw = rng.uniform(0.9, 1.35)
    bd = rng.uniform(0.75, 1.15)
    bh = rng.uniform(0.10, 0.16)
    hx, hy = bw * 0.5, bd * 0.5

    if rng.random() < 0.6:
        ch = min(bw, bd) * 0.16
        hr_h = min(bw, bd) * 0.09
        ox, oy = bw * 0.34, bd * 0.32
        pts = f"[({_f(-hx)},{_f(-hy + ch)}),({_f(-hx + ch)},{_f(-hy)}),({_f(hx - ch)},{_f(-hy)}),({_f(hx)},{_f(-hy + ch)}),({_f(hx)},{_f(hy - ch)}),({_f(hx - ch)},{_f(hy)}),({_f(-hx + ch)},{_f(hy)}),({_f(-hx)},{_f(hy - ch)})]"
        h1 = f"[({_f(-ox - hr_h)},{_f(-oy - hr_h)}),({_f(-ox + hr_h)},{_f(-oy - hr_h)}),({_f(-ox + hr_h)},{_f(-oy + hr_h)}),({_f(-ox - hr_h)},{_f(-oy + hr_h)})]"
        h2 = f"[({_f(ox - hr_h)},{_f(oy - hr_h)}),({_f(ox + hr_h)},{_f(oy - hr_h)}),({_f(ox + hr_h)},{_f(oy + hr_h)}),({_f(ox - hr_h)},{_f(oy + hr_h)})]"
        parts.append(("base_plate", f"base_plate = extrude2d({pts}, 0, {_f(bh)}, holes=[{h1}, {h2}]) | bevel(top_rim, 0.015) | {_m('steel', c4, 0.85, 0.35)}"))
    else:
        parts.append(("base_plate", f"base_plate = box({_f(bw)}, {_f(bd)}, {_f(bh)}, z0=0) | bevel(sharp, 0.02, segs=2) | {_m('steel', c4, 0.85, 0.35)}"))

    bx, by = bw * 0.36, bd * 0.34
    parts.append((
        "mount_bolts",
        f"mount_bolts = cyl({_f(min(bw, bd) * 0.07)}, {_f(bh + 0.07)}, segs=6, z0=0) | array(2, ({_f(2 * bx)}, 0, 0)) | move({_f(-bx)}, {_f(-by)}, 0) | mirror(y) | {_m('brass', c3, 0.9, 0.28)}",
    ))

    hr = rng.uniform(0.24, 0.34)
    hz = bh + rng.uniform(0.32, 0.48)
    hy_thick = rng.uniform(0.26, 0.38)
    parts.append((
        "main_housing",
        f"main_housing = box({_f(hr * 2.3)}, {_f(hy_thick)}, {_f(hz - bh * 0.5)}, z0={_f(bh * 0.6)})"
        f" | add(cyl({_f(hr)}, {_f(hy_thick)}, segs=20, axis=y, at=(0, 0, {_f(hz)})))"
        f" | bevel(sharp, 0.018) | cut(cyl({_f(hr * 0.52)}, {_f(hy_thick + 0.10)}, segs=18, axis=y, at=(0, 0, {_f(hz)})))"
        f" | {_c(c1)}",
    ))

    fl_t = rng.uniform(0.06, 0.09)
    parts.append((
        "bearing_collar",
        f"bearing_collar = pipe({_f(hr * 0.84)}, {_f(hr * 0.50)}, {_f(hy_thick + 0.14)}, segs=20) | rot(90, 0, 0) | move(0, 0, {_f(hz)})"
        f" | add(pipe({_f(hr * 1.06)}, {_f(hr * 0.52)}, {_f(fl_t)}, segs=20) | rot(90, 0, 0) | move(0, {_f(-hy_thick * 0.5 - fl_t * 0.4)}, {_f(hz)}))"
        f" | {_m('alu', c2, 0.88, 0.25)}",
    ))

    sh_len = hy_thick + rng.uniform(0.38, 0.56)
    parts.append((
        "drive_shaft",
        f"drive_shaft = cyl({_f(hr * 0.48)}, {_f(sh_len)}, segs=18, axis=y, at=(0, 0, {_f(hz)})) | {_m('chrome', c2, 0.92, 0.2)}",
    ))

    n_teeth = rng.choice([12, 14, 16, 18])
    mod = round(hr * 1.65 / n_teeth, 3)
    gy_front = -sh_len * 0.40
    parts.append((
        "primary_gear",
        f"primary_gear = gear({n_teeth}, m={_f(mod)}, h={_f(0.09)}, bore={_f(hr * 0.44)}) | rot(90, 0, 0) | move(0, {_f(gy_front)}, {_f(hz)}) | {_m('brass', c3, 0.9, 0.28)}",
    ))

    if rng.random() < 0.55:
        r_th = hr * 0.44
        parts.append((
            "threaded_spindle",
            f"threaded_spindle = thread({_f(r_th * 0.78)}, {_f(r_th)}, 0.045, 4) | rot(-90, 0, 0) | move(0, {_f(sh_len * 0.35)}, {_f(hz)}) | {_m('steel', c4, 0.85, 0.3)}",
        ))
    else:
        parts.append((
            "flywheel_hub",
            f"flywheel_hub = pipe({_f(hr * 0.95)}, {_f(hr * 0.42)}, 0.07, segs=18) | rot(90, 0, 0)"
            f" | add(cyl(0.045, 0.08, segs=10, axis=y, at=(0, 0, {_f(hr * 0.68)})) | radial(6, axis=y))"
            f" | move(0, {_f(sh_len * 0.38)}, {_f(hz)}) | {_m('steel', c4, 0.85, 0.3)}",
        ))

    if rng.random() < 0.6:
        parts.append((
            "cooling_fins",
            f"cooling_fins = box({_f(hr * 2.15)}, 0.025, 0.14, at=(0, {_f(-hy_thick * 0.36)}, {_f(hz + hr * 0.88)})) | array(5, (0, {_f(hy_thick * 0.18)}, 0)) | {_m('alu', c2, 0.85, 0.3)}",
        ))
    else:
        parts.append((
            "valve_cap",
            f"valve_cap = cyl({_f(hr * 0.45)}, 0.16, segs=14, at=(0, 0, {_f(hz + hr * 0.95)})) | add(torus({_f(hr * 0.55)}, 0.035, segs=14, at=(0, 0, {_f(hz + hr * 1.12)}))) | {_c(c3)}",
        ))

    mx = hr * 1.05
    parts.append((
        "conduit_pipe",
        f"conduit_pipe = tube([({_f(mx - 0.10)}, 0, {_f(hz)}), ({_f(mx + 0.15)}, 0, {_f(hz)}), ({_f(mx + 0.15)}, 0, {_f(bh + 0.09)}), ({_f(mx - 0.04)}, 0, {_f(bh * 0.7)})], r=0.045, segs=10)"
        f" | add(cyl(0.075, 0.07, segs=12, at=({_f(mx + 0.15)}, 0, {_f(bh + 0.07)}))) | mirror(x) | {_m('copper', c3, 0.85, 0.32)}",
    ))
    return style, parts


# ---------------------------------------------------------------------------------------------- 2. Architecture / Tower / Pavilion
def _gen_arch_structure(rng: random.Random, subtype: str | None = None) -> tuple[str, list[tuple[str, str]]]:
    c1, c2, c3, c4 = _pick_pal(rng)
    parts: list[tuple[str, str]] = []
    style = subtype or rng.choice(FAMILY_SUBTYPES["arch_structure"])

    if style == "pagoda_tower":
        w0 = rng.uniform(1.1, 1.45)
        h1 = rng.uniform(0.75, 1.0)
        parts.append(("plinth", f"plinth = box({_f(w0 * 1.24)}, {_f(w0 * 1.24)}, 0.22, z0=0) | bevel(top_rim, 0.03) | add(box({_f(w0 * 1.08)}, {_f(w0 * 1.08)}, 0.16, z0=0.18)) | {_c(c4)}"))
        door_w, door_h = w0 * 0.34, h1 * 0.56
        parts.append(("lower_core", f"lower_core = box({_f(w0)}, {_f(w0)}, {_f(h1)}, z0=0.30) | cut(box({_f(door_w)}, {_f(w0 + 0.12)}, {_f(door_h)}, z0=0.30)) | {_c(c2)}"))
        parts.append(("corner_pillars", f"corner_pillars = cyl(0.075, {_f(h1 + 0.06)}, segs=10, at=({_f(w0 * 0.48)}, {_f(w0 * 0.48)}, {_f(0.30 + h1 * 0.5)})) | mirror(x) | mirror(y) | {_c(c3)}"))
        z_cur = 0.30 + h1 - 0.03
        tiers = rng.choice([2, 3])
        for ti in range(tiers):
            sc = 0.84 ** ti
            ew = w0 * 1.38 * sc
            mw = w0 * 0.82 * sc
            eh = 0.22 * sc
            th = h1 * 0.72 * sc
            roof_pts = f"[({_f(z_cur)}, [({_f(-ew*0.5)},{_f(-ew*0.5)}),({_f(ew*0.5)},{_f(-ew*0.5)}),({_f(ew*0.5)},{_f(ew*0.5)}),({_f(-ew*0.5)},{_f(ew*0.5)})]), ({_f(z_cur + eh)}, [({_f(-mw*0.52)},{_f(-mw*0.52)}),({_f(mw*0.52)},{_f(-mw*0.52)}),({_f(mw*0.52)},{_f(mw*0.52)}),({_f(-mw*0.52)},{_f(mw*0.52)})])]"
            parts.append((f"eaves_{ti + 1}", f"eaves_{ti + 1} = loft({roof_pts}) | bevel(all, 0.015) | {_c(c1)}"))
            z_cur += eh - 0.02
            if ti < tiers - 1:
                parts.append((f"tier_{ti + 2}", f"tier_{ti + 2} = box({_f(mw)}, {_f(mw)}, {_f(th)}, z0={_f(z_cur)}) | add(box({_f(mw * 1.12)}, {_f(mw * 1.12)}, 0.07, z0={_f(z_cur)})) | {_c(c2)}"))
                z_cur += th - 0.02
            else:
                parts.append(("spire_roof", f"spire_roof = cone({_f(mw * 0.55)}, 0.05, {_f(th * 0.9)}, segs=8, z0={_f(z_cur)}) | add(cyl(0.055, {_f(th * 0.7)}, segs=10, z0={_f(z_cur + th * 0.75)})) | add(sphere(0.09, segs=12, at=(0, 0, {_f(z_cur + th * 1.45)}))) | {_m('gold', c3, 0.85, 0.3)}"))
        parts.append(("entry_steps", f"entry_steps = box({_f(door_w * 1.5)}, 0.34, 0.14, at=(0, {_f(-w0 * 0.62)}, 0.07)) | add(box({_f(door_w * 1.3)}, 0.20, 0.26, at=(0, {_f(-w0 * 0.54)}, 0.13))) | {_c(c4)}"))
        return style, parts

    if style == "arched_pavilion":
        r = rng.uniform(0.85, 1.15)
        n_col = rng.choice([6, 8])
        col_h = rng.uniform(0.95, 1.35)
        parts.append(("stepped_base", f"stepped_base = cyl({_f(r * 1.28)}, 0.14, segs={n_col * 2}, z0=0) | add(cyl({_f(r * 1.10)}, 0.14, segs={n_col * 2}, z0=0.10)) | {_c(c4)}"))
        parts.append(("inner_altar", f"inner_altar = cyl({_f(r * 0.32)}, {_f(col_h * 0.42)}, segs=12, z0=0.20) | add(cone({_f(r * 0.36)}, {_f(r * 0.24)}, 0.12, segs=12, z0={_f(0.20 + col_h * 0.38)})) | {_c(c3)}"))
        parts.append(("colonnade", f"colonnade = cyl(0.075, {_f(col_h)}, segs=12, at=({_f(r * 0.88)}, 0, {_f(0.20 + col_h * 0.5)})) | add(box(0.20, 0.20, 0.08, at=({_f(r * 0.88)}, 0, {_f(0.20 + col_h)}))) | radial({n_col}) | {_c(c2)}"))
        z_top = 0.20 + col_h
        parts.append(("entablature", f"entablature = pipe({_f(r * 1.06)}, {_f(r * 0.62)}, 0.18, segs={n_col * 2}, z0={_f(z_top - 0.02)}) | add(torus({_f(r * 1.04)}, 0.045, segs=16, at=(0, 0, {_f(z_top + 0.14)}))) | {_c(c2)}"))
        parts.append(("dome", f"dome = revolve([({_f(r * 0.96)}, 0), ({_f(r * 0.92)}, 0.24), ({_f(r * 0.68)}, 0.55), ({_f(r * 0.32)}, 0.78), (0.04, 0.88)], segs=20) | move(0, 0, {_f(z_top + 0.12)}) | {_c(c1)}"))
        parts.append(("dome_finial", f"dome_finial = cyl(0.06, 0.24, segs=10, z0={_f(z_top + 0.94)}) | add(sphere(0.09, segs=12, at=(0, 0, {_f(z_top + 1.20)}))) | {_m('brass', c3, 0.88, 0.28)}"))
        return style, parts

    if style == "lighthouse":
        r0 = rng.uniform(0.56, 0.72)
        h = rng.uniform(1.45, 1.85)
        parts.append(("rock_base", f"rock_base = cyl({_f(r0 * 1.32)}, 0.22, segs=10, z0=0) | add(cyl({_f(r0 * 1.12)}, 0.16, segs=10, z0=0.18)) | {_c(c4)}"))
        parts.append(("tower_shaft", f"tower_shaft = cone({_f(r0 * 0.88)}, {_f(r0 * 0.56)}, {_f(h)}, segs=16, z0=0.30) | {_c(c2)}"))
        parts.append(("stripe_band", f"stripe_band = cone({_f(r0 * 0.76)}, {_f(r0 * 0.65)}, {_f(h * 0.34)}, segs=16, z0={_f(0.30 + h * 0.34)}) | {_c(c1)}"))
        zg = 0.30 + h - 0.04
        gr = r0 * 0.76
        parts.append(("gallery_deck", f"gallery_deck = cyl({_f(gr)}, 0.11, segs=16, z0={_f(zg)}) | add(pipe({_f(gr * 0.96)}, {_f(gr * 0.86)}, 0.14, segs=16, z0={_f(zg + 0.09)})) | {_c(c4)}"))
        parts.append(("lantern_room", f"lantern_room = cyl({_f(r0 * 0.44)}, 0.34, segs=14, z0={_f(zg + 0.08)}) | {_m('glow', (1.0, 0.88, 0.45), 0.1, 0.2)}"))
        parts.append(("lantern_roof", f"lantern_roof = cyl(0.028, 0.36, segs=6, at=({_f(r0 * 0.46)}, 0, {_f(zg + 0.24)})) | radial(6) | add(cone({_f(r0 * 0.58)}, 0.04, 0.30, segs=14, z0={_f(zg + 0.40)})) | add(sphere(0.06, segs=10, at=(0, 0, {_f(zg + 0.72)}))) | {_c(c1)}"))
        parts.append(("keeper_annex", f"keeper_annex = box({_f(r0 * 0.96)}, {_f(r0 * 0.92)}, 0.56, at=({_f(r0 * 0.76)}, 0, 0.48)) | bevel(sharp, 0.015) | add(loft([(0.72, [({ _f(r0*0.24) }, { _f(-r0*0.50) }), ({ _f(r0*1.28) }, { _f(-r0*0.50) }), ({ _f(r0*1.28) }, { _f(r0*0.50) }), ({ _f(r0*0.24) }, { _f(r0*0.50) })]), (0.98, [({ _f(r0*0.24) }, -0.06), ({ _f(r0*1.18) }, -0.06), ({ _f(r0*1.18) }, 0.06), ({ _f(r0*0.24) }, 0.06)])])) | {_c(c3)}"))
        return style, parts

    if style == "bridge_arch":
        span = rng.uniform(0.95, 1.25)
        bw = rng.uniform(0.56, 0.72)
        dh = rng.uniform(0.76, 0.96)
        parts.append(("abutment_piers", f"abutment_piers = box(0.36, {_f(bw * 1.12)}, {_f(dh + 0.04)}, at=({_f(span)}, 0, {_f((dh + 0.04) * 0.5)})) | bevel(top_rim, 0.02) | mirror(x) | {_c(c4)}"))
        parts.append(("arch_ribs", f"arch_ribs = arc_tube(center=(0, {_f(-bw * 0.36)}, 0.14), rx={_f(span * 0.96)}, rz={_f(dh * 0.80)}, start=0, end=180, r=0.065, segs=12) | mirror(y) | {_c(c1)}"))
        parts.append(("spandrel_struts", f"spandrel_struts = cyl(0.036, {_f(dh * 0.48)}, segs=8, at=({_f(span * 0.58)}, {_f(-bw * 0.36)}, {_f(dh * 0.72)})) | add(cyl(0.036, {_f(dh * 0.70)}, segs=8, at=({_f(span * 0.80)}, {_f(-bw * 0.36)}, {_f(dh * 0.60)}))) | mirror(x) | mirror(y) | {_c(c3)}"))
        parts.append(("deck_slab", f"deck_slab = box({_f(span * 2.24)}, {_f(bw)}, 0.11, z0={_f(dh * 0.92)}) | bevel(sharp, 0.015) | {_c(c2)}"))
        parts.append(("parapet_rails", f"parapet_rails = box({_f(span * 2.20)}, 0.06, 0.16, at=(0, {_f(-bw * 0.44)}, {_f(dh * 0.92 + 0.16)})) | mirror(y) | {_c(c4)}"))
        parts.append(("lamp_posts", f"lamp_posts = cyl(0.025, 0.30, segs=8, at=({_f(span * 0.88)}, {_f(-bw * 0.44)}, {_f(dh * 0.92 + 0.34)})) | add(sphere(0.055, segs=10, at=({_f(span * 0.88)}, {_f(-bw * 0.44)}, {_f(dh * 0.92 + 0.50)}))) | mirror(x) | mirror(y) | {_m('lamp', (1.0, 0.90, 0.55), 0.1, 0.2)}"))
        return style, parts

    # gatehouse
    gw = rng.uniform(1.4, 1.8)
    gd = rng.uniform(0.75, 1.0)
    gh = rng.uniform(1.0, 1.35)
    parts.append(("gate_plinth", f"gate_plinth = box({_f(gw * 1.12)}, {_f(gd * 1.18)}, 0.18, z0=0) | bevel(top_rim, 0.025) | {_c(c4)}"))
    aw, ah = gw * 0.38, gh * 0.65
    parts.append((
        "gate_wall",
        f"gate_wall = box({_f(gw)}, {_f(gd)}, {_f(gh)}, z0=0.14) | cut(box({_f(aw)}, {_f(gd + 0.12)}, {_f(ah * 0.65)}, z0=0.14) | add(cyl({_f(aw * 0.5)}, {_f(gd + 0.12)}, segs=16, axis=y, at=(0, 0, {_f(0.14 + ah * 0.65)})))) | {_c(c2)}",
    ))
    tw = gw * 0.28
    parts.append((
        "flank_towers",
        f"flank_towers = box({_f(tw)}, {_f(gd * 1.12)}, {_f(gh * 1.28)}, at=({_f(gw * 0.48)}, 0, {_f(0.14 + gh * 0.64)})) | bevel(vertical, 0.03) | mirror(x) | {_c(c2)}",
    ))
    parts.append((
        "tower_roofs",
        f"tower_roofs = cone({_f(tw * 0.76)}, 0.02, 0.44, segs=4, rot=(0, 0, 45), at=({_f(gw * 0.48)}, 0, {_f(0.14 + gh * 1.28 + 0.18)})) | mirror(x) | {_c(c1)}",
    ))
    parts.append((
        "battlements",
        f"battlements = box(0.16, 0.14, 0.18, at=({_f(-gw * 0.30)}, {_f(-gd * 0.42)}, {_f(0.14 + gh + 0.07)})) | array(4, ({_f(gw * 0.20)}, 0, 0)) | mirror(y) | {_c(c4)}",
    ))
    parts.append((
        "crest_badge",
        f"crest_badge = cyl(0.14, 0.08, segs=6, axis=y, at=(0, {_f(-gd * 0.50)}, {_f(0.14 + gh * 0.85)})) | {_m('gold', c3, 0.85, 0.3)}",
    ))
    return style, parts


# ---------------------------------------------------------------------------------------------- 3. Vehicle / Rover / Mech / Craft
def _gen_vehicle_mech(rng: random.Random, subtype: str | None = None) -> tuple[str, list[tuple[str, str]]]:
    c1, c2, c3, c4 = _pick_pal(rng)
    parts: list[tuple[str, str]] = []
    kind = subtype or rng.choice(FAMILY_SUBTYPES["vehicle_mech"])

    if kind == "rover":
        wr = rng.uniform(0.24, 0.32)
        wt = rng.uniform(0.14, 0.20)
        wx = rng.uniform(0.58, 0.76)
        wy = rng.uniform(0.62, 0.82)
        cz = wr * 1.05
        parts.append(("chassis_frame", f"chassis_frame = box({_f(wx * 1.32)}, {_f(wy * 2.15)}, 0.26, z0={_f(wr * 0.65)}) | bevel(sharp, 0.025) | {_c(c4)}"))
        parts.append(("axles", f"axles = cyl(0.06, {_f(wx * 2.08)}, segs=12, axis=x, at=(0, {_f(-wy)}, {_f(wr)})) | add(cyl(0.06, {_f(wx * 2.08)}, segs=12, axis=x, at=(0, {_f(wy)}, {_f(wr)}))) | {_m('steel', c4, 0.85, 0.3)}"))
        parts.append((
            "wheels",
            f"wheels = pipe({_f(wr)}, {_f(wr * 0.44)}, {_f(wt)}, segs=18) | rot(0, 90, 0) | add(cyl({_f(wr * 0.54)}, {_f(wt * 0.85)}, segs=12, axis=x))"
            f" | add(pipe({_f(wr)}, {_f(wr * 0.44)}, {_f(wt)}, segs=18) | rot(0, 90, 0) | add(cyl({_f(wr * 0.54)}, {_f(wt * 0.85)}, segs=12, axis=x)) | move(0, {_f(2 * wy)}, 0))"
            f" | move({_f(wx)}, {_f(-wy)}, {_f(wr)}) | mirror(x) | {_c((0.14, 0.14, 0.16))}",
        ))
        parts.append((
            "upper_hull",
            f"upper_hull = box(1, 1, 1) | deform(\"lattice\", corners=[({_f(-wx*0.72)},{_f(-wy*1.05)},{_f(cz+0.02)}),({_f(wx*0.72)},{_f(-wy*1.05)},{_f(cz+0.02)}),({_f(-wx*0.78)},{_f(wy*1.02)},{_f(cz+0.02)}),({_f(wx*0.78)},{_f(wy*1.02)},{_f(cz+0.02)}),({_f(-wx*0.56)},{_f(-wy*0.68)},{_f(cz+0.46)}),({_f(wx*0.56)},{_f(-wy*0.68)},{_f(cz+0.46)}),({_f(-wx*0.66)},{_f(wy*0.86)},{_f(cz+0.50)}),({_f(wx*0.66)},{_f(wy*0.86)},{_f(cz+0.50)})]) | {_c(c1)}",
        ))
        parts.append(("cabin_visor", f"cabin_visor = box({_f(wx * 0.92)}, {_f(wy * 0.52)}, 0.22, at=(0, {_f(-wy * 0.42)}, {_f(cz + 0.34)})) | bevel(sharp, 0.02) | {_m('glass', (0.18, 0.66, 0.86), 0.2, 0.15)}"))
        parts.append(("roll_cage", f"roll_cage = arc_tube(center=(0, 0, 0), rx={_f(wx * 0.54)}, rz=0.30, start=-90, end=90, r=0.04, segs=10) | rot(0, 0, 90) | move(0, {_f(wy * 0.25)}, {_f(cz + 0.38)}) | {_m('steel', c2, 0.85, 0.3)}"))
        parts.append(("roof_dish", f"roof_dish = cyl(0.06, 0.26, segs=10, at=(0, {_f(wy * 0.38)}, {_f(cz + 0.56)})) | add(cone(0.24, 0.04, 0.12, segs=16, rot=(45, 0, 0), at=(0, {_f(wy * 0.36)}, {_f(cz + 0.70)}))) | {_c(c3)}"))
        parts.append(("headlights", f"headlights = cyl(0.065, 0.12, segs=12, axis=y, at=({_f(wx * 0.48)}, {_f(-wy * 1.02)}, {_f(cz + 0.08)})) | mirror(x) | {_m('lamp', (1.0, 0.92, 0.65), 0.1, 0.2)}"))
        return kind, parts

    if kind == "starfighter":
        z0 = 0.22
        parts.append(("fuselage", f"fuselage = loft([( -1.4, [(-0.26,-0.16),(0.26,-0.16),(0.22,0.16),(-0.22,0.16)] ), ( -0.1, [(-0.34,-0.22),(0.34,-0.22),(0.28,0.24),(-0.28,0.24)] ), ( 1.05, [(-0.18,-0.12),(0.18,-0.12),(0.14,0.14),(-0.14,0.14)] )]) | rot(90, 0, 0) | move(0, 0, {_f(z0 + 0.26)}) | {_c(c2)}"))
        parts.append(("landing_skids", f"landing_skids = box(0.07, 0.82, 0.06, z0=0, at=(0.24, 0.05, 0.03)) | add(cyl(0.035, 0.34, segs=8, rot=(0, 14, 0), at=(0.21, 0.24, 0.20))) | add(cyl(0.035, 0.34, segs=8, rot=(0, 14, 0), at=(0.21, -0.18, 0.20))) | mirror(x) | {_m('steel', c4, 0.85, 0.3)}"))
        parts.append(("cockpit_canopy", f"cockpit_canopy = sphere(1, segs=16) | scale(0.20, 0.56, 0.18) | move(0, -0.22, {_f(z0 + 0.42)}) | {_m('canopy', c3, 0.4, 0.15)}"))
        ws = rng.uniform(1.15, 1.45)
        parts.append(("main_wings", f"main_wings = extrude2d([(0.16,-0.45),({_f(ws)},0.35),({_f(ws)},0.75),(0.16,0.68)], {_f(z0 + 0.18)}, {_f(z0 + 0.28)}) | bevel(all, 0.012) | mirror(x) | {_c(c1)}"))
        parts.append(("wing_thrusters", f"wing_thrusters = pipe(0.15, 0.09, 0.72, segs=16) | rot(90, 0, 0) | add(cyl(0.10, 0.14, segs=14, axis=y, at=(0, -0.28, 0))) | move(0.46, 0.42, {_f(z0 + 0.26)}) | mirror(x) | {_m('steel', c4, 0.88, 0.28)}"))
        parts.append(("tail_fin", f"tail_fin = extrude2d([(0.20, -0.10), (0.95, -0.10), (0.85, 0.52), (0.55, 0.52)], -0.035, 0.035) | rot(90, 0, -90) | move(0, 0.15, {_f(z0 + 0.32)}) | {_c(c3)}"))
        parts.append(("wing_cannons", f"wing_cannons = cyl(0.032, 0.75, segs=10, axis=y, at=({_f(ws * 0.86)}, 0.12, {_f(z0 + 0.23)})) | mirror(x) | {_m('gunmetal', c4, 0.9, 0.25)}"))
        return kind, parts

    if kind == "locomotive":
        wr = 0.20
        parts.append(("wheel_sets", f"wheel_sets = pipe({_f(wr)}, 0.08, 0.10, segs=14) | rot(0, 90, 0) | add(cyl(0.10, 0.82, segs=10, axis=x, at=(-0.41, 0, 0))) | move(0.42, -0.64, {_f(wr)}) | array(3, (0, 0.58, 0)) | mirror(x) | {_m('iron', c4, 0.85, 0.35)}"))
        parts.append(("underframe", f"underframe = box(0.76, 1.98, 0.16, at=(0, 0.02, {_f(wr + 0.04)})) | bevel(sharp, 0.015) | {_c(c4)}"))
        parts.append(("cowcatcher", f"cowcatcher = loft([({_f(wr - 0.10)}, [(-0.36,-1.28),(0.36,-1.28),(0.36,-0.92),(-0.36,-0.92)]), ({_f(wr + 0.14)}, [(-0.24,-0.98),(0.24,-0.98),(0.36,-0.88),(-0.36,-0.88)])]) | {_c(c3)}"))
        bz = wr + 0.42
        parts.append(("boiler_barrel", f"boiler_barrel = cyl(0.34, 1.24, segs=18, axis=y, at=(0, -0.34, {_f(bz)})) | add(cyl(0.36, 0.22, segs=18, axis=y, at=(0, -0.84, {_f(bz)}))) | {_c(c1)}"))
        parts.append(("smokestack_domes", f"smokestack_domes = cone(0.10, 0.15, 0.34, segs=14, at=(0, -0.84, {_f(bz + 0.42)})) | add(cyl(0.14, 0.24, segs=14, at=(0, -0.26, {_f(bz + 0.36)}))) | add(sphere(0.14, segs=14, at=(0, -0.26, {_f(bz + 0.48)}))) | {_m('brass', c3, 0.9, 0.26)}"))
        parts.append(("engineer_cab", f"engineer_cab = box(0.74, 0.72, 0.78, z0={_f(wr + 0.10)}, at=(0, 0.62, {_f(wr + 0.49)})) | bevel(sharp, 0.015) | add(box(0.86, 0.84, 0.09, at=(0, 0.62, {_f(wr + 0.90)})) | bevel(top_rim, 0.015)) | {_c(c2)}"))
        return kind, parts

    if kind == "helicopter":
        parts.append(("skid_gear", f"skid_gear = cyl(0.032, 1.28, segs=10) | rot(90, 0, 0) | add(cyl(0.025, 0.28, segs=8) | rot(0, -24, 0) | move(-0.06, -0.26, 0.14)) | add(cyl(0.025, 0.28, segs=8) | rot(0, -24, 0) | move(-0.06, 0.28, 0.14)) | move(0.34, -0.04, 0.032) | mirror(x) | {_m('steel', c4, 0.85, 0.3)}"))
        parts.append(("fuselage_body", f"fuselage_body = sphere(1, segs=18) | scale(0.38, 0.74, 0.34) | move(0, -0.05, 0.46) | {_c(c1)}"))
        parts.append(("cockpit_glass", f"cockpit_glass = sphere(1, segs=16) | scale(0.34, 0.44, 0.25) | move(0, -0.34, 0.48) | {_m('glass', (0.18, 0.66, 0.86), 0.2, 0.15)}"))
        parts.append(("tail_boom", f"tail_boom = cone(0.16, 0.065, 1.22, segs=12) | rot(-90, 0, 0) | move(0, 1.12, 0.54) | add(box(0.06, 0.28, 0.42) | rot(18, 0, 0) | move(0, 1.56, 0.72)) | add(box(0.46, 0.14, 0.04, at=(0, 1.48, 0.56))) | {_c(c2)}"))
        parts.append(("tail_rotor", f"tail_rotor = cyl(0.045, 0.14, segs=10, axis=x) | add(box(0.018, 0.05, 0.40, at=(0.05, 0, 0)) | radial(2, axis=x)) | move(0.07, 1.66, 0.66) | {_c(c3)}"))
        parts.append(("main_rotor", f"main_rotor = cyl(0.08, 0.24, segs=12, z0=0.72) | add(box(0.11, 1.15, 0.028, at=(0, 0.54, 0.92)) | radial(4)) | {_m('carbon', c4, 0.4, 0.35)}"))
        return kind, parts

    # mech
    tw = rng.uniform(0.70, 0.88)
    lh = rng.uniform(0.50, 0.64)
    parts.append(("feet", f"feet = box(0.24, 0.44, 0.11, at=(0.30, -0.05, 0.055)) | bevel(top_rim, 0.02) | mirror(x) | {_c(c4)}"))
    parts.append(("lower_legs", f"lower_legs = box(0.18, 0.22, {_f(lh)}, at=(0.30, 0.02, {_f(0.08 + lh * 0.5)})) | bevel(sharp, 0.02) | mirror(x) | {_c(c2)}"))
    uz = 0.08 + lh
    parts.append(("upper_legs", f"upper_legs = cyl(0.11, 0.48, segs=12, at=(0.28, 0.0, {_f(uz + 0.18)})) | add(sphere(0.12, segs=12, at=(0.28, 0.0, {_f(uz)}))) | mirror(x) | {_c(c1)}"))
    pz = uz + 0.42
    parts.append(("pelvis_waist", f"pelvis_waist = box(0.68, 0.38, 0.22, at=(0, 0, {_f(pz)})) | bevel(sharp, 0.02) | add(cyl(0.20, 0.22, segs=14, at=(0, 0, {_f(pz + 0.14)}))) | {_c(c4)}"))
    tz = pz + 0.48
    parts.append(("torso_chest", f"torso_chest = box({_f(tw)}, 0.52, 0.58, at=(0, -0.02, {_f(tz)})) | deform(\"taper\", factor=0.14) | bevel(sharp, 0.03) | {_c(c1)}"))
    sx = tw * 0.5 + 0.14
    parts.append(("shoulder_arms", f"shoulder_arms = box(0.26, 0.30, 0.24, at=({_f(sx)}, 0, {_f(tz + 0.16)})) | add(cyl(0.09, 0.52, segs=12, at=({_f(sx + 0.04)}, -0.04, {_f(tz - 0.16)}))) | add(box(0.18, 0.22, 0.26, at=({_f(sx + 0.04)}, -0.10, {_f(tz - 0.48)}))) | mirror(x) | {_c(c2)}"))
    hz = tz + 0.40
    if rng.random() < 0.5:
        parts.append(("head_visor", f"head_visor = box(0.32, 0.34, 0.28, at=(0, -0.04, {_f(hz)})) | bevel(sharp, 0.02) | add(box(0.26, 0.08, 0.09, at=(0, -0.19, {_f(hz + 0.02)})) | {_m('visor', c3, 0.3, 0.2)}) | add(cyl(0.02, 0.22, segs=8, at=(0.11, 0, {_f(hz + 0.20)}))) | {_c(c4)}"))
    else:
        parts.append(("head_visor", f"head_visor = sphere(0.20, segs=16, at=(0, -0.02, {_f(hz)})) | add(box(0.24, 0.09, 0.09, at=(0, -0.17, {_f(hz + 0.02)})) | {_m('visor', c3, 0.3, 0.2)}) | {_c(c4)}"))
    parts.append(("backpack_jets", f"backpack_jets = box(0.48, 0.26, 0.44, at=(0, 0.32, {_f(tz + 0.02)})) | add(cone(0.10, 0.06, 0.22, segs=12, rot=(15, 0, 0), at=(0.15, 0.38, {_f(tz - 0.24)})) | mirror(x)) | {_m('steel', c4, 0.85, 0.3)}"))
    return kind, parts


# ---------------------------------------------------------------------------------------------- 4. Vessel / Organic
def _gen_vessel_organic(rng: random.Random, subtype: str | None = None) -> tuple[str, list[tuple[str, str]]]:
    c1, c2, c3, c4 = _pick_pal(rng)
    parts: list[tuple[str, str]] = []
    style = subtype or rng.choice(FAMILY_SUBTYPES["vessel_organic"])

    if style == "amphora_urn":
        r_base = rng.uniform(0.30, 0.40)
        r_mid = rng.uniform(0.46, 0.62)
        h = rng.uniform(1.15, 1.55)
        parts.append(("pedestal_foot", f"pedestal_foot = cyl({_f(r_base * 1.15)}, 0.10, segs=20, z0=0) | add(cone({_f(r_base * 0.95)}, {_f(r_base * 0.62)}, 0.16, segs=20, z0=0.08)) | {_m('bronze', c4, 0.8, 0.32)}"))
        pts = f"[({_f(r_base * 0.64)}, 0.20), ({_f(r_mid)}, {_f(h * 0.48)}), ({_f(r_mid * 0.86)}, {_f(h * 0.70)}), ({_f(r_base * 0.60)}, {_f(h * 0.88)}), ({_f(r_base * 0.78)}, {_f(h)})]"
        parts.append(("vessel_body", f"vessel_body = revolve({pts}, segs=22) | {_c(c1)}"))
        parts.append(("collar_rings", f"collar_rings = torus({_f(r_mid * 0.89)}, 0.038, segs=16, at=(0, 0, {_f(h * 0.70)})) | add(torus({_f(r_base * 0.76)}, 0.04, segs=16, at=(0, 0, {_f(h)}))) | {_m('gold', c3, 0.88, 0.28)}"))
        parts.append(("scroll_handles", f"scroll_handles = arc_tube(center=({_f(r_mid * 0.72)}, 0, {_f(h * 0.68)}), rx={_f(r_mid * 0.50)}, rz={_f(h * 0.20)}, start=-85, end=85, r=0.048, segs=12) | mirror(x) | {_m('gold', c3, 0.85, 0.3)}"))
        return style, parts

    if style == "lantern_totem":
        r = rng.uniform(0.38, 0.50)
        parts.append(("lantern_base", f"lantern_base = cyl({_f(r * 1.1)}, 0.12, segs=8, z0=0) | add(cone({_f(r * 0.88)}, {_f(r * 0.62)}, 0.18, segs=8, z0=0.10)) | {_m('iron', c4, 0.85, 0.35)}"))
        parts.append(("glow_core", f"glow_core = cyl({_f(r * 0.44)}, 0.58, segs=12, z0=0.26) | {_m('amber_glow', (1.0, 0.78, 0.32), 0.1, 0.25)}"))
        n_ribs = rng.choice([6, 8])
        parts.append(("cage_ribs", f"cage_ribs = arc_tube(center=({_f(r * 0.32)}, 0, 0.55), rx={_f(r * 0.42)}, rz=0.34, start=-78, end=78, r=0.032, segs=10) | radial({n_ribs}) | {_m('iron', c4, 0.85, 0.35)}"))
        parts.append(("crown_cap", f"crown_cap = cyl({_f(r * 0.78)}, 0.08, segs=8, z0=0.82) | add(cone({_f(r * 0.88)}, 0.06, 0.32, segs=8, z0=0.88)) | {_c(c1)}"))
        parts.append(("bail_ring", f"bail_ring = torus(0.14, 0.028, segs=12) | rot(90, 0, 0) | move(0, 0, 1.30) | {_m('brass', c3, 0.9, 0.28)}"))
        return style, parts

    if style == "teapot_kettle":
        rb = rng.uniform(0.42, 0.54)
        parts.append(("foot_ring", f"foot_ring = cyl({_f(rb * 0.74)}, 0.08, segs=18, z0=0) | {_m('ceramic_dark', c4, 0.2, 0.3)}"))
        pts = f"[({_f(rb * 0.66)}, 0.05), ({_f(rb * 1.06)}, 0.30), ({_f(rb * 0.98)}, 0.56), ({_f(rb * 0.62)}, 0.74), ({_f(rb * 0.70)}, 0.80)]"
        parts.append(("kettle_belly", f"kettle_belly = revolve({pts}, segs=20) | {_c(c1)}"))
        parts.append(("spout_neck", f"spout_neck = tube([({_f(rb * 0.72)}, 0, 0.32), ({_f(rb * 1.24)}, 0, 0.48), ({_f(rb * 1.42)}, 0, 0.78)], r=0.075, segs=12) | add(torus(0.085, 0.022, segs=12, at=({_f(rb * 1.42)}, 0, 0.78))) | {_c(c2)}"))
        parts.append(("loop_handle", f"loop_handle = arc_tube(center=({_f(-rb * 0.74)}, 0, 0.48), rx={_f(rb * 0.56)}, rz=0.26, start=85, end=275, r=0.052, segs=12) | {_c(c2)}"))
        parts.append(("domed_lid", f"domed_lid = cone({_f(rb * 0.64)}, 0.14, 0.14, segs=18, z0=0.76) | add(sphere(0.11, segs=12, at=(0, 0, 0.94))) | {_m('brass', c3, 0.85, 0.28)}"))
        return style, parts

    if style == "bonsai_crystal":
        pw = rng.uniform(0.68, 0.84)
        parts.append(("planter_pot", f"planter_pot = cyl({_f(pw)}, 0.26, segs=8, z0=0) | bevel(top_rim, 0.02) | add(cyl({_f(pw * 0.84)}, 0.09, segs=12, z0=0.22)) | {_c(c4)}"))
        parts.append(("gnarled_trunk", f"gnarled_trunk = tube([(0, 0, 0.24), (0.06, -0.04, 0.50), (-0.08, 0.05, 0.82), (0.05, 0.02, 1.12)], r=0.11, segs=10) | add(cone(0.22, 0.12, 0.22, segs=10, z0=0.24)) | {_c(c2)}"))
        parts.append(("branch_limbs", f"branch_limbs = tube([(0.04, 0.01, 0.74), (0.44, 0.12, 0.94)], r=0.058, segs=8) | add(tube([(-0.04, 0.02, 0.86), (-0.42, -0.10, 1.06)], r=0.052, segs=8)) | {_c(c2)}"))
        parts.append(("foliage_pads", f"foliage_pads = sphere(1, segs=14) | scale(0.36, 0.30, 0.16) | move(0.06, 0.02, 1.18) | add(sphere(1, segs=12) | scale(0.28, 0.24, 0.13) | move(0.46, 0.12, 0.98)) | add(sphere(1, segs=12) | scale(0.26, 0.22, 0.13) | move(-0.44, -0.10, 1.10)) | {_c(c1)}"))
        parts.append(("crystal_clusters", f"crystal_clusters = cone(0.08, 0.01, 0.24, segs=6, rot=(18, 12, 0), at=({_f(pw * 0.42)}, -0.16, 0.34)) | add(cone(0.06, 0.01, 0.19, segs=6, rot=(-14, -18, 0), at=({_f(-pw * 0.38)}, 0.18, 0.32))) | {_m('gem', c3, 0.3, 0.2)}"))
        return style, parts

    # chalice_bloom
    n_petals = rng.choice([6, 8])
    parts.append(("base_disc", f"base_disc = cyl(0.46, 0.08, segs=20, z0=0) | add(torus(0.40, 0.04, segs=16, at=(0, 0, 0.08))) | {_m('bronze', c4, 0.85, 0.32)}"))
    parts.append(("twisted_stem", f"twisted_stem = box(0.24, 0.24, 0.74, z0=0.06) | deform(\"twist\", angle=90) | deform(\"taper\", factor=-0.25) | {_c(c2)}"))
    parts.append(("bowl_shell", f"bowl_shell = cone(0.20, 0.52, 0.46, segs=20, z0=0.72) | shell(0.06, open_top=true) | {_c(c1)}"))
    parts.append(("outer_petals", f"outer_petals = box(0.08, 0.24, 0.52, at=(0.33, 0, 0.94)) | deform(\"bend\", angle=-26) | deform(\"taper\", factor=-0.42) | radial({n_petals}) | {_c(c3)}"))
    parts.append(("center_orb", f"center_orb = sphere(0.22, segs=16, at=(0, 0, 0.90)) | {_m('pearl', c2, 0.2, 0.2)}"))
    return style, parts


# ---------------------------------------------------------------------------------------------- 5. Furniture & Prop
def _gen_furniture_prop(rng: random.Random, subtype: str | None = None) -> tuple[str, list[tuple[str, str]]]:
    c1, c2, c3, c4 = _pick_pal(rng)
    parts: list[tuple[str, str]] = []
    kind = subtype or rng.choice(FAMILY_SUBTYPES["furniture_prop"])

    if kind == "armchair":
        sw = rng.uniform(0.75, 0.95)
        sd = rng.uniform(0.68, 0.82)
        lh = rng.uniform(0.26, 0.36)
        parts.append(("legs", f"legs = cone(0.045, 0.030, {_f(lh)}, segs=10, rot=(180, 0, 0), z0=0) | move({_f(sw * 0.42)}, {_f(-sd * 0.40)}, 0) | mirror(x) | mirror(y) | {_m('wood_dark', c4, 0.1, 0.5)}"))
        parts.append(("seat_base", f"seat_base = box({_f(sw)}, {_f(sd)}, 0.16, z0={_f(lh - 0.02)}) | bevel(sharp, 0.02) | {_c(c1)}"))
        parts.append(("seat_cushion", f"seat_cushion = box({_f(sw * 0.82)}, {_f(sd * 0.84)}, 0.14, z0={_f(lh + 0.12)}) | bevel(all, 0.03) | {_c(c2)}"))
        parts.append(("backrest", f"backrest = box({_f(sw)}, 0.15, 0.58, at=(0, {_f(sd * 0.42)}, {_f(lh + 0.42)})) | bevel(sharp, 0.025) | {_c(c1)}"))
        parts.append(("armrests", f"armrests = box(0.14, {_f(sd * 0.92)}, 0.34, at=({_f(sw * 0.44)}, 0, {_f(lh + 0.30)})) | bevel(all, 0.025) | mirror(x) | {_c(c1)}"))
        parts.append(("back_pillow", f"back_pillow = box({_f(sw * 0.72)}, 0.12, 0.36, at=(0, {_f(sd * 0.28)}, {_f(lh + 0.42)})) | bevel(all, 0.03) | {_c(c3)}"))
        return kind, parts

    if kind == "slatted_cabinet":
        w = rng.uniform(1.05, 1.35)
        d = rng.uniform(0.48, 0.62)
        h = rng.uniform(1.15, 1.50)
        lh = 0.18
        parts.append(("legs", f"legs = box(0.09, 0.09, {_f(lh)}, at=({_f(w * 0.44)}, {_f(-d * 0.40)}, {_f(lh * 0.5)})) | mirror(x) | mirror(y) | {_m('steel', c4, 0.85, 0.35)}"))
        parts.append((
            "cabinet_shell",
            f"cabinet_shell = box({_f(w)}, {_f(d)}, {_f(h)}, z0={_f(lh - 0.02)})"
            f" | cut(box({_f(w - 0.14)}, {_f(d)}, {_f(h * 0.40)}, at=(0, -0.07, {_f(lh + h * 0.70)})))"
            f" | bevel(sharp, 0.015) | {_c(c1)}",
        ))
        parts.append(("top_cornice", f"top_cornice = box({_f(w + 0.10)}, {_f(d + 0.08)}, 0.07, z0={_f(lh + h - 0.04)}) | bevel(top_rim, 0.02) | {_c(c2)}"))
        parts.append(("drawer_fronts", f"drawer_fronts = box({_f(w - 0.12)}, 0.07, {_f(h * 0.36)}, at=(0, {_f(-d * 0.49)}, {_f(lh + h * 0.23)})) | bevel(sharp, 0.01) | {_c(c2)}"))
        parts.append(("handles", f"handles = arc_tube(center=(0, 0, 0), rx=0.14, rz=0.06, start=0, end=180, r=0.018, segs=8) | rot(90, 0, 0) | move(0, {_f(-d * 0.47)}, {_f(lh + h * 0.24)}) | {_m('brass', c3, 0.9, 0.25)}"))
        n_slats = 5
        parts.append(("top_slats", f"top_slats = box(0.03, {_f(d * 0.82)}, {_f(h * 0.44)}, at=({_f(-w * 0.32)}, 0.02, {_f(lh + h * 0.70)})) | array({n_slats}, ({_f(w * 0.16)}, 0, 0)) | {_c(c3)}"))
        return kind, parts

    if kind == "bookshelf_unit":
        w = rng.uniform(1.05, 1.35)
        d = rng.uniform(0.36, 0.48)
        h = rng.uniform(1.35, 1.65)
        parts.append(("plinth_base", f"plinth_base = box({_f(w + 0.04)}, {_f(d + 0.04)}, 0.12, z0=0) | bevel(top_rim, 0.015) | {_c(c4)}"))
        parts.append(("side_uprights", f"side_uprights = box(0.06, {_f(d)}, {_f(h)}, z0=0.09, at=({_f(w * 0.47)}, 0, {_f(0.09 + h * 0.5)})) | mirror(x) | {_c(c1)}"))
        parts.append(("back_panel", f"back_panel = box({_f(w * 0.96)}, 0.04, {_f(h)}, at=(0, {_f(d * 0.46)}, {_f(0.09 + h * 0.5)})) | {_c(c2)}"))
        sh_gap = h / 4.0
        parts.append(("shelves", f"shelves = box({_f(w * 0.94)}, {_f(d * 0.96)}, 0.045, at=(0, 0, {_f(0.11 + sh_gap)})) | array(3, (0, 0, {_f(sh_gap)})) | add(box({_f(w + 0.08)}, {_f(d + 0.06)}, 0.06, z0={_f(0.07 + h)})) | {_c(c1)}"))
        z_b1 = 0.13 + sh_gap
        z_b2 = 0.13 + 2 * sh_gap
        parts.append(("book_rows", f"book_rows = box(0.055, {_f(d * 0.68)}, 0.24, at=({_f(-w * 0.34)}, 0.02, {_f(z_b1 + 0.11)})) | array(5, (0.068, 0, 0)) | add(box(0.06, {_f(d * 0.66)}, 0.22, at=({_f(w * 0.12)}, 0.02, {_f(z_b2 + 0.10)})) | array(4, (0.072, 0, 0))) | {_c(c3)}"))
        return kind, parts

    if kind == "floor_clock":
        w = rng.uniform(0.46, 0.58)
        d = rng.uniform(0.32, 0.40)
        parts.append(("stepped_base", f"stepped_base = box({_f(w * 1.24)}, {_f(d * 1.24)}, 0.18, z0=0) | bevel(top_rim, 0.02) | add(box({_f(w * 1.08)}, {_f(d * 1.08)}, 0.14, z0=0.14)) | {_c(c4)}"))
        parts.append(("waist_case", f"waist_case = box({_f(w * 0.88)}, {_f(d * 0.90)}, 0.92, z0=0.26) | cut(box({_f(w * 0.56)}, {_f(d * 0.45)}, 0.68, at=(0, {_f(-d * 0.32)}, 0.72))) | bevel(sharp, 0.015) | {_c(c1)}"))
        parts.append(("pendulum_bob", f"pendulum_bob = cyl(0.014, 0.56, segs=8, at=(0, {_f(-d * 0.08)}, 0.78)) | add(cyl(0.095, 0.04, segs=14, axis=y, at=(0, {_f(-d * 0.08)}, 0.52))) | {_m('brass', c3, 0.9, 0.25)}"))
        parts.append(("clock_hood", f"clock_hood = box({_f(w * 1.06)}, {_f(d * 1.08)}, 0.44, z0=1.14) | bevel(sharp, 0.02) | add(cone({_f(w * 0.62)}, 0.08, 0.24, segs=4, rot=(0, 0, 45), z0=1.55)) | {_c(c1)}"))
        parts.append(("clock_dial", f"clock_dial = torus({_f(w * 0.34)}, 0.028, segs=16) | rot(90, 0, 0) | move(0, {_f(-d * 0.56)}, 1.36) | add(cyl({_f(w * 0.32)}, 0.04, segs=18, axis=y, at=(0, {_f(-d * 0.545)}, 1.36))) | {_c(c2)}"))
        parts.append(("dial_hands", f"dial_hands = box(0.024, 0.03, 0.13, at=(0, {_f(-d * 0.59)}, 1.41)) | add(box(0.10, 0.03, 0.022, at=(0.04, {_f(-d * 0.59)}, 1.36))) | {_c(c4)}"))
        return kind, parts

    # console_desk
    w = rng.uniform(1.3, 1.65)
    d = rng.uniform(0.68, 0.84)
    th = rng.uniform(0.74, 0.86)
    parts.append(("desk_legs", f"desk_legs = box(0.08, {_f(d * 0.84)}, {_f(th)}, at=({_f(w * 0.44)}, 0, {_f(th * 0.5)})) | cut(box(0.14, {_f(d * 0.58)}, {_f(th * 0.74)}, at=({_f(w * 0.44)}, 0, {_f(th * 0.48)}))) | mirror(x) | {_m('steel', c4, 0.85, 0.3)}"))
    parts.append(("tabletop", f"tabletop = box({_f(w)}, {_f(d)}, 0.07, z0={_f(th - 0.03)}) | bevel(all, 0.018) | {_c(c1)}"))
    parts.append(("monitor_stand", f"monitor_stand = box(0.34, 0.22, 0.04, z0={_f(th + 0.03)}) | add(box(0.09, 0.08, 0.32, at=(0, 0.05, {_f(th + 0.20)}))) | {_m('alu', c4, 0.85, 0.3)}"))
    parts.append(("display_panel", f"display_panel = box(0.76, 0.05, 0.46, at=(0, 0.01, {_f(th + 0.46)})) | bevel(sharp, 0.012) | cut(box(0.70, 0.04, 0.40, at=(0, -0.02, {_f(th + 0.46)}))) | {_c(c2)}"))
    parts.append(("desk_lamp", f"desk_lamp = cyl(0.11, 0.04, segs=14, z0={_f(th + 0.03)}) | add(tube([(0,0,{_f(th + 0.06)}),(0,-0.02,{_f(th + 0.34)}),(-0.10,-0.06,{_f(th + 0.48)})], r=0.022, segs=8)) | add(cone(0.11, 0.04, 0.12, segs=14, rot=(25, 0, 0), at=(-0.12, -0.07, {_f(th + 0.46)}))) | move({_f(w * 0.34)}, 0.10, 0) | {_c(c3)}"))
    parts.append(("keyboard_pad", f"keyboard_pad = box(0.46, 0.16, 0.025, at=(0, {_f(-d * 0.24)}, {_f(th + 0.045)})) | bevel(top_rim, 0.008) | {_c(c2)}"))
    return kind, parts


# ---------------------------------------------------------------------------------------------- 6. Abstract / Non-Semantic Geometry
def _gen_abstract_sculpture(rng: random.Random, subtype: str | None = None) -> tuple[str, list[tuple[str, str]]]:
    c1, c2, c3, c4 = _pick_pal(rng)
    parts: list[tuple[str, str]] = []
    motif = subtype or rng.choice(FAMILY_SUBTYPES["abstract_sculpture"])

    parts.append(("plinth_a", f"plinth_a = cyl(0.68, 0.12, segs=16, z0=0) | add(box(0.92, 0.92, 0.09, z0=0.09) | rot(0, 0, 45)) | {_c(c4)}"))

    if motif == "twisted_totem":
        tw = rng.choice([75, 105, 135])
        parts.append(("core_b", f"core_b = box(0.48, 0.48, 1.35, z0=0.15) | deform(\"twist\", angle={tw}) | deform(\"taper\", factor=-0.38) | {_c(c1)}"))
        parts.append(("ring_c", f"ring_c = torus(0.56, 0.07, segs=18) | rot(25, 0, 0) | move(0, 0, 0.78) | add(torus(0.44, 0.055, segs=18) | rot(-25, 0, 0) | move(0, 0, 1.12)) | {_m('brass', c3, 0.88, 0.28)}"))
        parts.append(("wing_d", f"wing_d = extrude2d([(0.16, 0.22), (0.68, 0.56), (0.62, 0.98), (0.14, 0.76)], -0.05, 0.05) | rot(90, 0, 0) | mirror(x) | {_c(c2)}"))
        parts.append(("bridge_e", f"bridge_e = arc_tube(center=(0, 0, 1.15), rx=0.58, rz=0.45, start=-80, end=80, r=0.048, segs=10) | {_m('alu', c2, 0.85, 0.28)}"))
        parts.append(("finial_f", f"finial_f = sphere(0.20, segs=16, at=(0, 0, 1.56)) | add(cone(0.14, 0.01, 0.28, segs=12, z0=1.68)) | {_c(c3)}"))
        return motif, parts

    if motif == "interlock_rings":
        parts.append(("pillar_b", f"pillar_b = pipe(0.42, 0.24, 1.05, segs=20, z0=0.14) | cut(box(1.1, 0.30, 0.44, at=(0, 0, 0.68))) | {_c(c2)}"))
        parts.append(("ring_c", f"ring_c = torus(0.54, 0.08, segs=20) | rot(90, 0, 0) | move(0, 0, 0.76) | {_c(c1)}"))
        parts.append(("ring_d", f"ring_d = torus(0.46, 0.065, segs=20) | rot(90, 0, 90) | move(0, 0, 0.82) | {_m('brass', c3, 0.88, 0.28)}"))
        parts.append(("fin_e", f"fin_e = box(0.10, 0.34, 0.62, at=(0.48, 0, 0.62)) | deform(\"bend\", angle=-30) | mirror(x) | {_c(c4)}"))
        parts.append(("crown_f", f"crown_f = loft([(1.15, [(-0.24,-0.24),(0.24,-0.24),(0.24,0.24),(-0.24,0.24)]), (1.45, [(-0.08,-0.08),(0.08,-0.08),(0.08,0.08),(-0.08,0.08)])]) | {_c(c3)}"))
        return motif, parts

    if motif == "mobius_arch":
        parts.append(("arch_ribbon", f"arch_ribbon = arc_tube(center=(0, 0, 0.12), rx=0.58, rz=1.08, start=0, end=180, r=0.11, segs=16) | {_c(c1)}"))
        parts.append(("central_spine", f"central_spine = box(0.24, 0.24, 1.24, z0=0.12) | deform(\"twist\", angle=90) | {_c(c2)}"))
        parts.append(("orbital_halos", f"orbital_halos = torus(0.48, 0.048, segs=18) | rot(32, 20, 0) | move(0, 0, 0.86) | add(torus(0.38, 0.042, segs=18) | rot(-32, -20, 0) | move(0, 0, 1.04)) | {_m('brass', c3, 0.88, 0.26)}"))
        parts.append(("apex_prism", f"apex_prism = cone(0.20, 0.02, 0.32, segs=6, z0=1.32) | {_m('alu', c2, 0.85, 0.28)}"))
        return motif, parts

    if motif == "crystal_cluster":
        parts.append(("main_spire", f"main_spire = cone(0.26, 0.03, 1.28, segs=6, rot=(6, -4, 0), z0=0.12) | {_c(c1)}"))
        parts.append(("side_crystals", f"side_crystals = cone(0.16, 0.02, 0.82, segs=6) | rot(0, 26, 0) | move(0.16, 0, 0.44) | radial(5) | {_c(c3)}"))
        parts.append(("collar_bands", f"collar_bands = pipe(0.32, 0.22, 0.14, segs=12, z0=0.28) | add(torus(0.24, 0.035, segs=12, at=(0, 0, 0.52))) | {_m('brass', c3, 0.88, 0.28)}"))
        parts.append(("accent_facets", f"accent_facets = cone(0.09, 0.01, 0.34, segs=5) | rot(0, -32, 0) | move(0.10, 0, 0.72) | radial(5) | {_m('pearl', c2, 0.2, 0.2)}"))
        return motif, parts

    # radial_turbine
    n_blades = rng.choice([5, 6, 8])
    parts.append(("stem_b", f"stem_b = revolve([(0.44, 0.14), (0.26, 0.45), (0.36, 0.85), (0.28, 1.18)], segs=18) | {_c(c4)}"))
    parts.append(("blades_c", f"blades_c = box(0.06, 0.42, 0.56, at=(0.44, 0, 0.68)) | rot(22, 0, 0) | bevel(sharp, 0.015) | radial({n_blades}) | {_c(c1)}"))
    parts.append(("shroud_d", f"shroud_d = pipe(0.68, 0.56, 0.24, segs=24, z0=0.56) | {_m('alu', c2, 0.85, 0.28)}"))
    parts.append(("ribs_e", f"ribs_e = tube([(0.24, 0, 0.22), (0.62, 0, 0.45), (0.62, 0, 0.64)], r=0.036, segs=8) | radial({n_blades}) | {_m('brass', c3, 0.88, 0.3)}"))
    parts.append(("apex_f", f"apex_f = cone(0.32, 0.04, 0.38, segs=16, z0=1.14) | {_c(c3)}"))
    return motif, parts


# ---------------------------------------------------------------------------------------------- 7. Tool / Instrument
def _gen_tool_instrument(rng: random.Random, subtype: str | None = None) -> tuple[str, list[tuple[str, str]]]:
    c1, c2, c3, c4 = _pick_pal(rng)
    parts: list[tuple[str, str]] = []
    style = subtype or rng.choice(FAMILY_SUBTYPES["tool_instrument"])

    if style == "microscope":
        parts.append(("foot_base", f"foot_base = box(0.56, 0.72, 0.11, z0=0) | bevel(top_rim, 0.02) | add(cyl(0.14, 0.06, segs=14, z0=0.09, at=(0, -0.14, 0.12))) | {_c(c4)}"))
        parts.append(("curved_arm", f"curved_arm = tube([(0, 0.24, 0.09), (0, 0.28, 0.54), (0, 0.16, 0.90), (0, -0.10, 1.02)], r=0.075, segs=12) | {_c(c1)}"))
        parts.append(("specimen_stage", f"specimen_stage = box(0.44, 0.44, 0.055, at=(0, -0.02, 0.52)) | cut(cyl(0.06, 0.10, segs=12, at=(0, -0.08, 0.52))) | bevel(sharp, 0.01) | {_m('steel', c4, 0.85, 0.3)}"))
        parts.append(("optical_tube", f"optical_tube = cyl(0.085, 0.44, segs=16) | add(cone(0.085, 0.045, 0.14, segs=14, at=(0, 0, -0.26))) | add(cyl(0.055, 0.18, segs=14, at=(0, 0, 0.28))) | rot(-16, 0, 0) | move(0, -0.12, 1.00) | {_m('alu', c2, 0.88, 0.25)}"))
        parts.append(("focus_knobs", f"focus_knobs = cyl(0.075, 0.32, segs=14, axis=x, at=(0, 0.26, 0.34)) | add(cyl(0.095, 0.04, segs=16, axis=x, at=(0.17, 0.26, 0.34)) | mirror(x)) | {_m('brass', c3, 0.9, 0.26)}"))
        return style, parts

    if style == "telescope":
        parts.append(("tripod_legs", f"tripod_legs = cyl(0.04, 0.92, segs=10) | rot(-26, 0, 0) | move(0, -0.20, 0.42) | radial(3) | {_c(c4)}"))
        parts.append(("mount_head", f"mount_head = cyl(0.14, 0.16, segs=14, at=(0, 0, 0.84)) | add(box(0.20, 0.16, 0.24, at=(0, 0, 1.00))) | add(cyl(0.025, 0.34, segs=8, rot=(35, 0, 0), at=(0, 0.14, 0.90))) | {_m('brass', c3, 0.88, 0.28)}"))
        parts.append(("optical_barrel", f"optical_barrel = cyl(0.12, 1.04, segs=18) | add(pipe(0.14, 0.115, 0.24, segs=18, at=(0, 0, 0.56))) | add(cone(0.115, 0.06, 0.14, segs=16, at=(0, 0, -0.56))) | rot(62, 0, 0) | move(0, 0, 1.12) | {_c(c2)}"))
        parts.append(("finderscope", f"finderscope = cyl(0.045, 0.34, segs=12) | add(box(0.03, 0.04, 0.12, at=(0, 0, -0.07))) | rot(62, 0, 0) | move(0.09, -0.10, 1.24) | {_c(c1)}"))
        return style, parts

    if style == "camera_retro":
        bw = rng.uniform(0.95, 1.15)
        bh = rng.uniform(0.56, 0.68)
        parts.append(("camera_body", f"camera_body = box({_f(bw)}, 0.42, {_f(bh)}, z0=0) | bevel(sharp, 0.025) | {_c(c4)}"))
        parts.append(("top_housing", f"top_housing = box({_f(bw * 0.98)}, 0.40, 0.14, z0={_f(bh - 0.02)}) | add(loft([({_f(bh + 0.10)}, [(-0.22,-0.18),(0.22,-0.18),(0.22,0.16),(-0.22,0.16)]), ({_f(bh + 0.24)}, [(-0.15,-0.11),(0.15,-0.11),(0.14,0.10),(-0.14,0.10)])])) | {_m('alu', c2, 0.88, 0.28)}"))
        parts.append(("control_dials", f"control_dials = cyl(0.09, 0.08, segs=16, z0={_f(bh + 0.10)}, at=({_f(bw * 0.30)}, 0, {_f(bh + 0.14)})) | add(cyl(0.055, 0.07, segs=14, z0={_f(bh + 0.10)}, at=({_f(-bw * 0.32)}, 0, {_f(bh + 0.14)}))) | {_m('brass', c3, 0.9, 0.25)}"))
        parts.append(("lens_barrel", f"lens_barrel = cyl(0.28, 0.34, segs=22, axis=y, at=(0, -0.34, {_f(bh * 0.48)})) | add(pipe(0.295, 0.23, 0.16, segs=22) | rot(90, 0, 0) | move(0, -0.44, {_f(bh * 0.48)})) | {_m('gunmetal', c4, 0.9, 0.25)}"))
        parts.append(("lens_element", f"lens_element = sphere(0.18, segs=16) | scale(1, 0.35, 1) | move(0, -0.48, {_f(bh * 0.48)}) | {_m('glass', (0.16, 0.56, 0.84), 0.2, 0.1)}"))
        parts.append(("front_grip", f"front_grip = box(0.18, 0.12, {_f(bh * 0.86)}, at=({_f(bw * 0.38)}, -0.22, {_f(bh * 0.48)})) | bevel(all, 0.025) | {_c(c1)}"))
        return style, parts

    if style == "anvil_forge":
        parts.append(("timber_stump", f"timber_stump = cyl(0.46, 0.52, segs=12, z0=0) | add(pipe(0.48, 0.44, 0.07, segs=14, z0=0.38)) | {_c(c1)}"))
        parts.append(("anvil_foot", f"anvil_foot = box(0.66, 0.42, 0.14, z0=0.49) | bevel(top_rim, 0.025) | {_m('iron', c4, 0.85, 0.35)}"))
        parts.append(("anvil_waist", f"anvil_waist = loft([(0.60, [(-0.28,-0.18),(0.28,-0.18),(0.28,0.18),(-0.28,0.18)]), (0.86, [(-0.20,-0.13),(0.20,-0.13),(0.20,0.13),(-0.20,0.13)]), (1.02, [(-0.34,-0.16),(0.34,-0.16),(0.34,0.16),(-0.34,0.16)])]) | {_m('iron', c4, 0.85, 0.35)}"))
        parts.append(("anvil_top_horn", f"anvil_top_horn = box(0.84, 0.34, 0.18, z0=0.98) | bevel(sharp, 0.015) | add(cone(0.16, 0.025, 0.54, segs=14) | rot(0, -90, 0) | move(-0.38, 0, 1.07)) | {_m('steel', c2, 0.88, 0.28)}"))
        return style, parts

    # compass_astrolabe
    parts.append(("pedestal_base", f"pedestal_base = cyl(0.42, 0.12, segs=18, z0=0) | add(cone(0.28, 0.14, 0.24, segs=16, z0=0.10)) | {_m('bronze', c4, 0.82, 0.32)}"))
    parts.append(("gimbal_yoke", f"gimbal_yoke = arc_tube(center=(0, 0, 0.84), rx=0.58, rz=0.54, start=172, end=368, r=0.055, segs=14) | {_m('brass', c3, 0.88, 0.26)}"))
    parts.append(("outer_ring", f"outer_ring = torus(0.48, 0.052, segs=20) | rot(90, 0, 0) | add(cyl(0.03, 0.22, segs=8, axis=x, at=(0.50, 0, 0)) | mirror(x)) | move(0, 0, 0.84) | {_m('brass', c3, 0.9, 0.25)}"))
    parts.append(("inner_ring", f"inner_ring = torus(0.36, 0.044, segs=18) | rot(70, 0, 0) | add(cyl(0.028, 0.22, segs=8, axis=x, at=(0.42, 0, 0)) | mirror(x)) | move(0, 0, 0.84) | {_c(c1)}"))
    parts.append(("star_needle", f"star_needle = sphere(0.11, segs=12, at=(0, 0, 0.84)) | add(cyl(0.032, 0.72, segs=8, axis=x, at=(0, 0, 0.84)) | radial(2)) | {_m('gold', c3, 0.92, 0.22)}"))
    return style, parts


# ---------------------------------------------------------------------------------------------- 8. Creature / Bot
def _gen_creature_bot(rng: random.Random, subtype: str | None = None) -> tuple[str, list[tuple[str, str]]]:
    c1, c2, c3, c4 = _pick_pal(rng)
    parts: list[tuple[str, str]] = []
    kind = subtype or rng.choice(FAMILY_SUBTYPES["creature_bot"])

    if kind == "quadruped_bot":
        parts.append(("foot_pads", f"foot_pads = cyl(0.08, 0.08, segs=12, z0=0, at=(0.36, -0.44, 0.04)) | mirror(x) | mirror(y) | {_c(c4)}"))
        parts.append(("leg_limbs", f"leg_limbs = box(0.09, 0.11, 0.48, at=(0.36, -0.44, 0.29)) | add(cyl(0.09, 0.12, segs=12, axis=x, at=(0.30, -0.44, 0.52))) | mirror(x) | mirror(y) | {_c(c2)}"))
        parts.append(("torso_chassis", f"torso_chassis = box(0.56, 1.06, 0.28, at=(0, 0, 0.58)) | bevel(sharp, 0.03) | {_c(c1)}"))
        parts.append(("dorsal_pack", f"dorsal_pack = box(0.40, 0.56, 0.14, at=(0, 0.08, 0.76)) | bevel(top_rim, 0.02) | add(cyl(0.02, 0.28, segs=8, at=(0.14, 0.28, 0.92))) | {_c(c3)}"))
        parts.append(("sensor_head", f"sensor_head = box(0.34, 0.22, 0.20, at=(0, -0.58, 0.64)) | bevel(all, 0.02) | add(cyl(0.055, 0.08, segs=12, axis=y, at=(0.09, -0.68, 0.65)) | mirror(x)) | {_m('visor', c3, 0.4, 0.2)}"))
        return kind, parts

    if kind == "quad_drone":
        parts.append(("skid_rails", f"skid_rails = cyl(0.028, 0.86, segs=10) | rot(90, 0, 0) | add(box(0.04, 0.06, 0.26, at=(-0.05, -0.18, 0.13))) | add(box(0.04, 0.06, 0.26, at=(-0.05, 0.18, 0.13))) | move(0.28, 0, 0.028) | mirror(x) | {_m('carbon', c4, 0.4, 0.35)}"))
        parts.append(("center_pod", f"center_pod = box(0.46, 0.58, 0.20, at=(0, 0, 0.34)) | bevel(all, 0.03) | add(sphere(0.13, segs=14, at=(0, -0.32, 0.28))) | {_c(c1)}"))
        parts.append(("rotor_arms", f"rotor_arms = box(0.44, 0.08, 0.06, at=(0.36, 0.28, 0.36)) | mirror(x) | mirror(y) | {_c(c2)}"))
        parts.append(("ducted_shrouds", f"ducted_shrouds = pipe(0.24, 0.20, 0.11, segs=18, at=(0.56, 0.32, 0.38)) | add(cyl(0.05, 0.12, segs=10, at=(0.56, 0.32, 0.38))) | mirror(x) | mirror(y) | {_c(c3)}"))
        parts.append(("prop_rotors", f"prop_rotors = box(0.34, 0.045, 0.018, at=(0.56, 0.32, 0.43)) | mirror(x) | mirror(y) | {_c(c4)}"))
        return kind, parts

    if kind == "owl_automaton":
        parts.append(("perch_base", f"perch_base = cyl(0.44, 0.14, segs=14, z0=0) | bevel(top_rim, 0.02) | add(box(0.12, 0.18, 0.10, at=(0.14, -0.06, 0.16)) | mirror(x)) | {_c(c4)}"))
        parts.append(("body_plumage", f"body_plumage = revolve([(0.22, 0.14), (0.36, 0.42), (0.34, 0.76), (0.24, 0.96)], segs=18) | {_c(c1)}"))
        parts.append(("folded_wings", f"folded_wings = sphere(1, segs=14) | scale(0.14, 0.26, 0.34) | rot(0, -14, 0) | move(0.32, 0.04, 0.56) | mirror(x) | {_c(c2)}"))
        parts.append(("owl_head", f"owl_head = sphere(0.28, segs=16, at=(0, -0.02, 1.04)) | add(cone(0.08, 0.01, 0.22, segs=6, rot=(0, 26, 0), at=(0.18, -0.04, 1.24)) | mirror(x)) | {_c(c1)}"))
        parts.append(("eyes_beak", f"eyes_beak = torus(0.095, 0.024, segs=14) | rot(90, 0, 0) | add(sphere(0.07, segs=12, at=(0, -0.02, 0))) | move(0.12, -0.25, 1.06) | mirror(x) | add(cone(0.075, 0.01, 0.16, segs=6, rot=(105, 0, 0), at=(0, -0.32, 0.98))) | {_m('brass', c3, 0.9, 0.25)}"))
        return kind, parts

    if kind == "turret_sentry":
        parts.append(("tripod_base", f"tripod_base = cyl(0.18, 0.24, segs=14, at=(0, 0, 0.34)) | add(box(0.12, 0.56, 0.09) | rot(-36, 0, 0) | move(0, 0.16, 0.22) | radial(3)) | {_c(c4)}"))
        parts.append(("swivel_yoke", f"swivel_yoke = cyl(0.22, 0.14, segs=16, z0=0.42) | add(box(0.09, 0.16, 0.32, at=(0.24, 0, 0.66)) | mirror(x)) | {_m('steel', c4, 0.85, 0.3)}"))
        parts.append(("weapon_pod", f"weapon_pod = box(0.38, 0.56, 0.28, at=(0, 0.02, 0.78)) | bevel(sharp, 0.02) | {_c(c1)}"))
        parts.append(("twin_barrels", f"twin_barrels = cyl(0.055, 0.64, segs=12, axis=y) | add(cyl(0.072, 0.12, segs=12, axis=y, at=(0, -0.28, 0))) | move(0.10, -0.48, 0.78) | mirror(x) | {_m('gunmetal', c2, 0.9, 0.24)}"))
        parts.append(("optic_sensor", f"optic_sensor = box(0.22, 0.22, 0.14, at=(0, -0.06, 0.97)) | add(sphere(0.065, segs=12, at=(0, -0.17, 0.97))) | {_m('optic', c3, 0.4, 0.15)}"))
        return kind, parts

    # crab_walker
    parts.append(("lower_chassis", f"lower_chassis = cyl(0.42, 0.18, segs=14, at=(0, 0, 0.28)) | {_c(c4)}"))
    parts.append(("domed_carapace", f"domed_carapace = sphere(1, segs=18) | scale(0.56, 0.44, 0.22) | move(0, 0.02, 0.42) | {_c(c1)}"))
    parts.append(("leg_cluster", f"leg_cluster = box(0.26, 0.08, 0.07, at=(0.48, 0, 0.34)) | add(box(0.09, 0.08, 0.36, at=(0.60, 0, 0.18))) | rot(0, 0, -24) | add(box(0.26, 0.08, 0.07, at=(0.48, 0, 0.34)) | add(box(0.09, 0.08, 0.36, at=(0.60, 0, 0.18)))) | add(box(0.26, 0.08, 0.07, at=(0.48, 0, 0.34)) | add(box(0.09, 0.08, 0.36, at=(0.60, 0, 0.18))) | rot(0, 0, 24)) | mirror(x) | {_c(c2)}"))
    parts.append(("front_claws", f"front_claws = box(0.12, 0.30, 0.10, at=(0.36, -0.34, 0.34)) | add(cone(0.11, 0.02, 0.24, segs=8, rot=(90, 0, 12), at=(0.36, -0.54, 0.34))) | mirror(x) | {_c(c3)}"))
    parts.append(("eye_stalks", f"eye_stalks = cyl(0.032, 0.18, segs=8, at=(0.14, -0.36, 0.48)) | add(sphere(0.06, segs=10, at=(0.14, -0.36, 0.58))) | mirror(x) | {_m('optic', c3, 0.3, 0.18)}"))
    return kind, parts


GENERATORS = {
    "cad_assembly": _gen_cad_assembly,
    "arch_structure": _gen_arch_structure,
    "vehicle_mech": _gen_vehicle_mech,
    "vessel_organic": _gen_vessel_organic,
    "furniture_prop": _gen_furniture_prop,
    "abstract_sculpture": _gen_abstract_sculpture,
    "tool_instrument": _gen_tool_instrument,
    "creature_bot": _gen_creature_bot,
}


def _load_extra_families() -> None:
    """Discover `posttrain/data/families/*.py` packs and register their FAMILY_SUBTYPES / GENERATORS."""
    global FAMILIES
    fam_dir = Path(HERE) / "families"
    if fam_dir.is_dir():
        for py in sorted(fam_dir.glob("*.py")):
            if py.name.startswith("_"):
                continue
            mod = importlib.import_module(f"data.families.{py.stem}")
            sub_map = getattr(mod, "FAMILY_SUBTYPES", {})
            gen_map = getattr(mod, "GENERATORS", {})
            for name, fn in gen_map.items():
                if name in GENERATORS:
                    raise ValueError(f"Duplicate family {name!r} in {py}")
                subs = tuple(sub_map.get(name) or ())
                if not subs:
                    raise ValueError(f"Missing FAMILY_SUBTYPES[{name!r}] in {py}")
                FAMILY_SUBTYPES[name] = subs
                GENERATORS[name] = fn
    prefixes = [f[:6] for f in GENERATORS]
    if len(prefixes) != len(set(prefixes)):
        raise ValueError(f"Duplicate 6-char ID prefixes across families: {prefixes}")
    FAMILIES = tuple(GENERATORS.keys())


_load_extra_families()


def generate_one(family: str, seed: int, subtype: str | None = None) -> dict[str, Any]:
    if family not in GENERATORS:
        raise ValueError(f"Unknown family {family!r}; expected one of {FAMILIES}")
    subtypes = FAMILY_SUBTYPES[family]
    chosen = subtype or subtypes[int(seed) % len(subtypes)]
    rng = random.Random(f"autogen_forma_v2:{family}:{chosen}:{seed}")
    st, parts = GENERATORS[family](rng, subtype=chosen)
    code = Program(setup="", parts=parts).to_code()
    return {
        "id": f"ag_{family[:6]}_{seed:05d}",
        "family": family,
        "subtype": st,
        "seed": int(seed),
        "source": "autogen_forma_v2",
        "code": code,
        "parts": [n for n, _ in parts],
        "n_parts": len(parts),
    }


def generate_to_sample_store(
    out_dir: str | Path,
    *,
    families: tuple[str, ...] = FAMILIES,
    count_per_family: int = 30,
    workers: int = 8,
    seed_offset: int = 0,
    append: bool = True,
    res: int = 320,
    check_prefixes: bool = True,
) -> dict[str, Any]:
    """Generate `count_per_family` verified pairs per family and write directly into `<out_dir>/<id>/`."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    offsets = sample_store.next_seed_offsets(root, families) if append else {f: seed_offset for f in families}
    stats: dict[str, Any] = {"out_dir": str(root), "append": append, "by_family": {}, "total_added": 0}
    tmp_dir = str(root / "_pool_tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    try:
        with HarnessPool(workers=workers, work_dir=tmp_dir) as pool:
            for fam in families:
                added = 0
                tried = 0
                cur_seed = max(seed_offset, offsets.get(fam, 0)) if append else seed_offset
                max_tries = max(20, count_per_family * 4)
                drop_acc: Counter[str] = Counter()

                while added < count_per_family and tried < max_tries:
                    need = count_per_family - added
                    batch_n = min(max(need + max(2, need // 4), need), max_tries - tried)
                    cands = [generate_one(fam, cur_seed + i) for i in range(batch_n)]
                    cur_seed += batch_n
                    tried += batch_n
                    saved, bst = sample_store.verify_and_save_candidates(
                        cands,
                        root,
                        workers=workers,
                        res=res,
                        check_prefixes=check_prefixes,
                        skip_existing=True,
                        default_source="autogen_forma_v2",
                        min_parts=4,
                        max_parts=16,
                        pool=pool,
                    )
                    for k, v in (bst.get("dropped") or {}).items():
                        drop_acc[k] += v
                    if len(saved) > need:
                        for extra in saved[need:]:
                            shutil.rmtree(root / extra["id"], ignore_errors=True)
                        added += need
                    else:
                        added += len(saved)

                stats["total_added"] += added
                stats["by_family"][fam] = {
                    "requested": count_per_family,
                    "added": added,
                    "attempts": tried,
                    "pass_rate": round(added / max(1, tried), 3),
                    "dropped": dict(drop_acc),
                }
                print(
                    f"[autogen] {fam}: +{added}/{count_per_family} (tried={tried}, rate={stats['by_family'][fam]['pass_rate']:.1%}, drop={dict(drop_acc)})",
                    flush=True,
                )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return stats


def generate_verified_batch(
    *,
    families: tuple[str, ...] = FAMILIES,
    count_per_family: int = 4,
    workers: int = 4,
    out_dir: str | None = None,
    seed_offset: int = 0,
    res: int = 320,
    render: bool = True,
    check_prefixes: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate `count_per_family` Forma+Hullyeah-verified assets per family with automatic retry."""
    keep_renders = bool(out_dir and render)
    tmp_dir = os.path.join(out_dir, "_pool_tmp") if out_dir else os.path.join(PT, "_autogen_tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    verified: list[dict[str, Any]] = []
    stats: dict[str, Any] = {"by_family": {}}

    with HarnessPool(workers=workers, work_dir=tmp_dir) as pool:
        for fam in families:
            got: list[dict[str, Any]] = []
            tried = 0
            total_passed = 0
            cur_seed = seed_offset
            max_tries = max(16, count_per_family * 6)
            drop_reasons = Counter()

            while len(got) < count_per_family and tried < max_tries:
                need = count_per_family - len(got)
                batch_n = min(max(need * 2, need), max_tries - tried)
                cands = [generate_one(fam, cur_seed + i) for i in range(batch_n)]
                cur_seed += batch_n
                tried += batch_n

                jobs = [
                    {
                        "key": c["id"],
                        "kind": "code",
                        "code": c["code"],
                        "render": render,
                        "shading": "color",
                        "res": res,
                        "samples": 1,
                        "maps": False,
                        "parts": True,
                        "timeout": 45,
                    }
                    for c in cands
                ]
                res_map = pool.run(jobs, label=f"autogen:{fam}")
                pass_cands = []
                for c in cands:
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
                    if not (120 <= tris <= 18000):
                        drop_reasons["tris_bounds"] += 1
                        continue
                    if not (4 <= c["n_parts"] <= 16):
                        drop_reasons["parts_bounds"] += 1
                        continue
                    c["audit"] = {
                        "tris": tris,
                        "watertight": bool(r.get("watertight")),
                        "floating_parts": int(r.get("floating_parts") or 0),
                        "n_islands": int(r.get("n_islands") or 1),
                        "out_dir": r.get("out_dir"),
                    }
                    pass_cands.append(c)

                if check_prefixes and pass_cands:
                    pref_jobs = []
                    for c in pass_cands:
                        prog = Program.parse(c["code"])
                        for k in range(1, len(prog.parts)):
                            pcode = Program(setup=prog.setup, parts=prog.parts[:k]).to_code()
                            pref_jobs.append({"key": f"{c['id']}_p{k}", "kind": "code", "code": pcode, "render": False, "timeout": 30})
                    pres = pool.run(pref_jobs, label=f"prefix:{fam}") if pref_jobs else {}
                    clean_pass = []
                    for c in pass_cands:
                        n_p = c["n_parts"]
                        if all((pres.get(f"{c['id']}_p{k}") or {}).get("ok") for k in range(1, n_p)):
                            clean_pass.append(c)
                        else:
                            drop_reasons["prefix_fail"] += 1
                    pass_cands = clean_pass

                for c in pass_cands:
                    total_passed += 1
                    if len(got) < count_per_family:
                        got.append(c)

            stats["by_family"][fam] = {
                "requested": count_per_family,
                "verified": len(got),
                "total_passed": total_passed,
                "attempts": tried,
                "pass_rate": round(total_passed / max(1, tried), 3),
                "dropped": dict(drop_reasons),
            }
            verified.extend(got)

    if out_dir and keep_renders:
        renders_dir = os.path.join(out_dir, "renders")
        os.makedirs(renders_dir, exist_ok=True)
        for c in verified:
            od = c["audit"].get("out_dir")
            dst = os.path.join(renders_dir, c["id"])
            os.makedirs(dst, exist_ok=True)
            if od and os.path.isdir(od):
                for az in STD_AZ:
                    sp = os.path.join(od, f"color_{az:03d}.png")
                    if os.path.exists(sp):
                        shutil.copy2(sp, os.path.join(dst, f"color_{az:03d}.png"))
            c["audit"]["render_dir"] = dst
            c["audit"].pop("out_dir", None)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return verified, stats


def _font(size: int, mono: bool = False):
    cands = ["C:/Windows/Fonts/consola.ttf"] if mono else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
    for fp in cands:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _load_rgb(path: str, size: int, bg=(226, 229, 233)) -> Image.Image:
    with Image.open(path) as im:
        rgba = im.convert("RGBA")
        out = Image.new("RGB", rgba.size, bg)
        out.paste(rgba, mask=rgba.getchannel("A"))
        return out.resize((size, size), Image.Resampling.LANCZOS)


def render_preview_artifacts(verified: list[dict[str, Any]], stats: dict[str, Any], out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    f_hdr = _font(18)
    f_sub = _font(13)

    by_fam: dict[str, list[dict[str, Any]]] = {fam: [] for fam in FAMILIES}
    for c in verified:
        by_fam.setdefault(c["family"], []).append(c)

    tile = 210
    pad = 12
    for fam, items in by_fam.items():
        if not items:
            continue
        w = 4 * tile + 320 + 2 * pad
        row_h = tile + 28
        canvas = Image.new("RGB", (w, 46 + len(items) * row_h + pad), (246, 248, 251))
        dr = ImageDraw.Draw(canvas)
        dr.rectangle([0, 0, w, 40], fill=(32, 42, 58))
        dr.text((pad, 9), f"Family: {fam} (4 views: 45 / 135 / 225 / 315 deg)", fill=(255, 255, 255), font=f_hdr)
        y = 46
        for c in items:
            rdir = c["audit"]["render_dir"]
            for i, az in enumerate(STD_AZ):
                im = _load_rgb(os.path.join(rdir, f"color_{az:03d}.png"), tile)
                canvas.paste(im, (pad + i * (tile + 4), y))
            tx = pad + 4 * (tile + 4) + 10
            au = c["audit"]
            lines = [
                f"{c['id']} ({c.get('subtype', '')}, seed={c['seed']})",
                f"parts={c['n_parts']} | tris={au['tris']:,}",
                f"wt={au['watertight']} | float={au['floating_parts']} | isl={au['n_islands']}",
                "parts: " + ", ".join(c["parts"][:5]),
                ("       " + ", ".join(c["parts"][5:10])) if len(c["parts"]) > 5 else "",
            ]
            for j, ln in enumerate(lines):
                if ln:
                    dr.text((tx, y + 10 + j * 24), ln[:42], fill=(30, 35, 45), font=f_sub)
            y += row_h
        canvas.save(os.path.join(out_dir, f"family_{fam}.png"))

    cw, ch = 260, 260
    lbl_w = 190
    cols = max(1, max(len(v) for v in by_fam.values()))
    gw = lbl_w + cols * (cw + 10) + 16
    gh = 54 + len(FAMILIES) * (ch + 44) + 16
    gal = Image.new("RGB", (gw, gh), (240, 243, 248))
    dr = ImageDraw.Draw(gal)
    dr.rectangle([0, 0, gw, 44], fill=(24, 34, 48))
    dr.text((14, 10), f"Structured Procedural Forma-Pipe 0.4.5 Auto-Gen — {len(verified)} Verified Assets", fill=(255, 255, 255), font=f_hdr)
    y = 54
    for fam in FAMILIES:
        items = by_fam.get(fam, [])
        dr.rectangle([10, y, lbl_w - 8, y + ch + 30], fill=(34, 46, 66))
        fst = stats["by_family"].get(fam, {})
        dr.text((20, y + 18), fam, fill=(255, 255, 255), font=f_sub)
        dr.text((20, y + 48), f"pass: {fst.get('total_passed')}/{fst.get('attempts')} ({100 * fst.get('pass_rate', 0):.0f}%)", fill=(170, 230, 190), font=f_sub)
        for ci, c in enumerate(items):
            x = lbl_w + ci * (cw + 10)
            rdir = c["audit"]["render_dir"]
            im = _load_rgb(os.path.join(rdir, "color_045.png"), cw)
            gal.paste(im, (x, y))
            au = c["audit"]
            dr.rectangle([x, y + ch, x + cw, y + ch + 30], fill=(255, 255, 255))
            dr.text((x + 6, y + ch + 6), f"{c['id']} | {c['n_parts']}p | {au['tris']}t | wt", fill=(25, 30, 40), font=f_sub)
        y += ch + 44
    gal.save(os.path.join(out_dir, f"gallery_{len(verified)}.png"))

    cards_html = []
    for c in verified:
        rdir = c["audit"]["render_dir"]
        imgs_b64 = []
        for az in STD_AZ:
            im = _load_rgb(os.path.join(rdir, f"color_{az:03d}.png"), 220)
            buf = io.BytesIO()
            im.save(buf, "PNG")
            imgs_b64.append((az, base64.b64encode(buf.getvalue()).decode()))
        au = c["audit"]
        img_tags = "".join(f'<img src="data:image/png;base64,{b}" title="az {az}"/>' for az, b in imgs_b64)
        cards_html.append(
            f'<div class="card"><h3>{html.escape(c["id"])} — {html.escape(c["family"])}/{html.escape(c.get("subtype", ""))} '
            f'({c["n_parts"]} parts, {au["tris"]} tris, wt={au["watertight"]}, float={au["floating_parts"]})</h3>'
            f'<div class="row">{img_tags}</div><pre>{html.escape(c["code"])}</pre></div>'
        )
    html_doc = (
        "<!doctype html><html><head><meta charset='utf-8'><title>Forma AutoGen Preview</title>"
        "<style>body{font-family:Segoe UI,Arial,sans-serif;margin:20px;background:#f4f6f9;}"
        ".card{background:#fff;border:1px solid #d7dde8;border-radius:8px;padding:14px;margin-bottom:16px;}"
        ".row{display:flex;gap:8px;flex-wrap:wrap;} .row img{width:220px;height:220px;border-radius:4px;}"
        "pre{background:#0f172a;color:#e2e8f0;padding:10px;border-radius:6px;font-size:12px;overflow:auto;}</style></head><body>"
        f"<h1>Forma-Pipe 0.4.5 Auto-Gen Preview ({len(verified)} assets)</h1>{''.join(cards_html)}</body></html>"
    )
    Path(out_dir, "preview.html").write_text(html_doc, encoding="utf-8")
    Path(out_dir, "samples.json").write_text(json.dumps({"stats": stats, "samples": verified}, indent=2), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preview", action="store_true", help="Write legacy HTML/gallery preview folder instead of sample store")
    ap.add_argument("--families", default=",".join(FAMILIES))
    ap.add_argument("--count-per-family", type=int, default=30)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--res", type=int, default=320)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--no-append", action="store_true", help="Start from --seed-offset instead of continuing past max seed in --out")
    ap.add_argument("--no-prefix-check", action="store_true")
    ap.add_argument("--gallery", default="", help="Optional path to render a contact sheet PNG after saving")
    ap.add_argument("--out", default=os.path.join(PT, "..", "dataset", "sample"))
    a = ap.parse_args()

    fams = tuple(x.strip() for x in a.families.split(",") if x.strip())
    t0 = time.time()
    if a.preview:
        verified, stats = generate_verified_batch(
            families=fams,
            count_per_family=a.count_per_family,
            workers=a.workers,
            out_dir=a.out,
            seed_offset=a.seed_offset,
            res=a.res,
            render=True,
            check_prefixes=not a.no_prefix_check,
        )
        render_preview_artifacts(verified, stats, a.out)
        print(f"AUTOGEN_PREVIEW_DONE {len(verified)} assets in {time.time() - t0:.1f}s -> {a.out}", flush=True)
        print(json.dumps(stats, indent=2), flush=True)
        return 0

    stats = generate_to_sample_store(
        a.out,
        families=fams,
        count_per_family=a.count_per_family,
        workers=a.workers,
        seed_offset=a.seed_offset,
        append=not a.no_append,
        res=a.res,
        check_prefixes=not a.no_prefix_check,
    )
    print(f"AUTOGEN_SAMPLE_STORE_DONE +{stats['total_added']} pairs in {time.time() - t0:.1f}s -> {a.out}", flush=True)
    if a.gallery:
        gp = sample_store.render_gallery(a.out, a.gallery)
        print("Gallery ->", gp, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
