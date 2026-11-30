"""Bộ sinh chương trình creature ngẫu nhiên bằng creature_lib → dữ liệu CÓ CẶP (ảnh ↔ code) không giới hạn.

Dùng cho: (1) SFT khởi động để student biết dùng thư viện (RLRF: phải SFT trước RL);
          (2) target RL có code đáp án (chấm Chamfer/IoU chính xác, không cần mesh ngoài).
Chương trình sinh ra là code thật mà model sẽ học viết — giữ phong cách gọn, có chú thích ngắn.

python data/random_creatures.py --n 2000 --out data/gen/creatures.jsonl --seed 0
→ rồi: python env/targets.py --blender B --from-code data/gen/creatures.jsonl --out data/targets/creatures
"""
import argparse
import json
import os
import random

PALETTES = [  # (base, belly, pattern_color)
    ((0.18, 0.32, 0.12), (0.75, 0.68, 0.45), (0.06, 0.10, 0.04)),
    ((0.45, 0.10, 0.08), (0.85, 0.70, 0.40), (0.05, 0.05, 0.05)),
    ((0.12, 0.20, 0.45), (0.70, 0.80, 0.90), (0.03, 0.05, 0.15)),
    ((0.35, 0.33, 0.30), (0.55, 0.52, 0.48), (0.18, 0.16, 0.14)),
    ((0.55, 0.40, 0.15), (0.90, 0.85, 0.65), (0.20, 0.12, 0.04)),
    ((0.30, 0.12, 0.40), (0.75, 0.60, 0.80), (0.95, 0.80, 0.20)),
    ((0.80, 0.78, 0.72), (0.95, 0.93, 0.90), (0.30, 0.30, 0.32)),
    ((0.10, 0.10, 0.10), (0.35, 0.10, 0.10), (0.90, 0.30, 0.05)),
]
PATTERNS = [None, "spots", "stripes", "scales", "mottled", "bands"]


def f(x, nd=2):
    return round(x, nd)


def col(c, rng, j=0.06):
    return tuple(f(min(1, max(0, v + rng.uniform(-j, j)))) for v in c)


def gen_program(rng: random.Random) -> tuple[str, dict]:
    kind = rng.choices(["quadruped", "biped", "serpent"], weights=[5, 3, 2])[0]
    L = []
    meta = {"template": kind, "parts": []}
    if kind == "quadruped":
        bl = f(rng.uniform(1.4, 3.0))
        L.append(f"c = cl.quadruped(body_length={bl}, girth={f(rng.uniform(0.22, 0.5))}, "
                 f"leg_length={f(rng.uniform(0.35, 1.0))}, leg_thickness={f(rng.uniform(0.07, 0.18))}, "
                 f"neck_length={f(rng.uniform(0.2, 0.9))}, tail_length={f(rng.uniform(0.3, 2.2))}, "
                 f"head_size={f(rng.uniform(0.2, 0.42))}, snout={f(rng.uniform(0.1, 0.4))}, seed={rng.randint(0, 99)})")
        head, body_chain, tail_chain, limbs = "head", "spine", "tail", ["foreleg", "hindleg"]
    elif kind == "biped":
        L.append(f"c = cl.biped(height={f(rng.uniform(1.3, 2.6))}, girth={f(rng.uniform(0.18, 0.42))}, "
                 f"leg_length={f(rng.uniform(0.5, 1.0))}, arm_length={f(rng.uniform(0.5, 1.1))}, "
                 f"head_size={f(rng.uniform(0.15, 0.3))}, seed={rng.randint(0, 99)})")
        head, body_chain, tail_chain, limbs = "head", "spine", None, ["arm", "leg"]
    else:
        L.append(f"c = cl.serpent(length={f(rng.uniform(2.5, 6.0))}, girth={f(rng.uniform(0.12, 0.3))}, "
                 f"coils={f(rng.uniform(0.5, 2.0))}, amplitude={f(rng.uniform(0.2, 0.9))}, "
                 f"head_size={f(rng.uniform(0.16, 0.32))}, seed={rng.randint(0, 99)})")
        head, body_chain, tail_chain, limbs = "head", "body", None, []
    if rng.random() < 0.6:
        L.append("# horns")
        L.append(f"c.horn(\"{head}\", forward={f(rng.uniform(-0.1, 0.1))}, up={f(rng.uniform(0.08, 0.2))}, "
                 f"side={f(rng.uniform(0.05, 0.16))}, length={f(rng.uniform(0.15, 0.7))}, "
                 f"curl={rng.randint(-20, 90)}, direction=({f(rng.uniform(0, 0.6))}, {f(rng.uniform(0, 0.6))}, 1), "
                 f"mirror=True)")
        meta["parts"].append("horn")
    if rng.random() < 0.6:
        L.append("# dorsal spikes")
        L.append(f"c.spikes(\"{body_chain}\", count={rng.randint(4, 14)}, length={f(rng.uniform(0.08, 0.3))}, "
                 f"taper={f(rng.uniform(0.2, 0.9))})")
        meta["parts"].append("spikes")
    if tail_chain and rng.random() < 0.4:
        L.append(f"c.spikes(\"{tail_chain}\", count={rng.randint(3, 9)}, length={f(rng.uniform(0.05, 0.18))}, "
                 f"stop=0.85)")
    if kind == "quadruped" and rng.random() < 0.3:
        L.append("# wings")
        L.append(f"c.wing(\"spine.{rng.randint(4, 5)}\", span={f(rng.uniform(1.0, 2.4))}, "
                 f"chord={f(rng.uniform(0.5, 1.1))}, fingers={rng.randint(3, 5)})")
        meta["parts"].append("wings")
    for lb in limbs:
        if rng.random() < 0.5:
            L.append(f"c.claws(\"{lb}\", count={rng.randint(2, 4)}, length={f(rng.uniform(0.05, 0.14))})")
            meta["parts"].append("claws")
    if rng.random() < 0.35:
        L.append(f"c.teeth(\"{'snout' if kind != 'biped' else 'head'}\", forward={f(rng.uniform(0.0, 0.12))}, "
                 f"up={f(rng.uniform(-0.08, -0.02))}, width={f(rng.uniform(0.06, 0.14))}, count={rng.randint(6, 12)}, "
                 f"length={f(rng.uniform(0.03, 0.08))})")
        meta["parts"].append("teeth")
    for _ in range(rng.choice([0, 0, 1, 2])):
        j = rng.choice([f"{body_chain}.{rng.randint(1, 3)}", head])
        L.append(f"c.blob(c.at(\"{j}\", up={f(rng.uniform(0, 0.2))}), "
                 f"({f(rng.uniform(0.15, 0.5))}, {f(rng.uniform(0.15, 0.5))}, {f(rng.uniform(0.12, 0.4))}))")
        meta["parts"].append("blob")
    L.append(f"body = c.build(voxel={rng.choice([0.012, 0.014, 0.016])})")
    for _ in range(rng.choice([0, 1, 1, 2])):
        k = rng.choice(["scales", "bumps", "wrinkles", "ridges", "pores"])
        reg = rng.choice(["all", "back", "belly", "head"])
        st = {"scales": (0.006, 0.015), "bumps": (0.008, 0.025), "wrinkles": (0.004, 0.01),
              "ridges": (0.01, 0.03), "pores": (0.003, 0.008)}[k]
        L.append(f"c.detail(body, \"{k}\", strength={f(rng.uniform(*st), 3)}, scale={f(rng.uniform(0.03, 0.2))}, "
                 f"region=\"{reg}\")")
    L.append(f"c.eyes(\"{head}\", forward={f(rng.uniform(0.12, 0.25))}, up={f(rng.uniform(0.03, 0.12))}, "
             f"side={f(rng.uniform(0.07, 0.16))}, radius={f(rng.uniform(0.03, 0.06))}, "
             f"color={col(rng.choice([(0.9, 0.7, 0.1), (0.8, 0.1, 0.1), (0.2, 0.8, 1.0), (0.1, 0.9, 0.3)]), rng)})")
    base, belly, pc = rng.choice(PALETTES)
    pat = rng.choice(PATTERNS)
    L.append(f"c.paint(body, base={col(base, rng)}, belly={col(belly, rng) if rng.random() < 0.7 else None}, "
             f"pattern={json.dumps(pat) if pat else None}, pattern_color={col(pc, rng)}, "
             f"pattern_scale={f(rng.uniform(2, 10), 1)})")
    L.append("c.finalize(max_tris=20000)")
    code = "import creature_lib as cl\n\n" + "\n".join(L) + "\n"
    return code, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fo:
        for i in range(a.n):
            code, meta = gen_program(rng)
            fo.write(json.dumps({"id": f"rc{a.seed}_{i:06d}", "code": code, "license": "CC0 (procedural)",
                                 "with_lib": True, **meta}, ensure_ascii=False) + "\n")
    print(f"{a.n} chương trình → {a.out}")


if __name__ == "__main__":
    main()
