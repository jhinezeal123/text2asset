"""Pack RGBA `.webp` + JSONL SFT datasets into Zstd-compressed Parquet shards.

Stores raw `.webp` bytes (preserving RGBA alpha for dynamic R-03 background augmentation)
directly in `img_bytes: list<binary>` alongside prompt/target/metadata columns using an explicit
PyArrow schema so empty lists (`[]` on text-only rows) stay schema-consistent across shards.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tarfile
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

PARQUET_SCHEMA = pa.schema([
    ("id", pa.string()),
    ("task", pa.string()),
    ("source", pa.string()),
    ("category", pa.string()),
    ("turn", pa.int32()),
    ("kind", pa.string()),
    ("split", pa.string()),
    ("system", pa.string()),
    ("obs_text", pa.string()),
    ("target", pa.string()),
    ("img_names", pa.list_(pa.string())),
    ("img_bytes", pa.list_(pa.binary())),
    ("tris", pa.int32()),
    ("fg_frac", pa.float32()),
    ("license", pa.string()),
    ("n_ref", pa.int32()),
])


def _normalize_row(row: dict[str, Any], default_system: str = "") -> dict[str, Any]:
    names = [str(x) for x in (row.get("img_names") or [])]
    raw_bytes = [bytes(b) for b in (row.get("img_bytes") or [])]
    return {
        "id": str(row["id"]),
        "task": str(row.get("task") or ""),
        "source": str(row.get("source") or ""),
        "category": str(row.get("category") or ""),
        "turn": int(row.get("turn") or 0),
        "kind": str(row.get("kind") or "add"),
        "split": str(row.get("split") or "train"),
        "system": str(row.get("system") or default_system),
        "obs_text": str(row["obs_text"]),
        "target": str(row["target"]),
        "img_names": names,
        "img_bytes": raw_bytes,
        "tris": int(row.get("tris") or 0),
        "fg_frac": float(row.get("fg_frac") or 0.0),
        "license": str(row.get("license") or ""),
        "n_ref": int(row["n_ref"]) if row.get("n_ref") is not None else -1,
    }


def write_parquet_shards(
    rows: list[dict[str, Any]],
    out_dir: str,
    prefix: str,
    shard_rows: int = 2000,
    default_system: str = "",
) -> list[str]:
    """Write normalized SFT rows into `{prefix}_part_{idx:03d}.parquet` shards."""
    os.makedirs(out_dir, exist_ok=True)
    if not rows:
        path = os.path.join(out_dir, f"{prefix}_part_000.parquet")
        empty_cols = {f.name: [] for f in PARQUET_SCHEMA}
        pq.write_table(pa.Table.from_pydict(empty_cols, schema=PARQUET_SCHEMA), path, compression="zstd")
        return [path]

    norm = [_normalize_row(r, default_system=default_system) for r in rows]
    n_shards = math.ceil(len(norm) / max(1, shard_rows))
    written: list[str] = []
    for idx in range(n_shards):
        chunk = norm[idx * shard_rows : (idx + 1) * shard_rows]
        cols = {f.name: [r[f.name] for r in chunk] for f in PARQUET_SCHEMA}
        table = pa.Table.from_pydict(cols, schema=PARQUET_SCHEMA)
        path = os.path.join(out_dir, f"{prefix}_part_{idx:03d}.parquet")
        pq.write_table(table, path, compression="zstd")
        written.append(path)
    return written


def convert_tar_or_dir(src_path: str, out_dir: str, prefix: str, shard_rows: int = 2000) -> dict[str, Any]:
    """Pack a `.tar`/`.tar.gz` or directory (`dataset.jsonl` + `images/` + optional `system.txt`) into Parquet."""
    src_abs = os.path.abspath(src_path)
    rows: list[dict[str, Any]] = []
    sys_txt = ""
    missing_images = 0

    if os.path.isfile(src_abs):
        with tarfile.open(src_abs, "r:*") as tf:
            members = {m.name.lstrip("./"): m for m in tf.getmembers() if m.isfile()}

            def _read_member(rel: str) -> bytes | None:
                key = rel.lstrip("./")
                if key in members:
                    return tf.extractfile(members[key]).read()
                for mk, m in members.items():
                    if mk.endswith("/" + key):
                        return tf.extractfile(m).read()
                return None

            sys_raw = _read_member("system.txt")
            if sys_raw is not None:
                sys_txt = sys_raw.decode("utf-8", "replace").strip()

            ds_raw = _read_member("dataset.jsonl")
            if ds_raw is None:
                raise FileNotFoundError(f"Missing dataset.jsonl in archive: {src_path}")

            for line in ds_raw.decode("utf-8", "replace").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                rels = row.get("images") or []
                blobs = []
                names = []
                ok = True
                for rel in rels:
                    b = _read_member(rel)
                    if b is None:
                        ok = False
                        break
                    blobs.append(b)
                    names.append(os.path.basename(rel))
                if rels and not ok:
                    missing_images += 1
                    continue
                row["img_names"] = names
                row["img_bytes"] = blobs
                rows.append(row)
    elif os.path.isdir(src_abs):
        sp = os.path.join(src_abs, "system.txt")
        if os.path.exists(sp):
            with open(sp, encoding="utf-8") as f:
                sys_txt = f.read().strip()
        dp = os.path.join(src_abs, "dataset.jsonl")
        if not os.path.exists(dp):
            raise FileNotFoundError(f"Missing dataset.jsonl in directory: {src_path}")
        with open(dp, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                rels = row.get("images") or []
                blobs = []
                names = []
                ok = True
                for rel in rels:
                    ip = os.path.join(src_abs, rel)
                    if not os.path.exists(ip):
                        ok = False
                        break
                    with open(ip, "rb") as imf:
                        blobs.append(imf.read())
                    names.append(os.path.basename(rel))
                if rels and not ok:
                    missing_images += 1
                    continue
                row["img_names"] = names
                row["img_bytes"] = blobs
                rows.append(row)
    else:
        raise FileNotFoundError(f"Source path not found: {src_path}")

    shards = write_parquet_shards(rows, out_dir, prefix=prefix, shard_rows=shard_rows, default_system=sys_txt)
    return {
        "rows": len(rows),
        "missing_images": missing_images,
        "shards": shards,
        "total_bytes": sum(os.path.getsize(p) for p in shards),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Path to .tar/.tar.gz archive or directory with dataset.jsonl")
    ap.add_argument("--out", required=True, help="Output directory for .parquet shards")
    ap.add_argument("--prefix", required=True, help="Output shard filename prefix")
    ap.add_argument("--shard-rows", type=int, default=2000)
    a = ap.parse_args()
    res = convert_tar_or_dir(a.src, a.out, prefix=a.prefix, shard_rows=a.shard_rows)
    print(json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
