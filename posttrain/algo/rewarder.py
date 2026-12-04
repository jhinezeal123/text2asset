"""Chấm điểm hàng loạt completion: code Forma → HarnessPool → Scorer so với target. Có cache theo hash code."""
from __future__ import annotations

import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from env.pool import HarnessPool, code_key  # noqa: E402
from env.reward import STD_AZ, RewardConfig, Scorer  # noqa: E402


class Rewarder:
    def __init__(self, pool: HarnessPool, cfg: RewardConfig, work_dir: str, device: str = "cpu", res: int = 256,
                 samples: int = 8, timeout: int = 90, shading: str = "both", cache_size: int = 20000,
                 maps: bool = True):
        self.pool, self.scorer = pool, Scorer(cfg, device)
        self.cfg, self.work_dir = cfg, work_dir
        self.res, self.samples, self.timeout, self.shading = res, samples, timeout, shading
        self.cache: dict[str, dict] = {}
        self.cache_size = cache_size
        self.maps = maps  # render normal/depth map (thành phần nrm của reward; target cũng phải có, xem env/maps.py)
        os.makedirs(work_dir, exist_ok=True)

    def score(self, items: list[tuple[dict, str]], tag: str = "b", keep: set[int] | None = None,
              job_extra: dict | None = None) -> list[dict]:
        """items: [(task, code)]. Trả về list dict (total, iou, …, ok, error, tris, out_dir nếu giữ lại).
        keep: chỉ số các mẫu giữ lại thư mục render (để làm lưới ảnh); còn lại xoá sau khi chấm.
        job_extra: tham số thêm cho job harness (vd {"part_ids": True} cho vòng sửa theo bộ phận)."""
        keep = keep or set()
        job_extra = job_extra or {}
        out: list[dict | None] = [None] * len(items)
        jobs, owners = [], {}
        for i, (task, code) in enumerate(items):
            ck = code_key(code, t=task["target_dir"], r=self.res, m=self.maps, **job_extra)
            if ck in self.cache and i not in keep:
                out[i] = dict(self.cache[ck], cached=True)
                continue
            if not code.strip():
                out[i] = {"total": self.cfg.fail, "ok": False, "error": "EMPTY_COMPLETION"}
                continue
            key = f"{tag}_{i}_{ck[:10]}"
            owners.setdefault(key, []).append((i, ck))
            if len(owners[key]) == 1:
                jobs.append({"key": key, "code": code, "render": True, "shading": self.shading, "res": self.res,
                             "samples": self.samples, "timeout": self.timeout, "maps": self.maps,
                             "out_dir": os.path.join(self.work_dir, key), **job_extra})
        res = self.pool.run(jobs, label=f"reward:{tag}") if jobs else {}
        for key, lst in owners.items():
            r = res.get(key, {"ok": False, "error": "NO_RESULT"})
            task = items[lst[0][0]][0]
            try:
                s = self.scorer.score(r, r.get("out_dir", ""), task["target_dir"])
            except Exception as e:  # ảnh thiếu/hỏng → coi như thất bại render
                s = {"total": self.cfg.fail, "error": f"SCORE_ERROR {type(e).__name__}: {e}"}
            d = {**s, "ok": bool(r.get("ok")), "error": r.get("error") or s.get("error"), "tris": r.get("tris"),
                 "n_islands": r.get("n_islands"), "floating_parts": r.get("floating_parts"), "traceback": (r.get("traceback") or "")[-800:],
                 "error_part": r.get("error_part")}
            for i, ck in lst:
                out[i] = dict(d)
                if len(self.cache) < self.cache_size:
                    self.cache[ck] = {k: v for k, v in d.items() if k != "out_dir"}
            if any(i in keep for i, _ in lst) and r.get("out_dir"):
                for i, _ in lst:
                    out[i]["out_dir"] = r["out_dir"]
            elif r.get("out_dir"):
                shutil.rmtree(r["out_dir"], ignore_errors=True)
        return out  # type: ignore[return-value]

    @staticmethod
    def view_paths(out_dir: str, prefix: str = "color") -> list[str]:
        ps = [os.path.join(out_dir, f"{prefix}_{a:03d}.png") for a in STD_AZ]
        return ps if all(os.path.exists(p) for p in ps) else [os.path.join(out_dir, f"view_{a:03d}.png") for a in STD_AZ]
