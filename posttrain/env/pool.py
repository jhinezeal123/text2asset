"""Pool tiến trình Python chạy job của env/harness.py (Forma + raster numpy) song song.

    pool = HarnessPool(workers=8)
    results = pool.run([{"key": "a", "kind": "code", "code": "...", "render": True}, ...])
    pool.close()

- Job có thể truyền "code" (chuỗi Forma); pool ghi bản sao ra <out_dir>/program.forma để tra lại.
- "out_dir" mặc định: <work_dir>/<key> (giữ lại cho reward đọc ảnh/điểm; caller tự dọn).
- Timeout: fuel của wasm (tất định) + hạn chót của supervisor; tiến trình chết → dựng pool mới, job báo WORKER_CRASH.
- BlenderPool là tên cũ (giữ để các chỗ gọi cũ chạy được); tham số blender/threads/lib_dir bị bỏ qua.
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def code_key(code: str, **opts) -> str:
    h = hashlib.sha1(code.encode("utf-8", "replace"))
    h.update(json.dumps(opts, sort_keys=True).encode())
    return h.hexdigest()[:20]


def _init():
    import sys
    sys.path.insert(0, os.path.join(HERE, ".."))
    from env.forma import _module
    _module()          # biên dịch wasm một lần mỗi tiến trình


def _work(job):
    from env.harness import run_job
    try:
        return run_job(job)
    except BaseException as e:  # lỗi của chính harness
        return {"key": job.get("key"), "ok": False, "error": f"HARNESS_FATAL {type(e).__name__}: {e}"[:800]}


class HarnessPool:
    def __init__(self, blender: str | None = None, workers: int = 4, threads: int = 1, work_dir: str | None = None,
                 lib_dir: str | None = None, max_jobs_per_worker: int = 200, max_rss_mb: int = 3500,
                 default_timeout: float = 20.0, startup_timeout: float = 90.0, log=print):
        self.workers = max(1, int(workers))
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # tiến trình con kế thừa
            os.environ.setdefault(k, str(max(1, int(threads))))
        self.work_dir = work_dir or os.path.join(tempfile.gettempdir(), "t2a_pool")
        os.makedirs(self.work_dir, exist_ok=True)
        self.max_jobs = max_jobs_per_worker
        self.default_timeout, self.log = default_timeout, log
        self._ex = None
        self._served = 0
        self._lock = threading.Lock()

    def _executor(self):
        # Không dùng max_tasks_per_child: trên Python 3.12 pool có thể treo khi thay worker (đã gặp: tiến trình chính
        # chờ mãi, không còn worker). Thay vào đó tự dựng lại pool giữa các lô khi đã chạy đủ max_jobs/worker.
        if self._ex is not None and self._served >= self.max_jobs * self.workers:
            self._reset()
        if self._ex is None:
            ctx = mp.get_context("spawn")
            self._ex = cf.ProcessPoolExecutor(self.workers, mp_context=ctx, initializer=_init)
            self._served = 0
        return self._ex

    def _prep(self, job: dict) -> dict:
        j = dict(job)
        j.setdefault("out_dir", os.path.join(self.work_dir, _safe(j["key"])))
        os.makedirs(j["out_dir"], exist_ok=True)
        if "code" in j:
            with open(os.path.join(j["out_dir"], "program.forma"), "w", encoding="utf-8", errors="replace") as f:
                f.write(j["code"])
        j.setdefault("timeout", self.default_timeout)
        return j

    def run(self, jobs: list[dict], on_result=None, label: str = "pool") -> dict[str, dict]:
        todo = [self._prep(j) for j in jobs]
        results: dict[str, dict] = {}
        n, t0 = len(todo), time.time()
        if self.workers == 1:      # chạy tại chỗ (debug, test)
            from env.harness import run_job
            for j in todo:
                res = run_job(j)
                res["out_dir"] = j["out_dir"]
                results[j["key"]] = res
                if on_result:
                    on_result(j, res)
        else:
            pending = list(todo)
            while pending:
                ex = self._executor()
                futs = {ex.submit(_work, j): j for j in pending}
                self._served += len(pending)
                pending = []
                tmax = max(float(j["timeout"]) for j in futs.values())
                deadline = (len(futs) // self.workers + 2) * (tmax * 1.5 + 30)   # hàng đợi + biên an toàn
                left = set(futs)
                try:
                    for fu in cf.as_completed(futs, timeout=deadline):
                        left.discard(fu)
                        j = futs[fu]
                        try:
                            res = fu.result()
                        except cf.process.BrokenProcessPool:
                            res = {"key": j["key"], "ok": False, "error": "WORKER_CRASH"}
                            self._reset()
                        except Exception as e:
                            res = {"key": j["key"], "ok": False, "error": f"POOL {type(e).__name__}: {e}"[:500]}
                        self._put(results, j, res, on_result)
                except cf.TimeoutError:          # worker treo: báo TIMEOUT cho phần còn lại, dựng pool mới
                    self.log(f"[{label}] pool quá hạn {deadline:.0f}s, {len(left)} job chưa xong → dựng lại pool")
                    for fu in left:
                        self._put(results, futs[fu], {"key": futs[fu]["key"], "ok": False, "error": "TIMEOUT"},
                                  on_result)
                    self._reset(kill=True)
        ok = sum(bool(r.get("ok")) for r in results.values())
        self.log(f"[{label}] {ok}/{n} ok trong {time.time() - t0:.1f}s")
        return results

    def _put(self, results, j, res, on_result):
        res["out_dir"] = j["out_dir"]
        with self._lock:
            results[j["key"]] = res
        if on_result:
            on_result(j, res)

    def _reset(self, kill: bool = False):
        if self._ex is not None:
            procs = list((getattr(self._ex, "_processes", None) or {}).values())
            try:
                self._ex.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
            if kill:
                for p in procs:
                    try:
                        p.kill()
                    except Exception:
                        pass
            self._ex = None

    def close(self):
        self._reset()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


BlenderPool = HarnessPool


def _safe(key: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in str(key))[:80]


def clean(out_dirs):
    for d in out_dirs:
        shutil.rmtree(d, ignore_errors=True)
