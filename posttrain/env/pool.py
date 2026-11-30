"""Pool tiến trình Blender sống lâu (Linux + Windows) chạy job của harness.py song song.

    pool = BlenderPool(blender="/content/blender/blender", workers=8)
    results = pool.run([{"key": "a", "kind": "code", "code": "...", "render": True}, ...])
    pool.close()

- Mỗi job có thể truyền "code" (chuỗi) thay cho "code_path"; pool ghi ra file tạm.
- "out_dir" mặc định: <work_dir>/<key> (giữ lại cho reward đọc ảnh/điểm; caller tự dọn).
- Timeout do supervisor đảm bảo (giết tiến trình) — chạy được cả trên Windows (không có SIGALRM).
- Tiến trình giữ sống giữa các lần run() (dùng cho vòng RL), tự respawn khi crash/timeout/quá RAM.
"""
from __future__ import annotations

import hashlib
import json
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
HARNESS = os.path.join(HERE, "harness.py")
LIB_DIR = os.path.abspath(os.path.join(HERE, "..", "lib"))


def code_key(code: str, **opts) -> str:
    h = hashlib.sha1(code.encode("utf-8", "replace"))
    h.update(json.dumps(opts, sort_keys=True).encode())
    return h.hexdigest()[:20]


class _Proc:
    """Một tiến trình Blender worker + luồng đọc stdout vào queue (thay cho select, chạy được trên Windows)."""

    def __init__(self, cmd: list[str], startup_timeout: float):
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  text=True, encoding="utf-8", errors="replace", bufsize=1, creationflags=flags)
        self.q: queue.Queue = queue.Queue()
        self.jobs = 0
        threading.Thread(target=self._reader, daemon=True).start()
        t0 = time.time()
        while time.time() - t0 < startup_timeout:
            try:
                line = self.q.get(timeout=1.0)
            except queue.Empty:
                if self.p.poll() is not None:
                    break
                continue
            if line is None:
                break
            if line.strip() == "@@READY@@":
                return
        self.kill()
        raise RuntimeError("Blender worker không khởi động được")

    def _reader(self):
        try:
            for line in self.p.stdout:
                self.q.put(line)
        except Exception:
            pass
        self.q.put(None)

    def ask(self, job: dict, timeout: float):
        """Gửi job, chờ @@RESULT@@. Trả về dict hoặc None nếu chết/timeout."""
        try:
            self.p.stdin.write(json.dumps(job, ensure_ascii=False) + "\n")
            self.p.stdin.flush()
        except Exception:
            return None
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                line = self.q.get(timeout=min(1.0, max(0.05, deadline - time.time())))
            except queue.Empty:
                if self.p.poll() is not None:
                    return None
                continue
            if line is None:
                return None
            if line.startswith("@@RESULT@@"):
                return json.loads(line[len("@@RESULT@@"):])
        return None

    def alive(self):
        return self.p.poll() is None

    def kill(self):
        try:
            self.p.kill()
            self.p.wait(timeout=5)
        except Exception:
            pass

    def quit(self):
        try:
            if self.alive():
                self.p.stdin.write("__QUIT__\n")
                self.p.stdin.flush()
                self.p.wait(timeout=5)
        except Exception:
            self.kill()


class BlenderPool:
    def __init__(self, blender: str, workers: int = 4, threads: int = 1, work_dir: str | None = None,
                 lib_dir: str = LIB_DIR, max_jobs_per_worker: int = 40, max_rss_mb: int = 3500,
                 default_timeout: float = 60.0, startup_timeout: float = 90.0, log=print):
        self.blender = shutil.which(blender) or os.path.abspath(blender)
        self.workers, self.threads = workers, threads
        self.work_dir = work_dir or os.path.join(tempfile.gettempdir(), "t2a_pool")
        os.makedirs(self.work_dir, exist_ok=True)
        self.lib_dir, self.max_jobs, self.max_rss = lib_dir, max_jobs_per_worker, max_rss_mb
        self.default_timeout, self.startup_timeout, self.log = default_timeout, startup_timeout, log
        self._slots: list[_Proc | None] = [None] * workers
        self._lock = threading.Lock()

    def _cmd(self):
        return [self.blender, "-b", "--factory-startup", "--python-exit-code", "1", "--python", HARNESS, "--",
                "--worker", "--max-jobs", str(self.max_jobs), "--max-rss-mb", str(self.max_rss)]

    def _prep(self, job: dict) -> dict:
        j = dict(job)
        j.setdefault("out_dir", os.path.join(self.work_dir, _safe(j["key"])))
        if "code" in j:
            os.makedirs(j["out_dir"], exist_ok=True)
            cp = os.path.join(j["out_dir"], "program.py")
            with open(cp, "w", encoding="utf-8", errors="replace") as f:
                f.write(j.pop("code"))
            j["code_path"] = cp
        j.setdefault("lib_dir", self.lib_dir)
        j.setdefault("threads", self.threads)
        j.setdefault("timeout", self.default_timeout)
        return j

    def run(self, jobs: list[dict], on_result=None, label: str = "pool") -> dict[str, dict]:
        todo: queue.Queue = queue.Queue()
        for j in jobs:
            todo.put(self._prep(j))
        results: dict[str, dict] = {}
        n, t0 = len(jobs), time.time()

        def work(slot: int):
            while True:
                try:
                    job = todo.get_nowait()
                except queue.Empty:
                    return
                res = None
                for attempt in range(2):
                    proc = self._slots[slot]
                    if proc is None or not proc.alive():
                        try:
                            proc = _Proc(self._cmd(), self.startup_timeout)
                        except Exception as e:
                            res = {"key": job["key"], "ok": False, "error": f"SPAWN_FAILED: {e}"}
                            break
                        self._slots[slot] = proc
                    reused = proc.jobs > 0
                    t_job = time.time()
                    res = proc.ask(job, float(job["timeout"]) + 30.0)  # + thời gian render
                    proc.jobs += 1
                    if res is not None:
                        if res.get("worker_exit"):
                            proc.quit()
                            self._slots[slot] = None
                        break
                    proc.kill()
                    self._slots[slot] = None
                    timed_out = time.time() - t_job >= float(job["timeout"])
                    res = {"key": job["key"], "ok": False, "error": "TIMEOUT" if timed_out else "WORKER_CRASH"}
                    # worker đã chạy job khác trước đó có thể chết vì trạng thái cũ → thử lại 1 lần trên tiến trình mới
                    if attempt == 0 and reused and not timed_out:
                        continue
                    break
                res["out_dir"] = job["out_dir"]
                with self._lock:
                    results[job["key"]] = res
                if on_result:
                    on_result(job, res)

        threads = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(self.workers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        ok = sum(bool(r.get("ok")) for r in results.values())
        self.log(f"[{label}] {ok}/{n} ok trong {time.time() - t0:.1f}s")
        return results

    def close(self):
        for i, p in enumerate(self._slots):
            if p is not None:
                p.quit()
            self._slots[i] = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def _safe(key: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in str(key))[:80]


def clean(out_dirs):
    for d in out_dirs:
        shutil.rmtree(d, ignore_errors=True)
