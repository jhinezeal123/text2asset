"""Persistent multi-worker Blender 5.0 pool trên RAM-disk (/dev/shm) cho lọc và render tốc độ cao.

Hai chế độ:
  1. Supervisor (import BlenderWorkerPool từ prep_sft_v2.py): giữ N tiến trình Blender sống
     liên tục, giao việc qua stdin/stdout JSON-line, tự respawn nếu worker crash/timeout,
     checkpoint cache định kỳ mỗi 500 mẫu.
  2. Worker (chạy bên trong Blender):
     blender -b --factory-startup --python-exit-code 1 --python blender_worker_pool.py -- \
       --worker --threads 1 --max-jobs 120
"""

from __future__ import annotations

import collections
import concurrent.futures
import json
import math
import os
import select
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback

SHM_ROOT = "/dev/shm/t2a_bl"


class _JobTimeout(BaseException):
    pass


def _live_rss_kb() -> int:
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    except Exception:
        pass
    return 0


def _worker_main(threads: int, max_jobs: int, max_rss_kb: int) -> None:
    import contextlib
    import io

    import bpy
    import numpy as np
    from mathutils import Vector

    real_out_fd = os.dup(1)
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull_fd, 1)
    os.dup2(devnull_fd, 2)
    os.close(devnull_fd)
    real_out = os.fdopen(real_out_fd, "w", encoding="utf-8", buffering=1)

    GEOM_TYPES = {"MESH", "CURVE", "SURFACE", "META", "FONT", "CURVES", "POINTCLOUD"}

    def _alarm_handler(signum, frame):
        raise _JobTimeout("EXEC_TIMEOUT")

    signal.signal(signal.SIGALRM, _alarm_handler)

    real_out.write("@@READY@@\n")
    real_out.flush()

    jobs_done = 0
    while jobs_done < max_jobs:
        line = sys.stdin.readline()
        if not line:
            break
        line = line.strip()
        if not line:
            continue
        if line == "__QUIT__":
            break

        job = json.loads(line)
        key = job["key"]
        code_path = job["code_path"]
        out_dir = job.get("out_dir") or ""
        want_render = bool(job.get("render", False))
        res_px = int(job.get("res", 448))
        samples = int(job.get("samples", 4))
        timeout = int(job.get("timeout", 20))

        res = {
            "key": key,
            "ok": False,
            "error": None,
            "n_mesh_objects": 0,
            "tris": 0,
            "extent": 0.0,
            "exec_s": 0.0,
            "render_s": 0.0,
        }

        buf = io.StringIO()
        t0 = time.time()
        try:
            signal.alarm(timeout)
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                src = open(code_path, encoding="utf-8", errors="replace").read()
                try:
                    exec(compile(src, code_path, "exec"), {"__name__": "__main__", "__file__": code_path})
                except SystemExit as se:
                    if se.code not in (None, 0):
                        res["error"] = f"SystemExit: {se.code}"[:500]
                res["exec_s"] = round(time.time() - t0, 3)

                if res["error"] is None:
                    dg = bpy.context.evaluated_depsgraph_get()
                    mn_all, mx_all = None, None
                    n_obj, total_tris = 0, 0
                    for inst in dg.object_instances:
                        ob = inst.object
                        if ob.type not in GEOM_TYPES:
                            continue
                        try:
                            me = ob.to_mesh()
                        except Exception:
                            continue
                        if me is None:
                            continue
                        me.calc_loop_triangles()
                        nt = len(me.loop_triangles)
                        if nt > 0 and len(me.vertices) > 0:
                            n_obj += 1
                            total_tris += nt
                            co = np.empty(len(me.vertices) * 3, dtype=np.float32)
                            me.vertices.foreach_get("co", co)
                            M = np.array(inst.matrix_world, dtype=np.float32)
                            wco = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
                            bmin = wco.min(0)
                            bmax = wco.max(0)
                            mn_all = bmin if mn_all is None else np.minimum(mn_all, bmin)
                            mx_all = bmax if mx_all is None else np.maximum(mx_all, bmax)
                        ob.to_mesh_clear()

                    res["n_mesh_objects"] = n_obj
                    res["tris"] = int(total_tris)
                    if mn_all is not None and total_tris > 0:
                        extent = float((mx_all - mn_all).max())
                        res["extent"] = round(extent, 6)
                        res["ok"] = extent > 1e-6 and math.isfinite(extent)
                    else:
                        res["ok"] = False

                if want_render and res["ok"] and out_dir:
                    t1 = time.time()
                    os.makedirs(out_dir, exist_ok=True)
                    sc = bpy.context.scene
                    for o in list(sc.objects):
                        if o.type in {"LIGHT", "CAMERA"}:
                            bpy.data.objects.remove(o, do_unlink=True)
                    sc.render.engine = "CYCLES"
                    sc.cycles.device = "CPU"
                    sc.cycles.samples = samples
                    sc.cycles.use_adaptive_sampling = True
                    sc.cycles.use_denoising = False
                    sc.cycles.max_bounces = 2
                    sc.cycles.diffuse_bounces = 1
                    sc.cycles.glossy_bounces = 1
                    sc.render.threads_mode = "FIXED"
                    sc.render.threads = threads
                    sc.render.resolution_x = sc.render.resolution_y = res_px
                    sc.render.resolution_percentage = 100
                    sc.render.film_transparent = True
                    sc.render.image_settings.file_format = "PNG"
                    sc.render.image_settings.color_mode = "RGBA"

                    world = bpy.data.worlds.new("t2a_world")
                    sc.world = world
                    world.use_nodes = True
                    bg = world.node_tree.nodes.get("Background")
                    if bg is not None:
                        bg.inputs[0].default_value = (1, 1, 1, 1)
                        bg.inputs[1].default_value = 0.6

                    mat = bpy.data.materials.new("t2a_grey")
                    mat.use_nodes = True
                    bsdf = mat.node_tree.nodes.get("Principled BSDF")
                    if bsdf is not None:
                        bsdf.inputs["Base Color"].default_value = (0.7, 0.7, 0.7, 1)
                    sc.view_layers[0].material_override = mat

                    sun = bpy.data.objects.new("t2a_sun", bpy.data.lights.new("t2a_sun", "SUN"))
                    sun.data.energy = 3.0
                    sun.rotation_euler = (math.radians(50), 0, math.radians(30))
                    sc.collection.objects.link(sun)

                    cam_data = bpy.data.cameras.new("t2a_cam")
                    cam_data.lens_unit = "FOV"
                    cam_data.angle = math.radians(40)
                    cam = bpy.data.objects.new("t2a_cam", cam_data)
                    sc.collection.objects.link(cam)
                    sc.camera = cam

                    center = (mn_all + mx_all) / 2.0
                    c = Vector([float(x) for x in center])
                    d = 5.2 * (extent / 2.0)
                    cam_data.clip_start = max(d * 0.01, 1e-4)
                    cam_data.clip_end = d * 10.0
                    el = math.radians(25)
                    for az in (45, 135, 225, 315):
                        a_ = math.radians(az)
                        pos = c + Vector((d * math.cos(el) * math.cos(a_), d * math.cos(el) * math.sin(a_), d * math.sin(el)))
                        cam.location = pos
                        cam.rotation_euler = (c - pos).to_track_quat("-Z", "Y").to_euler()
                        sc.render.filepath = os.path.join(out_dir, f"view_{az:03d}.png")
                        bpy.ops.render.render(write_still=True)
                    res["render_s"] = round(time.time() - t1, 3)

        except _JobTimeout:
            res["error"] = "TIMEOUT"
            res["ok"] = False
        except BaseException as e:
            res["error"] = f"{type(e).__name__}: {e}"[:500]
            res["ok"] = False
        finally:
            signal.alarm(0)

        will_exit = (jobs_done + 1 >= max_jobs) or (_live_rss_kb() > max_rss_kb) or (res["error"] == "TIMEOUT")
        res["worker_exit"] = will_exit
        real_out.write("@@RESULT@@" + json.dumps(res, ensure_ascii=False) + "\n")
        real_out.flush()
        jobs_done += 1
        if will_exit:
            break


class BlenderWorkerPool:
    """Quản lý pool tiến trình Blender 5.0 sống liên tục với cache JSON an toàn."""

    def __init__(
        self,
        blender_path: str = "/content/blender/blender",
        workers: int = 8,
        threads: int = 1,
        max_jobs_per_worker: int = 120,
        timeout: int = 20,
        cache_path: str | None = None,
        shm_root: str = SHM_ROOT,
    ):
        self.blender_path = blender_path
        self.workers = workers
        self.threads = threads
        self.max_jobs_per_worker = max_jobs_per_worker
        self.timeout = timeout
        self.cache_path = cache_path
        self.shm_root = shm_root
        self.self_script = os.path.abspath(__file__)
        os.makedirs(self.shm_root, exist_ok=True)
        self.cache: dict[str, dict] = {}
        if cache_path and os.path.exists(cache_path):
            try:
                raw_c = json.load(open(cache_path, encoding="utf-8"))
                self.cache = {
                    k: v for k, v in raw_c.items()
                    if v.get("error") != "WORKER_CRASH_OR_TIMEOUT"
                    and not str(v.get("error") or "").startswith("SUPERVISOR_ERR")
                }
            except Exception:
                self.cache = {}

    def save_cache(self) -> None:
        if not self.cache_path:
            return
        os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
        tmp = f"{self.cache_path}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.cache, f)
        os.replace(tmp, self.cache_path)

    def _spawn(self, max_jobs: int) -> subprocess.Popen:
        cmd = [
            self.blender_path,
            "-b",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            self.self_script,
            "--",
            "--worker",
            "--threads",
            str(self.threads),
            "--max-jobs",
            str(max_jobs),
        ]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        t0 = time.time()
        while time.time() - t0 < 30.0:
            rlist, _, _ = select.select([proc.stdout], [], [], 5.0)
            if not rlist:
                continue
            line = proc.stdout.readline()
            if not line:
                break
            if line.strip() == "@@READY@@":
                return proc
        try:
            proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass
        raise RuntimeError("Blender worker không khởi động kịp trong 30s")

    def run_jobs(
        self,
        items: list[dict],
        render: bool = False,
        res_px: int = 448,
        samples: int = 4,
        timeout: int | None = None,
        use_cache: bool = True,
        max_jobs_per_worker: int | None = None,
        on_result=None,
        log_fn=print,
        label: str = "pool",
    ) -> dict[str, dict]:
        """Chạy hàng loạt job (exec hoặc exec+render). items=[{'key': str, 'code': str, ...}]."""
        t_out = timeout if timeout is not None else self.timeout
        mjobs = max_jobs_per_worker if max_jobs_per_worker is not None else (25 if render else self.max_jobs_per_worker)
        results: dict[str, dict] = {}
        todo: list[dict] = []

        for it in items:
            k = it["key"]
            if use_cache and not render and k in self.cache:
                results[k] = self.cache[k]
                if on_result is not None:
                    on_result(it, self.cache[k])
            else:
                todo.append(it)

        if not todo:
            log_fn(f"[{label}] 100% cache hit ({len(items)} mẫu)")
            return results

        q: collections.deque[dict] = collections.deque(todo)
        q_lock = threading.Lock()
        done_cnt = 0
        ok_cnt = 0
        t_start = time.time()

        def _worker_thread(wid: int) -> None:
            nonlocal done_cnt, ok_cnt
            proc = None
            jobs_on_proc = 0
            while True:
                with q_lock:
                    if not q:
                        break
                    it = q.popleft()
                key = it["key"]
                safe_k = "".join(c if c.isalnum() or c in "-_" else "_" for c in key[:64])
                cp = os.path.join(self.shm_root, f"w{wid}_{safe_k}.py")
                od = os.path.join(self.shm_root, f"out_{wid}_{safe_k}") if render else ""
                with open(cp, "w", encoding="utf-8", errors="replace") as f:
                    f.write(it["code"])

                payload = {
                    "key": key,
                    "code_path": cp,
                    "out_dir": od,
                    "render": render,
                    "res": res_px,
                    "samples": samples,
                    "timeout": t_out,
                }
                res_obj = None
                for attempt in range(2):
                    was_reused = jobs_on_proc > 0
                    res_obj = None
                    try:
                        if proc is None or proc.poll() is not None:
                            proc = self._spawn(mjobs)
                            jobs_on_proc = 0
                            was_reused = False
                        proc.stdin.write(json.dumps(payload) + "\n")
                        proc.stdin.flush()

                        deadline = time.time() + t_out + 12.0
                        while time.time() < deadline:
                            rem = max(0.2, deadline - time.time())
                            rlist, _, _ = select.select([proc.stdout], [], [], min(5.0, rem))
                            if not rlist:
                                if proc.poll() is not None:
                                    break
                                continue
                            line = proc.stdout.readline()
                            if not line:
                                break
                            if line.startswith("@@RESULT@@"):
                                res_obj = json.loads(line[len("@@RESULT@@"):])
                                break
                    except Exception as e:
                        res_obj = {"key": key, "ok": False, "error": f"SUPERVISOR_ERR: {e}"}

                    if res_obj is not None:
                        jobs_on_proc += 1
                        if res_obj.get("worker_exit"):
                            try:
                                proc.wait(timeout=5)
                            except Exception:
                                try:
                                    proc.kill()
                                    proc.wait(timeout=2)
                                except Exception:
                                    pass
                            proc = None
                            jobs_on_proc = 0
                        break

                    if proc is not None:
                        try:
                            proc.kill()
                            proc.wait(timeout=5)
                        except Exception:
                            pass
                        proc = None
                    jobs_on_proc = 0
                    if attempt == 0 and was_reused:
                        continue
                    res_obj = {"key": key, "ok": False, "error": "WORKER_CRASH_OR_TIMEOUT"}
                    break

                if on_result is not None:
                    try:
                        on_result(it, res_obj, od)
                    except TypeError:
                        on_result(it, res_obj)

                try:
                    os.remove(cp)
                except OSError:
                    pass
                if od and os.path.exists(od):
                    shutil.rmtree(od, ignore_errors=True)

                with q_lock:
                    results[key] = res_obj
                    err_str = str(res_obj.get("error") or "")
                    if use_cache and not render and err_str != "WORKER_CRASH_OR_TIMEOUT" and not err_str.startswith("SUPERVISOR_ERR"):
                        self.cache[key] = {
                            "ok": bool(res_obj.get("ok")),
                            "tris": int(res_obj.get("tris") or 0),
                            "error": res_obj.get("error"),
                        }
                    done_cnt += 1
                    if res_obj.get("ok"):
                        ok_cnt += 1
                    if done_cnt % 500 == 0 or done_cnt == len(todo):
                        dt = max(time.time() - t_start, 1e-3)
                        log_fn(
                            f"[{label}] {done_cnt}/{len(todo)} ok={ok_cnt} ({ok_cnt / done_cnt:.1%}) "
                            f"rate={done_cnt / dt:.1f}/s"
                        )
                        if use_cache and not render:
                            self.save_cache()

            if proc is not None:
                try:
                    if proc.poll() is None:
                        proc.stdin.write("__QUIT__\n")
                        proc.stdin.flush()
                        proc.wait(timeout=5)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=3)
                    except Exception:
                        pass

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.workers) as ex:
            futs = [ex.submit(_worker_thread, wid) for wid in range(self.workers)]
            for f in futs:
                f.result()

        if use_cache and not render:
            self.save_cache()
        return results


def _cli() -> None:
    if "--worker" in sys.argv:
        args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
        threads = int(args[args.index("--threads") + 1]) if "--threads" in args else 1
        max_jobs = int(args[args.index("--max-jobs") + 1]) if "--max-jobs" in args else 120
        max_rss_kb = int(args[args.index("--max-rss-kb") + 1]) if "--max-rss-kb" in args else 3_500_000
        _worker_main(threads, max_jobs, max_rss_kb)
        return

    # Smoke test: python3 blender_worker_pool.py --smoke --blender /content/blender/blender
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--blender", default="/content/blender/blender")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if a.smoke:
        pool = BlenderWorkerPool(blender_path=a.blender, workers=a.workers, threads=1)
        items = [
            {
                "key": f"cube_{i}",
                "code": f"import bpy\nbpy.ops.mesh.primitive_cube_add(size={1.0 + i * 0.05})\n",
            }
            for i in range(20)
        ]
        items.append({"key": "bad_0", "code": "import bpy\n1/0\n"})
        t0 = time.time()
        res = pool.run_jobs(items, use_cache=False, label="smoke_exec")
        dt = time.time() - t0
        ok_n = sum(1 for v in res.values() if v.get("ok"))
        print(f"SMOKE_EXEC: ok={ok_n}/{len(items)} in {dt:.2f}s ({len(items) / dt:.1f}/s)")

        ren_items = items[:4]
        views_seen = {}
        def on_ren(it, r, od):
            views_seen[it["key"]] = sorted(os.listdir(od)) if od and os.path.exists(od) else []
        t1 = time.time()
        res_r = pool.run_jobs(ren_items, render=True, res_px=448, samples=4, use_cache=False, on_result=on_ren, label="smoke_ren")
        dt_r = time.time() - t1
        print(f"SMOKE_RENDER: ok={sum(1 for v in res_r.values() if v.get('ok'))}/{len(ren_items)} in {dt_r:.2f}s views={views_seen}")


if __name__ == "__main__":
    _cli()
