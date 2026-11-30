"""Điều khiển job trên runtime Colab (tạo qua tools/watch_gpu_api.py) bằng Jupyter API qua proxy Colab.

python tools/colab_job.py start   [--runtime text2asset] [--env SMOKE=1]   # tải code colab/phase0 lên & chạy nền
python tools/colab_job.py monitor [--interval 120]   # in dòng STAGE/WARN/... mới; thoát khi PHASE0_DONE/FAILED
python tools/colab_job.py status                     # in 40 dòng log cuối
python tools/colab_job.py fetch   [--dest results/phase0]   # tải results/ + gen/ + log về máy
python tools/colab_job.py exec "print(1)"            # chạy nhanh một đoạn code

Thiết kế (do proxy Colab hay cắt websocket sau vài message):
- Gửi lệnh qua websocket, chỉ cần kernel xác nhận đã nhận (execute_input/busy) là xong.
- Kết quả/log đọc qua Jupyter Contents API (HTTP; gốc là "/" của VM).
Job chạy trong một kernel riêng (kernel bận -> runtime không bị thu hồi vì idle). Log: /content/t2a/run.log
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import io
import json
import re
import shutil
import sys
import tarfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import websocket

sys.path.insert(0, str(Path(__file__).resolve().parent))
import watch_gpu_api as wg  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / ".colab_job.json"
SYNC_DIR = ROOT / "results" / "phase0_sync"  # bản sao kết quả dở dang (monitor tự cập nhật)
REMOTE = "/content/t2a"
LOG = f"{REMOTE}/run.log"
EVENT_RE = re.compile(
    r"\] STAGE |\] WARN |PHASE0_|MODEL_FAILED|Traceback|CUDA out of memory|\[gen\] \d+/\d+ |"
    r"\[execset\] \d+/|mẫu, |nạp model|\[sft |SFT_OK|SFT_FAILED|\[eval |EVAL_DONE|EVAL_FAILED|"
    r"\[prep |PREP_DONE|LIGER"
)


class Runtime:
    def __init__(self, runtime_id: str):
        self.id = runtime_id
        self.s = wg.session(None)
        self.refresh()

    # ------------------------------------------------------------ kết nối
    def refresh(self):
        rt = wg.get_runtime(self.s, self.id)
        if not rt:
            raise SystemExit(f"RUNTIME_LOST runtime '{self.id}' không tồn tại")
        ci = rt["connectionInfo"]
        self.base = ci["url"].rstrip("/")
        self.token = ci["token"]
        # Giống Colab CLI chính thức: token trong header + query param, kèm client agent.
        self.hdr = {"X-Colab-Runtime-Proxy-Token": ci["token"], "X-Colab-Client-Agent": "colab-cli"}
        self.expire = dt.datetime.fromisoformat(ci["expireTime"].replace("Z", "+00:00"))

    def ensure_fresh(self):
        if self.expire - dt.datetime.now(dt.timezone.utc) < dt.timedelta(minutes=10):
            self.refresh()

    def req(self, method, path, params=None, **kw):
        self.ensure_fresh()
        p = {"colab-runtime-proxy-token": self.token, **(params or {})}
        return self.s.request(method, f"{self.base}{path}", headers=self.hdr, params=p, timeout=120, **kw)

    def http(self, method, path, **kw):
        r = self.req(method, path, **kw)
        r.raise_for_status()
        return r.json() if r.content else {}

    # ------------------------------------------------------------ file (Contents API)
    def read_file(self, path: str, binary: bool = False) -> bytes | str | None:
        r = self.req("GET", f"/api/contents{path}",
                     params={"content": 1, "type": "file", "format": "base64" if binary else "text"})
        if r.status_code == 404:
            return None
        r.raise_for_status()
        c = r.json()["content"]
        return base64.b64decode(c) if binary else c

    def delete_file(self, path: str):
        try:
            self.req("DELETE", f"/api/contents{path}")
        except Exception:
            pass

    # ------------------------------------------------------------ kernel
    def kernels(self) -> list[dict]:
        last = None
        for attempt in range(5):
            try:
                return self.http("GET", "/api/kernels")
            except Exception as e:
                last = e
                if attempt < 4:
                    time.sleep(3 * (attempt + 1))
                    try:
                        self.refresh()
                    except Exception:
                        pass
        raise last

    def new_kernel(self) -> str:
        # Không chờ "idle": Jupyter giữ kernel ở "starting" cho tới khi có websocket kết nối.
        last = None
        for attempt in range(6):
            try:
                return self.http("POST", "/api/kernels", json={"name": "python3"})["id"]
            except Exception as e:
                last = e
                if attempt < 5:
                    time.sleep(12)
        raise last

    def connect(self, kid: str, timeout: int = 300):
        """Mở websocket tới kernel; thử lại khi tiến trình kernel chưa lên (404/502)."""
        t0, last = time.time(), None
        while time.time() - t0 < timeout:
            self.ensure_fresh()
            url = (self.base.replace("https://", "wss://") + f"/api/kernels/{kid}/channels"
                   f"?session_id={uuid.uuid4().hex}&colab-runtime-proxy-token={self.token}")
            try:
                return websocket.create_connection(url, header=[f"{k}: {v}" for k, v in self.hdr.items()], timeout=60)
            except (websocket.WebSocketBadStatusException, websocket.WebSocketConnectionClosedException, OSError) as e:
                last = e
                time.sleep(5)
        raise TimeoutError(f"không kết nối được kernel {kid}: {last}")

    def helper_kernel(self) -> str:
        """Kernel phụ để chạy lệnh ngắn (khác kernel đang chạy job)."""
        job_kid = json.loads(STATE.read_text()).get("kernel") if STATE.exists() else None
        for k in self.kernels():
            if k["id"] != job_kid and k.get("execution_state") == "idle":
                return k["id"]
        return self.new_kernel()

    def send(self, kid: str, code: str, timeout: int = 180):
        """Gửi execute_request; trả về khi kernel xác nhận đã nhận lệnh."""
        ws = self.connect(kid)
        mid = uuid.uuid4().hex
        try:
            ws.send(json.dumps({
                "header": {"msg_id": mid, "username": "t2a", "session": uuid.uuid4().hex,
                           "msg_type": "execute_request", "version": "5.3",
                           "date": dt.datetime.now(dt.timezone.utc).isoformat()},
                "parent_header": {}, "metadata": {}, "channel": "shell", "buffers": [],
                "content": {"code": code, "silent": False, "store_history": False, "user_expressions": {},
                            "allow_stdin": False, "stop_on_error": True}}))
            t0 = time.time()
            while time.time() - t0 < timeout:
                m = json.loads(ws.recv())
                if m.get("parent_header", {}).get("msg_id") == mid and (
                        m["msg_type"] == "execute_input" or
                        (m["msg_type"] == "status" and m["content"]["execution_state"] == "busy")):
                    return
            raise TimeoutError("kernel không xác nhận lệnh")
        finally:
            try:
                ws.close()
            except Exception:
                pass

    def run(self, code: str, timeout: int = 900) -> str:
        """Chạy code trên kernel phụ, lấy stdout qua file (không phụ thuộc websocket)."""
        rid = uuid.uuid4().hex[:12]
        out, done = f"/tmp/t2a_{rid}.out", f"/tmp/t2a_{rid}.done"
        wrapped = (
            "import contextlib as _c, io as _io, traceback as _t\n"
            "_b = _io.StringIO()\n"
            "try:\n"
            "    with _c.redirect_stdout(_b), _c.redirect_stderr(_b):\n"
            f"        exec({code!r}, {{'__name__': '__t2a__'}})\n"
            "except BaseException:\n"
            "    _b.write(_t.format_exc())\n"
            f"open({out!r}, 'w').write(_b.getvalue())\n"
            f"open({done!r}, 'w').write('1')\n")
        self.send(self.helper_kernel(), wrapped)
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.read_file(done) is not None:
                text = self.read_file(out) or ""
                self.delete_file(out)
                self.delete_file(done)
                return text
            time.sleep(2)
        raise TimeoutError(f"lệnh chưa xong sau {timeout}s")


def pack_code() -> str:
    """Đóng gói colab/phase0, ép xuống dòng LF (file CRLF làm bash trên VM chết ngay)."""
    buf = io.BytesIO()
    src = ROOT / "colab" / "phase0"
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for f in sorted(src.iterdir()):
            if not f.is_file() or f.suffix not in (".py", ".sh"):
                continue
            data = f.read_bytes().replace(b"\r\n", b"\n")
            ti = tarfile.TarInfo(f"phase0/{f.name}")
            ti.size, ti.mode, ti.mtime = len(data), 0o755, int(time.time())
            tf.addfile(ti, io.BytesIO(data))
    return base64.b64encode(buf.getvalue()).decode()


def cmd_start(rt: Runtime, a):
    env = dict(kv.split("=", 1) for kv in a.env)
    print(rt.run(f"""
import base64, io, os, tarfile
os.makedirs({REMOTE!r}, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode({pack_code()!r}))).extractall({REMOTE!r} + '/code')
print('uploaded:', sorted(os.listdir({REMOTE!r} + '/code/phase0')))
""", timeout=600).strip())
    gen_dir = SYNC_DIR / "gen"
    want_restore = a.restore_gen if a.restore_gen is not None else a.script in ("run_phase0.sh", "score_subset.sh")
    if want_restore and gen_dir.exists() and any(gen_dir.glob("*.jsonl")):
        # Khôi phục kết quả sinh code từ lần chạy trước -> zeroshot_gen tự bỏ qua mục đã có.
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            tf.add(gen_dir, arcname="gen")
        print(rt.run(f"""
import base64, io, os, tarfile
tarfile.open(fileobj=io.BytesIO(base64.b64decode({base64.b64encode(buf.getvalue()).decode()!r}))).extractall({REMOTE!r})
print('restored gen:', sorted(os.listdir({REMOTE!r} + '/gen')))
""", timeout=600).strip())
    idle = [k["id"] for k in rt.kernels() if k.get("execution_state") == "idle"]
    kid = idle[0] if idle else rt.new_kernel()
    STATE.write_text(json.dumps({"runtime": rt.id, "kernel": kid, "started": time.time()}))
    rt.send(kid, f"""
import os, subprocess
env = dict(os.environ, **{env!r})
rc = subprocess.run('bash {REMOTE}/code/phase0/{a.script} >> {LOG} 2>&1', shell=True, env=env).returncode
log = open({LOG!r}, encoding='utf-8', errors='replace').read()
if rc != 0 and 'PHASE0_FAILED' not in log and 'PHASE0_DONE' not in log[-2000:]:
    with open({LOG!r}, 'a') as f:
        f.write(f'PHASE0_FAILED script thoát bất thường rc={{rc}}\\n')
""")
    print(f"JOB_STARTED kernel={kid} log={LOG}")


def cmd_monitor(rt: Runtime, a):
    seen, errors = None if a.from_end else 0, 0
    last_sync = 0.0
    while True:
        try:
            if a.sync_every > 0 and time.time() - last_sync > a.sync_every:  # 0 = tắt sao lưu
                # Sao lưu kết quả dở dang về máy: runtime Colab có thể bị thu hồi bất cứ lúc nào.
                try:
                    fetch_rels(rt, ["gen", "results", "run.log", "execset.log"], SYNC_DIR)
                    last_sync = time.time()
                except Exception as e:
                    print(f"MONITOR_ERR sync: {type(e).__name__}: {str(e)[:150]}", flush=True)
            text = rt.read_file(LOG) or ""
            errors = 0
            lines = text.splitlines()
            if seen is None:  # --from-end: bỏ qua log cũ
                seen = len(lines)
            for line in lines[seen:]:
                if EVENT_RE.search(line):
                    print(line[:300], flush=True)
                if "PHASE0_DONE" in line:
                    return 0
                if "PHASE0_FAILED" in line:
                    return 1
            seen = len(lines)
        except wg.Fatal as e:  # lỗi xác thực/quota không nên thử lại vô hạn
            print(f"MONITOR_FATAL {e}", flush=True)
            return 5
        except SystemExit as e:  # runtime không còn
            print(str(e), flush=True)
            return 4
        except Exception as e:
            errors += 1
            if errors in (1, 5) or errors % 20 == 0:
                print(f"MONITOR_ERR lần {errors}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            try:
                rt.refresh()
            except SystemExit as e2:
                print(str(e2), flush=True)
                return 4
            except Exception:
                pass
        time.sleep(a.interval)


def cmd_status(rt: Runtime, a):
    text = rt.read_file(LOG)
    print("\n".join((text or "(chưa có log)").splitlines()[-40:]))


def fetch_rels(rt: Runtime, rels: list[str], dest: Path) -> int:
    tgz = f"/tmp/t2a_fetch_{uuid.uuid4().hex[:8]}.tar.gz"
    rt.run(f"""
import os, tarfile
with tarfile.open({tgz!r}, 'w:gz') as tf:
    for rel in {rels!r}:
        p = os.path.join({REMOTE!r}, rel)
        if os.path.exists(p): tf.add(p, arcname=rel)
""", timeout=900)
    data = rt.read_file(tgz, binary=True) or b""
    rt.delete_file(tgz)
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data)) as tf:
        tf.extractall(dest, filter="data")
    return len(data)


def cmd_fetch(rt: Runtime, a):
    rels = (a.rels.split(",") if a.rels else ["results", "gen", "run.log", "execset.log", "tasks.jsonl"]
            + (["render"] if a.with_render else []))
    n = fetch_rels(rt, rels, ROOT / a.dest)
    print(f"FETCHED {n / 1e6:.1f} MB -> {ROOT / a.dest}")


def cmd_push(rt: Runtime, a):
    """Đẩy thư mục local (--src) lên REMOTE/<--dst> (ưu tiên HTTP Contents API 16 MB, fallback websocket 4 MB)."""
    src = ROOT / a.src
    if not src.is_dir():
        raise SystemExit(f"PUSH_ERR không có thư mục {src}")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        tf.add(src, arcname=".")
    data, part = buf.getvalue(), f"/tmp/t2a_push_{uuid.uuid4().hex[:8]}.tar"

    def upload_via_run(raw_bytes: bytes) -> int:
        step = 4 << 20
        chunks = [raw_bytes[i:i + step] for i in range(0, len(raw_bytes), step)]
        for idx, ch in enumerate(chunks):
            cpath = f"{part}.{idx:04d}"
            b64 = base64.b64encode(ch).decode()
            last_err = ""
            for _ in range(3):
                try:
                    out = rt.run(
                        f"open({cpath!r}, 'wb').write(__import__('base64').b64decode({b64!r}))",
                        timeout=600,
                    )
                    if not out.strip():
                        last_err = ""
                        break
                    last_err = out.strip()[:300]
                except Exception as e:
                    last_err = f"{type(e).__name__}: {str(e)[:250]}"
                time.sleep(10)
            if last_err:
                rt.run(f"import glob, os\nfor p in glob.glob({part!r} + '*'): os.remove(p)", timeout=120)
                raise SystemExit(f"PUSH_ERR mảnh {idx}/{len(chunks)}: {last_err}")
        return len(chunks)

    n_chunks = 0
    step_http = 16 << 20
    http_chunks = [data[i:i + step_http] for i in range(0, len(data), step_http)]
    use_http = True
    for idx, ch in enumerate(http_chunks):
        cpath = f"{part}.{idx:04d}"
        b64 = base64.b64encode(ch).decode()
        ok = False
        last_err = ""
        for _ in range(3):
            try:
                rt.http("PUT", f"/api/contents{cpath}", json={"type": "file", "format": "base64", "content": b64})
                ok = True
                break
            except Exception as e:
                last_err = f"{type(e).__name__}: {str(e)[:250]}"
                if idx == 0:
                    use_http = False
                    break
                time.sleep(10)
        if not use_http:
            rt.run(f"import glob, os\nfor p in glob.glob({part!r} + '*'): os.remove(p)", timeout=120)
            n_chunks = upload_via_run(data)
            break
        if not ok:
            rt.run(f"import glob, os\nfor p in glob.glob({part!r} + '*'): os.remove(p)", timeout=120)
            raise SystemExit(f"PUSH_ERR HTTP mảnh {idx}/{len(http_chunks)}: {last_err}")
    else:
        n_chunks = len(http_chunks)

    dst = f"{REMOTE}/{a.dst}"
    out = rt.run(f"""
import os, shutil, tarfile
with open({part!r}, 'wb') as fout:
    for idx in range({n_chunks}):
        cp = f"{part}.{{idx:04d}}"
        fout.write(open(cp, 'rb').read())
        os.remove(cp)
shutil.rmtree({dst!r}, ignore_errors=True); os.makedirs({dst!r})
assert os.path.getsize({part!r}) == {len(data)}, 'sai kích thước'
tarfile.open({part!r}).extractall({dst!r}, filter='data'); os.remove({part!r})
print('PUSHED', sorted(os.listdir({dst!r})))
""", timeout=600)
    print(out.strip())
    if "PUSHED" not in out:
        raise SystemExit(1)


def cmd_pull(rt: Runtime, a):
    """Tải thư mục checkpoint-N hoàn chỉnh mới nhất dưới REMOTE/<--src> về <--dest>/checkpoint-N, theo mảnh 32 MB.
    Hỗ trợ cả checkpoint có file `.ready` lẫn checkpoint legacy (trainer_state.json + adapter + ổn định >= 15s).
    Chỉ thay bản local khi bước mới > bước local. In PULLED <tên>, PULL_SKIP hoặc PULL_NONE."""
    dest = ROOT / a.dest
    dest.mkdir(parents=True, exist_ok=True)
    have = [int(re.sub(r"\D", "", d.name) or 0) for d in dest.glob("checkpoint-*")]
    have_max = max(have) if have else -1
    tag = uuid.uuid4().hex[:8]
    out = rt.run(f"""
import glob, json, os, re, shutil, tarfile, time
cks = sorted(glob.glob(os.path.join({REMOTE!r}, {a.src!r}, 'checkpoint-*')), key=lambda p: int(re.sub(r'\\D', '', os.path.basename(p)) or 0))
def is_ready(p):
    if os.path.exists(os.path.join(p, '.ready')):
        return True
    ts = os.path.join(p, 'trainer_state.json')
    has_adapter = os.path.exists(os.path.join(p, 'adapter_model.safetensors')) or os.path.exists(os.path.join(p, 'adapter_model.bin'))
    if not (os.path.exists(ts) and has_adapter):
        return False
    try:
        json.load(open(ts, encoding='utf-8'))
    except Exception:
        return False
    now = time.time()
    mtimes = [os.path.getmtime(os.path.join(r, f)) for r, _, fs in os.walk(p) for f in fs]
    return bool(mtimes) and (now - max(mtimes) >= 15)

ready_cks = [p for p in cks if is_ready(p)]
if not ready_cks:
    print('PULL_NONE')
else:
    ck = ready_cks[-1]
    latest_step = int(re.sub(r'\\D', '', os.path.basename(ck)) or 0)
    if latest_step <= {have_max}:
        print('PULL_SKIP', os.path.basename(ck))
    else:
        tar = '/tmp/t2a_pull_{tag}.tar'
        snap = os.path.join({REMOTE!r}, '.snap_{tag}')
        shutil.rmtree(snap, ignore_errors=True)
        try:
            shutil.copytree(ck, snap, copy_function=os.link)
        except OSError:
            shutil.rmtree(snap, ignore_errors=True)
            shutil.copytree(ck, snap)
        try:
            with tarfile.open(tar, 'w') as tf:
                tf.add(snap, arcname=os.path.basename(ck))
        finally:
            shutil.rmtree(snap, ignore_errors=True)
        n, i = 0, 0
        with open(tar, 'rb') as f:
            while True:
                b = f.read(32 << 20)
                if not b: break
                open(tar + '.%04d' % i, 'wb').write(b); i += 1; n += len(b)
        os.remove(tar)
        print(json.dumps({{'name': os.path.basename(ck), 'parts': i, 'size': n}}))
""", timeout=900).strip()
    if "PULL_SKIP" in out:
        print(f"PULL_SKIP đã có local checkpoint-{have_max} (>= {out.splitlines()[-1]})")
        return
    if "PULL_NONE" in out or not out.startswith("{"):
        print("PULL_NONE", out[:300])
        return
    info = json.loads(out.splitlines()[-1])
    name, step = info["name"], int(re.sub(r"\D", "", info["name"]) or 0)
    if have and step <= max(have):
        try:
            rt.run(f"import glob, os\nfor p in glob.glob('/tmp/t2a_pull_{tag}.tar*'): os.remove(p)", timeout=120)
        except Exception:
            pass
        print(f"PULL_SKIP đã có local checkpoint-{max(have)} (>= {name})")
        return
    tar = dest / f".pull_{tag}.tar"
    tls = threading.local()
    rt_lock = threading.Lock()

    def get_sess():
        s = getattr(tls, "s", None)
        if s is None:
            s = wg.session(None)
            tls.s = s
        return s

    def fetch_part(i: int):
        part = f"/tmp/t2a_pull_{tag}.tar.{i:04d}"
        out_part = dest / f".part_{tag}_{i:04d}"
        s = get_sess()
        last_err = None
        for attempt in range(3):
            try:
                with rt_lock:
                    rt.ensure_fresh()
                    base, hdr, token = rt.base, dict(rt.hdr), rt.token
                r = s.request(
                    "GET",
                    f"{base}/api/contents{part}",
                    headers=hdr,
                    params={"content": 1, "type": "file", "format": "base64", "colab-runtime-proxy-token": token},
                    timeout=120,
                )
                if r.status_code == 404:
                    raise SystemExit(f"PULL_ERR thiếu mảnh {i}")
                r.raise_for_status()
                raw = base64.b64decode(r.json()["content"])
                out_part.write_bytes(raw)
                try:
                    s.request(
                        "DELETE",
                        f"{base}/api/contents{part}",
                        headers=hdr,
                        params={"colab-runtime-proxy-token": token},
                        timeout=60,
                    )
                except Exception:
                    pass
                return
            except SystemExit:
                raise
            except Exception as e:
                last_err = e
                if attempt < 2:
                    time.sleep(5)
                    with rt_lock:
                        try:
                            rt.refresh()
                        except Exception:
                            pass
        raise SystemExit(f"PULL_ERR mảnh {i}: {type(last_err).__name__}: {str(last_err)[:200]}")

    try:
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(fetch_part, i) for i in range(info["parts"])]
            for fut in futs:
                fut.result()
        with open(tar, "wb") as f:
            for i in range(info["parts"]):
                out_part = dest / f".part_{tag}_{i:04d}"
                f.write(out_part.read_bytes())
                out_part.unlink(missing_ok=True)
        if tar.stat().st_size != info["size"]:
            raise SystemExit(f"PULL_ERR sai kích thước {tar.stat().st_size} != {info['size']}")
        tmp = dest / f".new_{tag}"
        with tarfile.open(tar) as tf:
            tf.extractall(tmp, filter="data")
        new_ck = tmp / name
        ts_path = new_ck / "trainer_state.json"
        has_adapter = (new_ck / "adapter_model.safetensors").exists() or (new_ck / "adapter_model.bin").exists()
        if not (ts_path.exists() and has_adapter):
            shutil.rmtree(tmp, ignore_errors=True)
            raise SystemExit(f"PULL_ERR checkpoint {name} thiếu trainer_state.json hoặc adapter_model")
        json.loads(ts_path.read_text(encoding="utf-8"))
        old_dir = dest / f".old_{tag}"
        olds = list(dest.glob("checkpoint-*"))
        if olds:
            old_dir.mkdir(parents=True, exist_ok=True)
            for old in olds:
                old.rename(old_dir / old.name)
        try:
            new_ck.rename(dest / name)
        except Exception:
            if old_dir.exists():
                for old in old_dir.iterdir():
                    old.rename(dest / old.name)
            raise
        shutil.rmtree(old_dir, ignore_errors=True)
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"PULLED {name} {info['size'] / 1e6:.0f} MB -> {dest / name}")
    finally:
        tar.unlink(missing_ok=True)
        for p in dest.glob(f".part_{tag}_*"):
            p.unlink(missing_ok=True)
        try:
            rt.run(f"import glob, os\nfor p in glob.glob('/tmp/t2a_pull_{tag}.tar*'): os.remove(p)", timeout=120)
        except Exception:
            pass


def cmd_pull_file(rt: Runtime, a):
    """Tải một file lớn dưới REMOTE/<--src> về file local <--dest>, theo mảnh 32 MB."""
    tag = uuid.uuid4().hex[:8]
    out = rt.run(f"""
import json, os
src = os.path.join({REMOTE!r}, {a.src!r})
if not os.path.isfile(src):
    print('PULL_FILE_NONE')
else:
    n, i = 0, 0
    with open(src, 'rb') as f:
        while True:
            b = f.read(32 << 20)
            if not b: break
            open(f'/tmp/t2a_pf_{tag}.%04d' % i, 'wb').write(b); i += 1; n += len(b)
    print(json.dumps({{'parts': i, 'size': n}}))
""", timeout=900).strip()
    if "PULL_FILE_NONE" in out or not out.startswith("{"):
        raise SystemExit(f"PULL_FILE_ERR không thấy file {a.src}: {out[:200]}")
    info = json.loads(out.splitlines()[-1])
    dest = ROOT / a.dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp_{tag}")
    try:
        with open(tmp, "wb") as f:
            for i in range(info["parts"]):
                part = f"/tmp/t2a_pf_{tag}.{i:04d}"
                data = rt.read_file(part, binary=True)
                if data is None:
                    raise SystemExit(f"PULL_FILE_ERR thiếu mảnh {i}")
                f.write(data)
                rt.delete_file(part)
        if tmp.stat().st_size != info["size"]:
            raise SystemExit(f"PULL_FILE_ERR sai kích thước {tmp.stat().st_size} != {info['size']}")
        tmp.replace(dest)
        print(f"PULLED_FILE {info['size'] / 1e6:.1f} MB -> {dest}")
    finally:
        tmp.unlink(missing_ok=True)
        rt.run(f"import glob, os\nfor p in glob.glob('/tmp/t2a_pf_{tag}.*'): os.remove(p)", timeout=120)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["start", "monitor", "status", "fetch", "exec", "push", "pull", "pull-file"])
    p.add_argument("code", nargs="?")
    p.add_argument("--runtime", default="text2asset")
    p.add_argument("--env", nargs="*", action="extend", default=[])
    p.add_argument("--interval", type=float, default=120)
    p.add_argument("--from-end", action="store_true", help="monitor: chỉ in dòng mới từ bây giờ")
    p.add_argument("--sync-every", type=float, default=600, help="monitor: giây giữa các lần sao lưu kết quả về máy (0 = tắt)")
    p.add_argument("--dest", default="results/phase0")
    p.add_argument("--with-render", action="store_true", help="fetch: tải cả ảnh render + points (render/)")
    p.add_argument("--rels", default="", help="fetch: danh sách đường dẫn (tương đối với /content/t2a) thay mặc định")
    p.add_argument("--src", default="", help="push: thư mục local (tương đối với repo)")
    p.add_argument("--dst", default="resume", help="push: thư mục đích dưới /content/t2a")
    p.add_argument("--script", default="run_phase0.sh", help="start: script trong colab/phase0 để chạy")
    p.add_argument("--restore-gen", dest="restore_gen", action="store_true", default=None,
                   help="start: khôi phục results/phase0_sync/gen lên VM (mặc định tự động theo script)")
    p.add_argument("--no-restore-gen", dest="restore_gen", action="store_false",
                   help="start: không tải results/phase0_sync/gen lên VM")
    a = p.parse_args()
    rt = Runtime(a.runtime)
    if a.cmd == "start":
        cmd_start(rt, a)
    elif a.cmd == "monitor":
        sys.exit(cmd_monitor(rt, a))
    elif a.cmd == "status":
        cmd_status(rt, a)
    elif a.cmd == "fetch":
        cmd_fetch(rt, a)
    elif a.cmd == "pull":
        cmd_pull(rt, a)
    elif a.cmd == "pull-file":
        cmd_pull_file(rt, a)
    elif a.cmd == "push":
        cmd_push(rt, a)
    elif a.cmd == "exec":
        print(rt.run(a.code))


if __name__ == "__main__":
    main()
