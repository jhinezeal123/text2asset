"""Lõi hình học Forma (github.com/wrong-nebula/forma, GPL-3.0) chạy ngay trong Python qua wasmtime.

forma.wasm (gói npm forma-3d, ghim phiên bản) có ABI kiểu C, không import gì → nạp thẳng bằng wasmtime, không cần Node.
Giới hạn mỗi lần eval bằng fuel (số lệnh wasm, tất định) và trần bộ nhớ; bẫy (hết fuel, panic) → dựng instance mới.

    fs = FormaSession()
    obs = fs.eval(code)                 # dict: ok, elapsed_ms, text, parts{name: {...}}
    glb = fs.export("glb", part="")     # bytes; part="" = phần gán cuối cùng
    mesh = fs.mesh(part="")             # Mesh: tri [N,3,3], normal [N,3,3], mat [N], materials [...]

File wasm tải về posttrain/env/_forma/ (không commit — GPL, tải lúc cài: python env/forma.py --fetch).
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import struct
import tarfile
import urllib.request
from dataclasses import dataclass, field

import numpy as np

VERSION = "0.4.5"
TARBALL = f"https://registry.npmjs.org/forma-3d/-/forma-3d-{VERSION}.tgz"
WASM_SHA256 = "a07b19d11c4f038198c7e8f1292bda5ead1aad09ec716907d068362d560a18a9"
HERE = os.path.dirname(os.path.abspath(__file__))
WASM_DIR = os.path.join(HERE, "_forma")
WASM_PATH = os.path.join(WASM_DIR, f"forma-{VERSION}.wasm")

DEFAULT_FUEL = 4_000_000_000        # ~ vài giây CPU; chương trình bình thường dùng < 5%
DEFAULT_MEM_MB = 1024


class FormaError(RuntimeError):
    pass


class FormaTrap(FormaError):
    """wasm bị bẫy (hết fuel = TIMEOUT, tràn bộ nhớ, panic trong Rust)."""


def fetch_wasm(path: str = WASM_PATH) -> str:
    if os.path.exists(path) and _sha(open(path, "rb").read()) == WASM_SHA256:
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = urllib.request.urlopen(TARBALL, timeout=60).read()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
        wasm = tf.extractfile("package/wasm/forma.wasm").read()
        lic = tf.extractfile("package/LICENSE").read()
    if _sha(wasm) != WASM_SHA256:
        raise FormaError(f"forma.wasm sha256 không khớp bản ghim {VERSION}")
    with open(path, "wb") as f:
        f.write(wasm)
    with open(os.path.join(os.path.dirname(path), "LICENSE"), "wb") as f:
        f.write(lic)
    return path


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


_ENGINE = None
_MODULE = None


def _module():
    global _ENGINE, _MODULE
    if _MODULE is None:
        import wasmtime
        cfg = wasmtime.Config()
        cfg.consume_fuel = True
        _ENGINE = wasmtime.Engine(cfg)
        _MODULE = wasmtime.Module.from_file(_ENGINE, fetch_wasm())
    return _ENGINE, _MODULE


class _Instance:
    def __init__(self, mem_mb: int):
        import wasmtime
        engine, module = _module()
        self.store = wasmtime.Store(engine)
        self.store.set_limits(memory_size=mem_mb * 1024 * 1024)
        self.store.set_fuel(DEFAULT_FUEL)
        inst = wasmtime.Instance(self.store, module, [])
        self.ex = inst.exports(self.store)
        self.mem = self.ex["memory"]

    def call(self, name, *args, fuel=DEFAULT_FUEL):
        import wasmtime
        self.store.set_fuel(fuel)
        try:
            return self.ex[name](self.store, *args)
        except wasmtime.Trap as e:
            full = str(e)
            kind = "TIMEOUT" if "fuel" in full else "TRAP"
            msg = next((l.strip() for l in full.splitlines() if "fuel" in l or "unreachable" in l or "panic" in l),
                       full.splitlines()[-1].strip() if full else "")
            raise FormaTrap(f"{kind}: {msg}") from None
        except wasmtime.WasmtimeError as e:
            raise FormaTrap(f"TRAP: {str(e).splitlines()[0]}") from None

    def put(self, b: bytes):
        ptr = self.call("forma_alloc", len(b))
        if b:
            self.mem.write(self.store, b, ptr)
        return ptr

    def free(self, ptr, n):
        self.call("forma_dealloc", ptr, n)

    def result(self) -> bytes:
        ptr, n = self.call("forma_result_ptr"), self.call("forma_result_len")
        data = bytes(self.mem.read(self.store, ptr, ptr + n))
        if self.call("forma_result_is_err"):
            raise FormaError(data.decode("utf-8", "replace"))
        return data


class FormaSession:
    """Một phiên Forma (trạng thái các part). Mỗi eval nên dùng phiên mới (reset) để tất định."""

    def __init__(self, mem_mb: int = DEFAULT_MEM_MB, fuel: int = DEFAULT_FUEL):
        self.mem_mb, self.fuel = mem_mb, int(fuel)
        self._new()

    def _new(self):
        self.inst = _Instance(self.mem_mb)
        self.sid = self.inst.call("forma_session_new")

    def _with(self, s: str, fn):
        b = (s or "").encode("utf-8")
        ptr = self.inst.put(b)
        try:
            return fn(ptr, len(b))
        finally:
            try:
                self.inst.free(ptr, len(b))
            except FormaTrap:
                pass

    def _guard(self, fn):
        """Bẫy → instance hỏng: dựng lại rồi ném lỗi."""
        try:
            return fn()
        except FormaTrap:
            self._new()
            raise

    def reset(self):
        self._guard(lambda: self._with("reset", lambda ap, al: self._with(
            "default", lambda tp, tl: self.inst.call("forma_session_tx", self.sid, ap, al, tp, tl))))

    def eval(self, code: str, strict: bool = True) -> dict:
        def go():
            self._with(code, lambda p, n: self.inst.call("forma_session_eval", self.sid, p, n, 0, int(strict),
                                                         fuel=self.fuel))
            return json.loads(self.inst.result().decode("utf-8"))
        return self._guard(go)

    def export(self, fmt: str = "glb", part: str = "", size: int = 512) -> bytes:
        def go():
            self._with(fmt, lambda fp, fl: self._with(part, lambda pp, pl: self.inst.call(
                "forma_session_export", self.sid, fp, fl, pp, pl, size, fuel=self.fuel)))
            return self.inst.result()
        return self._guard(go)

    def invariants(self, part: str = "") -> dict:
        def go():
            self._with(part, lambda p, n: self.inst.call("forma_session_invariants", self.sid, p, n))
            return json.loads(self.inst.result().decode("utf-8"))
        return self._guard(go)

    def mesh(self, part: str = "") -> "Mesh":
        return parse_glb(self.export("glb", part))


def spec(gbnf: bool = False) -> str:
    inst = _Instance(256)
    inst.call("forma_spec", 0, int(gbnf))
    return inst.result().decode("utf-8")


# ---------------------------------------------------------------------------------------------- GLB → mảng
@dataclass
class Mesh:
    """Tam giác theo hệ Z-up của Forma (GLB lưu Y-up: đổi ngược (x, y, z)_gltf → (x, −z, y))."""
    tri: np.ndarray                      # [N, 3, 3] float64
    normal: np.ndarray                   # [N, 3, 3] pháp tuyến đỉnh (đơn vị)
    mat: np.ndarray                      # [N] chỉ số vật liệu
    materials: list = field(default_factory=list)   # [{"name", "color": (r,g,b) tuyến tính, "metallic", "roughness"}]


_CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def parse_glb(b: bytes) -> Mesh:
    if b[:4] != b"glTF":
        raise FormaError("không phải GLB")
    n = struct.unpack("<I", b[12:16])[0]
    j = json.loads(b[20:20 + n])
    off = 20 + n
    binbuf = b""
    if off + 8 <= len(b):
        bl = struct.unpack("<I", b[off:off + 4])[0]
        binbuf = b[off + 8:off + 8 + bl]

    def acc(i):
        a = j["accessors"][i]
        bv = j["bufferViews"][a["bufferView"]]
        dt, nc = np.dtype(_CT[a["componentType"]]), _NC[a["type"]]
        start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = bv.get("byteStride", 0) or dt.itemsize * nc
        raw = np.frombuffer(binbuf, dtype=np.uint8, count=stride * (a["count"] - 1) + dt.itemsize * nc, offset=start)
        out = np.lib.stride_tricks.as_strided(raw, (a["count"], dt.itemsize * nc), (stride, 1)).copy()
        return out.view(dt).reshape(a["count"], nc) if nc > 1 else out.view(dt).reshape(-1)

    mats = []
    for m in j.get("materials", []):
        p = m.get("pbrMetallicRoughness", {})
        mats.append({"name": m.get("name", f"mat{len(mats)}"), "color": tuple(p.get("baseColorFactor", [0.8] * 4)[:3]),
                     "metallic": float(p.get("metallicFactor", 1.0)), "roughness": float(p.get("roughnessFactor", 1.0))})
    T, N, M = [], [], []
    for node in j.get("nodes", []):
        if "mesh" not in node:
            continue
        for prim in j["meshes"][node["mesh"]]["primitives"]:
            if prim.get("mode", 4) != 4:
                continue
            P = acc(prim["attributes"]["POSITION"]).astype(np.float64)
            idx = acc(prim["indices"]).astype(np.int64) if "indices" in prim else np.arange(len(P))
            Nv = acc(prim["attributes"]["NORMAL"]).astype(np.float64) if "NORMAL" in prim["attributes"] else None
            P = P[:, [0, 2, 1]] * [1, -1, 1]
            t = idx.reshape(-1, 3)
            T.append(P[t])
            if Nv is None:
                fn = np.cross(P[t][:, 1] - P[t][:, 0], P[t][:, 2] - P[t][:, 0])
                fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
                N.append(np.repeat(fn[:, None], 3, 1))
            else:
                Nv = Nv[:, [0, 2, 1]] * [1, -1, 1]
                N.append(Nv[t])
            mi = prim.get("material")
            if mi is None:
                mats.append({"name": "_none", "color": (0.8, 0.8, 0.8), "metallic": 0.0, "roughness": 0.5})
                mi = len(mats) - 1
            M.append(np.full(len(t), mi, dtype=np.int32))
    if not T:
        return Mesh(np.zeros((0, 3, 3)), np.zeros((0, 3, 3)), np.zeros(0, np.int32), mats)
    return Mesh(np.concatenate(T), np.concatenate(N), np.concatenate(M), mats)


if __name__ == "__main__":
    import sys
    if "--fetch" in sys.argv:
        print(fetch_wasm())
    else:
        print(spec())
