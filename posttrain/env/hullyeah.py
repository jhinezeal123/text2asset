"""Hullyeah (github.com/wrong-nebula/hullyeah, MIT/Apache-2.0): công cụ hậu kỳ mesh, chạy trong Python qua wasmtime.

Forma dựng hình; Hullyeah chỉ đọc mesh có sẵn (.glb/.obj/.stl) rồi sửa / đo / xuất — KHÔNG có primitive hay boolean,
nên không thay được Forma. Harness dùng nó để kiểm tra lỗi hình học (thay mã đếm thành phần / đảo tự viết cũ) và để
đọc mesh mục tiêu .obj/.stl.

    rep = audit(glb_bytes, "glb", extent)       # dict: watertight, components, islands, floating{,_macro,_micro}, ...
    glb = to_glb(open("a.stl", "rb").read(), "stl")

hullyeah.wasm (tag GitHub, ghim sha256) có ABI kiểu C giống Forma, không import gì. Mỗi lần gọi dựng instance mới
(module biên dịch một lần mỗi tiến trình) → không rò bộ nhớ giữa các job; giới hạn bằng fuel và trần bộ nhớ.
File wasm tải về posttrain/env/_hullyeah/ (không commit, tải lúc cài: python env/hullyeah.py --fetch).
"""
from __future__ import annotations

import hashlib
import os
import re
import urllib.request

VERSION = "0.3.0"
BASE = f"https://raw.githubusercontent.com/wrong-nebula/hullyeah/v{VERSION}"
WASM_SHA256 = "9a81ac9331e8a006154077c4555fe5098c14b466a648dce5a3404af03bf98ad5"
HERE = os.path.dirname(os.path.abspath(__file__))
WASM_DIR = os.path.join(HERE, "_hullyeah")
WASM_PATH = os.path.join(WASM_DIR, f"hullyeah-{VERSION}.wasm")

# audit ~1.4e5 lệnh wasm mỗi tam giác (đo trên Forma GLB 1k–9k tris) → 20e9 ≈ 140k tris, vài giây CPU
DEFAULT_FUEL = 20_000_000_000
DEFAULT_MEM_MB = 1024
MAX_AUDIT_TRIS = 150_000             # lớn hơn: bỏ audit (đằng nào cũng vượt xa ngân sách 20k tris và bị phạt)


class HullyeahError(RuntimeError):
    pass


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fetch_wasm(path: str = WASM_PATH) -> str:
    if os.path.exists(path) and _sha(open(path, "rb").read()) == WASM_SHA256:
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    wasm = urllib.request.urlopen(f"{BASE}/wasm/hullyeah.wasm", timeout=60).read()
    if _sha(wasm) != WASM_SHA256:
        raise HullyeahError(f"hullyeah.wasm sha256 không khớp bản ghim v{VERSION}")
    lic = urllib.request.urlopen(f"{BASE}/LICENSE", timeout=60).read()
    with open(path, "wb") as f:
        f.write(wasm)
    with open(os.path.join(os.path.dirname(path), "LICENSE"), "wb") as f:
        f.write(lic)
    return path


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


class HullyeahSession:
    """Một instance wasm + một phiên Hullyeah. Dùng một lần cho một mesh (rẻ: module đã biên dịch sẵn)."""

    def __init__(self, fuel: int = DEFAULT_FUEL, mem_mb: int = DEFAULT_MEM_MB):
        import wasmtime
        engine, module = _module()
        self.store = wasmtime.Store(engine)
        self.store.set_limits(memory_size=mem_mb * 1024 * 1024)
        self.store.set_fuel(int(fuel))
        self.ex = wasmtime.Instance(self.store, module, []).exports(self.store)
        self.mem = self.ex["memory"]
        self.sid = self._call("hullyeah_session_new")

    def _call(self, name, *args):
        import wasmtime
        try:
            return self.ex[name](self.store, *args)
        except wasmtime.Trap as e:
            kind = "TIMEOUT" if "fuel" in str(e) else "TRAP"
            raise HullyeahError(f"{kind}: {str(e).splitlines()[0]}") from None
        except wasmtime.WasmtimeError as e:
            raise HullyeahError(f"TRAP: {str(e).splitlines()[0]}") from None

    def _put(self, b: bytes):
        ptr = self._call("hullyeah_alloc", len(b))
        if b:
            self.mem.write(self.store, b, ptr)
        return ptr, len(b)

    def _result(self) -> tuple[bytes, bool]:
        ptr, n = self._call("hullyeah_result_ptr"), self._call("hullyeah_result_len")
        return bytes(self.mem.read(self.store, ptr, ptr + n)), bool(self._call("hullyeah_result_is_err"))

    def load(self, data: bytes, ext: str = "glb") -> str:
        self._call("hullyeah_session_load", self.sid, *self._put(b"mesh"), *self._put(ext.encode()), *self._put(data))
        out, err = self._result()
        if err:
            raise HullyeahError(out.decode("utf-8", "replace"))
        return out.decode("utf-8", "replace")

    def eval(self, script: str) -> str:
        """Không strict: luôn trả bản tóm tắt (kể cả khi có dòng `error:`)."""
        self._call("hullyeah_session_eval", self.sid, *self._put(script.encode()), 0)
        return self._result()[0].decode("utf-8", "replace")

    def export(self, fmt: str = "glb") -> bytes:
        self._call("hullyeah_session_export", self.sid, *self._put(fmt.encode()), 0)
        out, err = self._result()
        if err:
            raise HullyeahError(out.decode("utf-8", "replace"))
        return out


# ---------------------------------------------------------------------------------------------- tóm tắt → dict
_KV = re.compile(r"([A-Za-z_][A-Za-z_0-9]*)=([^\s,()\[\]]+)")


def _num(v: str):
    v = v.rstrip("%").removesuffix("deg")
    try:
        f = float(v)
    except ValueError:
        return v
    return int(f) if f.is_integer() and "." not in v else f


def parse_summary(text: str) -> dict:
    """Bản tóm tắt chữ (wasm không trả JSON) → dict. Dòng đầu: V F WT B NM WC C g; `topo:` val_irr sl_1k zf;
    `audit:` islands float macro micro si_in si_cross panel_rms sym; `error:` → errors."""
    out, errors = {}, []
    for ln in text.splitlines():
        ln = ln.strip()
        if ln.startswith("error:"):
            errors.append(ln[6:].strip())
            continue
        head, _, rest = ln.partition(" ")
        if head in ("OK", "ROLLBACK", "ERROR"):
            out["status"] = head
            prefix = ""
        elif head.endswith(":"):
            prefix = head[:-1] + "."
        else:
            continue
        for k, v in _KV.findall(rest if head.endswith(":") else ln):
            out[prefix + k] = _num(v)
    out["errors"] = errors
    return out


def audit(data: bytes, ext: str = "glb", extent: float = 1.0, fuel: int = DEFAULT_FUEL) -> dict:
    """weld (hàn đỉnh trùng: Forma GLB lưu tam giác rời) → audit. Trả dict gọn cho harness/reward.

    floating = số thành phần không chạm đảo chính (khe > 0.4% đường chéo hộp bao); macro = mảnh chiếm > 0.5% thể tích,
    micro = mảnh vụn. self_intersections = cặp tam giác cắt nhau trong một thành phần + giữa các thành phần."""
    s = HullyeahSession(fuel=fuel)
    s.load(data, ext)
    eps = max(1e-7, 1e-6 * float(extent))
    raw = parse_summary(s.eval(f"weld(eps={eps:.3g}) | audit()"))
    if raw["errors"]:
        raise HullyeahError("; ".join(raw["errors"]))
    return {
        "watertight": raw.get("WT") == "ok",
        "boundary_edges": raw.get("B"), "non_manifold_edges": raw.get("NM"), "winding_conflicts": raw.get("WC"),
        "components": raw.get("C"), "genus": raw.get("g"),
        "islands": raw.get("audit.islands"), "floating": raw.get("audit.float"),
        "floating_macro": raw.get("audit.macro"), "floating_micro": raw.get("audit.micro"),
        "self_intersections": (raw.get("audit.si_in") or 0) + (raw.get("audit.si_cross") or 0),
        "zero_area_pct": raw.get("topo.zf"), "sym_err": raw.get("audit.sym"),
        "panel_rms_deg": raw.get("audit.panel_rms"),
    }


def to_glb(data: bytes, ext: str) -> bytes:
    """.obj/.stl/.glb → GLB của Hullyeah (Z-up nội bộ → glTF Y-up, như GLB của Forma), không kèm hull."""
    s = HullyeahSession()
    s.load(data, ext)
    return s.export("glb")


if __name__ == "__main__":
    import sys
    if "--fetch" in sys.argv:
        print(fetch_wasm())
    else:
        s = HullyeahSession()
        s._call("hullyeah_spec", 0)
        print(s._result()[0].decode())
