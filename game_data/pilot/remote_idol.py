"""Chạy Idol (turbo 5 bước; bản gốc 50 bước cho một phần) trên một shard ảnh, một GPU.

CUDA_VISIBLE_DEVICES=k python remote_idol.py --shard shard_k.json --out OUT --tag gpu_k [--save-ply-n 3]
Mỗi mục ghi:
  OUT/idol/<combo>/<idx>_rgba.png           ảnh Idol thấy (đã tách nền, crop), GIỮ alpha → dùng cho R_input sau này
  OUT/idol/<combo>/<idx>_{turbo,base}.png   dải 4 góc render splat: góc input, +90°, +180°, +270°
  OUT/idol/<combo>/<idx>_{turbo,base}.ply   (chỉ vài mục đầu, file nặng ~18 MB)
  OUT/idol/results_<tag>.jsonl              thời gian, camera, IoU silhouette ở góc input
Renderer ở đây là point-splat z-buffer đơn giản (đủ để xem trước và đo silhouette), không phải rasterizer 3DGS chuẩn.
"""
import argparse
import importlib.util
import json
import math
import os
import sys
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import IDOL_DINOV3, IDOL_DINOV3_COMFY, IDOL_DINOV3_TIMM, IDOL_REPO, IDOL_VAE_REPO  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), "[idol]", *a, flush=True)


# ---------------------------------------------------------------- Idol trên T4
def patch_vae_dtype():
    """idol-sdk ép ảnh sang bf16 trước VAE FLUX.2; trên T4 (không bf16 gốc) cho VAE chạy fp32 theo dtype của nó."""
    import idol.conditioning as C

    def _flux2_tokens(self, images):
        vae = self.flux2_vae
        dt = next(vae.parameters()).dtype
        latents = vae.encode(images.to(dt) * 2 - 1).latent_dist.sample()
        batch, channels, height, width = latents.shape
        latents = latents.view(batch, channels, height // 2, 2, width // 2, 2).permute(0, 1, 3, 5, 2, 4)
        latents = latents.reshape(batch, channels * 4, height // 2, width // 2)
        mean = vae.bn.running_mean.view(1, -1, 1, 1).to(latents.device, latents.dtype)
        std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(latents.device, latents.dtype)
        tokens = ((latents - mean) / std).float().flatten(2).transpose(1, 2).contiguous()
        padding = torch.zeros(batch, 5, tokens.shape[2], dtype=tokens.dtype, device=tokens.device)
        return torch.cat([padding, tokens], dim=1)

    C.ImageEncoder._flux2_tokens = _flux2_tokens


class TimmDinoV3(torch.nn.Module):
    """DINOv3 bản timm, giả giao diện transformers mà idol-sdk gọi: model(pixel_values=...).last_hidden_state.

    timm Eva.forward_features trả norm([CLS, 4 register, patch...]), cùng thứ tự và cùng layernorm cuối
    như DINOv3ViTModel.last_hidden_state; dynamic_img_size=True nên nhận thẳng ảnh 1024."""

    def __init__(self, name: str):
        super().__init__()
        import timm
        self.m = timm.create_model(name, pretrained=True, num_classes=0)

    def forward(self, pixel_values):
        import types
        return types.SimpleNamespace(last_hidden_state=self.m.forward_features(pixel_values))


def comfy_dinov3():
    """DINOv3ViTModel (transformers) với config ViT-H+/16 như convert_dinov3_vit_to_hf.py, weights từ Comfy-Org/Idol."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import DINOv3ViTConfig, DINOv3ViTModel

    cfg = DINOv3ViTConfig(patch_size=16, hidden_size=1280, intermediate_size=5120, num_hidden_layers=32,
                          num_attention_heads=20, num_register_tokens=4, use_gated_mlp=True, hidden_act="silu")
    model = DINOv3ViTModel(cfg)
    sd = load_file(hf_hub_download(*IDOL_DINOV3_COMFY))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    # chỉ chấp nhận thiếu buffer RoPE (tính lại khi khởi tạo); mọi tham số học được phải có trong file
    bad = [k for k in missing if "rope" not in k and "inv_freq" not in k]
    if bad or unexpected:
        raise RuntimeError(f"DINOv3 comfy: thiếu {bad[:5]} / thừa {list(unexpected)[:5]}")
    log(f"DINOv3 comfy: nạp {len(sd)} tensor, bỏ qua buffer {list(missing)[:3]}")
    return model.float()


@torch.no_grad()
def check_dino(img_path: str, out: str):
    """Cùng ảnh 1024² qua DINOv3 comfy (transformers) và timm: cosine theo token. Gần 1 → hai đường nạp tương đương."""
    img = Image.open(img_path).convert("RGB").resize((1024, 1024), Image.LANCZOS)
    x = torch.from_numpy(np.array(img)).permute(2, 0, 1).float().div(255)[None].cuda()
    mean = torch.tensor((0.485, 0.456, 0.406), device="cuda").view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), device="cuda").view(1, 3, 1, 1)
    x = (x - mean) / std
    res = {}
    for name, ctor in (("comfy", comfy_dinov3), ("timm", lambda: TimmDinoV3(IDOL_DINOV3_TIMM))):
        m = ctor().float().eval().cuda()
        res[name] = m(pixel_values=x).last_hidden_state.float().cpu()
        del m
        torch.cuda.empty_cache()
    a, b = res["comfy"], res["timm"]
    rep = {"shape_comfy": list(a.shape), "shape_timm": list(b.shape)}
    if a.shape == b.shape:
        cos = F.cosine_similarity(a, b, dim=-1)[0]
        rep.update(cos_mean=round(float(cos.mean()), 5), cos_min=round(float(cos.min()), 5),
                   cos_cls=round(float(cos[0]), 5), cos_patch_mean=round(float(cos[5:].mean()), 5))
    log(f"check_dino: {rep}")
    json.dump(rep, open(f"{out}/idol/check_dino.json", "w"), indent=2)


_ORIG_SAMPLE_FLOW = None


def build_pipeline(optimize: bool, dinov3_src: str = "timm"):
    global _ORIG_SAMPLE_FLOW
    import idol.pipeline as ip
    from diffusers.models import AutoencoderKLFlux2
    from huggingface_hub import hf_hub_download
    from idol import IdolPipeline

    # turbo.py thay idol.pipeline.sample_flow toàn cục; khi nạp lại phải khôi phục bản gốc trước khi patch lần nữa
    if _ORIG_SAMPLE_FLOW is None:
        _ORIG_SAMPLE_FLOW = ip.sample_flow
    ip.sample_flow = _ORIG_SAMPLE_FLOW

    bf16_ok = torch.cuda.get_device_capability(0)[0] >= 8
    vae = AutoencoderKLFlux2.from_pretrained(IDOL_VAE_REPO, subfolder="vae")  # fp32 mặc định
    if bf16_ok:
        vae = vae.to(torch.bfloat16)
    t0 = time.time()
    if dinov3_src in ("timm", "comfy"):
        dino = TimmDinoV3(IDOL_DINOV3_TIMM) if dinov3_src == "timm" else comfy_dinov3()
        if bf16_ok:
            dino = dino.to(torch.bfloat16)
    else:
        dino = IDOL_DINOV3
    pipe = IdolPipeline.from_pretrained(IDOL_REPO, image_encoders={"dinov3": dino, "flux2_vae": vae},
                                        dinov3_dtype="bf16" if bf16_ok else "fp32", optimize=optimize)
    spec = importlib.util.spec_from_file_location("idol_turbo", hf_hub_download(IDOL_REPO, "turbo.py"))
    turbo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(turbo)
    turbo.patch_pipeline_for_turbo(pipe, IDOL_REPO)
    pipe.denoiser.to(pipe.device)  # đưa tham số LoRA turbo lên GPU (mặc định nằm CPU)
    log(f"nạp Idol optimize={optimize} bf16_ok={bf16_ok} dinov3={dinov3_src} trong {time.time() - t0:.0f}s")
    return pipe, turbo


def prep_rgba(pipe, path: str, margin: float = 1.2) -> Image.Image:
    """Như idol.preprocess.preprocess_image nhưng giữ RGBA (không ghép nền đen)."""
    size = pipe.config["image_size"]
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = size / min(w, h)
    img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    img = pipe.background_remover.remove_background(img)
    img.putalpha(img.getchannel(3).filter(ImageFilter.MinFilter(3)))
    al = np.array(img.getchannel(3))
    ys, xs = np.nonzero(al > 0)
    if len(xs) == 0:
        raise ValueError("no_object")
    l, t, r, b = xs.min(), ys.min(), xs.max(), ys.max()
    cx, cy = (l + r) / 2, (t + b) / 2
    half = max(r - l, b - t) / 2 * margin
    img = img.crop([int(cx - half), int(cy - half), int(cx + half), int(cy + half)])
    return img.resize((size, size), Image.LANCZOS)


# ---------------------------------------------------------------- render point-splat
def _cam_dir(yaw: float, pitch: float) -> np.ndarray:
    # nghịch đảo idol.camera.decode_camera: yaw = atan2(dx, dy), pitch = asin(dz)
    return np.array([math.cos(pitch) * math.sin(yaw), math.cos(pitch) * math.cos(yaw), math.sin(pitch)])


@torch.no_grad()
def render(g, eye, fov_deg: float, res: int = 256, rad: int = 1, op_thr: float = 0.2, max_rad: int = 5):
    """Gaussian z-up → ảnh RGB (nền trắng) + mask, nhìn từ eye về gốc tọa độ, up = +z.
    Mỗi Gaussian vẽ thành đĩa bán kính ≈ 1.5σ_max chiếu lên ảnh (kẹp [rad, max_rad] px) để không thủng lỗ."""
    dev = g.xyz.device
    xyz = g.xyz.float()
    col = (0.5 + 0.28209479 * g.features_dc.float().reshape(-1, 3)).clamp(0, 1)
    keep = g.opacity.float().reshape(-1) > op_thr
    xyz, col = xyz[keep], col[keep]
    smax = g.scaling.float().reshape(-1, 3)[keep].max(dim=1).values
    eye_t = torch.tensor(eye, dtype=torch.float32, device=dev)
    fwd = F.normalize(-eye_t, dim=0)
    up = torch.tensor([0.0, 0.0, 1.0], device=dev)
    if abs(float(fwd @ up)) > 0.999:
        up = torch.tensor([0.0, 1.0, 0.0], device=dev)
    right = F.normalize(torch.linalg.cross(fwd, up), dim=0)
    upv = torch.linalg.cross(right, fwd)
    rel = xyz - eye_t
    x, y, z = rel @ right, rel @ upv, rel @ fwd
    fpx = 0.5 * res / math.tan(math.radians(fov_deg) / 2)
    px = fpx * x / z.clamp_min(1e-6) + res / 2
    py = res / 2 - fpx * y / z.clamp_min(1e-6)
    r_px = (1.5 * fpx * smax / z.clamp_min(1e-6)).round().clamp(rad, max_rad).long()
    idx_l, z_l, c_l = [], [], []
    for dx in range(-max_rad, max_rad + 1):
        for dy in range(-max_rad, max_rad + 1):
            d2 = dx * dx + dy * dy
            if d2 > max_rad * max_rad:
                continue
            ix, iy = (px + dx).round().long(), (py + dy).round().long()
            ok = (z > 1e-3) & (ix >= 0) & (ix < res) & (iy >= 0) & (iy < res) & (r_px * r_px >= d2)
            idx_l.append(iy[ok] * res + ix[ok]); z_l.append(z[ok]); c_l.append(col[ok])
    idx, zz, cc = torch.cat(idx_l), torch.cat(z_l), torch.cat(c_l)
    zbuf = torch.full((res * res,), float("inf"), device=dev).scatter_reduce(0, idx, zz, reduce="amin")
    win = zz <= zbuf[idx]
    img = torch.ones(res * res, 3, device=dev)
    img[idx[win]] = cc[win]
    mask = torch.isfinite(zbuf)
    return img.view(res, res, 3).cpu().numpy(), mask.view(res, res).cpu().numpy()


def _bbox_square(m: np.ndarray, n: int = 128) -> np.ndarray:
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return np.zeros((n, n), bool)
    crop = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    s = max(h, w)
    sq = np.zeros((s, s), bool)
    sq[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = crop
    return np.array(Image.fromarray(sq.astype(np.uint8) * 255).resize((n, n), Image.NEAREST)) > 127


def _iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def input_view_check(g, cam: dict, rgba: Image.Image, res: int = 256):
    """Render ở camera Idol dự đoán, thử 4 quy ước (dấu hướng × lật ngang), so silhouette với alpha input.
    Trả về quy ước tốt nhất + IoU thô và IoU sau căn bbox."""
    alpha = np.array(rgba.getchannel(3).resize((res, res), Image.BILINEAR)) > 127
    d = _cam_dir(cam["yaw"], cam["pitch"])
    radius, fov = float(cam["radius"]), float(cam["fov"])
    out = {}
    for sgn in (1, -1):
        _, m = render(g, sgn * radius * d, fov, res)
        for flip in (False, True):
            mm = m[:, ::-1] if flip else m
            out[f"s{sgn:+d}_f{int(flip)}"] = (_iou(mm, alpha), _iou(_bbox_square(mm), _bbox_square(alpha)))
    best = max(out, key=lambda k: out[k][1])
    return {"conv": best, "iou_raw": round(out[best][0], 4), "iou_bbox": round(out[best][1], 4),
            "all": {k: [round(v[0], 3), round(v[1], 3)] for k, v in out.items()}}


def strip(g, cam: dict, sgn: int, res: int = 256, elev_deg: float = 25.0) -> Image.Image:
    """Dải 4 góc: góc input (camera dự đoán) rồi +90/+180/+270° phương vị ở elevation 25°."""
    views = []
    d = sgn * _cam_dir(cam["yaw"], cam["pitch"])
    im, _ = render(g, float(cam["radius"]) * d, float(cam["fov"]), res)
    views.append(im)
    az0 = math.atan2(d[0], d[1])
    fov = 35.0
    dist = 0.9 / math.sin(math.radians(fov) / 2)
    for k in (1, 2, 3):
        az = az0 + k * math.pi / 2
        e = math.radians(elev_deg)
        eye = dist * np.array([math.cos(e) * math.sin(az), math.cos(e) * math.cos(az), math.sin(e)])
        im, _ = render(g, eye, fov, res)
        views.append(im)
    return Image.fromarray((np.concatenate(views, axis=1) * 255).astype(np.uint8))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--save-ply-n", type=int, default=3, help="lưu .ply cho các idx < n")
    ap.add_argument("--no-optimize", action="store_true")
    ap.add_argument("--dinov3", choices=["comfy", "timm", "hf"], default="comfy")
    ap.add_argument("--check-dino", action="store_true", help="so token DINOv3 comfy vs timm trên ảnh đầu")
    a = ap.parse_args()

    items = json.load(open(a.shard))
    log(f"{a.tag}: {len(items)} ảnh trên {torch.cuda.get_device_name(0)}")
    if a.check_dino and items:
        try:
            check_dino(items[0]["path"], a.out)
        except Exception as e:
            log(f"check_dino lỗi: {type(e).__name__}: {e}")
            traceback.print_exc()
        torch.cuda.empty_cache()
    patch_vae_dtype()
    optimize = not a.no_optimize
    pipe, turbo = build_pipeline(optimize, a.dinov3)
    res_f = open(f"{a.out}/idol/results_{a.tag}.jsonl", "a", encoding="utf-8")

    def call(img, mode_base: bool):
        if mode_base:
            turbo.set_turbo_mode(pipe, False)
            try:
                return pipe(img, mode="synthetic", seed=42, steps=50, cfg_strength=3.0)
            finally:
                turbo.set_turbo_mode(pipe, True)
        return pipe(img, mode="synthetic", seed=42, steps=5, cfg_strength=0.0)

    first = True
    for it in items:
        rec = {"id": it["id"], "combo": it["combo"], "idx": it["idx"], "ok": False}
        d_out = f"{a.out}/idol/{it['combo']}"
        os.makedirs(d_out, exist_ok=True)
        try:
            t0 = time.time()
            rgba = prep_rgba(pipe, it["path"])
            rgba.save(f"{d_out}/{it['idx']:02d}_rgba.png")
            rec["prep_s"] = round(time.time() - t0, 2)
            rec["alpha_frac"] = round(float((np.array(rgba.getchannel(3)) > 127).mean()), 4)
            modes = ["turbo"] + (["base"] if it.get("run_base") else [])
            for mode in modes:
                torch.cuda.synchronize()
                t0 = time.time()
                try:
                    out = call(rgba, mode == "base")
                except Exception as e:
                    if not (first and optimize):
                        raise
                    log(f"lần gọi đầu lỗi với optimize=True ({type(e).__name__}: {e}) → nạp lại optimize=False")
                    traceback.print_exc()
                    del pipe
                    torch.cuda.empty_cache()
                    optimize = False
                    pipe, turbo = build_pipeline(False, a.dinov3)
                    t0 = time.time()
                    out = call(rgba, mode == "base")
                torch.cuda.synchronize()
                dt = time.time() - t0
                first = False
                g = out.gaussian
                chk = input_view_check(g, out.camera, rgba)
                sgn = int(chk["conv"].split("_")[0][1:])
                strip(g, out.camera, sgn).save(f"{d_out}/{it['idx']:02d}_{mode}.png")
                if it["idx"] < a.save_ply_n:
                    g.save_ply(f"{d_out}/{it['idx']:02d}_{mode}.ply")
                rec[mode] = {"s": round(dt, 2), "camera": {k: round(float(v), 4) for k, v in out.camera.items()},
                             **chk, "n_gauss": int(g.xyz.shape[0]),
                             "n_opaque": int((g.opacity.reshape(-1) > 0.2).sum())}
                log(f"{it['id']} {mode}: {dt:.1f}s IoU(bbox) {chk['iou_bbox']:.3f} conv {chk['conv']}")
            rec["ok"] = True
            rec["optimize"] = optimize
            rec["dinov3"] = a.dinov3
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"[:400]
            log(f"{it['id']}: LỖI {rec['error']}")
            traceback.print_exc()
            torch.cuda.empty_cache()
        res_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        res_f.flush()
    log(f"{a.tag}: xong; VRAM đỉnh {torch.cuda.max_memory_allocated(0) / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
