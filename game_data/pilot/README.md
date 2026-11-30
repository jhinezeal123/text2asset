# Pilot: mô hình sinh ảnh × LoRA → Idol (Kaggle T4 x2)

Mục tiêu: chọn tổ hợp generator/LoRA cho dữ liệu game/stylized và đo chi phí thật trên T4.

| Tổ hợp | Generator | LoRA |
|---|---|---|
| `zit_base` | Z-Image-Turbo (Apache-2.0) | — |
| `zit_3drender` | Z-Image-Turbo | 3DRenderStyle Redmond |
| `zit_iso` | Z-Image-Turbo | Isometric Redmond |
| `klein4b_base` | FLUX.2 klein 4B (Apache-2.0) | — |
| `flux1_gameassets` | FLUX.1-dev NF4 (non-commercial) | Flux-Game-Assets-LoRA-v2 |
| `flux1_toybox` | FLUX.1-dev NF4 | toyboxflux v2 |

Mỗi tổ hợp dùng cùng N đối tượng × phong cách × seed (`config.py`). Idol chạy turbo 5 bước cho mọi ảnh,
bản gốc 50 bước cho `--idol-base-n` ảnh đầu mỗi tổ hợp; hai GPU chia đôi danh sách.

## DINOv3 cho Idol

Mặc định (`--dinov3 comfy`): lấy `clip_vision/dino_v3_vit_h_bf16.safetensors` từ `Comfy-Org/Idol`.
- Đây là DINOv3 ViT-H+ ở **đúng định dạng transformers**, không gated, nạp thẳng vào `DINOv3ViTModel`, cùng cài đặt Idol dùng khi train.
- Config lấy theo `convert_dinov3_vit_to_hf.py`; tên tensor đã đối chiếu khớp.
- Repo Comfy ghi Apache-2.0, nhưng weights DINOv3 vẫn theo license DINOv3.

Các tùy chọn khác:
- `--dinov3 timm`: `timm/vit_huge_plus_patch16_dinov3.lvd1689m` qua lớp bọc `TimmDinoV3`. Có thể lệch nhẹ do timm cài RoPE khác.
  GPU0 tự so token của comfy và timm (`idol/check_dino.json`) để đo độ lệch.
- `--dinov3 hf`: bản gốc của Meta. Repo gated, Meta duyệt thủ công, cần HF_TOKEN đã được duyệt.

Bản `Comfy-Org/Idol` không phải model tốt hơn: DiT và decoder là weights của speridlabs/idol ép sang fp16.
Bản gốc lưu fp32, nên pilot vẫn dùng weights gốc.

### Tùy chọn `--dinov3 hf`: HF_TOKEN cho bản gốc của Meta

Repo gốc gated, Meta duyệt thủ công. Token dùng ở đây phải được duyệt rồi.

1. Vào https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m, chấp nhận điều khoản (chờ duyệt).
2. Tạo token *read* tại https://huggingface.co/settings/tokens.
3. Mở kernel `t2a-gamedata-pilot` trên Kaggle (Edit) → **Add-ons → Secrets** → thêm `HF_TOKEN` và **bật gắn vào notebook này**.
   Kernel phải tồn tại trước (lần `push` đầu sẽ tạo).

## Chạy

```bash
# chạy thử nhỏ (2 đối tượng) để bắt lỗi môi trường
python -I -X utf8 game_data/tools/kaggle_pilot.py push --n-subjects 2 --idol-base-n 1 --save-ply-n 1
python -I -X utf8 game_data/tools/kaggle_pilot.py wait        # chờ + tải kết quả về game_data/out/pilot/

# chạy đủ 16 đối tượng (khoảng 2–3 giờ T4, ước tính)
python -I -X utf8 game_data/tools/kaggle_pilot.py push --wait
# chỉ chạy lại vài tổ hợp
python -I -X utf8 game_data/tools/kaggle_pilot.py push --combos zit_iso,flux1_toybox
```

## Kết quả (`game_data/out/pilot/out/`)

- `report/images_grid.jpg`: lưới ảnh sinh, hàng = đối tượng, cột = tổ hợp.
- `report/idol_<tổ hợp>.jpg`: ảnh sinh | ảnh Idol thấy | splat turbo 4 góc | splat gốc 4 góc.
- `report/summary.md`: tỷ lệ ảnh hỏng, dtype, VRAM đỉnh, giây/ảnh, giây Idol, IoU silhouette ở góc input,
  và phiếu bầu quy ước camera của Idol (dấu hướng × lật ngang), cần biết để căn trục cho verifier.
- `idol/<tổ hợp>/<idx>_rgba.png`: ảnh tách nền giữ alpha (dùng cho R_input sau này); `*.ply` cho vài mục đầu.

## Ghi chú kỹ thuật T4 (sm_75)

- Không có bf16 gốc: generator thử fp16 trước, ảnh đầu hỏng thì tự nạp lại bf16.
  Idol: DINOv3 chạy fp32, VAE FLUX.2 fp32 (vá `ImageEncoder._flux2_tokens`), DiT fp16 như gốc.
- VAE FLUX.2 lấy từ `FLUX.2-klein-4B` (không gated) thay vì FLUX.2-dev.
- Renderer xem trước là point-splat z-buffer (không phải rasterizer 3DGS chuẩn), đủ để nhìn hình và đo silhouette.
