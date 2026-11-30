# Chọn mô hình sinh ảnh & LoRA (research 2026-11-29)

Đã kiểm lại trực tiếp qua HF API / CivitAI API: license các model nền top, license/base của các LoRA Redmond, turnaround,
Flux-Game-Assets, và quyền CivitAI của 1059755, 1337621, 100435, 1901291, 685433. Phần còn lại lấy từ báo cáo research, **chưa sinh thử ảnh nào**.
Trước khi chạy thật vẫn phải đọc file LICENSE gốc.

## 1. Mô hình nền

### Dùng được (license thoáng, cho phép dùng output để train model khác)

| Model | Params | License | Bước / VRAM | Vai trò đề xuất |
|---|---|---|---|---|
| **Z-Image-Turbo** (+ Z-Image base để train LoRA) | 6B | Apache-2.0 | 8 NFE, CFG 0; ~16 GB | **Generator chính.** Nhanh, bám prompt tốt. Điểm yếu: ít đa dạng, thiên ảnh thật, nên cần LoRA style |
| **FLUX.2 [klein] 4B** | 4B | Apache-2.0 | 4 bước; ~13 GB | Generator phụ, thông lượng cao nhất, có edit/multi-reference. Giúp tránh lệch theo "thói quen" của một model |
| **Qwen-Image-2512** (+ Lightning LoRA 4–8 bước) | 20B | Apache-2.0 | ~40 GB weight → A100-80GB hoặc FP8 | Prompt khó: bố cục, góc camera, nền trắng, vật thể lạ |
| HiDream-O1-Image | 8B | MIT | 28–50 bước; ~20 GB | Dự phòng, chậm hơn |
| Chroma1-HD | 8.9B | Apache-2.0 | ~40 bước | Dự phòng, base trung tính |

### Tránh

| Model | Lý do |
|---|---|
| HunyuanImage 2.1 / 3.0 | Cấm dùng output để cải thiện model AI khác |
| Qwen-Image-2.1 / 2.1-Turbo | Research-only |
| Ideogram 4 | Non-commercial, kể cả ảnh tự sinh |
| SD3.5 | Cấm dùng output để "create or improve foundational generative AI model" |
| FLUX.1-dev, FLUX.2-dev, FLUX.2 klein 9B | FLUX Non-Commercial: chạy trong pipeline thương mại cần mua license BFL; có điều khoản về model cạnh tranh |
| NoobAI | Cấm dùng thương mại ảnh sinh ra |
| FLUX 3 Image Klein (10/2026), Krea 2 | Giới hạn doanh thu; **chưa xác minh** điều khoản về train trên output |

Không có model nào sinh sẵn phong cách game asset sạch, nên phải dùng LoRA.

## 2. LoRA

**Nghịch lý:** bộ LoRA game asset tốt nhất (white-background asset, isometric, icon, toy) gần như đều chạy trên **FLUX.1-dev (non-commercial)**.
Trên các base Apache (Z-Image, Qwen, Klein 4B), LoRA chủ yếu là bản port nhiều base của một số style chung.

### Trên base Apache (ưu tiên)

| LoRA | Base | Trigger | Ghi chú |
|---|---|---|---|
| [3DRenderStyle Redmond – Z-Image](https://huggingface.co/artificialguybr/3DRenderStyle-REDMOND-ZIMAGE) / [– Qwen](https://huggingface.co/artificialguybr/3DRenderStyle-REDMOND-QWENIMAGE) | ZIT / Qwen-2512 | `3D Render Style, 3DRenderAF` | Apache-2.0. Kiểu render 3D hoạt hình chung |
| [Isometric Redmond – Z-Image](https://huggingface.co/artificialguybr/ISOMETRIC-REDMOND-ZIMAGE) / [– Qwen](https://huggingface.co/artificialguybr/ISOMETRIC-REDMOND-QWENIMAGE) | ZIT / Qwen-2512 | `ISOMETRIC, ISOMETRICREDM` | Apache-2.0. Building, prop isometric |
| ClayAnimation Redmond ([HF](https://huggingface.co/artificialguybr/ClayAnimationRedmond), [CivitAI 143769](https://civitai.com/models/143769)) | ZIT / Qwen / SDXL | `Clay animation, Clay` | Khối đơn giản, dày, dễ dựng 3D |
| [3D Stylized 1359013](https://civitai.com/models/1359013) | ZIT / Illustrious | `3dc4r1c4tur3` | Nhân vật 3D kiểu caricature. Cho phép mọi quyền |
| [Character Design Sheet 100435](https://civitai.com/models/100435) | ZIT / Illustrious / Flux | `reference sheet, white background` | Cho phép mọi quyền. Ra sheet 3 góc nên phải cắt ra một góc |
| [Grimoires & Books 213215](https://civitai.com/models/213215) | ZIT / SDXL | `CitronsGrimoires` | Prop sách fantasy. allowDerivatives = không (chỉ dùng, không merge) |
| [Handpainted Miniature 685433](https://civitai.com/models/685433) | ZIT / Krea 2 / Chroma | `Handpainted Miniature` | Gần với kiểu hand-painted WoW/Clash nhất. Ảnh dùng thương mại được, allowDerivatives = không |
| [PSX Style 707972](https://civitai.com/models/707972), [Cube World 1822718](https://civitai.com/models/1822718) | Qwen / Klein 9B / Flux | `3D low-poly CGI-render`, `Cub3W0rld` | Low-poly / voxel nhưng hay ra cả cảnh, cần ép prompt nền trắng |
| [Character turnaround – Qwen-Image-Edit-2511](https://huggingface.co/tarn59/character_turnaround_sheet_qwen_edit_2511) | Qwen-Image-Edit | `Character turnaround sheet` | Apache-2.0. Một ảnh → nhiều góc. Có thể dùng để kiểm tra chéo mặt khuất của ref 3D |

### Chỉ trên FLUX.1-dev (non-commercial): dùng nếu dự án không thương mại hoặc chỉ để nghiên cứu

- [Flux-Game-Assets-LoRA-v2](https://huggingface.co/gokaygokay/Flux-Game-Assets-LoRA-v2) (`wbgmsst, …, white background`): khớp nhất, một asset game trên nền trắng.
- [isometric-skeumorphic-3d-bnb](https://huggingface.co/multimodalart/isometric-skeumorphic-3d-bnb), [Flux-Isometric-3D](https://huggingface.co/strangerzonehf/Flux-Isometric-3D-LoRA), [toyboxflux](https://huggingface.co/renderartist/toyboxflux) (giống Roblox nhất), [Cute-3D-Kawaii](https://huggingface.co/strangerzonehf/Flux-Cute-3D-Kawaii-LoRA).
- CivitAI: [3D asset 1059755](https://civitai.com/models/1059755), [Mobile Game Isometric Building 1901291](https://civitai.com/models/1901291) (cùng tác giả có thêm furniture 1904274 và stones 1904520), [Polygonized 1337621](https://civitai.com/models/1337621), [gmic 3D game icon 1075472](https://civitai.com/models/1075472).
- Nhãn Apache/OpenRAIL trên LoRA **không thay đổi** license của base FLUX.1-dev.

### Không dùng (train trên IP game hoặc cấm dùng thương mại ảnh)

WoW Style 471595, DK9 "3D MMORPG" (Lost Ark), Genshin 721863, Marvel Rivals, BOTW / Wind Waker, Minecraft Movie, Overwatch,
**mọi LoRA Roblox** (Roblox Chibi Doll 400063, Roblox-ify 1136514: ảnh không được dùng thương mại), ChatGPT-4o Renderer 1455014,
Vehicles Collection 477202 (có thương hiệu xe thật).

## 2b. Cập nhật: dự án hobby, open source hoàn toàn (2026-11-29)

Đã đọc lại license FLUX.1 [dev] Non-Commercial v1.1.1:
- §1(c): "hobby projects", "research … for the benefit of public knowledge" được tính là **Non-Commercial** → **được dùng** FLUX.1-dev, FLUX.2-dev, klein 9B
  (FLUX.2 cùng họ license, chưa đọc file gốc).
- §2(d): "You may use Output for any purpose … You may not use the Output to train, fine-tune or distill a model that is **competitive with the FLUX.1 [dev] Model**".
  Student là VLM sinh code Blender, không cạnh tranh với model sinh ảnh → ổn.
- §1(c) loại trừ "train … other models **for commercial use**". Model của mình open source, không thương mại → ổn.
  Người khác dùng lại dataset vào mục đích thương mại là rủi ro của họ, nhưng phải ghi rõ (xem dưới).
- §2(e): ảnh phải qua lọc nội dung hoặc review, và dataset phải **ghi rõ là ảnh do AI sinh**.

**Quy tắc phát hành dataset:**
- Mỗi record có trường `generator`, `generator_license`, `loras` (kèm license/quyền CivitAI).
- Chia sẵn hai subset `permissive` (Apache/MIT, không LoRA hạn chế) và `noncommercial` để người dùng tự lọc.
- Dataset card ghi rõ "AI-generated", liệt kê license từng generator.
- Vẫn **không dùng LoRA train trên IP / nhân vật có tên** (WoW, Genshin, Lost Ark, Overwatch, Dandy's World…), vì dataset công khai sẽ dễ bị takedown.
  LoRA phong cách Roblox chung (không phải nhân vật cụ thể) có thể dùng cho subset `noncommercial`, gắn tag riêng.

**Phân bổ generator mới (chốt sau pilot):**
FLUX.1-dev + game-asset LoRA ~35% · Z-Image-Turbo + LoRA ~35% · FLUX.2 klein 4B ~15% · Qwen-Image-2512 ~15%.

## 3. Đề xuất

1. **Generator:** Z-Image-Turbo làm chính, FLUX.2 klein 4B và Qwen-Image-2512 làm phụ. Phân bổ ví dụ 60/25/15, chốt sau pilot.
   Dùng nhiều generator giúp giảm bias của từng model.
2. **Tự train LoRA style trên Z-Image base** bằng ảnh render từ asset **CC0** (Kenney, Quaternius, KayKit):
   - Render bằng Blender theo chuẩn góc nhìn của mình (3/4 trước, nền trắng) → bộ data sạch license, đúng phong cách low-poly/blocky giống Roblox.
   - Đây là lỗ hổng lớn nhất: chưa có LoRA Roblox-like nào sạch license.
   - Mỗi style (low-poly, voxel, toon) cần vài trăm ảnh. Train LoRA ZIT trên A100 mất khoảng 1–2 giờ (ước tính, cần đo).
3. **Prompt:** template `{style trigger}, {object}, single object, centered, full body in frame, 3/4 front view, slightly from above, plain white background, no text`.
   Thêm lọc VLM để loại ảnh có cả cảnh, nhiều vật thể, vật bị cắt, chữ.
4. **Kiểm tra pilot:** với mỗi tổ hợp generator × LoRA, sinh 20 ảnh → chạy qua Idol → xem tỷ lệ ảnh "dựng 3D tốt".
   Style render-3D dễ dựng hơn ảnh vẽ 2D phẳng, nhưng vẫn nên giữ một phần ảnh concept 2D vì người dùng thật sẽ đưa loại ảnh đó.
