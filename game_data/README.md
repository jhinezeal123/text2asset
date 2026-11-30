# game_data — Dữ liệu ngoài phân phối đời thật (game / stylized)

Thư mục làm việc **tách riêng** khỏi `colab/phase0/`, `tools/` và `results/`. Không sửa file nào ngoài thư mục này.
Mọi dữ liệu sinh ra nằm trong `game_data/out/` (đã gitignore).

## Thiết kế đã chốt (2026-11-29)

- **Đầu vào khi train:** ảnh 2D do mô hình sinh ảnh tạo ra (concept, một góc nhìn). Đây cũng là dạng ảnh người dùng sẽ đưa khi dùng thật.
- **Tham chiếu cho verifier:** dựng 3D từ chính ảnh 2D đó bằng Idol (hoặc TRELLIS.2). 3D chỉ dùng để chấm điểm, **không** làm target train.
- Dùng cho **RFT / rejection sampling**: student sinh code bpy → Blender render → so với ảnh 2D và ref 3D. Không cần code GT.

## Pipeline

```
taxonomy (loại × phong cách × bảng màu × góc nhìn)
  → [1] sinh ảnh 2D          gen_images/   (Qwen-Image / FLUX.2 klein…, nền trắng, 1 vật, góc 3/4 trước)
  → [2] lọc ảnh               filter_images/ (VLM: đúng 1 vật, đủ khung, khớp prompt; dedup pHash/CLIP)
  → [3] dựng 3D               lift_3d/      (Idol synthetic mode → splat .ply + camera.json)
  → [4] dựng ref cho verifier build_ref/    (căn hệ trục chuẩn, render 4 góc chuẩn + góc input, point cloud / mesh)
  → [5] lọc ref               filter_ref/   (render ref ở góc input so với ảnh 2D; đồng thuận đa seed / đa mô hình)
  → out/records.jsonl
```

### Ghi chú về Idol (speridlabs/idol, Apache-2.0)

- **Output là Gaussian splat (.ply), không phải mesh.** Kèm `camera.json` (góc camera dự đoán của ảnh input), rất có ích để căn trục.
- Bản gốc: 50 step + CFG, ~16 s/ảnh trên A100 (H100 ~6.7 s), VRAM đỉnh ~7.2 GB.
  Bản `idol-turbo`: 5 step, không CFG, ~0.75 s trên H200. Chưa có số đo A100, cần tự đo.
- Cần quyền truy cập 2 model gated: DINOv3 ViT-H+/16 và FLUX.2-dev (**chỉ dùng VAE**; card ghi bản FLUX.2 nào có cùng VAE cũng dùng được). Phải kiểm tra license của cả hai.
- Có mode `synthetic` (ảnh render hoặc ảnh sinh) và `real` (ảnh chụp). Dữ liệu này dùng `synthetic`.

### Vấn đề cần xử lý ở bước [4] và verifier

1. **Splat ↔ renderer Blender.** Chuẩn hiện tại yêu cầu ảnh GT và ảnh sinh đi qua cùng một renderer. Hai phương án, chốt bằng pilot:
   - (a) Trích mesh từ splat (TSDF fusion depth nhiều góc → marching cubes, màu đỉnh) rồi đưa vào Blender như GT thường. Cách này tái dùng nguyên `score.py`.
   - (b) Render splat bằng gsplat cho ảnh và mask GT, chấp nhận lệch renderer. Với best-of-N trong cùng một prompt thì độ lệch gần như hằng số, nhưng ngưỡng tuyệt đối sẽ bị sai.
2. **Hướng vật.** Ảnh 2D không cho biết đâu là "mặt trước" trong hệ trục của code. Cách xử lý: ép góc nhìn trong prompt sinh ảnh, dùng `camera.json` xoay ref về quy ước chung, và chấm theo **max qua các góc xoay quanh Z** (cả mask/DINO, không chỉ Chamfer).
3. **Mặt khuất là ảo giác của mô hình 3D.** Tách reward thành hai phần:
   - `R_input`: render ứng viên ở camera input so với **ảnh 2D gốc** (mask IoU + DINO). Trọng số cao, đây là tín hiệu đáng tin nhất.
   - `R_canon`: 4 góc chuẩn so với ref 3D (mask IoU + DINO) và `R_geo` (Chamfer). Trọng số thấp hơn, chỉ để kiểm độ hợp lý.
4. **Lọc ref.** Loại mẫu khi ref render ở góc input khớp kém với ảnh 2D, hoặc khi 2 seed Idol (hoặc Idol và TRELLIS.2) không đồng thuận về silhouette.

## Pilot trước khi làm lớn

50 ảnh, trải đều phong cách → chạy [1]–[5] → đo:
- tỷ lệ giữ lại sau mỗi bước lọc;
- thời gian GPU mỗi mẫu (Idol gốc và turbo, trên A100);
- chọn (a) hay (b) cho bước [4];
- xem lưới ảnh (ảnh 2D | ref góc input | 4 góc chuẩn).

## Nguồn bổ sung (chưa làm)

- Asset game CC0: Kenney, Quaternius, KayKit, Poly Pizza (lọc CC0/CC-BY). Dùng làm prop RFT và một phần eval.
- Objaverse / TRELLIS-500K lọc theo tag `lowpoly`, `stylized`, `game-ready`, `voxel`.
- Nhân bản code 3DCodeData sang phong cách cách điệu (toon/flat material, decimate, scale chibi). Giữ được code GT nên dùng cho cả SFT.
