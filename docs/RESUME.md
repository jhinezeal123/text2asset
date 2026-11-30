# Hướng dẫn chạy tiếp & đánh giá SFT (cập nhật 2026-11-28)

> **Nguyên tắc tiết kiệm GPU:** Việc nào chỉ cần CPU/mạng (lọc Blender, tải & đóng gói Parquet, render & chấm điểm `score.py`) chạy trước trên **runtime CPU** hoặc Kaggle CPU; runtime GPU chỉ dùng để train hoặc sinh code (`GEN_ONLY=1`).

## 1. Đóng gói sẵn dataset 1 file Parquet trên CPU (tránh GPU ngồi chờ tải ảnh)
- File kết quả được lưu vào `results/sft_gpu_cache/sft_3dcodedata_qwen35.parquet` (~150–250 MB).
- Mỗi khi chạy A100, `tools/run_sft_gpu.sh` tự đẩy `results/sft_gpu_cache/` lên `/content/t2a/cache_in/` và `sft_gpu.py` nạp toàn bộ dữ liệu trong **~2 giây**.

```bash
python -I -X utf8 tools/watch_gpu_api.py --gpu CPU --name t2a-prep
python -I -X utf8 tools/colab_job.py push --runtime t2a-prep --src results/sft_gpu_cache --dst cache_in
python -I -X utf8 tools/colab_job.py start --runtime t2a-prep --script run_prep_sft.sh
python -I -X utf8 tools/colab_job.py monitor --runtime t2a-prep --interval 30 --sync-every 0 --from-end
python -I -X utf8 tools/colab_job.py pull-file --runtime t2a-prep --src results/prep/sft_3dcodedata_qwen35.parquet --dest results/sft_gpu_cache/sft_3dcodedata_qwen35.parquet
python -I -X utf8 tools/watch_gpu_api.py --release --name t2a-prep
```

## 2. Chạy SFT Qwen3.5-9B trên A100 (`sft_gpu.py` / `run_sft_gpu.sh`)
```bash
# Dry-run 64 mẫu kiểm tra tốc độ & VRAM:
DRY_RUN=1 bash tools/run_sft_gpu.sh >> sft_gpu.log 2>&1

# Chạy SFT chính thức (nạp từ packed Parquet, bf16 LoRA + rsLoRA r=64/a=128 + WSD + Hub kernels + Liger + dynamic batch):
bash tools/run_sft_gpu.sh >> sft_gpu.log 2>&1
```

## 3. Đánh giá 2 bước: Sinh code trên GPU (`GEN_ONLY=1`) -> Render/Score trên CPU
```bash
# Bước A (trên GPU): chỉ sinh gen/<tag>.jsonl rồi trả GPU ngay
python -I -X utf8 tools/colab_job.py push --runtime text2asset --src results/sft_gpu_final --dst adapter
python -I -X utf8 tools/colab_job.py start --runtime text2asset --script run_eval_sft.sh \
  --env ADAPTER=/content/t2a/adapter TAG=qwen35_9b_sft GEN_ONLY=1
# fetch gen/ về results/phase0_sync/gen/ rồi --release GPU ngay!

# Bước B (trên Kaggle CPU): render Blender + chấm điểm score.py
python -I -X utf8 tools/kaggle_render.py --cols "ZeroShot=qwen35_9b:image_off,SFT=qwen35_9b_sft:image_off" --tasks-from qwen35_9b_sft
```

## 4. Hạ tầng Colab REST API
- Kiểm tra runtime/quota: `python -I tools/watch_gpu_api.py --list`
- Trả runtime ngay để dừng tốn compute units: `python -I tools/watch_gpu_api.py --release --name text2asset`
- Đăng nhập lại ADC nếu hết hạn:
  `gcloud auth application-default login --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory`
