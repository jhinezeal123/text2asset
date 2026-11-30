# posttrain — môi trường & thuật toán post-training (thuần bpy)

Mục tiêu: kiểm tra một VLM 9B (Qwen3.5-9B, đã SFT) có thể **chỉ bằng code Blender Python** dựng creature/scene chi tiết
từ ảnh tham chiếu hay không. Không có mô hình 3D sinh hình nào được dùng lúc suy luận. Mesh ngoài (Objaverse…) chỉ làm
**đáp án để chấm** lúc train. Thư mục này độc lập, không đụng `colab/phase0`, `tools`, `results`.

```
env/harness.py     chạy TRONG Blender: sandbox (AST allowlist + builtins an toàn + timeout), thống kê hình học, render 4 góc chuẩn
env/pool.py        BlenderPool: N tiến trình Blender bền, timeout/respawn, chạy được trên Windows & Linux
env/reward.py      Scorer: IoU silhouette + DINOv2 + edge-F1 (chi tiết) + F-score@2%/5% + normal consistency + Chamfer,
                   phạt tris>20K và vỡ mảnh; bất biến xoay/lật (tuỳ chọn)
env/targets.py     dựng target từ code GT hoặc mesh (+license) → tasks.jsonl
lib/creature_lib.py  thư viện thuần bpy cho creature (khung xương → thân kín, sừng/gai/vuốt/răng/cánh, displacement, vật liệu)
lib/api_doc.py     sinh tài liệu API (chèn vào system prompt khi task bật with_lib)
data/random_creatures.py  sinh chương trình creature ngẫu nhiên → dữ liệu CÓ CẶP ảnh↔code không giới hạn
algo/losses.py     GRPO / Dr.GRPO / DAPO / GSPO / CISPO, TIS, KL k3, OPD, VOPD, logprob theo khối
algo/prompting.py  định dạng prompt khớp SFT (sft_gpu.py / eval_adapter.py)
algo/rewarder.py   code → pool → Scorer, cache theo hash
train_rl.py        trainer 1 GPU: phases rl/opd/vopd/mix, backend hf hoặc vllm (LoRA nạp nóng), hard-example mining
search/hill_climb.py  tìm kiếm chương trình có phản hồi render (teacher qua endpoint OpenAI-compatible) → best.jsonl + edits.jsonl
sft/bg_aug.py      đổi nền ảnh ref (v2 bị lệch nền đen): legacy_rgb / composite / augment_views / fixed_variant
sft/build_eval.py  (CPU) dựng bộ eval: bgrobust = 60 object category giữ lại × 5 nền; probe = ảnh 3DCodeData có alpha?
sft/eval_bg.py     gen (GPU, vLLM/HF, base+adapter merge) → score (CPU, harness+Scorer) → summary.md theo từng nền
sft/kaggle_job.py  đẩy giai đoạn CPU lên Kaggle CPU kernel (push/wait/fetch --stage build|score)
tests/             smoke_pool (sandbox), test_reward_invariance, test_losses (pytest), demo_creature,
                   test_bg_aug / test_reward_res / test_reward_surface / test_eval_bg (chạy được ở local, chỉ cần PIL+numpy)
setup_blender.sh   cài Blender 5.0.1 + scipy/trimesh/shapely/scikit-image cho Linux
```

## Cài đặt — CHỈ trên runtime (A100 / Colab / Kaggle), không tải gì về máy local
```bash
BL=$(bash posttrain/setup_blender.sh /opt | tail -1)
pip install "transformers>=5" peft accelerate bitsandbytes vllm scipy pillow
python -m pytest -q posttrain/tests/test_losses.py
python posttrain/tests/smoke_pool.py --blender $BL           # sandbox 14/14
python posttrain/tests/test_reward_invariance.py --blender $BL
```

## Quy trình đề xuất
1. **Dữ liệu có cặp cho thư viện** (SFT khởi động; RL không cứu được nếu model chưa biết dùng API):
   `python data/random_creatures.py --n 5000 --out data/gen/rc.jsonl` → `env/targets.py --from-code` → SFT tiếp
   adapter hiện tại bằng ảnh color_*.png ↔ code (dùng pipeline SFT sẵn có, thêm tài liệu API vào system prompt).
2. **Target thật**: mesh creature (Objaverse/… có license) → `env/targets.py --from-mesh --license-json`.
   Thêm holdout của 3DCodeData làm task không-thư-viện để giữ năng lực cũ.
3. **Tìm kiếm + chưng cất** (EFT/Hill Sampling): `search/hill_climb.py` với teacher 27B (vllm serve) trên target mesh
   → `best.jsonl` (SFT/EFT) và `edits.jsonl` (cặp sửa theo render, cho KTO/DPO hoặc SFT đa lượt).
4. **OPD → RL** (Sequential Beats Joint; dừng sớm theo eval — Overshoot):
   ```bash
   python posttrain/train_rl.py --model Qwen/Qwen3.5-9B --sft-adapter <adapter> \
     --system-prompt image_to_3d_system_prompt.txt --tasks data/targets/*/tasks.jsonl --eval-tasks data/eval/tasks.jsonl \
     --blender $BL --out runs/r1 --backend vllm --with-lib --teacher <teacher> --teacher-4bit \
     --phases opd:150,rl:400 --loss cispo --adv drgrpo --group 8 --prompts 4 --max-new-tokens 6144
   ```
   `--phases vopd:200,rl:300` khi teacher không chắc đúng (VOPD chỉ đẩy theo teacher trên prompt mà teacher đồng thuận
   với verifier). Teacher phải **cùng tokenizer** với student (trainer tự kiểm tra).

## Ghi chú
* Camera/ánh sáng render là chuẩn khoá của `colab/phase0/blender_exec.py` (az 45/135/225/315, el 25, FOV 40) — giữ nguyên
  để reward khớp phân phối SFT.
* `--backend hf` chạy được mọi nơi nhưng chậm; `vllm` lưu base đã merge SFT một lần (~18 GB) rồi nạp LoRA RL mỗi bước.
  Kiểm tra `mm_processor_kwargs` của vLLM khớp `configure_vision_processor` (--vllm-mm-kwargs) để prompt token trùng nhau.
* Theo dõi: `metrics.jsonl` (reward, exec, trunc, iou/sem/edge/cd, clip_frac, vopd_c, thời gian), `samples.jsonl`
  (code tốt nhất mỗi nhóm + lỗi). Reward hacking: xem ảnh render của mẫu điểm cao định kỳ (RLRF cảnh báo).
* Smoke test đầy đủ với model tí hon: xem `tests/README_smoke.txt` (chạy trên runtime sau `setup_blender.sh`).
