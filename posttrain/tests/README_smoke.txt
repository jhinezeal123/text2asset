Smoke test toàn bộ trainer (model tí hon, reward bằng Blender thật) — chạy TRÊN RUNTIME (Colab/Kaggle),
sau `B=$(bash setup_blender.sh /opt | tail -1)` và `pip install transformers peft accelerate torchvision`, từ thư mục posttrain/:

  python -X utf8 env/targets.py --blender <B> --from-code tests/smoke_gt.jsonl --out out/smoke/targets --res 192 --samples 4
  python -X utf8 train_rl.py \
    --model trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-NoThink \
    --teacher trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-3.8 \
    --system-prompt sft/prompts/image_to_3d_system_prompt.txt \
    --tasks out/smoke/targets/tasks.jsonl --eval-tasks out/smoke/targets/tasks.jsonl \
    --blender <B> --out out/smoke/run --with-lib --phases rl:1,opd:1,vopd:1,mix:1 \
    --group 4 --prompts 2 --max-new-tokens 48 --micro-bsz 2 --dtype float32 --no-sem \
    --workers 2 --render-res 128 --render-samples 2 --save-every 2 --eval-every 2

Mong đợi: 4 bước chạy hết, reward = -1 (model ngẫu nhiên), pha opd/vopd/mix có seq_used = 8 và grad_norm > 0,
adapter_step2/ adapter_step4/ được lưu, eval ở bước 0/2/4. (~15 phút nếu chỉ có CPU; vài phút trên GPU.)
