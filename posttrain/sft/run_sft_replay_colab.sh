#!/usr/bin/env bash
# Colab GPU runner for Molmo3-4B multi-turn replay SFT & GPU smoke verification.
# Markers for tools/colab_job.py monitor: STAGE / PHASE0_DONE / PHASE0_FAILED.
set -uo pipefail

PT="${PT:-/content/t2a/pt}"
DATA="${DATA:-/content/t2a/replay_data}"
OUT="${OUT:-/content/t2a/results/sft_molmo3_replay}"
MODEL="${MODEL:-allenai/Molmo3-4B}"
SMOKE_ONLY="${SMOKE_ONLY:-0}"
DRY_RUN="${DRY_RUN:-0}"

export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false

stage() { echo "[$(date '+%F %T')] STAGE $*"; }
fail()  { echo "[$(date '+%F %T')] PHASE0_FAILED $*"; exit 1; }

if [ -n "${HF_TOKEN:-}" ]; then
  mkdir -p /root/.cache/huggingface
  printf '%s' "$HF_TOKEN" > /root/.cache/huggingface/token
  chmod 600 /root/.cache/huggingface/token
fi

mkdir -p "$OUT"

stage "0 env"
nvidia-smi -L || fail "no GPU detected"
[ -d "$PT" ] || fail "missing posttrain dir: $PT"

stage "1 install dependencies (transformers>=5.2, peft>=0.18.0, liger-kernel)"
python3 -m pip install -q -U "transformers>=5.2" "peft>=0.18.0" \
  accelerate datasets pillow scipy bitsandbytes liger-kernel torchvision 2>&1 | tail -5
python3 -c "import importlib.util, torch, transformers, peft, pyarrow
has_liger = importlib.util.find_spec('liger_kernel') is not None
print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__, 'pyarrow', pyarrow.__version__, 'liger_kernel', has_liger)
assert torch.cuda.is_available()" || fail "dependency check failed"

if [ "$SMOKE_ONLY" = "1" ]; then
  stage "2 GPU smoke test (Molmo3-4B)"
  python3 "$PT/tests/smoke_molmo3_gpu.py" --model "$MODEL" --out "$OUT/smoke" || fail "smoke_molmo3_gpu failed"
  echo "[$(date '+%F %T')] PHASE0_DONE"
  exit 0
fi

[ -e "$DATA" ] || fail "missing replay dataset at $DATA"

stage "2 train SFT replay (Molmo3-4B)"
EXTRA_ARGS=()
if [ "$DRY_RUN" = "1" ]; then
  EXTRA_ARGS+=(--dry-run)
fi
if [ -n "${RESUME:-}" ]; then
  EXTRA_ARGS+=(--resume "$RESUME")
elif [ "$DRY_RUN" != "1" ] && [ "${AUTO_RESUME:-1}" = "1" ]; then
  AUTO_CK="$(ls -d /content/t2a/resume/checkpoint-* 2>/dev/null | sort -V | tail -1 || true)"
  if [ -n "$AUTO_CK" ]; then
    stage "2a auto-resume from $AUTO_CK"
    EXTRA_ARGS+=(--resume "$AUTO_CK")
  fi
fi
[ -n "${MAX_TRAIN:-}" ] && EXTRA_ARGS+=(--max-train "$MAX_TRAIN")
[ -n "${MAX_VAL:-}" ] && EXTRA_ARGS+=(--max-val "$MAX_VAL")
[ -n "${EVAL_STEPS:-}" ] && EXTRA_ARGS+=(--eval-steps "$EVAL_STEPS")
[ -n "${SAVE_STEPS:-}" ] && EXTRA_ARGS+=(--save-steps "$SAVE_STEPS")
[ -n "${EVAL_GEN:-}" ] && EXTRA_ARGS+=(--eval-gen "$EVAL_GEN")
[ -n "${QUANT:-}" ] && EXTRA_ARGS+=(--quant "$QUANT")
[ -n "${RANK:-}" ] && EXTRA_ARGS+=(--rank "$RANK")
[ -n "${ALPHA:-}" ] && EXTRA_ARGS+=(--alpha "$ALPHA")
[ -n "${NUM_WORKERS:-}" ] && EXTRA_ARGS+=(--num-workers "$NUM_WORKERS")
[ "${USE_LIGER:-0}" = "1" ] && EXTRA_ARGS+=(--use-liger)
[ "${DYNAMIC_BATCH:-0}" = "1" ] && EXTRA_ARGS+=(--dynamic-batch)
[ -n "${MAX_BATCH_TOKENS:-}" ] && EXTRA_ARGS+=(--max-batch-tokens "$MAX_BATCH_TOKENS")
[ -n "${MAX_BATCH_SIZE:-}" ] && EXTRA_ARGS+=(--max-batch-size "$MAX_BATCH_SIZE")
[ -n "${MAX_BATCH_IMAGES:-}" ] && EXTRA_ARGS+=(--max-batch-images "$MAX_BATCH_IMAGES")
[ -n "${EFF_BATCH_SIZE:-}" ] && EXTRA_ARGS+=(--eff-batch-size "$EFF_BATCH_SIZE")
[ -n "${SAVE_MIN:-}" ] && EXTRA_ARGS+=(--save-min "$SAVE_MIN")
[ -n "${LR_SCHEDULER:-}" ] && EXTRA_ARGS+=(--lr-scheduler "$LR_SCHEDULER")
[ -n "${CKPT_SKIP_LAYERS:-}" ] && EXTRA_ARGS+=(--ckpt-skip-layers "$CKPT_SKIP_LAYERS")

IMG_SIZE="${IMG_SIZE:-378}"
MAX_CROPS="${MAX_CROPS:-1}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"

echo "sft_replay args: --data $DATA --model $MODEL --out $OUT --img-size $IMG_SIZE --max-crops $MAX_CROPS --attn-impl $ATTN_IMPL --epochs ${EPOCHS:-2} --batch-size ${BATCH_SIZE:-2} --grad-accum ${GRAD_ACCUM:-8} --lr ${LR:-1e-4} --max-len ${MAX_LEN:-8192} ${EXTRA_ARGS[*]:-}"

python3 "$PT/sft/sft_replay.py" \
  --data "$DATA" \
  --model "$MODEL" \
  --out "$OUT" \
  --img-size "$IMG_SIZE" \
  --max-crops "$MAX_CROPS" \
  --attn-impl "$ATTN_IMPL" \
  --epochs "${EPOCHS:-2}" \
  --batch-size "${BATCH_SIZE:-2}" \
  --grad-accum "${GRAD_ACCUM:-8}" \
  --lr "${LR:-1e-4}" \
  --max-len "${MAX_LEN:-8192}" \
  "${EXTRA_ARGS[@]}" || fail "sft_replay failed"

echo "[$(date '+%F %T')] PHASE0_DONE"
