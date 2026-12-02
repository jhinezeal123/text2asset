#!/usr/bin/env bash
# Colab GPU runner for Youtu-VL-4B-Instruct multi-turn replay SFT & GPU smoke verification.
# Markers for tools/colab_job.py monitor: STAGE / PHASE0_DONE / PHASE0_FAILED.
set -uo pipefail

PT="${PT:-/content/t2a/pt}"
DATA="${DATA:-/content/t2a/replay_data}"
OUT="${OUT:-/content/t2a/results/sft_youtu_replay}"
MODEL="${MODEL:-tencent/Youtu-VL-4B-Instruct}"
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

stage "1 install pinned dependencies (transformers<=4.57.1)"
python3 -m pip install -q "transformers>=4.56.0,<=4.57.1" "peft>=0.14.0,<0.18.0" \
  accelerate datasets pillow scipy bitsandbytes 2>&1 | tail -5
python3 -c "import torch, transformers, peft; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__); assert torch.cuda.is_available()" \
  || fail "dependency check failed"

if [ "$SMOKE_ONLY" = "1" ]; then
  stage "2 GPU smoke test (Youtu-VL-4B-Instruct)"
  python3 "$PT/tests/smoke_youtu_vl_gpu.py" --model "$MODEL" --out "$OUT/smoke" || fail "smoke_youtu_vl_gpu failed"
  echo "[$(date '+%F %T')] PHASE0_DONE"
  exit 0
fi

[ -e "$DATA" ] || fail "missing replay dataset at $DATA"

stage "2 train SFT replay (Youtu-VL-4B-Instruct)"
EXTRA_ARGS=()
if [ "$DRY_RUN" = "1" ]; then
  EXTRA_ARGS+=(--dry-run)
fi
if [ -n "${RESUME:-}" ]; then
  EXTRA_ARGS+=(--resume "$RESUME")
fi

python3 "$PT/sft/sft_replay.py" \
  --data "$DATA" \
  --model "$MODEL" \
  --out "$OUT" \
  --epochs "${EPOCHS:-2}" \
  --batch-size "${BATCH_SIZE:-2}" \
  --grad-accum "${GRAD_ACCUM:-8}" \
  --lr "${LR:-1e-4}" \
  --max-len "${MAX_LEN:-8192}" \
  "${EXTRA_ARGS[@]}" || fail "sft_replay failed"

echo "[$(date '+%F %T')] PHASE0_DONE"
