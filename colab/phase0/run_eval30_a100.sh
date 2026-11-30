#!/usr/bin/env bash
set -uo pipefail
CODE="$(cd "$(dirname "$0")" && pwd)"
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
if [ -n "${HF_TOKEN:-}" ]; then
  mkdir -p /root/.cache/huggingface && printf '%s' "$HF_TOKEN" > /root/.cache/huggingface/token && chmod 600 /root/.cache/huggingface/token
fi

EXTRA=()
if [ -n "${EVAL30_ARGS:-}" ]; then
  read -ra USER_ARGS <<< "$EVAL30_ARGS"
  EXTRA+=("${USER_ARGS[@]}")
fi

cd "$CODE" || { echo "[$(date '+%F %T')] PHASE0_FAILED missing $CODE"; exit 1; }
python3 "$CODE/eval30_a100.py" "${EXTRA[@]}"
RC=$?
if [ "$RC" -eq 0 ]; then
  echo "[$(date '+%F %T')] PHASE0_DONE"
else
  echo "[$(date '+%F %T')] PHASE0_FAILED rc=$RC"
fi
exit "$RC"
