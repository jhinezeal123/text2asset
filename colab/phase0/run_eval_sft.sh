#!/usr/bin/env bash
# Đánh giá model HuggingFace (zero-shot hoặc kèm LoRA adapter) trên 3DCodeBench.
# Mặc định GEN_ONLY=1: trên GPU chỉ sinh code (gen/<tag>.jsonl) để trả GPU ngay; sau đó render & score trên runtime CPU hoặc Kaggle CPU.
# Đặt GEN_ONLY=0 nếu muốn chạy chung 1 máy (cài Blender + render GT chạy nền song song trong lúc GPU sinh code).
# Env: MODEL (google/gemma-4-E4B-it), ADAPTER, TAG, SETTINGS (image,text), N_TASKS (50), ONLY, GEN_ONLY (1).
set -uo pipefail
CODE="$(cd "$(dirname "$0")" && pwd)"
W=${WORK:-/content/t2a/eval}
BL=/content/blender/blender
MODEL=${MODEL:-Qwen/Qwen3.5-9B}
ADAPTER=${ADAPTER:-}
TAG=${TAG:-qwen35_9b_eval}
SETTINGS=${SETTINGS:-image,text}
N_TASKS=${N_TASKS:-50}
GEN_ONLY=${GEN_ONLY:-1}
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
if [ -n "${HF_TOKEN:-}" ]; then
  mkdir -p /root/.cache/huggingface && printf '%s' "$HF_TOKEN" > /root/.cache/huggingface/token && chmod 600 /root/.cache/huggingface/token
fi

stage() { echo "[$(date '+%F %T')] STAGE $*"; }
warn()  { echo "[$(date '+%F %T')] WARN $*"; }
fail()  { echo "[$(date '+%F %T')] PHASE0_FAILED $*"; exit 1; }

stage "0 env (GEN_ONLY=$GEN_ONLY)"
nvidia-smi -L || fail "không có GPU"
mkdir -p "$W/results" "$W/gen"

stage "1 cài thư viện & tải đề benchmark"
python3 -m pip install -q -U "transformers>=5.10.1" "peft>=0.19.0" accelerate bitsandbytes "kernels>=0.18.2,<0.19.0" qwen-vl-utils huggingface_hub scipy 2>&1 | tail -3
if [ ! -s "$W/tasks.jsonl" ]; then
  DP_ARGS=(--work "$W" --n-tasks "$N_TASKS" --bench-only)
  if [ -n "${ONLY:-}" ] && [[ "${ONLY}" != *.json ]]; then
    DP_ARGS+=(--only "$ONLY")
  fi
  python3 "$CODE/data_prep.py" "${DP_ARGS[@]}" || fail "data_prep"
fi

GT_PID=""
if [ "$GEN_ONLY" = 0 ]; then
  stage "2b chạy nền cài Blender 5.0 + render GT song song với GPU"
  (
    if [ ! -x "$BL" ]; then
      apt-get -qq update >/dev/null 2>&1
      apt-get -qq install -y libxi6 libxkbcommon0 libsm6 libxrender1 libxxf86vm1 libxfixes3 libgl1 libegl1 >/dev/null 2>&1 || true
      V=$(curl -s https://download.blender.org/release/Blender5.0/ | grep -oE 'blender-5\.0\.[0-9]+-linux-x64\.tar\.xz' | sort -uV | tail -1)
      [ -n "$V" ] && curl -sL "https://download.blender.org/release/Blender5.0/$V" -o /tmp/blender.tar.xz \
        && mkdir -p /content/blender && tar -xf /tmp/blender.tar.xz -C /content/blender --strip-components=1 && rm -f /tmp/blender.tar.xz
    fi
    BPY=$(ls /content/blender/*/python/bin/python3.* 2>/dev/null | grep -v config | head -1)
    if [ -n "$BPY" ] && ! "$BPY" -c "import scipy" 2>/dev/null; then
      { "$BPY" -m ensurepip -q && "$BPY" -m pip install -q scipy; } >/dev/null 2>&1 || true
    fi
    python3 "$CODE/score.py" --work "$W" --gt-manifest
    python3 "$CODE/exec_runner.py" --blender "$BL" --manifest "$W/manifest_gt.jsonl" --render --timeout 300 --threads 2 --label gt
  ) > /content/eval_gt_bg.log 2>&1 &
  GT_PID=$!
fi

stage "3 sinh code trên GPU ($TAG)"
ARGS=(--model "$MODEL" --tag "$TAG" --work "$W" --settings "$SETTINGS")
[ -n "$ADAPTER" ] && ARGS+=(--adapter "$ADAPTER")
[ -n "${ONLY:-}" ] && ARGS+=(--only "$ONLY")
[ -n "${EVAL_ARGS:-}" ] && { read -ra EA <<< "$EVAL_ARGS"; ARGS+=("${EA[@]}"); }
python3 "$CODE/eval_adapter.py" "${ARGS[@]}" || fail "eval_adapter"

if [ "$GEN_ONLY" = 1 ]; then
  echo "[$(date '+%F %T')] PHASE0_DONE (GEN_ONLY=1 -> có thể trả GPU ngay, rồi render/score bằng CPU)"
  exit 0
fi

stage "4 chờ GT nền & render + chấm điểm"
wait "$GT_PID" || warn "GT render nền lỗi (xem /content/eval_gt_bg.log)"
python3 "$CODE/score.py" --work "$W" --gen-manifest
python3 "$CODE/exec_runner.py" --blender "$BL" --manifest "$W/manifest_gen.jsonl" --render --timeout 240 --threads 2 --label gen
python3 "$CODE/score.py" --work "$W" --score || fail "score"
echo "[$(date '+%F %T')] PHASE0_DONE"
