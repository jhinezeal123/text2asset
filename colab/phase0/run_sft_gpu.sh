#!/usr/bin/env bash
# Trên Colab GPU: SFT Qwen3.5-9B / Gemma 4 (sft_gpu.py), ưu tiên nạp từ packed Parquet nếu có.
# Marker: STAGE / PHASE0_DONE / PHASE0_FAILED.
set -uo pipefail
CODE="$(cd "$(dirname "$0")" && pwd)"
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [ -n "${HF_TOKEN:-}" ]; then
  mkdir -p /root/.cache/huggingface && printf '%s' "$HF_TOKEN" > /root/.cache/huggingface/token && chmod 600 /root/.cache/huggingface/token
fi
stage() { echo "[$(date '+%F %T')] STAGE $*"; }
fail()  { echo "[$(date '+%F %T')] PHASE0_FAILED $*"; exit 1; }

stage "0 env"
nvidia-smi -L || fail "không có GPU"

PACKED="${PACKED_PARQUET:-}"
if [ -z "$PACKED" ]; then
  [ -d /content/t2a/cache_in/shards ] && PACKED=/content/t2a/cache_in/shards || PACKED=/content/t2a/cache_in/sft_3dcodedata_qwen35.parquet
fi
BL=/content/blender/blender
BL_PID=""
if [ ! -e "$PACKED" ] && { [ "${EXEC_FILTER:-0}" = 1 ] || [[ "${SFT_ARGS:-}" == *"--exec-filter"* ]]; } \
   && [ ! -x "$BL" ] && [ ! -f /content/t2a/cache_in/exec_ok.json ]; then
  stage "1b tải nền Blender 5.0 song song với pip install"
  (
    apt-get -qq update >/dev/null 2>&1
    apt-get -qq install -y libxi6 libxkbcommon0 libsm6 libxrender1 libxxf86vm1 libxfixes3 libgl1 libegl1 >/dev/null 2>&1 || true
    V=$(curl -s https://download.blender.org/release/Blender5.0/ | grep -oE 'blender-5\.0\.[0-9]+-linux-x64\.tar\.xz' | sort -uV | tail -1)
    [ -n "$V" ] && curl -sL "https://download.blender.org/release/Blender5.0/$V" -o /tmp/blender.tar.xz \
      && mkdir -p /content/blender && tar -xf /tmp/blender.tar.xz -C /content/blender --strip-components=1 && rm -f /tmp/blender.tar.xz
    BPY=$(ls /content/blender/*/python/bin/python3.* 2>/dev/null | grep -v config | head -1)
    if [ -n "$BPY" ] && ! "$BPY" -c "import scipy" 2>/dev/null; then
      { "$BPY" -m ensurepip -q && "$BPY" -m pip install -q scipy; } >/dev/null 2>&1 || true
    fi
  ) > /content/blender_setup.log 2>&1 &
  BL_PID=$!
fi

stage "1 cài thư viện (transformers>=5.10.1, peft>=0.19.0, kernels, liger-kernel)"
python3 -m pip install -q -U "transformers>=5.10.1" "peft>=0.19.0" accelerate datasets bitsandbytes \
  liger-kernel "kernels>=0.18.2,<0.19.0" qwen-vl-utils huggingface_hub 2>&1 | tail -3
python3 -c "import torch, transformers, peft; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__); assert torch.cuda.is_available()" \
  || fail "import thư viện lỗi"

OUT=/content/t2a/results/sft_gpu
mkdir -p "$OUT"; rm -f "$OUT/run_result.json"
python3 -m pip freeze | grep -iE '^(torch|transformers|peft|accelerate|datasets|bitsandbytes|liger|kernels|qwen-vl|huggingface|pandas|pyarrow|pillow)' > "$OUT/env_versions.txt" || true

if [ -n "$BL_PID" ]; then
  wait "$BL_PID" || echo "[$(date '+%F %T')] WARN cài Blender nền lỗi"
  "$BL" -b --factory-startup --version 2>/dev/null | head -1 || fail "Blender không chạy"
fi

stage "2 SFT"
RES=()
CK=$(ls -d /content/t2a/resume/checkpoint-* 2>/dev/null | sort -V | tail -1 || true)
[ -n "$CK" ] && RES=(--resume "$CK")
[ "${REQUIRE_RESUME:-0}" = 1 ] && [ -z "$CK" ] && fail "REQUIRE_RESUME nhưng không có checkpoint trong /content/t2a/resume"
EXTRA=()
[ -e "$PACKED" ] && EXTRA+=(--packed-parquet "$PACKED")
[ "${DRY_RUN:-0}" = 1 ] && EXTRA+=(--dry-run)
[ "${EXEC_FILTER:-0}" = 1 ] && [ ! -e "$PACKED" ] && EXTRA+=(--exec-filter)
if [ -n "${SFT_ARGS:-}" ]; then
  read -ra USER_ARGS <<< "$SFT_ARGS"
  EXTRA+=("${USER_ARGS[@]}")
fi

cd "$CODE" || fail "không vào được $CODE"
python3 sft_gpu.py --out "$OUT" "${RES[@]}" "${EXTRA[@]}" 2>&1 | grep --line-buffered -vE "^\s*$" | grep --line-buffered -vE "it/s\]|s/it\]"
python3 -c "import json,sys; sys.exit(0 if json.load(open('$OUT/run_result.json')).get('ok') else 1)" 2>/dev/null \
  || fail "SFT lỗi: $(python3 -c "import json;print(json.load(open('$OUT/run_result.json')).get('error','?')[:300])" 2>/dev/null)"
echo "[$(date '+%F %T')] PHASE0_DONE"
