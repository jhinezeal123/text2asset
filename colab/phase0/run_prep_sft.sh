#!/usr/bin/env bash
# Chuẩn bị & đóng gói sẵn dữ liệu SFT trên máy CPU thành 1 file Parquet (bỏ qua cài Blender nếu đã có exec_ok.json).
# Marker: STAGE / PHASE0_DONE / PHASE0_FAILED.
set -uo pipefail
CODE="$(cd "$(dirname "$0")" && pwd)"
OUT_PQ=${OUT_PARQUET:-/content/t2a/results/prep/sft_3dcodedata_qwen35.parquet}
BL=/content/blender/blender
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
if [ -n "${HF_TOKEN:-}" ]; then
  mkdir -p /root/.cache/huggingface && printf '%s' "$HF_TOKEN" > /root/.cache/huggingface/token && chmod 600 /root/.cache/huggingface/token
fi
stage() { echo "[$(date '+%F %T')] STAGE $*"; }
fail()  { echo "[$(date '+%F %T')] PHASE0_FAILED $*"; exit 1; }

stage "1 cài thư viện CPU"
if [ ! -f /content/t2a/cache_in/exec_ok.json ] && [ ! -x "$BL" ]; then
  stage "1b cài Blender 5.0 (chưa có exec_ok.json)"
  apt-get -qq update >/dev/null 2>&1
  apt-get -qq install -y libxi6 libxkbcommon0 libsm6 libxrender1 libxxf86vm1 libxfixes3 libgl1 libegl1 >/dev/null 2>&1 || true
  V=$(curl -s https://download.blender.org/release/Blender5.0/ | grep -oE 'blender-5\.0\.[0-9]+-linux-x64\.tar\.xz' | sort -uV | tail -1)
  [ -n "$V" ] || fail "không tìm thấy Blender 5.0"
  curl -sL "https://download.blender.org/release/Blender5.0/$V" -o /tmp/blender.tar.xz || fail "tải Blender"
  mkdir -p /content/blender && tar -xf /tmp/blender.tar.xz -C /content/blender --strip-components=1 && rm -f /tmp/blender.tar.xz
  BPY=$(ls /content/blender/*/python/bin/python3.* 2>/dev/null | grep -v config | head -1)
  if [ -n "$BPY" ] && ! "$BPY" -c "import scipy" 2>/dev/null; then
    { "$BPY" -m ensurepip -q && "$BPY" -m pip install -q scipy; } >/dev/null 2>&1 || true
  fi
fi
python3 -m pip install -q -U huggingface_hub "transformers>=5.10.1" 2>&1 | tail -3

stage "2 tải ảnh & đóng gói Parquet"
python3 "$CODE/prep_sft_data.py" --tokenizer "${TOKENIZER:-Qwen/Qwen3.5-9B}" --img-size "${IMG_SIZE:-448}" \
  --out-parquet "$OUT_PQ" --exec-filter --blender "$BL" || fail "prep_sft_data"
echo "[$(date '+%F %T')] PHASE0_DONE"
