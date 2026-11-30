#!/usr/bin/env bash
# Lọc thực thi & đóng gói bộ dữ liệu SFT V2 (đa nguồn bpy) trên máy CPU Colab High-Mem.
# Marker: STAGE / PHASE0_DONE / PHASE0_FAILED.
set -uo pipefail
CODE="$(cd "$(dirname "$0")" && pwd)"
OUT_DIR=${OUT_DIR:-/content/t2a/results/prep_v2}
BL=/content/blender/blender
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
if [ -n "${HF_TOKEN:-}" ] && [ ! -f /root/.cache/huggingface/token ]; then
  mkdir -p /root/.cache/huggingface && printf '%s' "$HF_TOKEN" > /root/.cache/huggingface/token && chmod 600 /root/.cache/huggingface/token
fi
stage() { echo "[$(date '+%F %T')] STAGE $*"; }
fail()  { echo "[$(date '+%F %T')] PHASE0_FAILED $*"; exit 1; }

stage "1 kiểm tra Blender 5.0 & thư viện"
if [ ! -x "$BL" ]; then
  stage "1b cài Blender 5.0"
  apt-get -qq update >/dev/null 2>&1 || true
  apt-get -qq install -y libxi6 libxkbcommon0 libsm6 libxrender1 libxxf86vm1 libxfixes3 libgl1 libegl1 >/dev/null 2>&1 || true
  V=$(curl -s https://download.blender.org/release/Blender5.0/ | grep -oE 'blender-5\.0\.[0-9]+-linux-x64\.tar\.xz' | sort -uV | tail -1)
  [ -n "$V" ] || fail "không tìm thấy Blender 5.0"
  curl -sL "https://download.blender.org/release/Blender5.0/$V" -o /tmp/blender.tar.xz || fail "tải Blender"
  mkdir -p /content/blender && tar -xf /tmp/blender.tar.xz -C /content/blender --strip-components=1 && rm -f /tmp/blender.tar.xz
  BPY=$(ls /content/blender/*/python/bin/python3.* 2>/dev/null | grep -v config | head -1)
  if [ -n "$BPY" ] && ! "$BPY" -c "import scipy" 2>/dev/null; then
    SP=$("$BPY" -c "import site; print(site.getsitepackages()[0])")
    PV=$("$BPY" -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')")
    pip install -q --no-deps --only-binary=:all: --python-version "$PV" --target "$SP" 'scipy<1.16' 2>&1 | tail -2 || true
  fi
fi

stage "2 lọc thực thi, render & đóng gói Parquet shards V2"
python3 "$CODE/prep_sft_v2.py" \
  --out-dir "$OUT_DIR" \
  --cache-in /content/t2a/cache_in \
  --blender "$BL" \
  --tokenizer "${TOKENIZER:-Qwen/Qwen3.5-9B}" \
  --img-size "${IMG_SIZE:-448}" \
  --max-len "${MAX_LEN:-12288}" \
  --workers "${WORKERS:-8}" \
  --render-workers "${RENDER_WORKERS:-8}" \
  --img-workers "${IMG_WORKERS:-16}" || fail "prep_sft_v2"

echo "[$(date '+%F %T')] PHASE0_DONE"
