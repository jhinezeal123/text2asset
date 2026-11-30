#!/usr/bin/env bash
# Cài sẵn môi trường GPU + tải trước weights Qwen/Qwen3.5-9B lên A100 trong khi chờ dữ liệu V2 đóng gói xong.
# Marker: STAGE / BOOTSTRAP_A100_DONE / PHASE0_FAILED.
set -uo pipefail
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
if [ -n "${HF_TOKEN:-}" ]; then
  mkdir -p /root/.cache/huggingface && printf '%s' "$HF_TOKEN" > /root/.cache/huggingface/token && chmod 600 /root/.cache/huggingface/token
fi
stage() { echo "[$(date '+%F %T')] STAGE $*"; }
fail()  { echo "[$(date '+%F %T')] PHASE0_FAILED $*"; exit 1; }

stage "0 kiểm tra GPU"
nvidia-smi -L || fail "không có GPU"

stage "1 cài thư viện SFT (transformers>=5.10.1, peft>=0.19.0, liger-kernel, kernels)"
python3 -m pip install -q -U "transformers>=5.10.1" "peft>=0.19.0" accelerate datasets bitsandbytes \
  liger-kernel "kernels>=0.18.2,<0.19.0" qwen-vl-utils huggingface_hub 2>&1 | tail -3
python3 -c "import torch, transformers, peft; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__); assert torch.cuda.is_available()" \
  || fail "import thư viện GPU lỗi"

stage "2 tải trước model & processor ${MODEL:-Qwen/Qwen3.5-9B}"
python3 - <<'PY' || fail "snapshot_download lỗi"
import os
from huggingface_hub import snapshot_download
from transformers import AutoProcessor

m = os.environ.get("MODEL", "Qwen/Qwen3.5-9B")
p = snapshot_download(m)
AutoProcessor.from_pretrained(m)
print("PREFETCHED:", m, "->", p, flush=True)
PY

echo "[$(date '+%F %T')] BOOTSTRAP_A100_DONE"
