#!/usr/bin/env bash
# Giai đoạn GPU của eval độ bền theo nền (Colab A100): merge adapter → vLLM (venv riêng) → nếu lỗi thì HF generate.
# Biến môi trường (mặc định theo bố cục push của tools/colab_job.py):
#   PT=/content/t2a/pt_stage/pt   ROOT=/content/t2a/pt_stage/bg_eval   ADAPTER=/content/t2a/adapter_v2
#   OUT=/content/t2a/results/bg_eval   TAG=sft_v2_final   MODEL=Qwen/Qwen3.5-9B
# Marker cho tools/colab_job.py monitor: STAGE / PHASE0_DONE / PHASE0_FAILED.
set -uo pipefail
PT="${PT:-/content/t2a/pt_stage/pt}"
ROOT="${ROOT:-/content/t2a/pt_stage/bg_eval}"
ADAPTER="${ADAPTER:-/content/t2a/adapter_v2}"
OUT="${OUT:-/content/t2a/results/bg_eval}"
TAG="${TAG:-sft_v2_final}"
MODEL="${MODEL:-Qwen/Qwen3.5-9B}"
MERGED="${MERGED:-/content/t2a/merged_$TAG}"
VENV=/content/vllm_env
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
stage() { echo "[$(date '+%F %T')] STAGE $*"; }
fail()  { echo "[$(date '+%F %T')] PHASE0_FAILED $*"; exit 1; }
if [ -n "${HF_TOKEN:-}" ]; then
  mkdir -p /root/.cache/huggingface && printf '%s' "$HF_TOKEN" > /root/.cache/huggingface/token && chmod 600 /root/.cache/huggingface/token
fi
mkdir -p "$OUT"
GEN="$OUT/gen_$TAG.jsonl"

stage "0 env"
nvidia-smi -L || fail "không có GPU"
[ -f "$ROOT/tasks_bg.jsonl" ] || fail "thiếu $ROOT/tasks_bg.jsonl"
[ -f "$ADAPTER/adapter_config.json" ] || fail "thiếu adapter tại $ADAPTER"

stage "1 cài transformers/peft (Python hệ thống) + vLLM (venv riêng, song song)"
( python3 -m pip install -q uv >/dev/null 2>&1 && python3 -m uv venv -q "$VENV" --python python3 \
  && python3 -m uv pip install -q --python "$VENV/bin/python" vllm pillow ) > "$OUT/vllm_install.log" 2>&1 &
VPID=$!
python3 -m pip install -q -U "transformers>=5.10.1" "peft>=0.19.0" accelerate 2>&1 | tail -2
python3 -c "import transformers, peft; print('transformers', transformers.__version__, 'peft', peft.__version__)" || fail "import lỗi"

stage "2 merge adapter → $MERGED"
python3 "$PT/sft/eval_bg.py" gen --root "$ROOT" --model "$MODEL" --adapter "$ADAPTER" --merged "$MERGED" \
  --out "$GEN" --merge-only || fail "merge lỗi"

stage "3 chờ cài vLLM"
if wait "$VPID" && "$VENV/bin/python" -c "import vllm; print('vllm', vllm.__version__)"; then
  stage "4 sinh bằng vLLM"
  "$VENV/bin/python" "$PT/sft/eval_bg.py" gen --root "$ROOT" --model "$MERGED" --merged "$MERGED" \
    --out "$GEN" --tag "$TAG" --backend vllm --no-fallback && GEN_OK=1 || GEN_OK=0
else
  echo "[$(date '+%F %T')] WARN cài vLLM lỗi:"; tail -20 "$OUT/vllm_install.log"; GEN_OK=0
fi

if [ "$GEN_OK" != 1 ]; then
  stage "4b vLLM không chạy được → HF generate (chậm hơn)"
  python3 "$PT/sft/eval_bg.py" gen --root "$ROOT" --model "$MERGED" --out "$GEN" --tag "$TAG" \
    --backend hf --batch "${HF_BATCH:-8}" || fail "HF generate lỗi"
fi
python3 - "$GEN" <<'EOF'
import json, sys, collections
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
fin = collections.Counter(r["finish_reason"] for r in rows)
print(f"gen: {len(rows)} mẫu, finish={dict(fin)}, tb token={sum(r['out_tokens'] for r in rows)/max(1,len(rows)):.0f}")
EOF
echo "[$(date '+%F %T')] PHASE0_DONE"
