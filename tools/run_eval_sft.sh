#!/usr/bin/env bash
# Sinh code đánh giá adapter SFT trên GPU (GEN_ONLY=1), đồng bộ định kỳ mỗi 5 phút & tự nối tiếp nếu mất runtime.
cd "$(dirname "$0")/.." || exit 1
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*"
PYRUN="python -I -X utf8"
RT=${RUNTIME:-t2a-eval}
TAG=${TAG:-qwen35_9b_sft}
MODEL=${MODEL:-Qwen/Qwen3.5-9B}
SETTINGS=${SETTINGS:-image,text}
ADAPTER_LOCAL=${ADAPTER_LOCAL:-results/sft_gpu_final}
DEST=${DEST:-results/eval_sft}
EVAL_ARGS=${EVAL_ARGS:---max-new-tokens 8192}
HF_TOKEN_FILE=${HF_TOKEN_FILE:-/d/Documents/secrets/HF_TOKEN.txt}
if [ -z "${HF_TOKEN:-}" ] && [ -f "$HF_TOKEN_FILE" ]; then
  HF_TOKEN="$(tr -d '\r\n' < "$HF_TOKEN_FILE")"
fi
say() { echo "[$(date '+%F %T')] $*"; }
fetch_gen() {
  say "$($PYRUN tools/colab_job.py fetch --runtime "$RT" --dest "$DEST" --rels "eval/gen/${TAG}.jsonl,run.log" 2>&1 | tail -1)"
}

while true; do
  if [ ! -f .colab_runtime.json ]; then
    say "WAIT xin ${ACC:-L4,A100} ($RT)"
    $PYRUN tools/watch_gpu_api.py --name "$RT" --gpu "${ACC:-L4,A100}" --interval "${INTERVAL:-2}" --max-hours "${MAX_HOURS:-2}" 2>&1 \
      | grep -E "STATUS=(ACQUIRED|TIMEOUT|FATAL)|Bỏ qua|Không có"
    [ -f .colab_runtime.json ] || { say "STOP không xin được GPU"; exit 1; }
    sleep 15
  fi

  if [ "${SKIP_ADAPTER_PUSH:-0}" != 1 ]; then
    ok=0
    for i in 1 2 3; do
      out=$($PYRUN tools/colab_job.py push --runtime "$RT" --src "$ADAPTER_LOCAL" --dst adapter 2>&1 | tail -1)
      echo "$out" | grep -q PUSHED && { ok=1; break; }
      say "push adapter lỗi (lần $i): ${out:0:200}"; sleep 20
    done
    [ $ok = 1 ] || { say "STOP không đẩy được adapter"; $PYRUN tools/watch_gpu_api.py --release --name "$RT"; rm -f .colab_runtime.json; exit 1; }
    say "PUSHED adapter"
  fi

  if [ -f "$DEST/eval/gen/${TAG}.jsonl" ]; then
    ok=0
    for i in 1 2 3; do
      out=$($PYRUN tools/colab_job.py push --runtime "$RT" --src "$DEST/eval/gen" --dst eval/gen 2>&1 | tail -1)
      echo "$out" | grep -q PUSHED && { ok=1; break; }
      say "push eval/gen lỗi (lần $i): ${out:0:200}"; sleep 15
    done
    [ $ok = 1 ] && say "RESTORED eval/gen ($(wc -l < "$DEST/eval/gen/${TAG}.jsonl") dòng)"
  fi

  ENV_ARGS=(--env "MODEL=$MODEL" "ADAPTER=/content/t2a/adapter" "TAG=$TAG" "SETTINGS=$SETTINGS" "GEN_ONLY=1" "EVAL_ARGS=$EVAL_ARGS")
  [ -n "${ONLY:-}" ] && ENV_ARGS+=(--env "ONLY=$ONLY")
  [ -n "${HF_TOKEN:-}" ] && ENV_ARGS+=(--env "HF_TOKEN=$HF_TOKEN")

  out=""
  for i in 1 2 3 4; do
    out=$($PYRUN tools/colab_job.py start --runtime "$RT" --script run_eval_sft.sh "${ENV_ARGS[@]}" 2>&1 | tail -1)
    echo "$out" | grep -q JOB_STARTED && break
    say "start lỗi (lần $i): ${out:0:200}"; sleep 25
  done
  echo "$out" | grep -q JOB_STARTED || { say "STOP không khởi động được eval job"; $PYRUN tools/watch_gpu_api.py --release --name "$RT"; rm -f .colab_runtime.json; exit 1; }
  say "EVAL_JOB_STARTED"

  SYNC_STOP=".eval_sync_stop.$$"
  rm -f "$SYNC_STOP"
  (
    interval=$(( ${SYNC_MIN:-5} * 60 ))
    elapsed=0
    while [ ! -f "$SYNC_STOP" ]; do
      sleep 5
      elapsed=$((elapsed + 5))
      if [ "$elapsed" -ge "$interval" ] && [ ! -f "$SYNC_STOP" ]; then
        elapsed=0
        fetch_gen
      fi
    done
  ) &
  SYNC_PID=$!

  $PYRUN tools/colab_job.py monitor --runtime "$RT" --interval 30 --sync-every 0 --from-end
  rc=$?
  touch "$SYNC_STOP"
  kill "$SYNC_PID" 2>/dev/null || true
  wait "$SYNC_PID" 2>/dev/null || true
  rm -f "$SYNC_STOP"
  say "EVAL_MONITOR_EXIT rc=$rc"

  if [ $rc = 4 ]; then
    say "RUNTIME_LOST -> xoá .colab_runtime.json và xin máy mới để nối tiếp"
    $PYRUN tools/watch_gpu_api.py --release --name "$RT" 2>&1 | tail -1
    rm -f .colab_runtime.json
    SKIP_ADAPTER_PUSH=0
    continue
  fi

  fetch_gen
  $PYRUN tools/watch_gpu_api.py --release --name "$RT" 2>&1 | tail -1
  rm -f .colab_runtime.json
  if [ $rc = 0 ]; then
    say "EVAL_WRAPPER_DONE -> $DEST/eval/gen/${TAG}.jsonl"
    exit 0
  fi
  say "EVAL_WRAPPER_FAILED rc=$rc"
  exit $rc
done
