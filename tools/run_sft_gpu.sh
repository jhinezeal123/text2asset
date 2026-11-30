#!/usr/bin/env bash
# SFT Gemma 4 trên Colab A100, nối tiếp qua nhiều máy:
#   lặp: xin máy -> đẩy checkpoint local lên -> run_sft_gpu.sh -> kéo checkpoint về mỗi SYNC_MIN phút -> trả máy
#   cho tới khi run_result.json có done=true (khi đó tải adapter final về results/sft_gpu_final/).
# Lỗi (rc=1): GIỮ máy HOLD_MIN phút rồi thoát (sửa và chạy lại script này để dùng tiếp máy); hết giờ tự trả máy.
# Checkpoint chính (Trainer: adapter + optimizer + scheduler) ở local: results/sft_gpu_ckpt/checkpoint-N. Log: sft_gpu.log
cd "$(dirname "$0")/.." || exit 1
PYRUN="python -I -X utf8"
LOCAL=results/sft_gpu_ckpt
HF_TOKEN_FILE=${HF_TOKEN_FILE:-/d/Documents/secrets/HF_TOKEN.txt}
if [ -z "${HF_TOKEN:-}" ] && [ -f "$HF_TOKEN_FILE" ]; then
  HF_TOKEN="$(tr -d '\r\n' < "$HF_TOKEN_FILE")"
fi
say() { echo "[$(date '+%F %T')] $*"; }
local_ck() { ls -d $LOCAL/checkpoint-* 2>/dev/null | sort -V | tail -1; }
pull_ckpt() { say "$($PYRUN tools/colab_job.py pull --runtime text2asset --src results/sft_gpu/ckpt --dest $LOCAL 2>&1 | tail -1)"; }

while true; do
  rm -f .colab_hold   # huỷ hẹn giờ trả máy của lần lỗi trước (nếu có)
  if [ ! -f .colab_runtime.json ]; then
    say "WAIT xin ${ACC:-A100,A100:hm} mỗi ${INTERVAL:-5} phút, tối đa ${MAX_HOURS:-12} giờ"
    $PYRUN tools/watch_gpu_api.py --gpu "${ACC:-A100,A100:hm}" --interval "${INTERVAL:-5}" --max-hours "${MAX_HOURS:-12}" 2>&1 \
      | grep -E "STATUS=(ACQUIRED|TIMEOUT|FATAL)|Bỏ qua|Không có"
    [ -f .colab_runtime.json ] || { say "STOP không xin được máy"; exit 1; }
    sleep 20
  fi

  ENV_ARGS=()
  CK=$(local_ck)
  if [ -n "$CK" ]; then
    ok=0
    for i in 1 2 3; do
      out=$($PYRUN tools/colab_job.py push --runtime text2asset --src "$LOCAL" --dst resume 2>&1 | tail -1)
      echo "$out" | grep -q PUSHED && { ok=1; break; }
      say "push lỗi (lần $i): ${out:0:200}"; sleep 30
    done
    [ $ok = 1 ] || { say "STOP không đẩy được checkpoint lên máy"; $PYRUN tools/watch_gpu_api.py --release --name text2asset; exit 1; }
    say "PUSHED $(basename "$CK")"
    ENV_ARGS+=(--env "REQUIRE_RESUME=1")
  fi

  if [ "${SKIP_CACHE_PUSH:-0}" != 1 ] && { [ -f results/sft_gpu_cache/sft_3dcodedata_qwen35.parquet ] || [ -f results/sft_gpu_cache/exec_ok.json ]; }; then
    ok=0
    for i in 1 2 3; do
      out=$($PYRUN tools/colab_job.py push --runtime text2asset --src results/sft_gpu_cache --dst cache_in 2>&1 | tail -1)
      echo "$out" | grep -q PUSHED && { ok=1; break; }
      say "push cache_in lỗi (lần $i): ${out:0:200}"; sleep 30
    done
    [ $ok = 1 ] || { say "STOP không đẩy được cache_in lên máy"; $PYRUN tools/watch_gpu_api.py --release --name text2asset; exit 1; }
    say "PUSHED cache_in: $out"
  fi

  for var in SFT_ARGS DRY_RUN EXEC_FILTER HF_TOKEN T2A_DATA_CACHE T2A_HUB_REPO; do
    val="${!var:-}"
    [ -n "$val" ] && ENV_ARGS+=(--env "$var=$val")
  done

  for i in 1 2 3 4; do
    out=$($PYRUN tools/colab_job.py start --runtime text2asset --script run_sft_gpu.sh "${ENV_ARGS[@]}" 2>&1 | tail -1)
    echo "$out" | grep -q JOB_STARTED && break
    say "start lỗi (lần $i): ${out:0:200}"; sleep 45
  done
  echo "$out" | grep -q JOB_STARTED || { say "STOP không khởi động được job"; $PYRUN tools/watch_gpu_api.py --release --name text2asset; exit 1; }
  say "JOB_STARTED"
  SYNC_PID=""
  SYNC_STOP=".sync_stop.$$"
  rm -f "$SYNC_STOP"
  if [ "${DRY_RUN:-0}" != 1 ]; then
    (
      interval=$(( ${SYNC_MIN:-10} * 60 ))
      elapsed=0
      while [ ! -f "$SYNC_STOP" ]; do
        sleep 5
        elapsed=$((elapsed + 5))
        if [ "$elapsed" -ge "$interval" ] && [ ! -f "$SYNC_STOP" ]; then
          elapsed=0
          pull_ckpt
        fi
      done
    ) &
    SYNC_PID=$!
  fi
  $PYRUN tools/colab_job.py monitor --runtime text2asset --interval 60 --sync-every 0 --from-end
  rc=$?
  touch "$SYNC_STOP"
  if [ -n "$SYNC_PID" ]; then
    kill "$SYNC_PID" 2>/dev/null || true
    wait "$SYNC_PID" 2>/dev/null || true
  fi
  rm -f "$SYNC_STOP"
  say "MONITOR_EXIT rc=$rc"
  if [ "${DRY_RUN:-0}" = 1 ]; then
    $PYRUN tools/colab_job.py fetch --runtime text2asset --dest results/sft_gpu_dryrun \
      --rels results/sft_gpu/run_result.json,results/sft_gpu/split.json,results/sft_gpu/env_versions.txt,run.log 2>&1 | tail -1
    say "DRY_RUN_DONE rc=$rc (giữ máy A100 để chạy full)"
    exit $rc
  fi
  if [ $rc = 4 ]; then
    say "RUNTIME_LOST -> xoá .colab_runtime.json và xin máy mới để nối tiếp từ checkpoint local"
    $PYRUN tools/watch_gpu_api.py --release --name text2asset 2>&1 | tail -1
    rm -f .colab_runtime.json
    SKIP_CACHE_PUSH=0
    continue
  fi
  pull_ckpt
  RUN=results/sft_gpu_runs/$(date +%Y%m%d_%H%M)
  $PYRUN tools/colab_job.py fetch --runtime text2asset --dest "$RUN" \
    --rels results/sft_gpu/run_result.json,results/sft_gpu/split.json,results/sft_gpu/exec_ok.json,results/sft_gpu/env_versions.txt,results/sft_gpu/final,results/sft_gpu/adapter_latest,run.log 2>&1 | tail -1
  if [ $rc = 1 ]; then
    tok=$(date +%s)
    echo "$tok" > .colab_hold
    nohup bash -c "sleep $(( ${HOLD_MIN:-45} * 60 )); [ \"\$(cat .colab_hold 2>/dev/null)\" = $tok ] && \
      $PYRUN tools/watch_gpu_api.py --release --name text2asset && rm -f .colab_hold" >> sft_gpu.log 2>&1 &
    say "HOLD job lỗi -> giữ máy ${HOLD_MIN:-45} phút (chạy lại script này để dùng tiếp máy; xoá .colab_hold để huỷ hẹn giờ)"
    exit 2
  fi
  $PYRUN tools/watch_gpu_api.py --release --name text2asset 2>&1 | tail -1
  rm -f .colab_runtime.json
  if $PYRUN -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('done') else 1)" "$RUN/results/sft_gpu/run_result.json" 2>/dev/null; then
    rm -rf results/sft_gpu_final && cp -r "$RUN/results/sft_gpu/final" results/sft_gpu_final
    say "SFT_ALL_DONE adapter cuối ở results/sft_gpu_final"
    exit 0
  fi
  SKIP_CACHE_PUSH=0
done
