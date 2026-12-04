#!/usr/bin/env bash
# Wait until GPU is completely idle (no running compute apps AND >= 18 GB free VRAM),
# then run CMU-MOSEI LLM transfer: Qwen3-VL-4B (LoRA) text vs facial action tokens, seeds 1-5 interleaved.
# Safe to launch while another pilot job is running: checks every 60s without disturbing active jobs.
# Launch on server 403:
#   cd ~/work/msa-pilot && setsid nohup bash scripts/run_llm_mosei.sh > outputs/mosei/logs/run_llm_mosei.log 2>&1 < /dev/null &
set -u
source ~/.venv/bin/activate
export HF_HUB_OFFLINE=1
export MSA_DATA=outputs/mosei
export MSA_DATASET=mosei
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

cd ~/work/msa-pilot/scripts
P=~/work/msa-pilot/outputs/mosei/llm_pilot
mkdir -p "$P" ~/work/msa-pilot/outputs/mosei/logs

ts() { echo "[$(date '+%F %T')] $*"; }

wait_gpu_idle() {
  local min_free=${1:-18000}
  while true; do
    local free apps
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
    apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d ' \n')
    if [ -z "$apps" ] && [ "${free:-0}" -ge "$min_free" ]; then
      # Double-check 15s later so we do not jump into a brief gap between two stages of another job
      sleep 15
      free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
      apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d ' \n')
      if [ -z "$apps" ] && [ "${free:-0}" -ge "$min_free" ]; then
        return 0
      fi
    fi
    sleep 60
  done
}

run_one() {
  local var=$1 seed=$2
  local b=8
  for try in $(seq 1 15); do
    [ -f "$P/${var}_seed${seed}.json" ] && return 0
    wait_gpu_idle 18000
    ts "start mosei $var seed $seed bs $b (try $try)"
    local tmp
    tmp=$(mktemp)
    LLM_BS=$b nice -n 10 python llm_mosei.py --variant "$var" --seed "$seed" 2>&1 \
      | grep --line-buffered -v "Loading weights" | tee "$tmp"
    if [ -f "$P/${var}_seed${seed}.json" ]; then
      rm -f "$tmp"
      return 0
    fi
    if grep -q "OutOfMemoryError\|CUDA out of memory" "$tmp"; then
      ts "OOM on mosei $var seed $seed at bs $b, halving bs and waiting"
      if [ "$b" -ge 8 ]; then b=4; else b=2; fi
      rm -f "$tmp"
      sleep 120
    else
      ts "NON-OOM ERROR on mosei $var seed $seed; stopping retries"
      rm -f "$tmp"
      return 1
    fi
  done
  return 1
}

ts "run_llm_mosei queued; waiting for GPU to become idle..."
for s in 1 2 3 4 5; do
  run_one text "$s" || ts "FAILED text seed $s"
  run_one au "$s"   || ts "FAILED au seed $s"
  python llm_mosei_analysis.py > /dev/null 2>&1 || true
  ts "LLM_MOSEI_SEED${s}_DONE"
done

python llm_mosei_analysis.py
ts "LLM_MOSEI_ALL_DONE"
