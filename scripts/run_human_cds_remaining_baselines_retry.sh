#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C LANG=C

source /root/evo2-finetune-torch28-te211/activate_evo2_torch28_env.sh
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/autodl-fs/data/huggingface
export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=0
export EVO2_ATTENTION_BACKEND=unfused
export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

BASE=/autodl-fs/data/evo2-finetune
OUT=$BASE/baselines/cds_forward
BENCH=$OUT/benchmark_test.jsonl
SMOKE=$OUT/benchmark_smoke4.jsonl
LOGDIR=$BASE/logs
mkdir -p "$LOGDIR"
LOG=$LOGDIR/run_human_cds_remaining_retry_$(date +%Y%m%d_%H%M%S).log
exec > >(tee -a "$LOG") 2>&1

echo "LOG=$LOG"
echo "START $(date -Is)"
echo "PYTORCH_CUDA_ALLOC_CONF=$PYTORCH_CUDA_ALLOC_CONF"
df -h / /autodl-fs/data
nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv,noheader || true

wait_for_gpu_free() {
  while true; do
    local pids
    pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | awk 'NF {print $1}' | paste -sd, - || true)
    if [[ -z "${pids:-}" ]]; then
      break
    fi
    echo "WAIT_GPU_BUSY $(date -Is) pids=$pids"
    ps -o pid,etime,pcpu,pmem,args -p "${pids//,/ }" || true
    sleep 300
  done
}

find_raw() {
  local repo=$1
  local file=$2
  find -L "$HF_HOME/hub/models--arcinstitute--${repo}/snapshots" -type f -name "$file" 2>/dev/null | sort | tail -1
}

prepare_config() {
  local cfg_dir=$1
  local model_size=$2
  local tokenizer=$BASE/bionemo-recipes/recipes/evo2_megatron/tokenizers/nucleotide_fast_tokenizer_256
  $BASE/scripts/prepare_arc_evo2_run_config.py \
    --out-dir "$cfg_dir" \
    --model-size "$model_size" \
    --tokenizer-path "$tokenizer" \
    --seq-length 8192
}

run_arc_full() {
  local model_size=$1
  local repo=$2
  local file=$3
  local do_smoke=${4:-0}
  local cfg_dir=$BASE/checkpoints/${model_size}_arc_raw_run_config
  local raw
  raw=$(find_raw "$repo" "$file")
  if [[ -z "${raw:-}" || ! -f "$raw" ]]; then
    echo "ERROR missing raw checkpoint repo=$repo file=$file under $HF_HOME"
    exit 3
  fi
  echo "RAW $model_size $raw"
  stat -Lc "%n %s bytes" "$raw"
  prepare_config "$cfg_dir" "$model_size"

  if [[ "$do_smoke" == "1" ]]; then
    local smoke_run=human_cds_${model_size}_arc_raw_smoke_retry_$(date +%Y%m%d_%H%M%S)
    echo "SMOKE_START human_cds $model_size $smoke_run $(date -Is)"
    wait_for_gpu_free
    torchrun --nproc_per_node 1 \
      $BASE/scripts/score_evo2_forward_baseline_arc_raw.py \
      --benchmark-jsonl "$SMOKE" \
      --ckpt-dir "$cfg_dir" \
      --arc-ckpt-path "$raw" \
      --model-size "$model_size" \
      --seq-length 8192 \
      --output-root "$OUT/runs" \
      --run-name "$smoke_run" \
      --attention-backend unfused
    echo "SMOKE_DONE human_cds $model_size $smoke_run $(date -Is)"
  fi

  local full_run=human_cds_${model_size}_zeroshot_retry_$(date +%Y%m%d_%H%M%S)
  echo "FULL_START human_cds $model_size $full_run $(date -Is)"
  echo "$full_run" > "$OUT/latest_${model_size}_run.txt"
  wait_for_gpu_free
  torchrun --nproc_per_node 1 \
    $BASE/scripts/score_evo2_forward_baseline_arc_raw.py \
    --benchmark-jsonl "$BENCH" \
    --ckpt-dir "$cfg_dir" \
    --arc-ckpt-path "$raw" \
    --model-size "$model_size" \
    --seq-length 8192 \
    --output-root "$OUT/runs" \
    --run-name "$full_run" \
    --attention-backend unfused
  echo "FULL_DONE human_cds $model_size $full_run $(date -Is)"
  cat "$OUT/runs/$full_run/summary.json"
}

# 1B full already completed in run_human_cds_three_baselines_20260508_214319.log.
# 7B smoke already completed there too; resume from 7B full, then run 7B-base smoke/full.
run_arc_full evo2_7b evo2_7b evo2_7b.pt 0
run_arc_full evo2_7b_base evo2_7b_base evo2_7b_base.pt 1

echo "END $(date -Is)"
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader || true
df -h /autodl-fs/data
