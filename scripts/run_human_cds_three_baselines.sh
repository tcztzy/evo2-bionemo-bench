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

BASE=/autodl-fs/data/evo2-finetune
OUT=$BASE/baselines/cds_forward
BENCH=$OUT/benchmark_test.jsonl
SMOKE=$OUT/benchmark_smoke4.jsonl
LOGDIR=$BASE/logs
mkdir -p "$LOGDIR"
LOG=$LOGDIR/run_human_cds_three_baselines_$(date +%Y%m%d_%H%M%S).log
exec > >(tee -a "$LOG") 2>&1

echo "LOG=$LOG"
echo "START $(date -Is)"
echo "HF_ENDPOINT=$HF_ENDPOINT"
echo "HF_HOME=$HF_HOME"
df -h / /autodl-fs/data
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader || true

if [[ ! -f "$BENCH" || ! -f "$SMOKE" ]]; then
  echo "ERROR missing CDS benchmark: $BENCH / $SMOKE"
  exit 2
fi

wait_for_no_score() {
  while ps -eo pid,args | grep -E "score_evo2_forward_baseline|torchrun --nproc_per_node 1 /autodl-fs/data/evo2-finetune/scripts/score_evo2" | grep -v grep | grep -v "$$"; do
    echo "WAIT_GPU_BUSY $(date -Is)"
    sleep 30
  done
}

run_1b() {
  local ckpt=$BASE/checkpoints/evo2_1b_base_mbridge_v2
  local smoke_run=human_cds_evo2_1b_base_smoke_$(date +%Y%m%d_%H%M%S)
  echo "SMOKE_START human_cds evo2_1b_base $smoke_run $(date -Is)"
  wait_for_no_score
  torchrun --nproc_per_node 1 \
    $BASE/scripts/score_evo2_forward_baseline.py \
    --benchmark-jsonl "$SMOKE" \
    --ckpt-dir "$ckpt" \
    --output-root "$OUT/runs" \
    --run-name "$smoke_run" \
    --attention-backend unfused
  echo "SMOKE_DONE human_cds evo2_1b_base $smoke_run $(date -Is)"

  local full_run=human_cds_evo2_1b_base_zeroshot_$(date +%Y%m%d_%H%M%S)
  echo "FULL_START human_cds evo2_1b_base $full_run $(date -Is)"
  echo "$full_run" > "$OUT/latest_evo2_1b_base_run.txt"
  wait_for_no_score
  torchrun --nproc_per_node 1 \
    $BASE/scripts/score_evo2_forward_baseline.py \
    --benchmark-jsonl "$BENCH" \
    --ckpt-dir "$ckpt" \
    --output-root "$OUT/runs" \
    --run-name "$full_run" \
    --attention-backend unfused
  echo "FULL_DONE human_cds evo2_1b_base $full_run $(date -Is)"
  cat "$OUT/runs/$full_run/summary.json"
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

run_arc() {
  local model_size=$1
  local repo=$2
  local file=$3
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

  local smoke_run=human_cds_${model_size}_arc_raw_smoke_$(date +%Y%m%d_%H%M%S)
  echo "SMOKE_START human_cds $model_size $smoke_run $(date -Is)"
  wait_for_no_score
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

  local full_run=human_cds_${model_size}_zeroshot_$(date +%Y%m%d_%H%M%S)
  echo "FULL_START human_cds $model_size $full_run $(date -Is)"
  echo "$full_run" > "$OUT/latest_${model_size}_run.txt"
  wait_for_no_score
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

run_1b
run_arc evo2_7b evo2_7b evo2_7b.pt
run_arc evo2_7b_base evo2_7b_base evo2_7b_base.pt

echo "END $(date -Is)"
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader || true
df -h /autodl-fs/data
