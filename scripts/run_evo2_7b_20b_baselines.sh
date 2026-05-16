#!/usr/bin/env bash
set -euo pipefail
source /root/evo2-finetune-torch28-te211/activate_evo2_torch28_env.sh
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/autodl-fs/data/huggingface
export HF_HUB_DISABLE_XET=1
export EVO2_ATTENTION_BACKEND=unfused
export CUDA_VISIBLE_DEVICES=0

BASE=/autodl-fs/data/evo2-finetune
BENCH=$BASE/baselines/ncorf_forward/benchmark_test.jsonl
SMOKE=$BASE/baselines/ncorf_forward/benchmark_smoke4.jsonl
TOKENIZER=$BASE/bionemo-recipes/recipes/evo2_megatron/tokenizers/nucleotide_fast_tokenizer_256
LOGDIR=$BASE/logs
mkdir -p "$LOGDIR"
LOG=$LOGDIR/run_evo2_7b_20b_baselines_$(date +%Y%m%d_%H%M%S).log
exec > >(tee -a "$LOG") 2>&1

echo "LOG=$LOG"
echo "START $(date -Is)"
echo "HF_ENDPOINT=$HF_ENDPOINT"
echo "HF_HOME=$HF_HOME"
df -h /autodl-fs/data

wait_for_snapshot() {
  local model_name=$1
  local filename=$2
  local repo_dir="$HF_HOME/hub/models--arcinstitute--${model_name}"
  local ref_file="$repo_dir/refs/main"
  echo "WAIT_SNAPSHOT $model_name $filename"
  while true; do
    if [[ -f "$ref_file" ]]; then
      local ref
      ref=$(cat "$ref_file")
      local raw="$repo_dir/snapshots/$ref/$filename"
      if [[ -f "$raw" ]]; then
        local size
        size=$(stat -Lc %s "$raw")
        if [[ "$size" -gt 1000000000 ]]; then
          echo "$raw"
          return 0
        fi
      fi
    fi
    if ! pgrep -f "hf download arcinstitute/evo2_" >/dev/null; then
      echo "Download process absent; running hf download for arcinstitute/$model_name"
      hf download "arcinstitute/$model_name" --repo-type model --max-workers 2
    fi
    sleep 30
  done
}

run_one() {
  local model_name=$1
  local model_size=$2
  local filename=$3
  local raw
  raw=$(wait_for_snapshot "$model_name" "$filename" | tail -1)
  echo "RAW $model_name $raw"
  stat -Lc "%n %s bytes" "$raw"

  local cfg_dir="$BASE/checkpoints/${model_size}_arc_raw_run_config"
  /autodl-fs/data/evo2-finetune/scripts/prepare_arc_evo2_run_config.py \
    --out-dir "$cfg_dir" \
    --model-size "$model_size" \
    --tokenizer-path "$TOKENIZER" \
    --seq-length 8192

  local smoke_run="${model_size}_arc_raw_smoke_$(date +%Y%m%d_%H%M%S)"
  echo "SMOKE_START $model_size $smoke_run $(date -Is)"
  torchrun --nproc_per_node 1 \
    /autodl-fs/data/evo2-finetune/scripts/score_evo2_forward_baseline_arc_raw.py \
    --benchmark-jsonl "$SMOKE" \
    --ckpt-dir "$cfg_dir" \
    --arc-ckpt-path "$raw" \
    --model-size "$model_size" \
    --seq-length 8192 \
    --run-name "$smoke_run" \
    --attention-backend unfused
  echo "SMOKE_DONE $model_size $smoke_run $(date -Is)"

  local full_run="${model_size}_zeroshot_$(date +%Y%m%d_%H%M%S)"
  echo "FULL_START $model_size $full_run $(date -Is)"
  echo "$full_run" > "$BASE/baselines/ncorf_forward/latest_${model_size}_run.txt"
  torchrun --nproc_per_node 1 \
    /autodl-fs/data/evo2-finetune/scripts/score_evo2_forward_baseline_arc_raw.py \
    --benchmark-jsonl "$BENCH" \
    --ckpt-dir "$cfg_dir" \
    --arc-ckpt-path "$raw" \
    --model-size "$model_size" \
    --seq-length 8192 \
    --run-name "$full_run" \
    --attention-backend unfused
  echo "FULL_DONE $model_size $full_run $(date -Is)"
  cat "$BASE/baselines/ncorf_forward/runs/$full_run/summary.json"
  nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader || true
  df -h /autodl-fs/data
}

run_one evo2_7b evo2_7b evo2_7b.pt
run_one evo2_20b evo2_20b evo2_20b.pt

echo "DONE $(date -Is)"
