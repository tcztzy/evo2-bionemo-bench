#!/usr/bin/env bash
set -euo pipefail

# Evo2 BioNeMo Benchmark — Full Pipeline
#
# Runs all model variants (1B base, 1B ncORF-FT, 7B, 7B-base, 20B)
# on ncORF and CDS benchmarks, then aggregates results and generates figures.
#
# Usage:
#   export EVO2_BASE=/path/to/data/root
#   ./run_all_cds_ncorf_nll_figure.sh
#
# Requirements:
#   - BioNeMo environment activated (source activate_evo2_env.sh)
#   - Model checkpoints available under $EVO2_BASE/checkpoints/
#   - Benchmark JSONL files under $EVO2_BASE/baselines/
#   - Scripts in same directory as this script

export LC_ALL=C
export LANG=C

# Source BioNeMo environment (customize per your setup)
# source /path/to/activate_evo2_env.sh

export HF_ENDPOINT=${HF_ENDPOINT:-https://huggingface.co}
export EVO2_ATTENTION_BACKEND=${EVO2_ATTENTION_BACKEND:-unfused}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

BASE=${EVO2_BASE:-/autodl-fs/data/evo2-finetune}
NCORF_OUT=$BASE/baselines/ncorf_forward
CDS_OUT=$BASE/baselines/cds_forward
NCORF_BENCH=$NCORF_OUT/benchmark_test.jsonl
NCORF_SMOKE=$NCORF_OUT/benchmark_smoke4.jsonl
CDS_BENCH=$CDS_OUT/benchmark_test.jsonl
CDS_SMOKE=$CDS_OUT/benchmark_smoke4.jsonl
LOGDIR=$BASE/logs
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
TOOLS=$SCRIPT_DIR/benchmark_nll_tools.py
UV=${UV:-uv}
RUN_ID=all_nll_$(date +%Y%m%d_%H%M%S)
FIG_DIR=$BASE/baselines/${RUN_ID}_figure
REGISTRY=$FIG_DIR/run_registry.jsonl
LOG=$LOGDIR/run_all_cds_ncorf_nll_${RUN_ID}.log
mkdir -p "$FIG_DIR" "$LOGDIR"
exec > >(tee -a "$LOG") 2>&1

printf "LOG=%s\nRUN_ID=%s\nFIG_DIR=%s\nSTART %s\n" "$LOG" "$RUN_ID" "$FIG_DIR" "$(date -Is)"
nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv,noheader || true

# --- Helper functions ---

json_quote() {
  local s=${1//\\/\\\\}
  s=${s//\"/\\\"}
  s=${s//$'\n'/ }
  printf '"%s"' "$s"
}

register_run() {
  local model=$1 dataset=$2 run_dir=$3 status=$4 note=${5:-}
  printf '{"model":%s,"dataset":%s,"run_dir":%s,"status":%s,"note":%s}\n' \
    "$(json_quote "$model")" "$(json_quote "$dataset")" "$(json_quote "$run_dir")" \
    "$(json_quote "$status")" "$(json_quote "$note")" >> "$REGISTRY"
}

wait_for_gpu_free() {
  while true; do
    local pids
    pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | awk 'NF {print $1}' | paste -sd, - || true)
    if [[ -z "${pids:-}" ]]; then
      break
    fi
    echo "WAIT_GPU_BUSY $(date -Is) pids=$pids"
    sleep 300
  done
}

summary_ok() {
  [[ -s "$1/summary.json" && -s "$1/scores.csv" ]]
}

find_raw() {
  local repo=$1 file=$2
  find -L "${HF_HOME:-$HOME/.cache/huggingface}/hub/models--arcinstitute--${repo}/snapshots" -type f -name "$file" 2>/dev/null | sort | tail -1
}

prepare_config() {
  local cfg_dir=$1 model_size=$2
  local tokenizer=$3
  $SCRIPT_DIR/prepare_arc_evo2_run_config.py \
    --out-dir "$cfg_dir" \
    --model-size "$model_size" \
    --tokenizer-path "$tokenizer" \
    --seq-length 8192
}

# --- Raw checkpoint runner ---

run_raw_once() {
  local benchmark=$1 cfg_dir=$2 raw=$3 model_size=$4 out_root=$5 run_name=$6
  torchrun --nproc_per_node 1 \
    $SCRIPT_DIR/score_evo2_forward_baseline_arc_raw.py \
    --benchmark-jsonl "$benchmark" \
    --ckpt-dir "$cfg_dir" \
    --arc-ckpt-path "$raw" \
    --model-size "$model_size" \
    --seq-length 8192 \
    --output-root "$out_root/runs" \
    --run-name "$run_name" \
    --attention-backend unfused
}

# --- Chunked runner for large benchmarks ---

run_raw_chunked() {
  local dataset=$1 model_label=$2 model_size=$3 benchmark=$4 out_root=$5 run_name=$6 cfg_dir=$7 raw=$8 max_records=$9
  local chunk_root=$FIG_DIR/chunks/${dataset}_${model_size}_${run_name}
  echo "CHUNK_SPLIT_START $dataset $model_label $chunk_root $(date -Is)"
  "$UV" run --script "$TOOLS" split --benchmark-jsonl "$benchmark" --out-dir "$chunk_root" --max-records "$max_records" --max-groups 64
  local chunk_dirs=()
  local failed=0
  while IFS= read -r chunk; do
    local base_name chunk_run chunk_dir
    base_name=$(basename "$chunk" .jsonl)
    chunk_run=${run_name}_${base_name}
    chunk_dir=$out_root/runs/$chunk_run
    if summary_ok "$chunk_dir"; then
      echo "CHUNK_SKIP_EXISTING $chunk_run"
      chunk_dirs+=("$chunk_dir")
      continue
    fi
    echo "CHUNK_START $dataset $model_label $chunk_run $(date -Is)"
    wait_for_gpu_free
    set +e
    run_raw_once "$chunk" "$cfg_dir" "$raw" "$model_size" "$out_root" "$chunk_run"
    local rc=$?
    set -e
    if [[ "$rc" -eq 0 && -s "$chunk_dir/summary.json" ]]; then
      echo "CHUNK_DONE $dataset $model_label $chunk_run $(date -Is)"
      chunk_dirs+=("$chunk_dir")
    else
      echo "CHUNK_FAILED $dataset $model_label $chunk_run rc=$rc $(date -Is)"
      failed=1
      break
    fi
  done < "$chunk_root/chunks.txt"
  local merged_dir=$out_root/runs/$run_name
  if [[ "$failed" -eq 0 && "${#chunk_dirs[@]}" -gt 0 ]]; then
    "$UV" run --script "$TOOLS" merge \
      --output-dir "$merged_dir" \
      --run-name "$run_name" \
      --model "$model_label" \
      --dataset "$dataset" \
      --benchmark-jsonl "$benchmark" \
      --ckpt-dir "$cfg_dir" \
      --chunk-dirs "${chunk_dirs[@]}"
    register_run "$model_label" "$dataset" "$merged_dir" complete chunked
    echo "CHUNK_MERGE_DONE $dataset $model_label $run_name $(date -Is)"
    return 0
  fi
  register_run "$model_label" "$dataset" "$merged_dir" failed_chunked "see chunks under $chunk_root"
  return 1
}

# --- Full raw pipeline runner ---

run_raw_full() {
  local dataset=$1 model_label=$2 model_size=$3 repo=$4 file=$5 benchmark=$6 smoke=$7 out_root=$8 run_name=$9 do_smoke=${10:-1} max_records=${11:-128}
  local run_dir=$out_root/runs/$run_name
  if summary_ok "$run_dir"; then
    echo "SKIP_EXISTING $model_label $dataset $run_dir"
    register_run "$model_label" "$dataset" "$run_dir" complete existing
    return 0
  fi
  local raw cfg_dir
  raw=$(find_raw "$repo" "$file")
  if [[ -z "${raw:-}" || ! -f "$raw" ]]; then
    echo "MISSING_RAW $model_label repo=$repo file=$file"
    register_run "$model_label" "$dataset" "$run_dir" missing_raw "$repo/$file"
    return 1
  fi
  cfg_dir=$BASE/checkpoints/${model_size}_arc_raw_run_config
  echo "RAW $model_label $raw"
  stat -Lc "%n %s bytes" "$raw"
  prepare_config "$cfg_dir" "$model_size" "$BASE/bionemo-recipes/recipes/evo2_megatron/tokenizers/nucleotide_fast_tokenizer_256"

  if [[ "$do_smoke" == "1" ]]; then
    local smoke_run=${run_name}_smoke
    local smoke_dir=$out_root/runs/$smoke_run
    if ! summary_ok "$smoke_dir"; then
      echo "SMOKE_START $dataset $model_label $smoke_run $(date -Is)"
      wait_for_gpu_free
      set +e
      run_raw_once "$smoke" "$cfg_dir" "$raw" "$model_size" "$out_root" "$smoke_run"
      local smoke_rc=$?
      set -e
      if [[ "$smoke_rc" -ne 0 || ! -s "$smoke_dir/summary.json" ]]; then
        echo "SMOKE_FAILED $dataset $model_label $smoke_run rc=$smoke_rc $(date -Is)"
        register_run "$model_label" "$dataset" "$run_dir" failed_smoke "rc=$smoke_rc"
        return 1
      fi
      echo "SMOKE_DONE $dataset $model_label $smoke_run $(date -Is)"
    else
      echo "SMOKE_SKIP_EXISTING $dataset $model_label $smoke_run"
    fi
  fi

  echo "FULL_START $dataset $model_label $run_name $(date -Is)"
  wait_for_gpu_free
  set +e
  run_raw_once "$benchmark" "$cfg_dir" "$raw" "$model_size" "$out_root" "$run_name"
  local rc=$?
  set -e
  if [[ "$rc" -eq 0 && -s "$run_dir/summary.json" ]]; then
    echo "FULL_DONE $dataset $model_label $run_name $(date -Is)"
    register_run "$model_label" "$dataset" "$run_dir" complete full
    return 0
  fi
  echo "FULL_FAILED_TRY_CHUNK $dataset $model_label $run_name rc=$rc $(date -Is)"
  run_raw_chunked "$dataset" "$model_label" "$model_size" "$benchmark" "$out_root" "$run_name" "$cfg_dir" "$raw" "$max_records" || true
}

# --- Execution ---

# Register existing complete results
for entry in \
  "Evo2-1B base|ncORF|$NCORF_OUT/runs/evo2_1b_base_zeroshot_20260508_184224" \
  "Evo2-7B|ncORF|$NCORF_OUT/runs/evo2_7b_zeroshot_20260508_192853" \
  "Evo2-7B-base|ncORF|$NCORF_OUT/runs/evo2_7b_base_zeroshot_20260508_204529" \
  "Evo2-1B base|CDS|$CDS_OUT/runs/human_cds_evo2_1b_base_zeroshot_20260508_214351"; do
  IFS='|' read -r model dataset dir <<< "$entry"
  register_run "$model" "$dataset" "$dir" complete existing
done

# Wait for GPU before running new evaluations
wait_for_gpu_free

# Run remaining baselines
run_raw_full "CDS" "Evo2-7B" "evo2_7b" "evo2_7b" "evo2_7b.pt" "$CDS_BENCH" "$CDS_SMOKE" "$CDS_OUT" "human_cds_evo2_7b_full_${RUN_ID}" 0 256 || true
run_raw_full "CDS" "Evo2-7B-base" "evo2_7b_base" "evo2_7b_base" "evo2_7b_base.pt" "$CDS_BENCH" "$CDS_SMOKE" "$CDS_OUT" "human_cds_evo2_7b_base_full_${RUN_ID}" 1 256 || true
run_raw_full "ncORF" "Evo2-20B" "evo2_20b" "evo2_20b" "evo2_20b.pt" "$NCORF_BENCH" "$NCORF_SMOKE" "$NCORF_OUT" "evo2_20b_full_${RUN_ID}" 1 64 || true
run_raw_full "CDS" "Evo2-20B" "evo2_20b" "evo2_20b" "evo2_20b.pt" "$CDS_BENCH" "$CDS_SMOKE" "$CDS_OUT" "human_cds_evo2_20b_full_${RUN_ID}" 1 64 || true

# Aggregate completed runs and generate figures
"$UV" run --script "$TOOLS" aggregate --registry-json "$REGISTRY" --out-dir "$FIG_DIR"

echo "ARTIFACTS"
find "$FIG_DIR" -maxdepth 2 -type f -printf "%s %p\n" | sort -nr | head -50

echo "END $(date -Is)"
