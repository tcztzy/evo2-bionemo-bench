#!/usr/bin/env bash
set -euo pipefail

# Short throughput/sizing benchmark for Evo2 1B ncORF fine-tuning.
# This script is prepared for later execution; it does not run unless invoked.
# Defaults benchmark Adam. Set OPTIMIZER=muon to benchmark the Muon wrapper.

export LC_ALL=C
export LANG=C
export TOKENIZERS_PARALLELISM=false
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HOME=${HF_HOME:-/autodl-fs/data/huggingface}
export HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-1}
export EVO2_ATTENTION_BACKEND=${EVO2_ATTENTION_BACKEND:-unfused}
export EVO2_DISABLE_CHECKPOINT=${EVO2_DISABLE_CHECKPOINT:-1}
export TMPDIR=${TMPDIR:-/root/autodl-tmp/tmp}
export UV_CACHE_DIR=${UV_CACHE_DIR:-/root/autodl-tmp/uv-cache}
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-/root/autodl-tmp/pip-cache}
mkdir -p "$TMPDIR" "$UV_CACHE_DIR" "$PIP_CACHE_DIR"

source /root/evo2-finetune-torch28-te211/activate_evo2_torch28_env.sh

DATASET_CONFIG=${DATASET_CONFIG:-/autodl-fs/data/evo2-finetune/dataset_config_ncorf.yaml}
TOKENIZER=${TOKENIZER:-/autodl-fs/data/bionemo-framework/bionemo-recipes/recipes/evo2_megatron/tokenizers/nucleotide_fast_tokenizer_256}
FINETUNE_CKPT_DIR=${FINETUNE_CKPT_DIR:-/autodl-fs/data/evo2-finetune/checkpoints/evo2_1b_base_mbridge_v2}
OPTIMIZER=${OPTIMIZER:-adam}
BENCH_MAX_STEPS=${BENCH_MAX_STEPS:-60}
BENCH_WARMUP_STEPS=${BENCH_WARMUP_STEPS:-5}
BENCH_DECAY_STEPS=${BENCH_DECAY_STEPS:-$(( BENCH_MAX_STEPS - BENCH_WARMUP_STEPS ))}
BENCH_EVAL_INTERVAL=${BENCH_EVAL_INTERVAL:-100000}
BENCH_EVAL_ITERS=${BENCH_EVAL_ITERS:-1}
LOG_INTERVAL=${LOG_INTERVAL:-1}
LR=${LR:-0.0003}
MIN_LR=${MIN_LR:-0.00003}
WD=${WD:-0.01}
PER_CONFIG_TIMEOUT=${PER_CONFIG_TIMEOUT:-1200}
WAIT_FOR_GPU=${WAIT_FOR_GPU:-1}
RUN_ROOT=${RUN_ROOT:-/autodl-fs/data/evo2-finetune/runs/benchmarks}
BENCH_NAME=${BENCH_NAME:-ncorf_1b_throughput}
SUMMARY_TSV=${SUMMARY_TSV:-$RUN_ROOT/${BENCH_NAME}_${OPTIMIZER}_summary.tsv}
PARSER=/autodl-fs/data/evo2-finetune/scripts/summarize_train_log.py

if [ "$BENCH_DECAY_STEPS" -le 0 ]; then
  echo "ERROR invalid benchmark schedule: max=$BENCH_MAX_STEPS warmup=$BENCH_WARMUP_STEPS decay=$BENCH_DECAY_STEPS" >&2
  exit 2
fi

case "$OPTIMIZER" in
  adam)
    WRAPPER=${WRAPPER:-/root/evo2-finetune-torch28-te211/scripts/train_evo2_backend_override.py}
    optimizer_args=()
    ;;
  muon)
    WRAPPER=${WRAPPER:-/root/evo2-finetune-torch28-te211/scripts/train_evo2_muon_backend_override.py}
    MUON_MOMENTUM=${MUON_MOMENTUM:-0.95}
    MUON_SCALE_MODE=${MUON_SCALE_MODE:-spectral}
    MUON_FP32_MATMUL_PREC=${MUON_FP32_MATMUL_PREC:-medium}
    MUON_NUM_NS_STEPS=${MUON_NUM_NS_STEPS:-5}
    MUON_TP_MODE=${MUON_TP_MODE:-blockwise}
    MUON_USE_NESTEROV=${MUON_USE_NESTEROV:-1}
    muon_nesterov_arg=--muon-use-nesterov
    if [ "$MUON_USE_NESTEROV" = "0" ] || [ "$MUON_USE_NESTEROV" = "false" ]; then
      muon_nesterov_arg=--no-muon-use-nesterov
    fi
    optimizer_args=(
      --optimizer muon
      --muon-momentum "$MUON_MOMENTUM"
      "$muon_nesterov_arg"
      --muon-scale-mode "$MUON_SCALE_MODE"
      --muon-fp32-matmul-prec "$MUON_FP32_MATMUL_PREC"
      --muon-num-ns-steps "$MUON_NUM_NS_STEPS"
      --muon-tp-mode "$MUON_TP_MODE"
    )
    ;;
  *)
    echo "ERROR OPTIMIZER must be adam or muon, got: $OPTIMIZER" >&2
    exit 2
    ;;
esac

for p in "$DATASET_CONFIG" "$TOKENIZER" "$FINETUNE_CKPT_DIR" "$WRAPPER" "$PARSER"; do
  if [ ! -e "$p" ]; then
    echo "ERROR missing required path: $p" >&2
    exit 2
  fi
done

mkdir -p "$RUN_ROOT"
BASE_MASTER_PORT=${BASE_MASTER_PORT:-29600}
case_idx=0

if [ -n "${CONFIGS:-}" ]; then
  mapfile -t configs <<< "$CONFIGS"
else
  configs=(
    "512 1 1"
    "1024 1 1"
    "2048 1 1"
    "4096 1 1"
    "8192 1 1"
    "2048 2 2"
    "4096 2 2"
    "8192 2 2"
  )
fi

wait_for_gpu() {
  if [ "$WAIT_FOR_GPU" != "1" ]; then
    return 0
  fi
  while true; do
    gpu_pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | awk 'NF {print $1}' | paste -sd, - || true)
    if [ -z "$gpu_pids" ]; then
      break
    fi
    echo "WAIT_GPU_BUSY $(date -Is) pids=$gpu_pids"
    ps -o pid,etime,pcpu,pmem,args -p "${gpu_pids//,/ }" || true
    sleep 60
  done
}

echo "BENCH_START $(date -Is) optimizer=$OPTIMIZER summary=$SUMMARY_TSV"
echo "CONFIGS"
printf '  %s\n' "${configs[@]}"

for cfg in "${configs[@]}"; do
  read -r SEQ_LENGTH MICRO_BATCH_SIZE GLOBAL_BATCH_SIZE <<< "$cfg"
  if [ -z "${SEQ_LENGTH:-}" ] || [ -z "${MICRO_BATCH_SIZE:-}" ] || [ -z "${GLOBAL_BATCH_SIZE:-}" ]; then
    echo "SKIP malformed config: $cfg" >&2
    continue
  fi

  wait_for_gpu

  export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
  export MASTER_PORT=$(( BASE_MASTER_PORT + case_idx ))
  case_idx=$(( case_idx + 1 ))

  label="sl${SEQ_LENGTH}_mbs${MICRO_BATCH_SIZE}_gbs${GLOBAL_BATCH_SIZE}"
  result_dir="$RUN_ROOT/${BENCH_NAME}_${OPTIMIZER}_${label}_$(date +%Y%m%d_%H%M%S)"
  mkdir -p "$result_dir"
  log="$result_dir/train.log"

  cmd=(
    "$WRAPPER"
    "${optimizer_args[@]}"
    --model-size evo2_1b_base
    --dataset-config "$DATASET_CONFIG"
    --finetune-ckpt-dir "$FINETUNE_CKPT_DIR"
    --max-steps "$BENCH_MAX_STEPS"
    --decay-steps "$BENCH_DECAY_STEPS"
    --constant-steps 0
    --warmup-steps "$BENCH_WARMUP_STEPS"
    --seq-length "$SEQ_LENGTH"
    --global-batch-size "$GLOBAL_BATCH_SIZE"
    --micro-batch-size "$MICRO_BATCH_SIZE"
    --lr "$LR"
    --min-lr "$MIN_LR"
    --wd "$WD"
    --hf-tokenizer-model-path "$TOKENIZER"
    --result-dir "$result_dir"
    --experiment-name "${BENCH_NAME}_${OPTIMIZER}_${label}"
    --log-interval "$LOG_INTERVAL"
    --eval-interval "$BENCH_EVAL_INTERVAL"
    --eval-iters "$BENCH_EVAL_ITERS"
    --most-recent-k 0
    --no-calculate-per-token-loss
    --no-activation-checkpointing
  )

  {
    echo "BENCH_CASE_START $(date -Is) label=$label optimizer=$OPTIMIZER master_port=$MASTER_PORT"
    printf 'RUN_COMMAND '
    printf '%q ' "${cmd[@]}"
    printf '\n'
  } | tee "$result_dir/command.txt"

  set +e
  timeout "$PER_CONFIG_TIMEOUT" "${cmd[@]}" > "$log" 2>&1
  rc=$?
  set -e

  echo "BENCH_CASE_EXIT $(date -Is) label=$label rc=$rc log=$log"
  "$VIRTUAL_ENV/bin/python" "$PARSER" \
    --log "$log" \
    --summary-tsv "$SUMMARY_TSV" \
    --label "$label" \
    --optimizer "$OPTIMIZER" \
    --seq-length "$SEQ_LENGTH" \
    --micro-batch-size "$MICRO_BATCH_SIZE" \
    --global-batch-size "$GLOBAL_BATCH_SIZE" \
    --max-steps "$BENCH_MAX_STEPS" \
    --rc "$rc" \
    --result-dir "$result_dir" || true

done

echo "BENCH_DONE $(date -Is) summary=$SUMMARY_TSV"
