#!/usr/bin/env bash
set -euo pipefail

export LC_ALL=C
export LANG=C
export TOKENIZERS_PARALLELISM=false
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HOME=${HF_HOME:-/autodl-fs/data/huggingface}
export HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-1}
export EVO2_ATTENTION_BACKEND=${EVO2_ATTENTION_BACKEND:-unfused}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export TMPDIR=${TMPDIR:-/root/autodl-tmp/tmp}
export UV_CACHE_DIR=${UV_CACHE_DIR:-/root/autodl-tmp/uv-cache}
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-/root/autodl-tmp/pip-cache}
mkdir -p "$TMPDIR" "$UV_CACHE_DIR" "$PIP_CACHE_DIR"

source /root/evo2-finetune-torch28-te211/activate_evo2_torch28_env.sh

DATASET_CONFIG=/autodl-fs/data/evo2-finetune/dataset_config_ncorf_genomic4096_sliding8192.yaml
TRAIN_BIN=/autodl-fs/data/evo2-finetune/preprocessed/ncorf_genomic4096_sliding8192_stride4096_trainonly_nucleotide_fast_tokenizer_256_train.bin
TOKENIZER=/autodl-fs/data/bionemo-framework/bionemo-recipes/recipes/evo2_megatron/tokenizers/nucleotide_fast_tokenizer_256
FINETUNE_CKPT_DIR=/autodl-fs/data/evo2-finetune/checkpoints/evo2_1b_base_mbridge_v2
WRAPPER=/root/evo2-finetune-torch28-te211/scripts/train_evo2_muon_backend_override.py
RUN_ROOT=/autodl-fs/data/evo2-finetune/runs
EXPERIMENT_NAME=ncorf_1b_muon8192_genomic4096
SEQ_LENGTH=8192
GLOBAL_BATCH_SIZE=1
MICRO_BATCH_SIZE=1
LR=0.0003
MIN_LR=0.00003
WD=0.01
EVAL_INTERVAL=5000
EVAL_ITERS=20
LOG_INTERVAL=10
MOST_RECENT_K=1
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29920}
export MASTER_ADDR MASTER_PORT

TRAIN_BIN_BYTES=$(stat -Lc "%s" "$TRAIN_BIN")
MAX_STEPS=$(( TRAIN_BIN_BYTES / (SEQ_LENGTH + 1) ))
WARMUP_STEPS=$(( MAX_STEPS / 20 ))
if [ "$WARMUP_STEPS" -lt 1 ]; then WARMUP_STEPS=1; fi
CONSTANT_STEPS=0
DECAY_STEPS=$(( MAX_STEPS - WARMUP_STEPS - CONSTANT_STEPS ))
if [ "$DECAY_STEPS" -le 0 ]; then
  echo "ERROR invalid schedule: max=$MAX_STEPS warmup=$WARMUP_STEPS decay=$DECAY_STEPS" >&2
  exit 2
fi

for p in "$DATASET_CONFIG" "$TRAIN_BIN" "$TOKENIZER" "$FINETUNE_CKPT_DIR" "$WRAPPER"; do
  if [ ! -e "$p" ]; then
    echo "ERROR missing required path: $p" >&2
    exit 2
  fi
done

wait_for_gpu() {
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

run_train() {
  local result_dir=$1
  local experiment_name=$2
  local max_steps=$3
  local warmup_steps=$4
  local decay_steps=$5
  local eval_interval=$6
  local eval_iters=$7
  local most_recent_k=$8
  local log_interval=$9
  shift 9
  local extra_args=("$@")
  mkdir -p "$result_dir"
  local command_txt="$result_dir/command.txt"
  local log="$result_dir/train.log"
  local cmd=(
    "$WRAPPER"
    --optimizer muon
    --muon-momentum 0.95
    --muon-use-nesterov
    --muon-scale-mode spectral
    --muon-fp32-matmul-prec medium
    --muon-num-ns-steps 5
    --muon-tp-mode blockwise
    --model-size evo2_1b_base
    --dataset-config "$DATASET_CONFIG"
    --finetune-ckpt-dir "$FINETUNE_CKPT_DIR"
    --max-steps "$max_steps"
    --decay-steps "$decay_steps"
    --constant-steps 0
    --warmup-steps "$warmup_steps"
    --seq-length "$SEQ_LENGTH"
    --global-batch-size "$GLOBAL_BATCH_SIZE"
    --micro-batch-size "$MICRO_BATCH_SIZE"
    --lr "$LR"
    --min-lr "$MIN_LR"
    --wd "$WD"
    --hf-tokenizer-model-path "$TOKENIZER"
    --result-dir "$result_dir"
    --experiment-name "$experiment_name"
    --log-interval "$log_interval"
    --eval-interval "$eval_interval"
    --eval-iters "$eval_iters"
    --most-recent-k "$most_recent_k"
    --no-calculate-per-token-loss
    "${extra_args[@]}"
  )
  {
    echo "RUN_START $(date -Is)"
    echo "HOST $(hostname)"
    echo "RESULT_DIR $result_dir"
    echo "EXPERIMENT_NAME $experiment_name"
    echo "DATASET_CONFIG $DATASET_CONFIG"
    echo "TRAIN_BIN $TRAIN_BIN"
    echo "TRAIN_BIN_BYTES $TRAIN_BIN_BYTES"
    echo "SEQ_LENGTH $SEQ_LENGTH"
    echo "MAX_STEPS $max_steps"
    echo "WARMUP_STEPS $warmup_steps"
    echo "DECAY_STEPS $decay_steps"
    echo "EVAL_INTERVAL $eval_interval"
    echo "EVAL_ITERS $eval_iters"
    echo "OPTIMIZER muon"
    echo "MASTER_ADDR $MASTER_ADDR"
    echo "MASTER_PORT $MASTER_PORT"
    printf 'RUN_COMMAND '
    printf '%q ' "${cmd[@]}"
    printf '\n'
    df -h / /autodl-fs/data || true
    nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv,noheader || true
  } | tee "$command_txt" | tee -a "$log"
  set +e
  "${cmd[@]}" 2>&1 | tee -a "$log"
  local rc=${PIPESTATUS[0]}
  set -e
  return "$rc"
}

QUEUE_ROOT=$RUN_ROOT/${EXPERIMENT_NAME}_queued_$(date +%Y%m%d_%H%M%S)
mkdir -p "$QUEUE_ROOT" /autodl-fs/data/evo2-finetune/logs

echo "QUEUE_START $(date -Is)"
echo "QUEUE_ROOT $QUEUE_ROOT"
echo "DATASET windows train=18154 val=2220 test=2277 all_len=8192 no_padding=true stride=4096"
echo "Waiting for GPU before smoke..."
wait_for_gpu

SMOKE_DIR=$QUEUE_ROOT/smoke_3steps
export EVO2_DISABLE_CHECKPOINT=1
set +e
run_train "$SMOKE_DIR" "${EXPERIMENT_NAME}_smoke3" 3 1 2 100000 1 0 1
smoke_rc=$?
set -e
unset EVO2_DISABLE_CHECKPOINT
if [ "$smoke_rc" -ne 0 ]; then
  echo "SMOKE_FAILED rc=$smoke_rc $(date -Is)"
  exit "$smoke_rc"
fi
if ! grep -q "iteration.*3/.*3" "$SMOKE_DIR"/train.log 2>/dev/null; then
  echo "SMOKE_WARNING no explicit iteration-3 marker found; inspect $SMOKE_DIR/train.log"
fi
echo "SMOKE_DONE $(date -Is)"

# Another queued job may have grabbed the GPU while smoke was finalizing.
echo "Waiting for GPU before full run..."
wait_for_gpu
FULL_DIR=$RUN_ROOT/${EXPERIMENT_NAME}_$(date +%Y%m%d_%H%M%S)
run_train "$FULL_DIR" "$EXPERIMENT_NAME" "$MAX_STEPS" "$WARMUP_STEPS" "$DECAY_STEPS" "$EVAL_INTERVAL" "$EVAL_ITERS" "$MOST_RECENT_K" "$LOG_INTERVAL"
rc=$?
echo "FULL_EXIT rc=$rc $(date -Is) dir=$FULL_DIR"
exit "$rc"
