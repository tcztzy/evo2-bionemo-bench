#!/usr/bin/env bash
set -euo pipefail

export LC_ALL=C
export LANG=C
export TOKENIZERS_PARALLELISM=false
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HOME=${HF_HOME:-/autodl-fs/data/huggingface}
export HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-1}
export EVO2_ATTENTION_BACKEND=${EVO2_ATTENTION_BACKEND:-unfused}
export TMPDIR=${TMPDIR:-/root/autodl-tmp/tmp}
export UV_CACHE_DIR=${UV_CACHE_DIR:-/root/autodl-tmp/uv-cache}
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-/root/autodl-tmp/pip-cache}
mkdir -p "$TMPDIR" "$UV_CACHE_DIR" "$PIP_CACHE_DIR"

source /root/evo2-finetune-torch28-te211/activate_evo2_torch28_env.sh

DATASET_CONFIG=${DATASET_CONFIG:-/autodl-fs/data/evo2-finetune/dataset_config_ncorf.yaml}
TRAIN_BIN=${TRAIN_BIN:-/autodl-fs/data/evo2-finetune/preprocessed/ncorf_splice_context_1000bp_nucleotide_fast_tokenizer_256_train.bin}
TOKENIZER=${TOKENIZER:-/autodl-fs/data/bionemo-framework/bionemo-recipes/recipes/evo2_megatron/tokenizers/nucleotide_fast_tokenizer_256}
FINETUNE_CKPT_DIR=${FINETUNE_CKPT_DIR:-/autodl-fs/data/evo2-finetune/checkpoints/evo2_1b_base_mbridge_v2}
WRAPPER=${WRAPPER:-/root/evo2-finetune-torch28-te211/scripts/train_evo2_backend_override.py}

SEQ_LENGTH=${SEQ_LENGTH:-512}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-1}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
TRAIN_BIN_BYTES=$(stat -Lc "%s" "$TRAIN_BIN")
DEFAULT_MAX_STEPS=$(( TRAIN_BIN_BYTES / (SEQ_LENGTH + 1) ))
MAX_STEPS=${MAX_STEPS:-$DEFAULT_MAX_STEPS}
WARMUP_STEPS=${WARMUP_STEPS:-$(( MAX_STEPS / 20 ))}
if [ "$WARMUP_STEPS" -lt 1 ]; then WARMUP_STEPS=1; fi
CONSTANT_STEPS=${CONSTANT_STEPS:-0}
DECAY_STEPS=${DECAY_STEPS:-$(( MAX_STEPS - WARMUP_STEPS - CONSTANT_STEPS ))}
EVAL_INTERVAL=${EVAL_INTERVAL:-5000}
EVAL_ITERS=${EVAL_ITERS:-20}
LOG_INTERVAL=${LOG_INTERVAL:-10}
MOST_RECENT_K=${MOST_RECENT_K:-1}
LR=${LR:-0.0003}
MIN_LR=${MIN_LR:-0.00003}

if [ "$DECAY_STEPS" -le 0 ]; then
  echo "ERROR invalid schedule: max=$MAX_STEPS warmup=$WARMUP_STEPS constant=$CONSTANT_STEPS decay=$DECAY_STEPS" >&2
  exit 2
fi

for p in "$DATASET_CONFIG" "$TRAIN_BIN" "$TOKENIZER" "$FINETUNE_CKPT_DIR" "$WRAPPER"; do
  if [ ! -e "$p" ]; then
    echo "ERROR missing required path: $p" >&2
    exit 2
  fi
done

RUN_ROOT=${RUN_ROOT:-/autodl-fs/data/evo2-finetune/runs}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-ncorf_1b_full}
if [ -z "${RESULT_DIR:-}" ]; then
  RESULT_DIR="$RUN_ROOT/${EXPERIMENT_NAME}_$(date +%Y%m%d_%H%M%S)"
fi
mkdir -p "$RESULT_DIR" /autodl-fs/data/evo2-finetune/logs
LOG="$RESULT_DIR/train.log"
COMMAND_TXT="$RESULT_DIR/command.txt"
RUN_INFO="$RESULT_DIR/run_info.txt"

exec > >(tee -a "$LOG") 2>&1

echo "RUN_START $(date -Is)"
echo "HOST $(hostname)"
echo "RESULT_DIR $RESULT_DIR"
echo "EXPERIMENT_NAME $EXPERIMENT_NAME"
echo "DATASET_CONFIG $DATASET_CONFIG"
echo "FINETUNE_CKPT_DIR $FINETUNE_CKPT_DIR"
echo "TRAIN_BIN_BYTES $TRAIN_BIN_BYTES"
echo "SEQ_LENGTH $SEQ_LENGTH"
echo "MAX_STEPS $MAX_STEPS"
echo "WARMUP_STEPS $WARMUP_STEPS"
echo "CONSTANT_STEPS $CONSTANT_STEPS"
echo "DECAY_STEPS $DECAY_STEPS"
echo "EVAL_INTERVAL $EVAL_INTERVAL"
echo "EVAL_ITERS $EVAL_ITERS"
echo "LR $LR"
echo "MIN_LR $MIN_LR"
echo "EVO2_ATTENTION_BACKEND $EVO2_ATTENTION_BACKEND"
echo "HF_HOME $HF_HOME"
df -h / /autodl-fs/data || true
nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv,noheader || true

# Do not steal the GPU from an already-running compute job. Downloads do not register here.
while true; do
  gpu_pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | awk 'NF {print $1}' | paste -sd, - || true)
  if [ -z "$gpu_pids" ]; then
    break
  fi
  echo "WAIT_GPU_BUSY $(date -Is) pids=$gpu_pids"
  ps -o pid,etime,pcpu,pmem,args -p "${gpu_pids//,/ }" || true
  sleep 60
done

cmd=(
  "$WRAPPER"
  --model-size evo2_1b_base
  --dataset-config "$DATASET_CONFIG"
  --finetune-ckpt-dir "$FINETUNE_CKPT_DIR"
  --max-steps "$MAX_STEPS"
  --decay-steps "$DECAY_STEPS"
  --constant-steps "$CONSTANT_STEPS"
  --warmup-steps "$WARMUP_STEPS"
  --seq-length "$SEQ_LENGTH"
  --global-batch-size "$GLOBAL_BATCH_SIZE"
  --micro-batch-size "$MICRO_BATCH_SIZE"
  --lr "$LR"
  --min-lr "$MIN_LR"
  --hf-tokenizer-model-path "$TOKENIZER"
  --result-dir "$RESULT_DIR"
  --experiment-name "$EXPERIMENT_NAME"
  --log-interval "$LOG_INTERVAL"
  --eval-interval "$EVAL_INTERVAL"
  --eval-iters "$EVAL_ITERS"
  --most-recent-k "$MOST_RECENT_K"
  --no-calculate-per-token-loss
  --no-activation-checkpointing
)
{
  printf 'RUN_COMMAND '
  printf '%q ' "${cmd[@]}"
  printf '\n'
} | tee "$COMMAND_TXT"
cp "$COMMAND_TXT" "$RUN_INFO"

echo "TRAIN_EXEC $(date -Is)"
set +e
"${cmd[@]}"
rc=$?
set -e
echo "TRAIN_EXIT rc=$rc $(date -Is)"
df -h / /autodl-fs/data || true
exit "$rc"
