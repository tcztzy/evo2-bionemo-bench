#!/usr/bin/env bash
set -euo pipefail
source /root/evo2-finetune-torch28-te211/activate_evo2_torch28_env.sh
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/autodl-fs/data/huggingface
export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=0
export EVO2_ATTENTION_BACKEND=unfused
export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false

BASE=/autodl-fs/data/evo2-finetune
BENCH=$BASE/baselines/ncorf_forward/benchmark_test.jsonl
SMOKE=$BASE/baselines/ncorf_forward/benchmark_smoke4.jsonl
TOKENIZER=$BASE/bionemo-recipes/recipes/evo2_megatron/tokenizers/nucleotide_fast_tokenizer_256
LOGDIR=$BASE/logs
mkdir -p "$LOGDIR"
LOG=$LOGDIR/run_evo2_7b_base_baseline_$(date +%Y%m%d_%H%M%S).log
exec > >(tee -a "$LOG") 2>&1

echo "LOG=$LOG"
echo "START $(date -Is)"
echo "HF_ENDPOINT=$HF_ENDPOINT"
echo "HF_HOME=$HF_HOME"
df -h / /autodl-fs/data

raw=$(find -L "$HF_HOME/hub/models--arcinstitute--evo2_7b_base/snapshots" -type f -name evo2_7b_base.pt 2>/dev/null | sort | tail -1)
if [[ -n "${raw:-}" && -f "$raw" ]]; then
  echo "DOWNLOAD_SKIP arcinstitute/evo2_7b_base already_present $raw $(date -Is)"
else
  echo "DOWNLOAD_START arcinstitute/evo2_7b_base $(date -Is)"
  hf download arcinstitute/evo2_7b_base --repo-type model --max-workers 2
  echo "DOWNLOAD_DONE arcinstitute/evo2_7b_base $(date -Is)"
  df -h /autodl-fs/data
  raw=$(find -L "$HF_HOME/hub/models--arcinstitute--evo2_7b_base/snapshots" -type f -name evo2_7b_base.pt | sort | tail -1)
fi
if [[ -z "${raw:-}" || ! -f "$raw" ]]; then
  echo "ERROR missing evo2_7b_base.pt under $HF_HOME/hub/models--arcinstitute--evo2_7b_base/snapshots"
  exit 2
fi
echo "RAW evo2_7b_base $raw"
stat -Lc "%n %s bytes" "$raw"

cfg_dir="$BASE/checkpoints/evo2_7b_base_arc_raw_run_config"
/autodl-fs/data/evo2-finetune/scripts/prepare_arc_evo2_run_config.py \
  --out-dir "$cfg_dir" \
  --model-size evo2_7b_base \
  --tokenizer-path "$TOKENIZER" \
  --seq-length 8192

wait_for_no_score() {
  while ps -eo pid,args | grep -E "score_evo2_forward_baseline|torchrun --nproc_per_node 1 /autodl-fs/data/evo2-finetune/scripts/score_evo2" | grep -v grep | grep -v "$$"; do
    echo "WAIT_GPU_BUSY $(date -Is)"
    sleep 30
  done
}

smoke_run="evo2_7b_base_arc_raw_smoke_$(date +%Y%m%d_%H%M%S)"
echo "SMOKE_START evo2_7b_base $smoke_run $(date -Is)"
wait_for_no_score
torchrun --nproc_per_node 1 \
  /autodl-fs/data/evo2-finetune/scripts/score_evo2_forward_baseline_arc_raw.py \
  --benchmark-jsonl "$SMOKE" \
  --ckpt-dir "$cfg_dir" \
  --arc-ckpt-path "$raw" \
  --model-size evo2_7b_base \
  --seq-length 8192 \
  --run-name "$smoke_run" \
  --attention-backend unfused
echo "SMOKE_DONE evo2_7b_base $smoke_run $(date -Is)"

full_run="evo2_7b_base_zeroshot_$(date +%Y%m%d_%H%M%S)"
echo "FULL_START evo2_7b_base $full_run $(date -Is)"
echo "$full_run" > "$BASE/baselines/ncorf_forward/latest_evo2_7b_base_run.txt"
wait_for_no_score
torchrun --nproc_per_node 1 \
  /autodl-fs/data/evo2-finetune/scripts/score_evo2_forward_baseline_arc_raw.py \
  --benchmark-jsonl "$BENCH" \
  --ckpt-dir "$cfg_dir" \
  --arc-ckpt-path "$raw" \
  --model-size evo2_7b_base \
  --seq-length 8192 \
  --run-name "$full_run" \
  --attention-backend unfused
echo "FULL_DONE evo2_7b_base $full_run $(date -Is)"
cat "$BASE/baselines/ncorf_forward/runs/$full_run/summary.json"
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader || true
df -h /autodl-fs/data
echo "END $(date -Is)"
