# Evo2 ncORF Muon/throughput scripts

Prepared only; not launched.

## Files

- `/root/evo2-finetune-torch28-te211/scripts/train_evo2_muon_backend_override.py`
  - Runtime wrapper around `bionemo.evo2.run.train`.
  - Preserves current attention override behavior.
  - Adds wrapper-only `--optimizer muon` and Muon hyperparameters.
  - Sets `cfg.optimizer=dist_muon`, `cfg.ddp.use_distributed_optimizer=False`, `overlap_param_gather=False`, `overlap_grad_reduce=False`.

- `/autodl-fs/data/evo2-finetune/scripts/run_ncorf_1b_muon_train.sh`
  - Full ncORF fine-tuning launcher with the same dataset/checkpoint/schedule defaults as current Adam run, except optimizer=Muon.
  - Waits for existing GPU jobs instead of stealing the GPU.

- `/autodl-fs/data/evo2-finetune/scripts/benchmark_ncorf_1b_configs.sh`
  - Short throughput benchmark matrix for seq length and batch size.
  - Defaults to Adam; set `OPTIMIZER=muon` to benchmark Muon.
  - Uses `EVO2_DISABLE_CHECKPOINT=1` and writes a TSV summary.

- `/autodl-fs/data/evo2-finetune/scripts/summarize_train_log.py`
  - Parses benchmark train logs into TSV rows.

## Later launch commands

Muon full run:

```bash
screen -dmS ncorf_1b_muon_$(date +%Y%m%d_%H%M%S) \
  /autodl-fs/data/evo2-finetune/scripts/run_ncorf_1b_muon_train.sh
```

Adam throughput benchmark:

```bash
/autodl-fs/data/evo2-finetune/scripts/benchmark_ncorf_1b_configs.sh
```

Muon throughput benchmark:

```bash
OPTIMIZER=muon /autodl-fs/data/evo2-finetune/scripts/benchmark_ncorf_1b_configs.sh
```

Custom small matrix example:

```bash
CONFIGS=$'2048 1 1\n4096 1 1\n4096 2 2' \
BENCH_MAX_STEPS=60 \
/autodl-fs/data/evo2-finetune/scripts/benchmark_ncorf_1b_configs.sh
```

## Notes

- Muon support was verified at import/config-source level only, not with a forward/backward run.
- `emerging_optimizers` is importable in the active env.
- Megatron-Core Muon explicitly rejects `use_distributed_optimizer=True`; the wrapper turns it off.
- Do not report Muon as validated until a small end-to-end smoke run completes.
