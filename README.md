# Evo2 BioNeMo Benchmark Suite

Scalable evaluation harness for [Evo2](https://arcinstitute.org/news/blog/evo2) genomic language models using **NVIDIA BioNeMo** on GPU infrastructure. Benchmarks model quality (NLL, perplexity, AUC) across genomic sequence variants (ncORF, CDS, shuffled controls) at scales from 1B to 20B parameters.

Built for **NVIDIA H800/A800 GPUs** on cloud GPU instances (AutoDL/Seacloud), using `torchrun` for distributed evaluation and Megatron-Core for model parallelism.

## Key Features

- **Multi-model benchmark pipeline** — evaluates Evo2-1B base, 1B fine-tuned, 7B, 7B-base, and 20B on the same benchmark sets
- **Smoke-gated testing** — fast 4-record smoke test gates each run before committing to full evaluation
- **Chunked processing** — automatically splits large benchmarks (2000+ records) into GPU-memory-sized chunks with merge aggregation
- **BioNeMo integration** — uses `bionemo.evo2.run.predict` for inference evaluation and `bionemo.evo2.models` for model loading
- **Publication-quality figures** — generates scatter plots, delta distributions, and metrics dashboards comparing per-model and per-dataset performance
- **AUC-based discrimination analysis** — evaluates how well each model separates actual sequences from composition-matched shuffled controls
- **GPU resource scheduling** — `wait_for_gpu_free` coordinating single-GPU job queue without preemption

## Pipeline Overview

```
benchmark JSONL
    │
    ├── smoke (4 records) ─── fast quality gate ───► fail fast
    │
    └── full run ─── if too large ───► chunked split
                                              │
                                    torchrun per chunk (1 GPU)
                                              │
                                    merge + aggregate
                                              │
                                    metrics + figures
```

## Scripts

| Script | Purpose |
|---|---|
| `score_evo2_forward_baseline_arc_raw.py` | Evaluate raw ARC checkpoint via `bionemo.evo2.run.predict` |
| `score_evo2_forward_baseline.py` | Evaluate Megatron-bridge checkpoint |
| `benchmark_nll_tools.py` | Split, merge, aggregate, and plot benchmark results |
| `prepare_arc_evo2_run_config.py` | Generate run_config.yaml for a given model size |
| `prepare_evo2_baseline_benchmark.py` | Prepare benchmark JSONL from FASTA + control sequences |
| `prepare_ncorf_data.py` | Extract ncORF sequences for benchmark construction |
| `prepare_cds_forward_benchmark.py` | Prepare CDS forward-strand benchmark |

### Shell Orchestration

| Script | Purpose |
|---|---|
| `run_all_cds_ncorf_nll_figure.sh` | Full pipeline: run all models on ncORF + CDS, aggregate, and plot |
| `run_ncorf_1b_full_train.sh` | Full fine-tuning launcher for Evo2-1B on ncORF |
| `run_ncorf_1b_muon_train.sh` | Fine-tuning with Muon optimizer |
| `run_evo2_7b_20b_baselines.sh` | Baseline runs for 7B and 20B models |
| `benchmark_ncorf_1b_configs.sh` | Throughput benchmark matrix (seq length × batch size) |

## Requirements

- **Hardware**: NVIDIA GPU with ≥80 GB VRAM (H800/A800 recommended for 20B)
- **Software**: BioNeMo framework (≥2.x), PyTorch, Megatron-Core, Transformer Engine
- **Environment**: Linux with CUDA 12.x, `torchrun` for distributed launcher

BioNeMo installation: https://docs.nvidia.com/bionemo-framework/stable/
Evo2 model weights: https://huggingface.co/arcinstitute

## Quick Start

```bash
# Prepare benchmark dataset
python scripts/prepare_evo2_baseline_benchmark.py \
    --fasta-path demo-data/sample_seqs.fa \
    --output demo-data/sample_benchmark.jsonl

# Generate run config for model size
python scripts/prepare_arc_evo2_run_config.py \
    --model-size evo2_1b \
    --tokenizer-path /path/to/nucleotide_fast_tokenizer_256 \
    --seq-length 8192 \
    --out-dir ./run_config

# Run smoke test
torchrun --nproc_per_node 1 \
    scripts/score_evo2_forward_baseline_arc_raw.py \
    --benchmark-jsonl demo-data/sample_benchmark.jsonl \
    --ckpt-dir ./run_config \
    --model-size evo2_1b \
    --seq-length 8192 \
    --output-root ./runs \
    --run-name smoke_test
```

## Repository Structure

```
evo2-bionemo-bench/
├── scripts/           # Python evaluation + shell orchestration scripts
├── configs/           # Example preprocess and dataset configs
├── demo-data/         # Sample benchmark input files (small subset)
├── figures/           # Generated metric dashboards and comparison plots
└── pyproject.toml     # Project metadata
```

## License

MIT
