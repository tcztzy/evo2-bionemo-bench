#!/usr/bin/env python
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from bionemo.evo2.models.evo2_provider import MODEL_OPTIONS
from bionemo.evo2.run import train as train_mod

WRAPPER = Path("/root/evo2-finetune-torch28-te211/scripts/train_evo2_muon_backend_override.py")
spec = importlib.util.spec_from_file_location("train_evo2_muon_backend_override", WRAPPER)
if spec is None or spec.loader is None:
    raise SystemExit(f"cannot import wrapper: {WRAPPER}")
wrapper = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = wrapper
spec.loader.exec_module(wrapper)

kwargs = {
    "model_provider": MODEL_OPTIONS["evo2_1b_base"],
    "mock": True,
    "train_iters": 2,
    "global_batch_size": 1,
    "micro_batch_size": 1,
    "seq_length": 512,
    "lr": 3e-4,
    "min_lr": 3e-5,
    "lr_warmup_iters": 1,
    "hf_tokenizer_model_or_path": "/autodl-fs/data/bionemo-framework/bionemo-recipes/recipes/evo2_megatron/tokenizers/nucleotide_fast_tokenizer_256",
}
cfg = train_mod.pretrain_config(**kwargs)
changes: list[str] = []
wrapper._apply_muon_optimizer(
    cfg,
    kwargs,
    wrapper.WrapperArgs(
        optimizer="muon",
        muon_momentum=0.95,
        muon_use_nesterov=True,
        muon_scale_mode="spectral",
        muon_fp32_matmul_prec="medium",
        muon_num_ns_steps=5,
        muon_tp_mode="blockwise",
        muon_extra_scale_factor=None,
        muon_split_qkv=None,
    ),
    changes,
)
print("optimizer", cfg.optimizer.optimizer)
print("opt_use_distributed_optimizer", cfg.optimizer.use_distributed_optimizer)
print("ddp_use_distributed_optimizer", cfg.ddp.use_distributed_optimizer)
print("ddp_overlap_param_gather", cfg.ddp.overlap_param_gather)
print("ddp_overlap_grad_reduce", cfg.ddp.overlap_grad_reduce)
print("muon_momentum", cfg.optimizer.muon_momentum)
print("muon_use_nesterov", cfg.optimizer.muon_use_nesterov)
print("changes", "; ".join(changes))
assert cfg.optimizer.optimizer == "dist_muon"
assert cfg.optimizer.use_distributed_optimizer is False
assert cfg.ddp.use_distributed_optimizer is False
assert cfg.ddp.overlap_param_gather is False
assert cfg.ddp.overlap_grad_reduce is False
