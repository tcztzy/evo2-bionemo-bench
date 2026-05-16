#!/usr/bin/env python3
"""Convert ArcInstitute Evo2 Vortex-format .pt checkpoints to BioNeMo MBridge.

BioNeMo's bundled evo2_convert_savanna_to_mbridge currently expects older
`sequential.*` Savanna keys. ArcInstitute/evo2_1b_base uses Vortex keys such as
`blocks.*`, `embedding_layer.weight`, and `norm.scale`. This shim maps Vortex
keys into the converter's expected intermediate form, then reuses BioNeMo's
packaging code so downstream predict/train paths stay official MBridge.
"""

import argparse
import logging
from pathlib import Path

import torch

from bionemo.evo2.utils.checkpoint.savanna_to_mbridge import (
    HYENA_MODEL_OPTIONS,
    MIXED_PRECISION_RECIPES,
    package_mbridge_checkpoint,
    savanna_to_mbridge_state_dict,
)


def _require(sd: dict, key: str) -> torch.Tensor:
    if key not in sd:
        raise KeyError(f"missing required Arc/Vortex checkpoint key: {key}")
    return sd[key]


def _invert_log_poles(log_poles: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return MBridge p/gamma whose product exactly reconstructs Vortex log_poles.

    MBridge computes glogp = -exp(p) * exp(gamma), then Vortex stores this as
    `filter.log_poles[..., None]`. The factorization is non-unique. gamma=0 and
    p=log(-log_poles) preserves inference exactly.
    """
    logp = log_poles.to(torch.float32)
    if logp.dim() == 3 and logp.shape[-1] == 1:
        logp = logp.squeeze(-1)
    if torch.any(logp >= 0):
        bad = int(torch.count_nonzero(logp >= 0).item())
        raise ValueError(f"expected negative log_poles; found {bad} non-negative entries")
    p = torch.log(torch.clamp(-logp, min=1e-30))
    gamma = torch.zeros_like(p)
    return p, gamma


def arc_vortex_to_sequential(sd: dict[str, torch.Tensor], pattern: str) -> dict[str, torch.Tensor]:
    seq: dict[str, torch.Tensor] = {}
    seq["sequential.0.word_embeddings.weight"] = _require(sd, "embedding_layer.weight")
    seq[f"sequential.{len(pattern) + 3}.norm.weight"] = _require(sd, "norm.scale")

    for i, symbol in enumerate(pattern):
        bp = f"blocks.{i}"
        sp = f"sequential.{i + 2}"

        seq[f"{sp}.input_layernorm.weight"] = _require(sd, f"{bp}.pre_norm.scale")
        seq[f"{sp}.pre_mlp_layernorm.weight"] = _require(sd, f"{bp}.post_norm.scale")
        seq[f"{sp}.mlp.w1.weight"] = _require(sd, f"{bp}.mlp.l1.weight")
        seq[f"{sp}.mlp.w2.weight"] = _require(sd, f"{bp}.mlp.l2.weight")
        seq[f"{sp}.mlp.w3.weight"] = _require(sd, f"{bp}.mlp.l3.weight")

        if symbol == "*":
            seq[f"{sp}.mixer.dense_projection.weight"] = _require(sd, f"{bp}.inner_mha_cls.Wqkv.weight")
            seq[f"{sp}.mixer.dense.weight"] = _require(sd, f"{bp}.inner_mha_cls.out_proj.weight")
            seq[f"{sp}.mixer.dense.bias"] = _require(sd, f"{bp}.inner_mha_cls.out_proj.bias")
            continue

        seq[f"{sp}.mixer.dense_projection.weight"] = _require(sd, f"{bp}.projections.weight")
        short_filter = _require(sd, f"{bp}.filter.short_filter_weight")
        if short_filter.dim() == 3 and short_filter.shape[1] == 1:
            short_filter = short_filter.squeeze(1)
        seq[f"{sp}.mixer.hyena_proj_conv.short_conv_weight"] = short_filter
        seq[f"{sp}.mixer.dense.weight"] = _require(sd, f"{bp}.out_filter_dense.weight")
        seq[f"{sp}.mixer.dense.bias"] = _require(sd, f"{bp}.out_filter_dense.bias")

        if symbol == "S":
            seq[f"{sp}.mixer.mixer.short_conv.short_conv_weight"] = _require(sd, f"{bp}.filter.h")
        elif symbol == "D":
            seq[f"{sp}.mixer.mixer.conv_bias"] = _require(sd, f"{bp}.filter.D")
            h = _require(sd, f"{bp}.filter.h")
            if h.dim() == 3 and h.shape[1] == 1:
                h = h.squeeze(1)
            seq[f"{sp}.mixer.mixer.filter.h"] = h
            seq[f"{sp}.mixer.mixer.filter.decay"] = torch.ones_like(h)
        elif symbol == "H":
            seq[f"{sp}.mixer.mixer.conv_bias"] = _require(sd, f"{bp}.filter.D")
            p, gamma = _invert_log_poles(_require(sd, f"{bp}.filter.log_poles"))
            seq[f"{sp}.mixer.mixer.filter.p"] = p
            seq[f"{sp}.mixer.mixer.filter.gamma"] = gamma
            seq[f"{sp}.mixer.mixer.filter.R"] = _require(sd, f"{bp}.filter.residues").to(torch.float32)
        else:
            raise ValueError(f"unsupported pattern symbol {symbol!r} at layer {i}")

    return seq


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arc-ckpt-path", type=Path, required=True)
    parser.add_argument("--mbridge-ckpt-dir", type=Path, required=True)
    parser.add_argument("--model-size", choices=sorted(HYENA_MODEL_OPTIONS), required=True)
    parser.add_argument("--tokenizer-path", type=Path, required=True)
    parser.add_argument("--seq-length", type=int, default=None)
    parser.add_argument("--no-te", action="store_true")
    parser.add_argument("--mixed-precision-recipe", choices=list(MIXED_PRECISION_RECIPES), default="bf16_mixed")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)
    provider_cls = HYENA_MODEL_OPTIONS[args.model_size]
    provider_kwargs = {"seq_length": args.seq_length} if args.seq_length is not None else {}
    model_provider = provider_cls(**provider_kwargs)
    pattern = model_provider.hybrid_override_pattern

    logging.info("Loading Arc/Vortex checkpoint from %s", args.arc_ckpt_path)
    arc_sd = torch.load(args.arc_ckpt_path, map_location="cpu", weights_only=False, mmap=True)
    if "module" in arc_sd:
        arc_sd = arc_sd["module"]
    logging.info("Loaded %d Arc/Vortex keys; pattern=%s", len(arc_sd), pattern)

    seq_sd = arc_vortex_to_sequential(arc_sd, pattern)
    del arc_sd
    logging.info("Built %d sequential intermediate keys", len(seq_sd))

    medium_conv_len = getattr(model_provider, "hyena_medium_conv_len", 128)
    params_dtype = getattr(model_provider, "params_dtype", torch.bfloat16)
    mbridge_sd = savanna_to_mbridge_state_dict(
        seq_sd,
        pattern,
        te_enabled=not args.no_te,
        medium_conv_len=medium_conv_len,
        params_dtype=params_dtype,
    )
    del seq_sd
    logging.info("Converted %d MBridge keys", len(mbridge_sd))

    result = package_mbridge_checkpoint(
        mbridge_sd,
        args.mbridge_ckpt_dir,
        model_provider,
        args.tokenizer_path,
        args.mixed_precision_recipe,
    )
    logging.info("MBridge checkpoint saved to %s", result)


if __name__ == "__main__":
    main()
