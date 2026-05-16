#!/usr/bin/env python3
"""Create a lightweight run_config-only checkpoint dir for Arc raw Evo2 scoring."""

import argparse
from pathlib import Path

from bionemo.evo2.utils.checkpoint.savanna_to_mbridge import HYENA_MODEL_OPTIONS, MIXED_PRECISION_RECIPES, pretrain_config
from megatron.bridge.training.tokenizers.tokenizer import build_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-size", choices=sorted(HYENA_MODEL_OPTIONS), required=True)
    parser.add_argument("--tokenizer-path", type=Path, required=True)
    parser.add_argument("--seq-length", type=int, default=None)
    parser.add_argument("--mixed-precision-recipe", choices=list(MIXED_PRECISION_RECIPES), default="bf16_mixed")
    args = parser.parse_args()

    provider_kwargs = {"seq_length": args.seq_length} if args.seq_length is not None else {}
    model_provider = HYENA_MODEL_OPTIONS[args.model_size](**provider_kwargs)
    config_container = pretrain_config(
        precision_config=args.mixed_precision_recipe,
        hf_tokenizer_model_or_path=args.tokenizer_path,
        mock=True,
    )
    tokenizer = build_tokenizer(config_container.tokenizer)
    model_provider.vocab_size = tokenizer.vocab_size
    config_container.model = model_provider
    args.out_dir.mkdir(parents=True, exist_ok=True)
    config_container.to_yaml(str(args.out_dir / "run_config.yaml"))
    print(args.out_dir / "run_config.yaml")


if __name__ == "__main__":
    main()
