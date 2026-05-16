#!/usr/bin/env python3
"""Run and collate Evo2 forward NLL baseline on a frozen ncORF benchmark.

This script intentionally reuses BioNeMo's bionemo.evo2.run.predict path so model
loading stays identical to the official inference implementation. It requests
per-token log-probabilities, then aggregates them over benchmark-defined score
regions (ORF body by default).

Typical usage after GPU device nodes are visible:

  source /root/evo2-finetune-torch28-te211/activate_evo2_torch28_env.sh
  export EVO2_ATTENTION_BACKEND=unfused
  torchrun --nproc_per_node 1 \
    /autodl-fs/data/evo2-finetune/scripts/score_evo2_forward_baseline.py \
    --benchmark-jsonl /autodl-fs/data/evo2-finetune/baselines/ncorf_forward/benchmark_test.jsonl \
    --ckpt-dir /path/to/evo2_checkpoint \
    --run-name evo2_1b_base_zeroshot
"""

import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import torch


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_fasta(path: Path, rows: list[dict]) -> None:
    with path.open("w") as handle:
        for row in rows:
            handle.write(f">{row['seq_id']}\n")
            seq = row["sequence"]
            for i in range(0, len(seq), 60):
                handle.write(seq[i:i + 60] + "\n")


def rank0() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def patch_attention_backend(backend_name: str | None) -> None:
    if not backend_name:
        return
    import bionemo.evo2.run.predict as predict_mod
    from megatron.core.transformer.enums import AttnBackend

    if not hasattr(AttnBackend, backend_name):
        valid = ",".join(x.name for x in AttnBackend)
        raise SystemExit(f"invalid --attention-backend {backend_name}; valid={valid}")

    backend = getattr(AttnBackend, backend_name)
    orig_instantiate = predict_mod.instantiate

    def patched_instantiate(node):
        obj = orig_instantiate(node)
        if hasattr(obj, "attention_backend"):
            old = getattr(obj, "attention_backend", None)
            obj.attention_backend = backend
            if rank0():
                print(f"EVO2_BASELINE_OVERRIDE attention_backend {old} -> {backend}", flush=True)
        return obj

    predict_mod.instantiate = patched_instantiate



def patch_arc_raw_loader(arc_ckpt_path: Path | None, model_size: str | None, seq_length: int | None) -> None:
    """Patch BioNeMo predict to load ArcInstitute/Vortex .pt weights directly.

    This avoids writing a second full-size MBridge DCP checkpoint, which is
    important for 7B/20B on the 200G /autodl-fs/data quota.
    """
    if arc_ckpt_path is None:
        return
    if model_size is None:
        raise SystemExit("--arc-ckpt-path requires --model-size")

    import bionemo.evo2.run.predict as predict_mod
    from bionemo.evo2.utils.checkpoint.savanna_to_mbridge import HYENA_MODEL_OPTIONS, savanna_to_mbridge_state_dict

    scripts_dir = Path(__file__).resolve().parent
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from convert_arc_evo2_pt_to_mbridge import arc_vortex_to_sequential

    provider_kwargs = {"seq_length": seq_length} if seq_length is not None else {}
    provider = HYENA_MODEL_OPTIONS[model_size](**provider_kwargs)
    pattern = provider.hybrid_override_pattern
    medium_conv_len = getattr(provider, "hyena_medium_conv_len", 128)
    params_dtype = getattr(provider, "params_dtype", torch.bfloat16)

    def load_arc_raw(checkpoint_path: str, model, dist_ckpt_strictness: str = "ignore_all") -> None:
        del checkpoint_path, dist_ckpt_strictness
        if rank0():
            print(f"EVO2_BASELINE_ARC_RAW_LOAD path={arc_ckpt_path} model_size={model_size} pattern={pattern}", flush=True)
        raw_sd = torch.load(arc_ckpt_path, map_location="cpu", weights_only=False, mmap=True)
        if "module" in raw_sd:
            raw_sd = raw_sd["module"]
        if "embedding_layer.weight" in raw_sd:
            seq_sd = arc_vortex_to_sequential(raw_sd, pattern)
        else:
            seq_sd = raw_sd
        del raw_sd
        mbridge_sd = savanna_to_mbridge_state_dict(
            seq_sd,
            pattern,
            te_enabled=True,
            medium_conv_len=medium_conv_len,
            params_dtype=params_dtype,
        )
        del seq_sd

        if len(model) != 1:
            raise RuntimeError(f"direct raw loader currently expects one model module, got {len(model)}")
        inner = model[0]
        if hasattr(inner, "module"):
            inner = inner.module

        target_sd = inner.state_dict()
        adjusted = []
        for key, value in list(mbridge_sd.items()):
            target = target_sd.get(key)
            if target is None or not hasattr(value, "shape"):
                continue
            if tuple(value.shape) == tuple(target.shape):
                continue
            if value.dim() == target.dim() and value.shape[0] >= target.shape[0] and tuple(value.shape[1:]) == tuple(target.shape[1:]):
                mbridge_sd[key] = value[: target.shape[0]].contiguous()
                adjusted.append((key, tuple(value.shape), tuple(target.shape)))
            else:
                raise RuntimeError(f"shape mismatch for {key}: checkpoint={tuple(value.shape)} target={tuple(target.shape)}")
        if rank0() and adjusted:
            print(f"EVO2_BASELINE_ARC_RAW_ADJUSTED_SHAPES {adjusted[:8]}", flush=True)

        load_ret = inner.load_state_dict(mbridge_sd, strict=False)
        del mbridge_sd
        if rank0():
            missing = list(getattr(load_ret, "missing_keys", []))
            unexpected = list(getattr(load_ret, "unexpected_keys", []))
            print(
                "EVO2_BASELINE_ARC_RAW_LOAD_DONE "
                f"missing={len(missing)} unexpected={len(unexpected)} "
                f"missing_head={missing[:8]} unexpected_head={unexpected[:8]}",
                flush=True,
            )

    predict_mod._load_model_weights_from_checkpoint = load_arc_raw


def run_predict(args: argparse.Namespace, fasta_path: Path, pred_dir: Path) -> None:
    patch_attention_backend(args.attention_backend)
    patch_arc_raw_loader(args.arc_ckpt_path, args.model_size, args.seq_length)
    import bionemo.evo2.run.predict as predict_mod

    predict_mod.predict(
        fasta_path=fasta_path,
        ckpt_dir=args.ckpt_dir,
        output_dir=pred_dir,
        tensor_parallel_size=args.tensor_parallel_size,
        pipeline_model_parallel_size=1,
        context_parallel_size=args.context_parallel_size,
        no_sequence_parallel=args.no_sequence_parallel,
        mixed_precision_recipe=args.mixed_precision_recipe,
        vortex_style_fp8=args.vortex_style_fp8,
        use_subquadratic_ops=args.use_subquadratic_ops,
        micro_batch_size=args.micro_batch_size,
        min_length=args.min_length,
        prepend_bos=False,
        write_interval="epoch",
        output_log_prob_seqs=True,
        log_prob_collapse_option="per_token",
    )


def collect_prediction_tensors(pred_dir: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    paths = sorted(pred_dir.rglob("predictions__rank_*__dp_rank_*.pt"))
    if not paths:
        raise FileNotFoundError(f"no prediction .pt files under {pred_dir}")
    logps = []
    masks = []
    seq_idxs = []
    for path in paths:
        obj = torch.load(path, map_location="cpu")
        logps.append(obj["log_probs_seqs"])
        masks.append(obj["loss_mask"].bool())
        seq_idxs.append(obj["seq_idx"].long())
    return torch.cat(logps, dim=0), torch.cat(masks, dim=0), torch.cat(seq_idxs, dim=0)


def safe_exp(x: float) -> float:
    if x > 50:
        return float("inf")
    return math.exp(x)


def auc_binary(labels: list[int], scores: list[float]) -> float | None:
    pos = [(s, i) for i, (y, s) in enumerate(zip(labels, scores)) if y == 1]
    neg = [(s, i) for i, (y, s) in enumerate(zip(labels, scores)) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    total = len(pos) * len(neg)
    for ps, _ in pos:
        for ns, _ in neg:
            if ps > ns:
                wins += 1.0
            elif ps == ns:
                wins += 0.5
    return wins / total


def summarize(rows: list[dict]) -> dict:
    by_variant: dict[str, list[dict]] = defaultdict(list)
    by_evidence: dict[str, list[dict]] = defaultdict(list)
    labels = []
    scores = []
    for row in rows:
        by_variant[row["variant"]].append(row)
        by_evidence[row.get("evidence_group", "")].append(row)
        labels.append(int(row["label"]))
        scores.append(-float(row["score_nll_mean"]))

    variant_summary = {}
    for key, vals in by_variant.items():
        nlls = [float(v["score_nll_mean"]) for v in vals]
        variant_summary[key] = {
            "n": len(vals),
            "mean_nll": sum(nlls) / len(nlls),
            "mean_ppl": sum(float(v["score_ppl"]) for v in vals if math.isfinite(float(v["score_ppl"]))) / len(vals),
        }

    evidence_summary = {}
    for key, vals in by_evidence.items():
        actual = [v for v in vals if v["variant"] == "actual"]
        if not actual:
            continue
        nlls = [float(v["score_nll_mean"]) for v in actual]
        evidence_summary[key] = {"n_actual": len(actual), "mean_actual_nll": sum(nlls) / len(nlls)}

    return {
        "n_records": len(rows),
        "auc_actual_vs_controls_by_neg_nll": auc_binary(labels, scores),
        "variant_summary": variant_summary,
        "actual_by_evidence_group": evidence_summary,
    }


def collate(args: argparse.Namespace, pred_dir: Path, rows: list[dict], out_dir: Path) -> None:
    seq_idx_map_path = pred_dir / "seq_idx_map.json"
    if not seq_idx_map_path.exists():
        raise FileNotFoundError(seq_idx_map_path)
    seq_to_idx = json.loads(seq_idx_map_path.read_text())
    idx_to_seq = {int(v): k for k, v in seq_to_idx.items()}
    row_by_seq = {r["seq_id"]: r for r in rows}

    logps, masks, seq_idxs = collect_prediction_tensors(pred_dir)
    scored_rows: list[dict] = []

    for tensor_row, seq_idx_tensor in enumerate(seq_idxs.tolist()):
        seq_id = idx_to_seq[int(seq_idx_tensor)]
        meta = row_by_seq[seq_id]
        logp = logps[tensor_row]
        mask = masks[tensor_row]

        # predict.py per-token index k is log P(token position k+1 | prefix <= k).
        score_start = int(meta["score_start"])
        score_end = int(meta["score_end"])
        lo = max(0, score_start - 1)
        hi = max(0, score_end - 1)
        selected_mask = mask[lo:hi]
        selected = logp[lo:hi][selected_mask]
        if selected.numel() == 0:
            raise ValueError(f"empty score region for {seq_id}: {score_start}-{score_end}")

        full_selected = logp[mask]
        score_logp_sum = float(selected.sum().item())
        score_token_count = int(selected.numel())
        score_logp_mean = score_logp_sum / score_token_count
        score_nll_mean = -score_logp_mean
        full_nll_mean = -float(full_selected.mean().item()) if full_selected.numel() else float("nan")

        out = {k: v for k, v in meta.items() if k != "sequence"}
        out.update({
            "score_token_count": score_token_count,
            "score_logp_sum": score_logp_sum,
            "score_logp_mean": score_logp_mean,
            "score_nll_mean": score_nll_mean,
            "score_ppl": safe_exp(score_nll_mean),
            "full_nll_mean": full_nll_mean,
            "full_ppl": safe_exp(full_nll_mean),
        })
        scored_rows.append(out)

    scored_rows.sort(key=lambda r: r["seq_id"])
    scores_csv = out_dir / "scores.csv"
    fieldnames = list(scored_rows[0].keys())
    with scores_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(scored_rows)

    actual_by_orf = {r["orf_name"]: r for r in scored_rows if r["variant"] == "actual"}
    controls_by_orf: dict[str, list[dict]] = defaultdict(list)
    for row in scored_rows:
        if row["variant"] != "actual":
            controls_by_orf[row["orf_name"]].append(row)

    pair_rows = []
    for orf_name, actual in actual_by_orf.items():
        controls = controls_by_orf.get(orf_name, [])
        if not controls:
            continue
        control_nlls = [float(c["score_nll_mean"]) for c in controls]
        actual_nll = float(actual["score_nll_mean"])
        mean_control_nll = sum(control_nlls) / len(control_nlls)
        pair_rows.append({
            "orf_name": orf_name,
            "split": actual["split"],
            "evidence_group": actual.get("evidence_group", ""),
            "orf_biotype": actual.get("orf_biotype", ""),
            "actual_nll": actual_nll,
            "mean_control_nll": mean_control_nll,
            "delta_control_minus_actual_nll": mean_control_nll - actual_nll,
            "actual_beats_mean_control": int(actual_nll < mean_control_nll),
            "actual_beats_all_controls": int(all(actual_nll < x for x in control_nlls)),
            "num_controls": len(controls),
        })

    pairs_csv = out_dir / "pairs.csv"
    with pairs_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pair_rows[0].keys()))
        writer.writeheader()
        writer.writerows(pair_rows)

    pair_delta = [float(r["delta_control_minus_actual_nll"]) for r in pair_rows]
    pair_summary = {
        "n_pairs": len(pair_rows),
        "mean_delta_control_minus_actual_nll": sum(pair_delta) / len(pair_delta),
        "fraction_actual_beats_mean_control": sum(int(r["actual_beats_mean_control"]) for r in pair_rows) / len(pair_rows),
        "fraction_actual_beats_all_controls": sum(int(r["actual_beats_all_controls"]) for r in pair_rows) / len(pair_rows),
    }

    summary = summarize(scored_rows)
    summary.update({
        "run_name": args.run_name,
        "ckpt_dir": str(args.ckpt_dir),
        "benchmark_jsonl": str(args.benchmark_jsonl),
        "prediction_dir": str(pred_dir),
        "scores_csv": str(scores_csv),
        "pairs_csv": str(pairs_csv),
        "pair_summary": pair_summary,
    })
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-jsonl", type=Path, default=Path("/autodl-fs/data/evo2-finetune/baselines/ncorf_forward/benchmark_test.jsonl"))
    parser.add_argument("--ckpt-dir", type=Path, required=True, help="MBridge ckpt dir, or a run_config-only dir when --arc-ckpt-path is used")
    parser.add_argument("--arc-ckpt-path", type=Path, default=None, help="ArcInstitute/Vortex .pt checkpoint to load directly without DCP conversion")
    parser.add_argument("--model-size", default=None, help="BioNeMo model-size key for --arc-ckpt-path, e.g. evo2_7b/evo2_20b")
    parser.add_argument("--seq-length", type=int, default=None, help="Optional provider seq_length override for --arc-ckpt-path")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--output-root", type=Path, default=Path("/autodl-fs/data/evo2-finetune/baselines/ncorf_forward/runs"))
    parser.add_argument("--micro-batch-size", type=int, default=1)
    parser.add_argument("--min-length", type=int, default=None)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--context-parallel-size", type=int, default=1)
    parser.add_argument("--no-sequence-parallel", action="store_true")
    parser.add_argument("--mixed-precision-recipe", default="bf16_mixed")
    parser.add_argument("--vortex-style-fp8", action="store_true")
    parser.add_argument("--use-subquadratic-ops", action="store_true")
    parser.add_argument("--attention-backend", default=os.environ.get("EVO2_ATTENTION_BACKEND", "unfused"))
    parser.add_argument("--skip-predict", action="store_true", help="only collate an existing prediction_dir")
    args = parser.parse_args()

    rows = read_jsonl(args.benchmark_jsonl)
    out_dir = args.output_root / args.run_name
    pred_dir = out_dir / "predict_pt"
    fasta_path = out_dir / "benchmark.fa"

    if rank0():
        out_dir.mkdir(parents=True, exist_ok=True)
        write_fasta(fasta_path, rows)
        (out_dir / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2, sort_keys=True) + "\n")

    if not args.skip_predict:
        run_predict(args, fasta_path, pred_dir)

    if rank0():
        collate(args, pred_dir, rows, out_dir)


if __name__ == "__main__":
    main()
