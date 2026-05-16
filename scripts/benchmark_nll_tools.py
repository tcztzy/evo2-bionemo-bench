#!/usr/bin/env python3
# /// script
# dependencies = ["matplotlib>=3.8"]
# ///
"""Utilities for Evo2 CDS/ncORF NLL benchmark aggregation and plotting."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def safe_exp(x: float) -> float:
    if x > 50:
        return float("inf")
    return math.exp(x)


def auc_binary(labels: list[int], scores: list[float]) -> float | None:
    pos = [(s, i) for i, (y, s) in enumerate(zip(labels, scores)) if y == 1]
    neg = [(s, i) for i, (y, s) in enumerate(zip(labels, scores)) if y == 0]
    if not pos or not neg:
        return None
    wins = ties = 0
    for ps, _ in pos:
        for ns, _ in neg:
            if ps > ns:
                wins += 1
            elif ps == ns:
                ties += 1
    return (wins + 0.5 * ties) / (len(pos) * len(neg))


def length_bin(max_len: int) -> str:
    if max_len <= 1024:
        return "le1024"
    if max_len <= 2048:
        return "le2048"
    if max_len <= 4096:
        return "le4096"
    if max_len <= 6144:
        return "le6144"
    return "gt6144"


def cmd_split(args: argparse.Namespace) -> None:
    rows = read_jsonl(args.benchmark_jsonl)
    groups: dict[str, list[dict]] = defaultdict(list)
    for i, row in enumerate(rows):
        key = str(row.get("orf_name") or row.get("pair_id") or row.get("seq_id") or i)
        groups[key].append(row)

    bins: dict[str, list[tuple[str, list[dict], int]]] = defaultdict(list)
    for key, group in groups.items():
        max_len = max(len(r["sequence"]) for r in group)
        bins[length_bin(max_len)].append((key, group, max_len))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    chunk_id = 0
    for bin_name in ["le1024", "le2048", "le4096", "le6144", "gt6144"]:
        items = sorted(bins.get(bin_name, []), key=lambda x: x[2])
        cur: list[dict] = []
        cur_groups = 0
        cur_max_len = 0
        for _, group, group_max_len in items:
            would_records = len(cur) + len(group)
            if cur and (would_records > args.max_records or cur_groups + 1 > args.max_groups):
                chunk_path = args.out_dir / f"chunk_{chunk_id:03d}_{bin_name}.jsonl"
                write_jsonl(chunk_path, cur)
                manifest.append({"chunk_id": chunk_id, "bin": bin_name, "path": str(chunk_path), "n_records": len(cur), "n_groups": cur_groups, "max_len": cur_max_len})
                chunk_id += 1
                cur = []
                cur_groups = 0
                cur_max_len = 0
            cur.extend(group)
            cur_groups += 1
            cur_max_len = max(cur_max_len, group_max_len)
        if cur:
            chunk_path = args.out_dir / f"chunk_{chunk_id:03d}_{bin_name}.jsonl"
            write_jsonl(chunk_path, cur)
            manifest.append({"chunk_id": chunk_id, "bin": bin_name, "path": str(chunk_path), "n_records": len(cur), "n_groups": cur_groups, "max_len": cur_max_len})
            chunk_id += 1
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    (args.out_dir / "chunks.txt").write_text("".join(str(x["path"]) + "\n" for x in manifest))
    print(json.dumps({"out_dir": str(args.out_dir), "chunks": len(manifest), "records": len(rows)}, indent=2))


def read_csv_rows(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv_rows(path: Path, rows: list[dict], preferred: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    keys = []
    if preferred:
        for key in preferred:
            if key in rows[0] and key not in keys:
                keys.append(key)
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def summarize_scores(scored_rows: list[dict]) -> dict:
    labels = []
    auc_scores = []
    by_variant: dict[str, list[dict]] = defaultdict(list)
    by_evidence: dict[str, list[dict]] = defaultdict(list)
    for row in scored_rows:
        variant = row.get("variant", "unknown")
        by_variant[variant].append(row)
        if variant == "actual":
            by_evidence[row.get("evidence_group", "actual")].append(row)
        labels.append(1 if variant == "actual" else 0)
        auc_scores.append(-float(row["score_nll_mean"]))

    variant_summary = {}
    for variant, vals in sorted(by_variant.items()):
        nlls = [float(v["score_nll_mean"]) for v in vals]
        ppls = [safe_exp(x) for x in nlls]
        finite_ppls = [x for x in ppls if math.isfinite(x)]
        variant_summary[variant] = {
            "n": len(vals),
            "mean_nll": mean(nlls) if nlls else None,
            "mean_ppl": mean(finite_ppls) if finite_ppls else float("inf"),
        }

    actual_by_orf = {r["orf_name"]: r for r in scored_rows if r.get("variant") == "actual" and "orf_name" in r}
    controls_by_orf: dict[str, list[dict]] = defaultdict(list)
    for row in scored_rows:
        if row.get("variant") != "actual" and "orf_name" in row:
            controls_by_orf[row["orf_name"]].append(row)

    pairs = []
    for orf_name, actual in actual_by_orf.items():
        controls = controls_by_orf.get(orf_name, [])
        if not controls:
            continue
        control_nlls = [float(c["score_nll_mean"]) for c in controls]
        actual_nll = float(actual["score_nll_mean"])
        mean_control = mean(control_nlls)
        pairs.append({
            "orf_name": orf_name,
            "evidence_group": actual.get("evidence_group", ""),
            "actual_nll": actual_nll,
            "mean_control_nll": mean_control,
            "delta_control_minus_actual_nll": mean_control - actual_nll,
            "actual_beats_mean_control": int(actual_nll < mean_control),
            "actual_beats_all_controls": int(all(actual_nll < x for x in control_nlls)),
            "n_controls": len(controls),
        })

    pair_summary = {
        "n_pairs": len(pairs),
        "mean_delta_control_minus_actual_nll": mean([float(p["delta_control_minus_actual_nll"]) for p in pairs]) if pairs else None,
        "fraction_actual_beats_mean_control": mean([int(p["actual_beats_mean_control"]) for p in pairs]) if pairs else None,
        "fraction_actual_beats_all_controls": mean([int(p["actual_beats_all_controls"]) for p in pairs]) if pairs else None,
    }
    actual_by_evidence = {}
    for evidence, vals in sorted(by_evidence.items()):
        nlls = [float(v["score_nll_mean"]) for v in vals]
        actual_by_evidence[evidence] = {"n_actual": len(vals), "mean_actual_nll": mean(nlls) if nlls else None}

    return {
        "n_records": len(scored_rows),
        "variant_summary": variant_summary,
        "actual_by_evidence_group": actual_by_evidence,
        "auc_actual_vs_controls_by_neg_nll": auc_binary(labels, auc_scores),
        "pair_summary": pair_summary,
        "pairs": pairs,
    }


def cmd_merge(args: argparse.Namespace) -> None:
    scored_rows = []
    for chunk_dir in args.chunk_dirs:
        scores_path = chunk_dir / "scores.csv"
        if not scores_path.exists():
            raise FileNotFoundError(scores_path)
        scored_rows.extend(read_csv_rows(scores_path))
    scored_rows.sort(key=lambda r: (r.get("orf_name", ""), r.get("variant", ""), r.get("seq_id", "")))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv_rows(args.output_dir / "scores.csv", scored_rows)
    summary = summarize_scores(scored_rows)
    pairs = summary.pop("pairs")
    write_csv_rows(args.output_dir / "pairs.csv", [{k: str(v) for k, v in p.items()} for p in pairs])
    summary.update({
        "run_name": args.run_name,
        "model": args.model,
        "dataset": args.dataset,
        "benchmark_jsonl": str(args.benchmark_jsonl),
        "ckpt_dir": str(args.ckpt_dir) if args.ckpt_dir else None,
        "scores_csv": str(args.output_dir / "scores.csv"),
        "pairs_csv": str(args.output_dir / "pairs.csv"),
        "chunk_dirs": [str(p) for p in args.chunk_dirs],
    })
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"merged": len(args.chunk_dirs), "records": len(scored_rows), "summary": str(args.output_dir / "summary.json")}, indent=2))


def load_summary(run_dir: Path) -> dict:
    with (run_dir / "summary.json").open() as handle:
        return json.load(handle)


def display_variant(variant: str) -> str:
    return "random" if variant in {"body_shuffle", "shuffle", "random"} else variant


def cmd_aggregate(args: argparse.Namespace) -> None:
    registry_text = args.registry_json.read_text()
    try:
        registry = json.loads(registry_text)
    except json.JSONDecodeError:
        registry = [json.loads(line) for line in registry_text.splitlines() if line.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    points = []
    pairs = []
    statuses = []
    long_rows = []
    for entry in registry:
        run_dir = Path(entry["run_dir"])
        status = dict(entry)
        status["summary_exists"] = (run_dir / "summary.json").exists()
        statuses.append(status)
        if entry.get("status") != "complete" or not status["summary_exists"]:
            continue
        summary = load_summary(run_dir)
        model = entry["model"]
        dataset = entry["dataset"]
        for variant, vals in summary.get("variant_summary", {}).items():
            points.append({
                "model": model,
                "dataset": dataset,
                "variant": display_variant(variant),
                "raw_variant": variant,
                "n": vals.get("n"),
                "mean_nll": vals.get("mean_nll"),
                "mean_ppl": vals.get("mean_ppl"),
                "run_dir": str(run_dir),
            })
        ps = summary.get("pair_summary", {})
        pairs.append({
            "model": model,
            "dataset": dataset,
            "auc_actual_vs_controls_by_neg_nll": summary.get("auc_actual_vs_controls_by_neg_nll"),
            "n_pairs": ps.get("n_pairs"),
            "mean_delta_control_minus_actual_nll": ps.get("mean_delta_control_minus_actual_nll"),
            "fraction_actual_beats_mean_control": ps.get("fraction_actual_beats_mean_control"),
            "fraction_actual_beats_all_controls": ps.get("fraction_actual_beats_all_controls"),
            "run_dir": str(run_dir),
        })
        scores_path = run_dir / "scores.csv"
        if scores_path.exists():
            for row in read_csv_rows(scores_path):
                row = dict(row)
                row["model"] = model
                row["dataset"] = dataset
                row["variant"] = display_variant(row.get("variant", ""))
                long_rows.append(row)

    write_csv_rows(args.out_dir / "all_nll_points.csv", [{k: "" if v is None else v for k, v in r.items()} for r in points])
    write_csv_rows(args.out_dir / "all_pair_summary.csv", [{k: "" if v is None else v for k, v in r.items()} for r in pairs])
    write_csv_rows(args.out_dir / "all_run_status.csv", [{k: "" if v is None else v for k, v in r.items()} for r in statuses])
    if long_rows:
        write_csv_rows(args.out_dir / "all_scores_long.csv", long_rows)
    plot_figure(points, pairs, args.out_dir)
    print(json.dumps({"out_dir": str(args.out_dir), "n_points": len(points), "n_pairs": len(pairs), "n_scores": len(long_rows)}, indent=2))


def plot_figure(points: list[dict], pairs: list[dict], out_dir: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    model_order = [
        "Evo2-1B base",
        "Evo2-1B ncORF-FT",
        "Evo2-7B",
        "Evo2-7B-base",
        "Evo2-20B",
    ]
    present_models = [m for m in model_order if any(p["model"] == m for p in points) or any(p["model"] == m for p in pairs)]
    other = sorted({p["model"] for p in points} | {p["model"] for p in pairs} - set(present_models))
    models = present_models + other
    colors = {
        "Evo2-1B base": "#4C4C4C",
        "Evo2-1B ncORF-FT": "#8E44AD",
        "Evo2-7B": "#1F77B4",
        "Evo2-7B-base": "#009E73",
        "Evo2-20B": "#D55E00",
    }
    fallback = ["#CC79A7", "#0072B2", "#F0E442", "#56B4E9"]
    for i, model in enumerate(models):
        colors.setdefault(model, fallback[i % len(fallback)])

    dataset_x = {"ncORF": 0, "CDS": 1}
    variant_marker = {"actual": "o", "random": "^"}
    dataset_marker = {"ncORF": "o", "CDS": "D"}
    model_offset = {model: (i - (len(models) - 1) / 2) * 0.055 for i, model in enumerate(models)}

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.0, 1.25]})
    ax = axes[0]
    for row in points:
        if row["dataset"] not in dataset_x or row["model"] not in model_offset:
            continue
        x = dataset_x[row["dataset"]] + model_offset[row["model"]]
        y = float(row["mean_nll"])
        variant = row["variant"]
        face = colors[row["model"]] if variant == "actual" else "white"
        ax.scatter(x, y, s=42, marker=variant_marker.get(variant, "s"), facecolors=face,
                   edgecolors=colors[row["model"]], linewidths=1.1, alpha=0.95, zorder=3)
    ax.set_xticks([0, 1], ["ncORF", "CDS"])
    ax.set_ylabel("Mean NLL over scored body")
    ax.set_title("A  Sequence likelihood")
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.7)
    ax.margins(x=0.18)

    ax = axes[1]
    xmap = {model: i for i, model in enumerate(models)}
    for row in pairs:
        if row["model"] not in xmap:
            continue
        delta = row.get("mean_delta_control_minus_actual_nll")
        if delta in (None, ""):
            continue
        dx = -0.08 if row["dataset"] == "ncORF" else 0.08
        ax.scatter(xmap[row["model"]] + dx, float(delta), s=48,
                   marker=dataset_marker.get(row["dataset"], "o"),
                   facecolors=colors[row["model"]], edgecolors="black", linewidths=0.45, alpha=0.95, zorder=3)
    ax.axhline(0, color="#777777", linewidth=0.8, linestyle="--", zorder=1)
    ax.set_xticks(range(len(models)), models, rotation=32, ha="right")
    ax.set_ylabel("Random − actual NLL")
    ax.set_title("B  Composition-matched contrast")
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.7)

    model_handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=colors[m],
                            markeredgecolor=colors[m], markersize=5, label=m) for m in models]
    variant_handles = [
        Line2D([0], [0], marker="o", color="black", markerfacecolor="black", linestyle="none", markersize=5, label="actual"),
        Line2D([0], [0], marker="^", color="black", markerfacecolor="white", linestyle="none", markersize=5, label="random"),
        Line2D([0], [0], marker="D", color="black", markerfacecolor="white", linestyle="none", markersize=5, label="CDS in panel B"),
    ]
    axes[0].legend(handles=model_handles, title="Model", frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.22), ncol=2)
    axes[1].legend(handles=variant_handles, title="Marker", frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.22), ncol=3)
    fig.tight_layout(pad=1.0)
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(out_dir / f"evo2_cds_ncorf_nll_scatter.{ext}", dpi=450, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("split")
    p.add_argument("--benchmark-jsonl", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--max-records", type=int, default=256)
    p.add_argument("--max-groups", type=int, default=64)
    p.set_defaults(func=cmd_split)

    p = sub.add_parser("merge")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--run-name", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--benchmark-jsonl", type=Path, required=True)
    p.add_argument("--ckpt-dir", type=Path)
    p.add_argument("--chunk-dirs", type=Path, nargs="+", required=True)
    p.set_defaults(func=cmd_merge)

    p = sub.add_parser("aggregate")
    p.add_argument("--registry-json", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.set_defaults(func=cmd_aggregate)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
