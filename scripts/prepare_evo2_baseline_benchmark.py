#!/usr/bin/env python3
"""Build a fixed Evo2 ncORF forward-scoring benchmark.

Primary benchmark unit:
- sequence: ncORF spliced context window (ORF body + transcript-end flanks)
- score region: ORF body only
- controls: same context/flanks, ORF body mononucleotide-shuffled

This freezes the before/after baseline target before fine-tuning:
actual ncORF body should receive lower NLL than matched shuffled bodies.
"""

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

DNA = set("ACGTN")


def read_fasta(path: Path) -> dict[str, str]:
    records: dict[str, list[str]] = {}
    name: str | None = None
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                raw = line[1:].split()[0]
                name = raw.split("|")[0]
                if name in records:
                    raise ValueError(f"duplicate FASTA id after ORF-name extraction: {name}")
                records[name] = []
            else:
                if name is None:
                    raise ValueError(f"sequence before header in {path}")
                records[name].append(line.upper())
    return {k: "".join(v) for k, v in records.items()}


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def read_fai(path: Path | None) -> dict[str, int]:
    if path is None or not path.exists():
        return {}
    out: dict[str, int] = {}
    with path.open() as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                out[parts[0]] = int(parts[1])
    return out


def gc_fraction(seq: str) -> float:
    seq = seq.upper()
    denom = sum(1 for ch in seq if ch in DNA)
    if denom == 0:
        return 0.0
    return (seq.count("G") + seq.count("C")) / denom


def stable_unit_interval(key: str) -> float:
    h = hashlib.sha256(key.encode()).hexdigest()[:16]
    return int(h, 16) / float(16**16)


def assign_split(orf_name: str, seed: int, test_frac: float, val_frac: float) -> str:
    r = stable_unit_interval(f"{seed}:{orf_name}")
    if r < test_frac:
        return "test"
    if r < test_frac + val_frac:
        return "val"
    return "train"


def parse_blocks(value: str) -> list[int]:
    return [int(x) for x in value.replace(",", ";").split(";") if x]


def score_start_from_coords(row: dict, body: str, context: str, flank: int, chrom_lengths: dict[str, int]) -> tuple[int, str, int]:
    starts = parse_blocks(str(row["starts_1based"]))
    ends = parse_blocks(str(row["ends_1based"]))
    strand = str(row["strand"])
    chrom = str(row["chrom"])

    method = "coord"
    if strand == "+":
        score_start = min(flank, max(0, starts[0] - 1))
    elif strand == "-" and chrom in chrom_lengths:
        score_start = min(flank, max(0, chrom_lengths[chrom] - ends[-1]))
    else:
        score_start = -1
        method = "fallback_find"

    if score_start >= 0:
        score_end = score_start + len(body)
        if context[score_start:score_end] == body:
            return score_start, method, context.count(body)

    # Fallback should be rare; keep explicit ambiguity count.
    match_count = context.count(body)
    fallback = context.find(body)
    if fallback < 0:
        raise ValueError(f"body not found in context for {row.get('orf_name')}")
    return fallback, "fallback_find", match_count


def shuffled(seq: str, seed_key: str) -> str:
    rng = random.Random(int(hashlib.sha256(seed_key.encode()).hexdigest()[:16], 16))
    chars = list(seq)
    if len(chars) <= 1:
        return seq
    for _ in range(20):
        rng.shuffle(chars)
        out = "".join(chars)
        if out != seq:
            return out
    return "".join(chars)


def fasta_write(path: Path, records: list[dict]) -> None:
    with path.open("w") as handle:
        for rec in records:
            handle.write(f">{rec['seq_id']}\n")
            seq = rec["sequence"]
            for i in range(0, len(seq), 60):
                handle.write(seq[i:i + 60] + "\n")


def jsonl_write(path: Path, records: list[dict]) -> None:
    with path.open("w") as handle:
        for rec in records:
            handle.write(json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n")


def make_record(seq_id: str, row: dict, split: str, variant: str, label: int, sequence: str, score_start: int, score_end: int, control_index: int | None, score_method: str, body_match_count: int) -> dict:
    score_seq = sequence[score_start:score_end]
    return {
        "seq_id": seq_id,
        "orf_name": row["orf_name"],
        "split": split,
        "variant": variant,
        "label": label,
        "control_index": control_index,
        "sequence": sequence,
        "sequence_len": len(sequence),
        "score_region": "orf_body",
        "score_start": score_start,
        "score_end": score_end,
        "score_len": score_end - score_start,
        "score_method": score_method,
        "body_match_count_in_context": body_match_count,
        "sequence_gc": round(gc_fraction(sequence), 6),
        "score_gc": round(gc_fraction(score_seq), 6),
        "evidence_group": row.get("evidence_group", ""),
        "source_sheet": row.get("source_sheet", ""),
        "orf_biotype": row.get("orf_biotype", ""),
        "gene_name": row.get("gene_name", ""),
        "gene_id": row.get("gene_id", ""),
        "transcript": row.get("transcript", ""),
        "chrom": row.get("chrom", ""),
        "strand": row.get("strand", ""),
        "starts_1based": row.get("starts_1based", ""),
        "ends_1based": row.get("ends_1based", ""),
        "peptide_supported": row.get("peptide_supported", ""),
        "hla_dataset": row.get("hla_dataset", ""),
        "riboseq_evidence": row.get("riboseq_evidence", ""),
        "sequence_sha256": hashlib.sha256(sequence.encode()).hexdigest(),
        "score_sha256": hashlib.sha256(score_seq.encode()).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ncorf-dir", type=Path, default=Path("/autodl-fs/data/evo2-finetune/genome_data/ncorf"))
    parser.add_argument("--context-fasta", type=Path, default=None)
    parser.add_argument("--body-fasta", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--reference-fai", type=Path, default=Path("/autodl-fs/data/evo2-finetune/genome_data/references/hg38/hg38.fa.fai"))
    parser.add_argument("--out-dir", type=Path, default=Path("/autodl-fs/data/evo2-finetune/baselines/ncorf_forward"))
    parser.add_argument("--flank", type=int, default=1000)
    parser.add_argument("--controls-per-positive", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20260508)
    parser.add_argument("--test-frac", type=float, default=0.10)
    parser.add_argument("--val-frac", type=float, default=0.10)
    parser.add_argument("--limit", type=int, default=0, help="debug: only use first N ORFs")
    args = parser.parse_args()

    context_fasta = args.context_fasta or args.ncorf_dir / f"ncorf_splice_context_{args.flank}bp.fa"
    body_fasta = args.body_fasta or args.ncorf_dir / "ncorf_orf_body.fa"
    manifest = args.manifest or args.ncorf_dir / "ncorf_manifest.jsonl"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(manifest)
    if args.limit:
        rows = rows[:args.limit]
    contexts = read_fasta(context_fasta)
    bodies = read_fasta(body_fasta)
    chrom_lengths = read_fai(args.reference_fai)

    records: list[dict] = []
    actual_by_split: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    split_rows: list[dict] = []
    warnings: list[dict] = []

    seq_counter = 0
    for row in rows:
        orf_name = row["orf_name"]
        if orf_name not in contexts or orf_name not in bodies:
            raise KeyError(f"missing FASTA sequence for {orf_name}")
        context = contexts[orf_name].upper()
        body = bodies[orf_name].upper()
        score_start, score_method, match_count = score_start_from_coords(row, body, context, args.flank, chrom_lengths)
        score_end = score_start + len(body)
        if match_count != 1 or score_method != "coord":
            warnings.append({"orf_name": orf_name, "score_method": score_method, "body_match_count": match_count})

        split = assign_split(orf_name, args.seed, args.test_frac, args.val_frac)
        seq_id = f"seq{seq_counter:07d}_actual"
        seq_counter += 1
        actual = make_record(seq_id, row, split, "actual", 1, context, score_start, score_end, None, score_method, match_count)
        records.append(actual)
        actual_by_split[split].append(actual)
        split_rows.append({"orf_name": orf_name, "split": split, "seq_id": seq_id})

        for control_index in range(args.controls_per_positive):
            body_ctl = shuffled(body, f"{args.seed}:{orf_name}:body_shuffle:{control_index}")
            control_seq = context[:score_start] + body_ctl + context[score_end:]
            ctl_id = f"seq{seq_counter:07d}_shuffle{control_index}"
            seq_counter += 1
            records.append(make_record(
                ctl_id,
                row,
                split,
                "body_shuffle",
                0,
                control_seq,
                score_start,
                score_end,
                control_index,
                score_method,
                match_count,
            ))

    for split in ["train", "val", "test"]:
        jsonl_write(args.out_dir / f"benchmark_{split}.jsonl", [r for r in records if r["split"] == split])
        fasta_write(args.out_dir / f"benchmark_{split}.fa", [r for r in records if r["split"] == split])
        fasta_write(args.out_dir / f"ncorf_actual_{split}.fa", actual_by_split[split])
    jsonl_write(args.out_dir / "benchmark_all.jsonl", records)
    fasta_write(args.out_dir / "benchmark_all.fa", records)

    with (args.out_dir / "baseline_split_manifest.tsv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["orf_name", "split", "seq_id"], delimiter="\t")
        writer.writeheader()
        writer.writerows(split_rows)

    counts = Counter((r["split"], r["variant"]) for r in records)
    actual_counts = Counter(r["split"] for r in split_rows)
    summary = {
        "source_manifest": str(manifest),
        "context_fasta": str(context_fasta),
        "body_fasta": str(body_fasta),
        "reference_fai": str(args.reference_fai),
        "out_dir": str(args.out_dir),
        "seed": args.seed,
        "test_frac": args.test_frac,
        "val_frac": args.val_frac,
        "controls_per_positive": args.controls_per_positive,
        "num_orfs": len(rows),
        "num_records": len(records),
        "actual_counts_by_split": dict(actual_counts),
        "record_counts_by_split_variant": {f"{k[0]}:{k[1]}": v for k, v in sorted(counts.items())},
        "warnings_count": len(warnings),
        "warnings_preview": warnings[:20],
        "primary_jsonl": str(args.out_dir / "benchmark_test.jsonl"),
        "primary_fasta": str(args.out_dir / "benchmark_test.fa"),
    }
    (args.out_dir / "benchmark_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    jsonl_write(args.out_dir / "benchmark_warnings.jsonl", warnings)

    readme = f"""# Evo2 ncORF forward baseline benchmark

Primary file for zero-shot baseline:
- {args.out_dir / 'benchmark_test.jsonl'}
- {args.out_dir / 'benchmark_test.fa'}

Scoring target:
- sequence is ncORF spliced context ({args.flank} bp transcript-end flank)
- NLL is aggregated only over the ORF body: score_start <= token < score_end

Controls:
- {args.controls_per_positive} mononucleotide-shuffled ORF bodies per actual ncORF
- flanking context is unchanged

Frozen split seed: {args.seed}
Actual ncORF counts:
- train: {actual_counts.get('train', 0)}
- val: {actual_counts.get('val', 0)}
- test: {actual_counts.get('test', 0)}

Do not fine-tune on test ORFs.
Use ncorf_actual_train.fa / ncorf_actual_val.fa for ncORF-only fine-tuning if you want a leakage-free before/after comparison.
"""
    (args.out_dir / "README.md").write_text(readme)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
