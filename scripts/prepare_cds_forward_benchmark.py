#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Build a human CDS forward benchmark matching the ncORF baseline shape.

Inputs are pre-extracted human CDS FASTA records. The benchmark keeps 718
actual CDS sequences and creates 3 mononucleotide-shuffled body controls for
each. The whole CDS body is the scored region.
"""

import argparse
import csv
import hashlib
import heapq
import json
import random
from pathlib import Path
from statistics import mean, median


def fasta_iter(path: Path):
    name = None
    chunks: list[str] = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(chunks)
                name = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)
        if name is not None:
            yield name, "".join(chunks)


def stable_int(key: str) -> int:
    return int(hashlib.sha256(key.encode()).hexdigest(), 16)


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
        for row in records:
            handle.write(f">{row['seq_id']}\n")
            seq = row["sequence"]
            for i in range(0, len(seq), 60):
                handle.write(seq[i:i + 60] + "\n")


def jsonl_write(path: Path, records: list[dict]) -> None:
    with path.open("w") as handle:
        for row in records:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def make_record(
    seq_id: str,
    orf_name: str,
    source_header: str,
    variant: str,
    label: int,
    sequence: str,
    control_index: int | None,
    source_fasta: Path,
) -> dict:
    return {
        "seq_id": seq_id,
        "orf_name": orf_name,
        "source_header": source_header,
        "split": "test",
        "evidence_group": "human_cds",
        "orf_biotype": "CDS",
        "variant": variant,
        "label": label,
        "control_index": control_index,
        "sequence": sequence,
        "score_start": 0,
        "score_end": len(sequence),
        "score_len": len(sequence),
        "score_method": "whole_cds_body",
        "body_match_count": 1,
        "source_fasta": str(source_fasta),
    }


def length_stats(lengths: list[int]) -> dict:
    if not lengths:
        return {}
    lengths_sorted = sorted(lengths)
    return {
        "n": len(lengths),
        "min": lengths_sorted[0],
        "max": lengths_sorted[-1],
        "mean": mean(lengths),
        "median": median(lengths),
        "p10": lengths_sorted[int(0.10 * (len(lengths_sorted) - 1))],
        "p90": lengths_sorted[int(0.90 * (len(lengths_sorted) - 1))],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-fasta", type=Path, default=Path("/autodl-fs/data/evo2-finetune/genome_data/training/proteome_cds.fa"))
    parser.add_argument("--out-dir", type=Path, default=Path("/autodl-fs/data/evo2-finetune/baselines/cds_forward"))
    parser.add_argument("--n-actual", type=int, default=718)
    parser.add_argument("--controls-per-positive", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20260508)
    parser.add_argument("--min-len", type=int, default=51)
    parser.add_argument("--max-len", type=int, default=8192)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    selected_heap: list[tuple[int, int, str, str, str]] = []
    seen_seq_digest: set[str] = set()
    total_records = 0
    duplicate_seq = 0
    skipped_non_acgt = 0
    skipped_length = 0
    skipped_frame = 0
    eligible_lengths: list[int] = []

    for ordinal, (name, seq) in enumerate(fasta_iter(args.input_fasta)):
        total_records += 1
        seq = seq.upper()
        seq_len = len(seq)
        if seq_len < args.min_len or seq_len > args.max_len:
            skipped_length += 1
            continue
        if seq_len % 3 != 0:
            skipped_frame += 1
            continue
        if set(seq) - set("ACGT"):
            skipped_non_acgt += 1
            continue
        digest = hashlib.sha256(seq.encode()).hexdigest()
        if digest in seen_seq_digest:
            duplicate_seq += 1
            continue
        seen_seq_digest.add(digest)
        eligible_lengths.append(seq_len)
        key = stable_int(f"{args.seed}:{name}")
        item = (-key, ordinal, name, name, seq)
        if len(selected_heap) < args.n_actual:
            heapq.heappush(selected_heap, item)
        elif key < -selected_heap[0][0]:
            heapq.heapreplace(selected_heap, item)

    selected = sorted([(-neg_key, ordinal, name, header, seq) for neg_key, ordinal, name, header, seq in selected_heap])
    if len(selected) != args.n_actual:
        raise SystemExit(f"selected {len(selected)} records, expected {args.n_actual}")

    records: list[dict] = []
    actual_records: list[dict] = []
    split_manifest: list[dict] = []
    seq_counter = 0
    selected_lengths: list[int] = []
    for _, _, name, header, seq in selected:
        selected_lengths.append(len(seq))
        actual_id = f"cds{seq_counter:07d}_actual"
        seq_counter += 1
        actual = make_record(actual_id, name, header, "actual", 1, seq, None, args.input_fasta)
        records.append(actual)
        actual_records.append(actual)
        split_manifest.append({"orf_name": name, "split": "test", "seq_id": actual_id, "length": len(seq)})
        for control_index in range(args.controls_per_positive):
            control_seq = shuffled(seq, f"{args.seed}:{name}:body_shuffle:{control_index}")
            ctl_id = f"cds{seq_counter:07d}_shuffle{control_index}"
            seq_counter += 1
            records.append(make_record(ctl_id, name, header, "body_shuffle", 0, control_seq, control_index, args.input_fasta))

    jsonl_write(args.out_dir / "benchmark_test.jsonl", records)
    fasta_write(args.out_dir / "benchmark_test.fa", records)
    jsonl_write(args.out_dir / "benchmark_smoke4.jsonl", records[: 1 + args.controls_per_positive])
    fasta_write(args.out_dir / "benchmark_smoke4.fa", records[: 1 + args.controls_per_positive])
    fasta_write(args.out_dir / "cds_actual_test.fa", actual_records)

    with (args.out_dir / "baseline_split_manifest.tsv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["orf_name", "split", "seq_id", "length"], delimiter="\t")
        writer.writeheader()
        writer.writerows(split_manifest)

    summary = {
        "source_fasta": str(args.input_fasta),
        "out_dir": str(args.out_dir),
        "seed": args.seed,
        "selection": "lowest sha256(seed:source_header) among eligible unique CDS records",
        "n_actual": len(actual_records),
        "controls_per_positive": args.controls_per_positive,
        "num_records": len(records),
        "record_counts_by_variant": {
            "actual": len(actual_records),
            "body_shuffle": len(records) - len(actual_records),
        },
        "filters": {
            "min_len": args.min_len,
            "max_len": args.max_len,
            "require_acgt_only": True,
            "require_len_multiple_of_3": True,
        },
        "input_counts": {
            "total_records": total_records,
            "eligible_unique_records": len(eligible_lengths),
            "duplicate_sequence_records_skipped": duplicate_seq,
            "skipped_length": skipped_length,
            "skipped_non_acgt": skipped_non_acgt,
            "skipped_frame": skipped_frame,
        },
        "eligible_length_stats": length_stats(eligible_lengths),
        "selected_length_stats": length_stats(selected_lengths),
        "primary_jsonl": str(args.out_dir / "benchmark_test.jsonl"),
        "primary_fasta": str(args.out_dir / "benchmark_test.fa"),
        "smoke_jsonl": str(args.out_dir / "benchmark_smoke4.jsonl"),
    }
    (args.out_dir / "benchmark_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (args.out_dir / "README.md").write_text(
        "# Human CDS forward baseline benchmark\n\n"
        "Matched to the ncORF baseline record count: 718 actual CDS and 3 body-shuffle controls each.\n"
        "The whole CDS body is scored: score_start=0, score_end=len(CDS).\n"
        "Controls are mononucleotide-shuffled CDS bodies.\n"
        f"Source FASTA: {args.input_fasta}\n"
        f"Seed: {args.seed}\n"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
