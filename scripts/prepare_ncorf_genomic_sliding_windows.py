# /// script
# dependencies = ["openpyxl==3.1.5", "pyfaidx==0.8.1.3"]
# ///

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from openpyxl import load_workbook
from pyfaidx import Fasta

COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")
CODON_TABLE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

MANIFEST_FIELDS = [
    "orf_name", "split", "source_sheet", "evidence_group", "chrom", "strand",
    "starts_1based", "ends_1based", "genomic_low", "genomic_high", "genomic_span_len",
    "flank_bp", "window_len", "stride", "window_index", "window_count",
    "window_start_1based", "window_end_1based", "transcript_offset_from_upstream_start",
    "gene_id", "gene_name", "transcript", "orf_biotype", "gene_biotype",
    "orf_nt_len_extracted", "translation_match", "translation_prefix_match",
    "contains_N", "seq_sha256",
]


def normalize_header(value):
    if value is None:
        return ""
    return " ".join(str(value).replace("\n", " ").replace("\r", " ").strip().split())


def parse_int_blocks(value):
    if value is None:
        return []
    out = []
    for part in str(value).replace(",", ";").split(";"):
        part = part.strip()
        if part:
            out.append(int(float(part)))
    return out


def rc(seq):
    return seq.translate(COMP)[::-1].upper()


def translate(seq):
    seq = seq.upper().replace("U", "T")
    return "".join(CODON_TABLE.get(seq[i:i + 3], "X") for i in range(0, len(seq) - 2, 3))


def clean_protein(seq):
    if seq is None:
        return ""
    return "".join(str(seq).split()).upper()


def chrom_name(chrm, ref_keys):
    c = str(chrm).strip().removesuffix(".0")
    aliases = [c]
    if c.startswith("chr"):
        aliases.append(c[3:])
    else:
        aliases.append("chrM" if c in {"M", "MT", "Mt", "mt"} else "chr" + c)
    if c in {"M", "MT", "Mt", "mt"}:
        aliases += ["MT", "M", "chrMT"]
    for a in aliases:
        if a in ref_keys:
            return a
    raise KeyError(f"chromosome {c!r} not found in reference")


def get_seq(ref, chrom, start1, end1):
    # pyfaidx slicing is 0-based, end-exclusive; source coords are 1-based inclusive.
    return str(ref[chrom][start1 - 1:end1]).upper()


def write_fasta_record(handle, header, seq, width=60):
    handle.write(f">{header}\n")
    for i in range(0, len(seq), width):
        handle.write(seq[i:i + width] + "\n")


def load_split_manifest(path):
    split_by_orf = {}
    with path.open(newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            split_by_orf[row["orf_name"]] = row["split"]
    return split_by_orf


def load_orf_rows(xlsx):
    wb = load_workbook(xlsx, read_only=True, data_only=True)
    specs = [
        ("S2. PHASE I Ribo-seq ORFs", "replicated_riboseq"),
        ("S3. Single-study Ribo-seq ORFs", "single_study_riboseq"),
    ]
    rows = []
    for sheet_name, evidence_group in specs:
        ws = wb[sheet_name]
        headers = [normalize_header(c.value) for c in next(ws.iter_rows(min_row=1, max_row=1))]
        for r in ws.iter_rows(min_row=2, values_only=True):
            d = {headers[i]: r[i] for i in range(min(len(headers), len(r))) if headers[i]}
            if not d.get("orf_name"):
                continue
            d["source_sheet"] = sheet_name
            d["evidence_group"] = evidence_group
            rows.append(d)
    return rows


def window_offsets(span, stride):
    # Region length is span + window_len because it includes 4096 bp on both sides.
    # Valid fixed-length 8192 windows have offsets [0, span]. Include both endpoints.
    offsets = list(range(0, span + 1, stride))
    if not offsets or offsets[-1] != span:
        offsets.append(span)
    return offsets


def make_header(row):
    return "|".join([
        row["orf_name"],
        f'split={row["split"]}',
        f'w={row["window_index"]}/{row["window_count"]}',
        f'{row["chrom"]}:{row["window_start_1based"]}-{row["window_end_1based"]}:{row["strand"]}',
        f'tx_offset={row["transcript_offset_from_upstream_start"]}',
        f'gene={row["gene_name"]}',
        f'tx={row["transcript"]}',
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", required=True, type=Path)
    ap.add_argument("--reference", required=True, type=Path)
    ap.add_argument("--split-manifest", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--preprocess-config", required=True, type=Path)
    ap.add_argument("--dataset-config", required=True, type=Path)
    ap.add_argument("--flank", type=int, default=4096)
    ap.add_argument("--window-len", type=int, default=8192)
    ap.add_argument("--stride", type=int, default=4096)
    ap.add_argument("--tokenizer", default="/autodl-fs/data/bionemo-framework/bionemo-recipes/recipes/evo2_megatron/tokenizers/nucleotide_fast_tokenizer_256")
    ap.add_argument("--preprocessed-dir", default="/autodl-fs/data/evo2-finetune/preprocessed")
    args = ap.parse_args()

    if args.window_len != args.flank * 2:
        raise SystemExit("This script expects window_len == 2 * flank for upstream/downstream anchored windows.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.preprocess_config.parent.mkdir(parents=True, exist_ok=True)
    args.dataset_config.parent.mkdir(parents=True, exist_ok=True)

    split_by_orf = load_split_manifest(args.split_manifest)
    rows = load_orf_rows(args.xlsx)
    ref = Fasta(str(args.reference), sequence_always_upper=True, read_ahead=1000000)
    ref_keys = set(ref.keys())

    prefix = f"ncorf_genomic{args.flank}_sliding{args.window_len}_stride{args.stride}"
    fasta_paths = {split: args.out_dir / f"{prefix}_{split}.fa" for split in ["train", "val", "test"]}
    manifest_path = args.out_dir / f"{prefix}_manifest.tsv"
    errors_path = args.out_dir / f"{prefix}_errors.jsonl"
    summary_path = args.out_dir / f"{prefix}_summary.json"

    fasta_handles = {split: fasta_paths[split].open("w") for split in fasta_paths}
    errors = []
    counts = Counter()
    window_counts_by_split = Counter()
    windows_per_orf = {}
    length_counter = Counter()
    n_counter = Counter()
    translation_counter = Counter()
    translation_prefix_counter = Counter()

    try:
        with manifest_path.open("w", newline="") as manifest_h:
            writer = csv.DictWriter(manifest_h, fieldnames=MANIFEST_FIELDS, delimiter="\t")
            writer.writeheader()
            for d in rows:
                name = str(d.get("orf_name", "")).strip()
                try:
                    split = split_by_orf[name]
                    starts = parse_int_blocks(d.get("starts"))
                    ends = parse_int_blocks(d.get("ends"))
                    if not starts or len(starts) != len(ends):
                        raise ValueError(f"bad blocks starts={starts} ends={ends}")
                    pairs = sorted(zip(starts, ends))
                    chrom = chrom_name(d.get("chrm"), ref_keys)
                    strand = str(d.get("strand", "+")).strip() or "+"
                    chrom_len = len(ref[chrom])
                    low = min(s for s, _ in pairs)
                    high = max(e for _, e in pairs)
                    span = high - low + 1
                    region_start = low - args.flank
                    region_end = high + args.flank
                    if region_start < 1 or region_end > chrom_len:
                        raise ValueError(
                            f"boundary_without_padding chrom_len={chrom_len} requested={region_start}-{region_end}"
                        )

                    body = "".join(get_seq(ref, chrom, s, e) for s, e in pairs)
                    if strand == "-":
                        body = rc(body)
                    table_protein = clean_protein(d.get("orf_sequence"))
                    translated = translate(body)
                    translation_match = translated == table_protein
                    translation_prefix_match = translated.rstrip("*") == table_protein.rstrip("*")
                    translation_counter["yes" if translation_match else "no"] += 1
                    translation_prefix_counter["yes" if translation_prefix_match else "no"] += 1

                    offsets = window_offsets(span, args.stride)
                    ordered_offsets = offsets if strand != "-" else list(reversed(offsets))
                    windows_per_orf[name] = len(ordered_offsets)

                    for window_index, offset in enumerate(ordered_offsets):
                        window_start = region_start + offset
                        window_end = window_start + args.window_len - 1
                        seq = get_seq(ref, chrom, window_start, window_end)
                        if len(seq) != args.window_len:
                            raise ValueError(f"short_window_without_padding len={len(seq)} at {chrom}:{window_start}-{window_end}")
                        if strand == "-":
                            seq = rc(seq)
                            transcript_offset = span - offset
                        else:
                            transcript_offset = offset
                        contains_n = "N" in seq.upper()
                        row = {
                            "orf_name": name,
                            "split": split,
                            "source_sheet": str(d.get("source_sheet", "")),
                            "evidence_group": str(d.get("evidence_group", "")),
                            "chrom": chrom,
                            "strand": strand,
                            "starts_1based": ";".join(str(x) for x in starts),
                            "ends_1based": ";".join(str(x) for x in ends),
                            "genomic_low": low,
                            "genomic_high": high,
                            "genomic_span_len": span,
                            "flank_bp": args.flank,
                            "window_len": args.window_len,
                            "stride": args.stride,
                            "window_index": window_index,
                            "window_count": len(ordered_offsets),
                            "window_start_1based": window_start,
                            "window_end_1based": window_end,
                            "transcript_offset_from_upstream_start": transcript_offset,
                            "gene_id": str(d.get("gene_id", "") or ""),
                            "gene_name": str(d.get("gene_name", "") or ""),
                            "transcript": str(d.get("transcript", "") or ""),
                            "orf_biotype": str(d.get("orf_biotype", "") or ""),
                            "gene_biotype": str(d.get("gene_biotype", "") or ""),
                            "orf_nt_len_extracted": len(body),
                            "translation_match": "yes" if translation_match else "no",
                            "translation_prefix_match": "yes" if translation_prefix_match else "no",
                            "contains_N": "yes" if contains_n else "no",
                            "seq_sha256": hashlib.sha256(seq.encode()).hexdigest(),
                        }
                        write_fasta_record(fasta_handles[split], make_header(row), seq)
                        writer.writerow(row)
                        counts["windows"] += 1
                        counts[f"orfs_{split}"] += 0
                        window_counts_by_split[split] += 1
                        length_counter[len(seq)] += 1
                        if contains_n:
                            n_counter[split] += 1
                    counts["orfs"] += 1
                except Exception as exc:
                    errors.append({"orf_name": name, "error": repr(exc), "row": {k: str(v) for k, v in d.items()}})
    finally:
        for h in fasta_handles.values():
            h.close()

    with errors_path.open("w") as h:
        for e in errors:
            h.write(json.dumps(e, ensure_ascii=False, sort_keys=True) + "\n")

    preprocess_prefixes = {
        "train": f"{prefix}_trainonly",
        "val": f"{prefix}_valonly",
        "test": f"{prefix}_testonly",
    }
    preproc_entries = []
    for split in ["train", "val", "test"]:
        preproc_entries.append({
            "datapaths": [str(fasta_paths[split])],
            "output_dir": args.preprocessed_dir,
            "output_prefix": preprocess_prefixes[split],
            "train_split": 1.0,
            "valid_split": 0.0,
            "test_split": 0.0,
            "hf_tokenizer_model_path": args.tokenizer,
            "workers": 1,
            "seed": 42,
            "overwrite": True,
        })

    def yaml_scalar(value):
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, float):
            return str(value)
        if isinstance(value, int):
            return str(value)
        return str(value)

    with args.preprocess_config.open("w") as h:
        for entry in preproc_entries:
            h.write("- datapaths:\n")
            for path in entry["datapaths"]:
                h.write(f"    - {path}\n")
            for key in ["output_dir", "output_prefix", "train_split", "valid_split", "test_split", "hf_tokenizer_model_path", "workers", "seed", "overwrite"]:
                h.write(f"  {key}: {yaml_scalar(entry[key])}\n")

    tokenizer_suffix = "nucleotide_fast_tokenizer_256"
    dataset_entries = [
        ("train", f"{args.preprocessed_dir}/{preprocess_prefixes['train']}_{tokenizer_suffix}_train"),
        ("validation", f"{args.preprocessed_dir}/{preprocess_prefixes['val']}_{tokenizer_suffix}_train"),
        ("test", f"{args.preprocessed_dir}/{preprocess_prefixes['test']}_{tokenizer_suffix}_train"),
    ]
    with args.dataset_config.open("w") as h:
        for split, dataset_prefix in dataset_entries:
            h.write(f"- dataset_split: {split}\n")
            h.write("  dataset_weight: 1.0\n")
            h.write(f"  dataset_prefix: {dataset_prefix}\n")

    split_orf_counts = Counter(split_by_orf.values())
    summary = {
        "source_xlsx": str(args.xlsx),
        "source_xlsx_sha256": hashlib.sha256(args.xlsx.read_bytes()).hexdigest(),
        "reference": str(args.reference),
        "split_manifest": str(args.split_manifest),
        "out_dir": str(args.out_dir),
        "flank_bp": args.flank,
        "window_len": args.window_len,
        "stride": args.stride,
        "no_padding": True,
        "records_in_source": len(rows),
        "orfs_written": counts["orfs"],
        "errors": len(errors),
        "windows_written": counts["windows"],
        "windows_by_split": dict(window_counts_by_split),
        "orfs_by_split_manifest": dict(split_orf_counts),
        "window_length_counts": dict(length_counter),
        "windows_with_reference_N_by_split": dict(n_counter),
        "windows_per_orf_min": min(windows_per_orf.values()) if windows_per_orf else None,
        "windows_per_orf_max": max(windows_per_orf.values()) if windows_per_orf else None,
        "translation_match": dict(translation_counter),
        "translation_prefix_match": dict(translation_prefix_counter),
        "fasta_paths": {k: str(v) for k, v in fasta_paths.items()},
        "manifest_tsv": str(manifest_path),
        "errors_jsonl": str(errors_path),
        "preprocess_config": str(args.preprocess_config),
        "dataset_config": str(args.dataset_config),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
