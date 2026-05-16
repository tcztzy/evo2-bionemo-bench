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
COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")

FIELDNAMES = [
    "orf_name", "source_sheet", "evidence_group", "chrm", "chrom", "starts_1based",
    "ends_1based", "strand", "transcript", "gene_id", "gene_name", "orf_biotype",
    "gene_biotype", "orf_nt_len_table", "orf_nt_len_extracted", "genomic_span_len",
    "context_len", "riboseq_evidence", "uniprot", "refseq_transcript",
    "phylocsf_120m", "peptide_supported", "hla_dataset", "translation_match",
    "translation_prefix_match", "body_sha256", "context_sha256",
]


def normalize_header(value: object) -> str:
    if value is None:
        return ""
    s = str(value).strip()
    s = s.replace("\n", " ").replace("\r", " ")
    s = " ".join(s.split())
    return s


def rc(seq: str) -> str:
    return seq.translate(COMP)[::-1].upper()


def translate(seq: str) -> str:
    seq = seq.upper().replace("U", "T")
    aas = []
    for i in range(0, len(seq) - 2, 3):
        codon = seq[i:i + 3]
        aas.append(CODON_TABLE.get(codon, "X"))
    return "".join(aas)


def clean_protein(seq: object) -> str:
    if seq is None:
        return ""
    return "".join(str(seq).split()).upper()


def parse_int_blocks(value: object) -> list[int]:
    if value is None:
        return []
    out = []
    for part in str(value).replace(",", ";").split(";"):
        part = part.strip()
        if not part:
            continue
        out.append(int(float(part)))
    return out


def chrom_name(chrm: object, ref_keys: set[str]) -> str:
    c = str(chrm).strip()
    c = c.removesuffix(".0")
    if c in ref_keys:
        return c
    aliases = []
    if c.startswith("chr"):
        aliases.append(c)
        aliases.append(c[3:])
    else:
        aliases.append("chrM" if c in {"M", "MT", "Mt", "mt"} else "chr" + c)
        aliases.append(c)
    if c in {"M", "MT", "Mt", "mt"}:
        aliases += ["MT", "M", "chrMT"]
    for a in aliases:
        if a in ref_keys:
            return a
    raise KeyError(f"chromosome {c!r} not found in reference")


def get_seq(ref: Fasta, chrom: str, start1: int, end1: int) -> str:
    if start1 < 1:
        start1 = 1
    chrom_len = len(ref[chrom])
    if end1 > chrom_len:
        end1 = chrom_len
    if start1 > end1:
        return ""
    # pyfaidx slicing is 0-based, end-exclusive; source coords are 1-based inclusive.
    return str(ref[chrom][start1 - 1:end1]).upper()


def write_fasta_record(handle, header: str, seq: str, width: int = 60) -> None:
    handle.write(f">{header}\n")
    for i in range(0, len(seq), width):
        handle.write(seq[i:i + width] + "\n")


def load_peptide_supported(wb) -> dict[str, dict[str, str]]:
    if "S11. Peptide-supported ORFs" not in wb.sheetnames:
        return {}
    ws = wb["S11. Peptide-supported ORFs"]
    headers = [normalize_header(c.value) for c in ws[1]]
    idx = {h: i for i, h in enumerate(headers) if h}
    out = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        name = row[idx.get("Ribo-seq ORF", -1)] if "Ribo-seq ORF" in idx else None
        if not name:
            continue
        name = str(name).strip()
        out[name] = {
            "gene": str(row[idx["gene"]]).strip() if "gene" in idx and row[idx["gene"]] is not None else "",
            "type": str(row[idx["type"]]).strip() if "type" in idx and row[idx["type"]] is not None else "",
            "hla_dataset": str(row[idx["HLA dataset"]]).strip() if "HLA dataset" in idx and row[idx["HLA dataset"]] is not None else "",
        }
    return out


def load_orf_rows(xlsx: Path) -> tuple[list[dict[str, object]], dict[str, dict[str, str]]]:
    wb = load_workbook(xlsx, read_only=True, data_only=True)
    peptide_supported = load_peptide_supported(wb)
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
    return rows, peptide_supported


def make_records(rows: list[dict[str, object]], peptide_supported: dict[str, dict[str, str]], ref: Fasta, flank: int):
    ref_keys = set(ref.keys())
    records = []
    errors = []
    for d in rows:
        name = str(d.get("orf_name", "")).strip()
        try:
            starts = parse_int_blocks(d.get("starts"))
            ends = parse_int_blocks(d.get("ends"))
            if not starts or len(starts) != len(ends):
                raise ValueError(f"bad blocks starts={starts} ends={ends}")
            pairs = sorted(zip(starts, ends))
            chrom = chrom_name(d.get("chrm"), ref_keys)
            strand = str(d.get("strand", "+")).strip() or "+"
            body_parts = [get_seq(ref, chrom, s, e) for s, e in pairs]
            body = "".join(body_parts)
            if strand == "-":
                body = rc(body)

            low = pairs[0][0]
            high = pairs[-1][1]
            context_pairs = [[s, e] for s, e in pairs]
            if strand == "-":
                # Genomic low side is transcript downstream; high side is transcript upstream.
                context_pairs[0][0] = max(1, context_pairs[0][0] - flank)
                context_pairs[-1][1] = min(len(ref[chrom]), context_pairs[-1][1] + flank)
            else:
                context_pairs[0][0] = max(1, context_pairs[0][0] - flank)
                context_pairs[-1][1] = min(len(ref[chrom]), context_pairs[-1][1] + flank)
            context = "".join(get_seq(ref, chrom, s, e) for s, e in context_pairs)
            if strand == "-":
                context = rc(context)

            table_protein = clean_protein(d.get("orf_sequence"))
            translated = translate(body)
            match = translated == table_protein
            prefix_match = translated.rstrip("*") == table_protein.rstrip("*")
            ps = peptide_supported.get(name, {})
            record = {
                "orf_name": name,
                "source_sheet": str(d.get("source_sheet", "")),
                "evidence_group": str(d.get("evidence_group", "")),
                "chrm": str(d.get("chrm", "")),
                "chrom": chrom,
                "starts_1based": ";".join(str(x) for x in starts),
                "ends_1based": ";".join(str(x) for x in ends),
                "strand": strand,
                "transcript": str(d.get("transcript", "") or ""),
                "gene_id": str(d.get("gene_id", "") or ""),
                "gene_name": str(d.get("gene_name", "") or ""),
                "orf_biotype": str(d.get("orf_biotype", "") or ""),
                "gene_biotype": str(d.get("gene_biotype", "") or ""),
                "orf_nt_len_table": str(d.get("orf_length", "") or ""),
                "orf_nt_len_extracted": len(body),
                "genomic_span_len": high - low + 1,
                "context_len": len(context),
                "riboseq_evidence": str(d.get("Riboseq_evidence", "") or ""),
                "uniprot": str(d.get("Uniprot", "") or ""),
                "refseq_transcript": str(d.get("RefSeq transcript", "") or ""),
                "phylocsf_120m": str(d.get("PhyloCSF (120 mammals)", "") or ""),
                "peptide_supported": "yes" if name in peptide_supported else "no",
                "hla_dataset": ps.get("hla_dataset", ""),
                "translation_match": "yes" if match else "no",
                "translation_prefix_match": "yes" if prefix_match else "no",
                "body_sha256": hashlib.sha256(body.encode()).hexdigest(),
                "context_sha256": hashlib.sha256(context.encode()).hexdigest(),
                "body_seq": body,
                "context_seq": context,
                "table_protein": table_protein,
                "translated_protein": translated,
            }
            records.append(record)
        except Exception as exc:
            errors.append({"orf_name": name, "error": repr(exc), "row": {k: str(v) for k, v in d.items()}})
    return records, errors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", required=True, type=Path)
    ap.add_argument("--reference", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--flank", type=int, default=1000)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows, peptide_supported = load_orf_rows(args.xlsx)
    ref = Fasta(str(args.reference), sequence_always_upper=True, read_ahead=1000000)
    records, errors = make_records(rows, peptide_supported, ref, args.flank)

    stem = f"ncorf_splice_context_{args.flank}bp"
    body_fa = args.out_dir / "ncorf_orf_body.fa"
    context_fa = args.out_dir / f"{stem}.fa"
    manifest_jsonl = args.out_dir / "ncorf_manifest.jsonl"
    tsv_path = args.out_dir / "ncorf_manifest.tsv"
    errors_path = args.out_dir / "ncorf_errors.jsonl"
    summary_path = args.out_dir / "ncorf_summary.json"

    with body_fa.open("w") as body_h, context_fa.open("w") as ctx_h, manifest_jsonl.open("w") as js_h, tsv_path.open("w", newline="") as tsv_h:
        writer = csv.DictWriter(tsv_h, fieldnames=FIELDNAMES, delimiter="\t")
        writer.writeheader()
        for r in records:
            header = "|".join([
                r["orf_name"], r["evidence_group"], r["orf_biotype"].replace(" ", "_"),
                f'{r["chrom"]}:{r["starts_1based"]}-{r["ends_1based"]}:{r["strand"]}',
                f'gene={r["gene_name"]}', f'tx={r["transcript"]}'
            ])
            write_fasta_record(body_h, header, r["body_seq"])
            write_fasta_record(ctx_h, header + f"|flank={args.flank}", r["context_seq"])
            js = {k: v for k, v in r.items() if k not in {"body_seq", "context_seq", "table_protein", "translated_protein"}}
            js_h.write(json.dumps(js, ensure_ascii=False, sort_keys=True) + "\n")
            writer.writerow({k: r[k] for k in FIELDNAMES})

    with errors_path.open("w") as h:
        for e in errors:
            h.write(json.dumps(e, ensure_ascii=False, sort_keys=True) + "\n")

    counts = Counter(r["evidence_group"] for r in records)
    biotypes = Counter(r["orf_biotype"] for r in records)
    translation = Counter(r["translation_match"] for r in records)
    translation_prefix = Counter(r["translation_prefix_match"] for r in records)
    peptide = Counter(r["peptide_supported"] for r in records)
    context_lengths = [int(r["context_len"]) for r in records]
    body_lengths = [int(r["orf_nt_len_extracted"]) for r in records]
    summary = {
        "source_xlsx": str(args.xlsx),
        "source_xlsx_sha256": hashlib.sha256(args.xlsx.read_bytes()).hexdigest(),
        "reference": str(args.reference),
        "reference_fai": str(args.reference) + ".fai",
        "flank_bp": args.flank,
        "rows_in_sheets": len(rows),
        "records_written": len(records),
        "errors": len(errors),
        "counts_by_evidence_group": dict(counts),
        "counts_by_biotype": dict(biotypes),
        "translation_match": dict(translation),
        "translation_prefix_match": dict(translation_prefix),
        "peptide_supported": dict(peptide),
        "body_nt_total": sum(body_lengths),
        "context_nt_total": sum(context_lengths),
        "body_nt_min": min(body_lengths) if body_lengths else None,
        "body_nt_max": max(body_lengths) if body_lengths else None,
        "context_nt_min": min(context_lengths) if context_lengths else None,
        "context_nt_max": max(context_lengths) if context_lengths else None,
        "outputs": {
            "body_fasta": str(body_fa),
            "context_fasta": str(context_fa),
            "manifest_jsonl": str(manifest_jsonl),
            "manifest_tsv": str(tsv_path),
            "errors_jsonl": str(errors_path),
        },
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
