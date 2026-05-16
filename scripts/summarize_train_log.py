#!/usr/bin/env python
"""Summarize Megatron/BioNeMo train.log files into a TSV row."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from statistics import mean, median

TRAIN_RE = re.compile(
    r"\[(?P<time>[^\]]+)\]\s+iteration\s+(?P<step>\d+)\s*/\s*(?P<total>\d+).*?"
    r"elapsed time per iteration \(ms\):\s*(?P<ms>[0-9.]+).*?"
    r"throughput per GPU \(TFLOP/s/GPU\):\s*(?P<tflops>[0-9.]+).*?"
    r"lm loss:\s*(?P<loss>[0-9.E+-]+).*?"
    r"number of skipped iterations:\s*(?P<skip>\d+).*?number of nan iterations:\s*(?P<nan>\d+)"
)

OVERRIDE_RE = re.compile(r"EVO2_WRAPPER_OVERRIDES (?P<text>.*)")


def parse_log(path: Path) -> dict[str, str | float | int]:
    points = []
    overrides: list[str] = []
    saw_oom = False
    saw_traceback = False
    text = path.read_text(errors="replace") if path.exists() else ""
    for line in text.splitlines():
        if "out of memory" in line.lower() or "cuda oom" in line.lower():
            saw_oom = True
        if "Traceback (most recent call last)" in line:
            saw_traceback = True
        om = OVERRIDE_RE.search(line)
        if om:
            overrides.append(om.group("text"))
        m = TRAIN_RE.search(line)
        if m:
            points.append(
                {
                    "time": m.group("time"),
                    "step": int(m.group("step")),
                    "total": int(m.group("total")),
                    "ms": float(m.group("ms")),
                    "tflops": float(m.group("tflops")),
                    "loss": float(m.group("loss")),
                    "skip": int(m.group("skip")),
                    "nan": int(m.group("nan")),
                }
            )
    if not points:
        return {
            "points": 0,
            "latest_step": "",
            "latest_total": "",
            "latest_time": "",
            "latest_loss": "",
            "avg_ms_last20": "",
            "median_ms_last20": "",
            "avg_tflops_last20": "",
            "median_tflops_last20": "",
            "max_tflops": "",
            "max_skip": "",
            "max_nan": "",
            "saw_oom": int(saw_oom),
            "saw_traceback": int(saw_traceback),
            "overrides": " | ".join(overrides[-3:]),
        }
    tail = points[-20:]
    return {
        "points": len(points),
        "latest_step": points[-1]["step"],
        "latest_total": points[-1]["total"],
        "latest_time": points[-1]["time"],
        "latest_loss": f"{points[-1]['loss']:.6g}",
        "avg_ms_last20": f"{mean(p['ms'] for p in tail):.1f}",
        "median_ms_last20": f"{median(p['ms'] for p in tail):.1f}",
        "avg_tflops_last20": f"{mean(p['tflops'] for p in tail):.3f}",
        "median_tflops_last20": f"{median(p['tflops'] for p in tail):.3f}",
        "max_tflops": f"{max(p['tflops'] for p in points):.3f}",
        "max_skip": max(p["skip"] for p in points),
        "max_nan": max(p["nan"] for p in points),
        "saw_oom": int(saw_oom),
        "saw_traceback": int(saw_traceback),
        "overrides": " | ".join(overrides[-3:]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--summary-tsv", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--optimizer", required=True)
    parser.add_argument("--seq-length", type=int, required=True)
    parser.add_argument("--micro-batch-size", type=int, required=True)
    parser.add_argument("--global-batch-size", type=int, required=True)
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--rc", type=int, required=True)
    parser.add_argument("--result-dir", required=True)
    args = parser.parse_args()

    row: dict[str, str | int | float] = {
        "label": args.label,
        "optimizer": args.optimizer,
        "seq_length": args.seq_length,
        "micro_batch_size": args.micro_batch_size,
        "global_batch_size": args.global_batch_size,
        "max_steps": args.max_steps,
        "rc": args.rc,
        "result_dir": args.result_dir,
    }
    row.update(parse_log(args.log))

    args.summary_tsv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not args.summary_tsv.exists() or args.summary_tsv.stat().st_size == 0
    with args.summary_tsv.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()), delimiter="\t")
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    print("SUMMARY_ROW", "\t".join(str(row[k]) for k in row))


if __name__ == "__main__":
    main()
