#!/usr/bin/env python
from __future__ import annotations

import csv
import re
import statistics
import sys
from pathlib import Path

SUMMARY = Path(sys.argv[1])
TRAIN_RE = re.compile(
    r"iteration\s+(?P<step>\d+)\s*/\s*(?P<total>\d+).*?"
    r"elapsed time per iteration \(ms\):\s*(?P<ms>[0-9.]+).*?"
    r"throughput per GPU \(TFLOP/s/GPU\):\s*(?P<tflops>[0-9.]+).*?"
    r"lm loss:\s*(?P<loss>[0-9.E+-]+).*?"
    r"number of skipped iterations:\s*(?P<skip>\d+).*?number of nan iterations:\s*(?P<nan>\d+)"
)

print("label\tseq\tmbs\trc\tpoints\tstable_steps\tmedian_ms\tmean_ms\tmedian_tflops\tmean_tflops\tmax_tflops\tlast_loss\tskip\tnan\tresult_dir")
with SUMMARY.open(newline="") as f:
    for row in csv.DictReader(f, delimiter="\t"):
        d = Path(row["result_dir"])
        log = d / "train.log"
        pts = []
        if log.exists():
            for line in log.read_text(errors="replace").splitlines():
                m = TRAIN_RE.search(line)
                if m:
                    pts.append({k: float(m.group(k)) if k in {"ms", "tflops", "loss"} else int(m.group(k)) for k in ["step", "total", "ms", "tflops", "loss", "skip", "nan"]})
        # Drop first two warmup/graph steps and final teardown-ish step when possible.
        stable = [p for p in pts if p["step"] >= 3 and p["step"] < max([q["step"] for q in pts], default=0)]
        if len(stable) < 3:
            stable = pts
        def fmt(x: float) -> str:
            return f"{x:.3f}"
        if stable:
            median_ms = fmt(statistics.median(p["ms"] for p in stable))
            mean_ms = fmt(statistics.mean(p["ms"] for p in stable))
            median_tf = fmt(statistics.median(p["tflops"] for p in stable))
            mean_tf = fmt(statistics.mean(p["tflops"] for p in stable))
            max_tf = fmt(max(p["tflops"] for p in stable))
            steps = f"{stable[0]['step']}-{stable[-1]['step']}"
        else:
            median_ms = mean_ms = median_tf = mean_tf = max_tf = steps = ""
        print("\t".join(map(str, [
            row["label"], row["seq_length"], row["micro_batch_size"], row["rc"], len(pts), steps,
            median_ms, mean_ms, median_tf, mean_tf, max_tf,
            pts[-1]["loss"] if pts else "", max([p["skip"] for p in pts], default=""), max([p["nan"] for p in pts], default=""), row["result_dir"]
        ])))
