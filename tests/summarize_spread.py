"""Summarize per-call times written by the benchmarks under DS_SPREAD_OUT.

    python3 tests/summarize_spread.py results/spread_<gpu>_<label>.jsonl

One line per configuration: calls, median, min, max, interquartile range,
and (max - min) and IQR as a percentage of the median.
"""
import json
import sys

import numpy as np


def main(path):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    print(f"  {'bench':<13} {'configuration':<22} {'calls':>5} {'median ms':>11} {'min':>11} "
          f"{'max':>11} {'p25':>11} {'p75':>11} {'range %':>8} {'IQR %':>7}")
    for r in rows:
        t = np.asarray(r["times_ms"], dtype=float)
        med = float(np.median(t))
        p25, p75 = np.percentile(t, [25, 75])
        print(f"  {r['bench']:<13} {r['config']:<22} {t.size:>5} {med:>11.3f} {t.min():>11.3f} "
              f"{t.max():>11.3f} {p25:>11.3f} {p75:>11.3f} {100 * (t.max() - t.min()) / med:>7.1f}% "
              f"{100 * (p75 - p25) / med:>6.1f}%")
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
