"""diag_ds_ops_binned.py — the per-op accuracy of diag_ds_ops_mp.py, binned.

Same inputs (seed 2026, same input sets), same 50-digit decimal reference and
same GPU runs as tests/diag_ds_ops_mp.py (imported, not copied), but each
input set's errors are reported per bin of the exact result's magnitude, so
that the DS range limit at the small end (the low word goes subnormal once
|result| is below ~2^-102 ~ 2e-31) is separated from the operation's own
error. For log, bins are by distance from 1 instead, with absolute error next
to relative (log x ~ x - 1 near 1, so its relative error is inflated there).

Errors: DS in units of 2^-49 and plain, f64 in units of 2^-53 and plain.

    PJRT_NAMES_AND_LIBRARY_PATHS=cuda:<plugin> python3 tests/diag_ds_ops_binned.py [n_random]
"""
import os
import sys
import tempfile
from decimal import Decimal

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diag_ds_ops_mp import U49, U53, input_sets, reference, rel_errors, run_gpu  # noqa: E402

# |exact result| bins (lower edges, decades); the first catches everything below 1e-30.
MAG_EDGES = [0.0, 1e-30, 1e-26, 1e-20, 1e-10, 1e10, 1e20, 1e30, np.inf]
# |x - 1| bins for log.
LOG_EDGES = [0.0, 2.0 ** -20, 2.0 ** -10, 2.0 ** -4, 0.5, np.inf]


def fmt_edges(lo, hi):
    f = lambda v: "0" if v == 0 else ("inf" if v == np.inf else f"{v:.0e}")
    return f"[{f(lo)}, {f(hi)})"


def stats(e):
    return f"max {e.max():11.2f}  p99.9 {np.quantile(e, 0.999):10.2f}  median {np.median(e):7.3f}"


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
    if not os.environ.get("PJRT_NAMES_AND_LIBRARY_PATHS"):
        print("Needs the PJRT plugin (set PJRT_NAMES_AND_LIBRARY_PATHS).")
        return 1
    rng = np.random.default_rng(2026)          # as diag_ds_ops_mp.main
    sets = input_sets(rng, n)
    print("=" * 112)
    print(f"  DS per-op accuracy vs 50-digit reference, binned; {n:,} random inputs per op "
          "(inputs of diag_ds_ops_mp.py)")
    print("  DS raw (hi, lo) pairs; units: DS 2^-49 (~1.78e-15), f64 2^-53 (~1.11e-16); "
          "'plain' = the max as a number")
    print("=" * 112)
    with tempfile.TemporaryDirectory() as tmp:
        for op, lst in sets.items():
            print(f"\n[{op}]")
            for name, a, b in lst:
                ref = reference(op, a, b)
                mag = np.array([float(abs(r)) for r in ref])
                if op == "log":
                    key, edges, label = np.abs(a - 1.0), LOG_EDGES, "|x - 1| in"
                else:
                    key, edges, label = mag, MAG_EDGES, "|result| in"
                out = {}
                for mode in ("ds", "f64"):
                    res = run_gpu(op, mode, a, b, tmp)
                    if res is None:
                        continue
                    rel = rel_errors(ref, *res)
                    ab = np.array([float(abs(Decimal(h) + Decimal(l) - r))
                                   for r, h, l in zip(ref, res[0].tolist(), res[1].tolist())]) \
                        if op == "log" else None
                    out[mode] = (rel, ab)
                print(f"  {name}  (n={len(a):,})")
                for lo, hi in zip(edges[:-1], edges[1:]):
                    m = (key >= lo) & (key < hi)
                    cnt = int(m.sum())
                    if cnt == 0:
                        continue
                    print(f"    {label} {fmt_edges(lo, hi):<18} n={cnt:>9,}")
                    for mode, unit, tag in (("ds", U49, "DS "), ("f64", U53, "f64")):
                        if mode not in out:
                            continue
                        rel, ab = out[mode]
                        e = rel[m]
                        e = e[np.isfinite(e)]
                        if e.size == 0:
                            print(f"      {tag} all non-finite")
                            continue
                        line = f"      {tag} {stats(e / unit)}   plain max {e.max():.2e}"
                        if ab is not None:
                            line += f"   abs max {ab[m].max():.2e}"
                        print(line)
    print("\nNotes:")
    print("  Bins are by the exact result (log: by the input's distance from 1). A DS result whose")
    print("  magnitude is below ~2e-31 cannot hold a normal f32 low word, so its error there is the")
    print("  format's range limit, not the operation's.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
