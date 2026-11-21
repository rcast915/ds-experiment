"""bench_split_ab.py — same-node A/B of the two two_prod splits on Black-Scholes.

Called by tests/run_split_ab.sh, which builds mlir-ds-opt twice (Veltkamp,
54f461b^; mask, current tree) and passes both binary paths. Each round copies
one binary into the plugin's fixed path and runs the DS Black-Scholes
benchmark; old/new order alternates per round. Native f64 (DS_BYPASS=1) is
timed every round as a control for node drift.

    python3 tests/bench_split_ab.py <live-binary> <old-binary> <new-binary> [rounds]
"""
import os, shutil, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_blackscholes as bs

live, old, new = sys.argv[1:4]
rounds = int(sys.argv[4]) if len(sys.argv) > 4 else 8
sizes = [1_048_576, 16_777_216]
t = {(v, n): [] for v in ("veltkamp", "mask", "f64") for n in sizes}
err = {}

print(f"warmup={bs.WARMUP_REPS}, reps={bs.BENCH_REPS} per measurement, {rounds} rounds\n")
print(f"{'round':>5} {'order':>15} {'batch':>11} {'veltkamp':>10} {'mask':>10} {'f64':>10}  (ms)")
for r in range(rounds):
    order = [("veltkamp", old), ("mask", new)]
    if r % 2:
        order.reverse()
    for n in sizes:
        row = {}
        for v, binary in order:
            shutil.copy2(binary, live)
            d = bs.run_bench(n, "float64", bypass=False)
            row[v] = d["median"] * 1e3 if d else float("nan")
            t[(v, n)].append(row[v])
            if d:
                err[(v, n)] = d["max_rel_err"]
        d = bs.run_bench(n, "float64", bypass=True)
        row["f64"] = d["median"] * 1e3 if d else float("nan")
        t[("f64", n)].append(row["f64"])
        print(f"{r + 1:>5} {order[0][0] + ' first':>15} {n:>11,} "
              f"{row['veltkamp']:>10.3f} {row['mask']:>10.3f} {row['f64']:>10.3f}")
shutil.copy2(new, live)

print("\nSummary (median over rounds, [min, max]):")
print(f"{'batch':>11} {'veltkamp':>22} {'mask':>22} {'mask/veltkamp':>14} {'f64':>22}")
for n in sizes:
    cells = []
    for v in ("veltkamp", "mask", "f64"):
        a = np.array(t[(v, n)])
        cells.append(f"{np.nanmedian(a):7.3f} [{np.nanmin(a):.3f}, {np.nanmax(a):.3f}]")
    ratio = np.nanmedian(t[("mask", n)]) / np.nanmedian(t[("veltkamp", n)])
    print(f"{n:>11,} {cells[0]:>22} {cells[1]:>22} {ratio:>13.3f}x {cells[2]:>22}")
print("\nDS max rel err:", {f"{v} {n:,}": f"{e:.2e}" for (v, n), e in sorted(err.items())})
