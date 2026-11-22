"""bench_variants.py — same-node comparison of pass variants on Black-Scholes.

A variant is a set of environment variables the pass reads at compile time
(DS_SPLIT, DS_MUL_RENORM, ...), so one build serves all of them. For each
variant this records:

  1. what XLA makes of Black-Scholes at 16M: kernel count and the DRAM traffic
     implied by kernel inputs/outputs, in bytes per option
     (tests/hlo_kernel_io.py on the optimized HLO);
  2. the median time per call at each batch size, over several rounds; the
     order of the variants rotates every round, and native f64
     (DS_BYPASS=1) is timed each round as a drift control.

    python3 tests/bench_variants.py <rounds> <sizes,comma,separated> \
        name=VAR=val,VAR=val  name=VAR=val ...

Run under the PJRT plugin (PJRT_NAMES_AND_LIBRARY_PATHS), e.g. from
tests/run_variants.sh.
"""
import glob
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_blackscholes as bs      # noqa: E402
import hlo_kernel_io                 # noqa: E402

VARIANT_VARS = ("DS_SPLIT", "DS_MUL_RENORM", "DS_ADD_RENORM")


def parse_variant(spec):
    name, _, rest = spec.partition("=")
    env = {}
    for kv in filter(None, rest.split(",")):
        k, _, v = kv.partition("=")
        env[k] = v
    return name, env


def set_env(env):
    for k in VARIANT_VARS:
        os.environ.pop(k, None)
    os.environ.update(env)


def hlo_traffic(env):
    set_env(env)
    with tempfile.TemporaryDirectory() as d:
        os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS_BASE", "") + f" --xla_dump_to={d}").strip()
        saved = bs.WARMUP_REPS, bs.BENCH_REPS
        bs.WARMUP_REPS, bs.BENCH_REPS = 0, 1
        r = bs.run_bench(16_777_216, "float64", bypass=False)
        bs.WARMUP_REPS, bs.BENCH_REPS = saved
        os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS_BASE", "")
        files = sorted(glob.glob(f"{d}/*after_optimizations.txt"), key=os.path.getsize)
        if not files:
            return None, None, r
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            k, total = hlo_kernel_io.main(files[-1])
        return k, total, r


def main():
    rounds = int(sys.argv[1])
    sizes = [int(s) for s in sys.argv[2].split(",")]
    variants = [parse_variant(s) for s in sys.argv[3:]]
    names = [n for n, _ in variants]

    print("Variants:")
    for n, env in variants:
        print(f"  {n:16s} {' '.join(f'{k}={v}' for k, v in env.items()) or '(defaults)'}")

    print("\nOptimized HLO, Black-Scholes 16M (one compile per variant):")
    print(f"  {'variant':16s} {'kernels':>7s} {'B/option':>9s} {'DS rel err':>11s}")
    traffic = {}
    for n, env in variants:
        k, total, r = hlo_traffic(env)
        traffic[n] = total
        err = f"{r['max_rel_err']:.2e}" if r else "ERR"
        tot = f"{total:9.1f}" if total is not None else f"{'?':>9s}"
        print(f"  {n:16s} {k if k is not None else '?':>7} {tot} {err:>11s}")

    print(f"\nTiming: warmup={bs.WARMUP_REPS}, reps={bs.BENCH_REPS} per measurement, "
          f"{rounds} rounds, variant order rotated each round (ms)")
    t = {(n, s): [] for n in names + ["f64"] for s in sizes}
    print(f"  {'round':>5} {'batch':>11} " + " ".join(f"{n:>14s}" for n in names) + f" {'f64':>10s}")
    for r in range(rounds):
        order = variants[r % len(variants):] + variants[:r % len(variants)]
        for s in sizes:
            row = {}
            for n, env in order:
                set_env(env)
                d = bs.run_bench(s, "float64", bypass=False)
                row[n] = d["median"] * 1e3 if d else float("nan")
                t[(n, s)].append(row[n])
            set_env({})
            d = bs.run_bench(s, "float64", bypass=True)
            row["f64"] = d["median"] * 1e3 if d else float("nan")
            t[("f64", s)].append(row["f64"])
            print(f"  {r + 1:>5} {s:>11,} " + " ".join(f"{row[n]:>14.3f}" for n in names)
                  + f" {row['f64']:>10.3f}", flush=True)
    set_env({})

    base = names[0]
    print(f"\nSummary: median over rounds [min, max] ms; ratio is to '{base}'; f64/DS is the speedup over native f64")
    for s in sizes:
        f64 = np.nanmedian(t[("f64", s)])
        print(f"  batch {s:,}   (f64 {f64:.3f} ms [{np.nanmin(t[('f64', s)]):.3f}, {np.nanmax(t[('f64', s)]):.3f}])")
        b = np.nanmedian(t[(base, s)])
        for n in names:
            a = np.array(t[(n, s)])
            m = np.nanmedian(a)
            print(f"    {n:16s} {m:8.3f} [{np.nanmin(a):.3f}, {np.nanmax(a):.3f}]   "
                  f"x{m / b:.3f} vs {base}   f64/DS {f64 / m:.2f}x   "
                  f"{(traffic[n] or float('nan')):.0f} B/option")


if __name__ == "__main__":
    main()
