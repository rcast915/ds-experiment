"""
Range tests for DS multiply and divide: large operands and products near
FLT_MAX.

The pass used to split operands with Veltkamp's method (t = 4097*a), which
overflows for |a| > FLT_MAX/4097 ~ 8.3e34 and turned the product error into
NaN even when the product was in range: 1e35 * 1e-3 gave (1e32, NaN), and
every quotient above ~8e34 gave (NaN, NaN), since divide forms
two_prod(b_hi, t1). The split is now a bit mask (emitSplit in
DsTransformPass.cpp), which has no multiply and truncates toward zero, so
neither the split nor a_hi*b_hi can overflow when the product is in range.

  Section 1 — NumPy Reference
    ds_ref.ds_mul / ds_div against exact products (f64 holds any product of
    two f32 exactly) and f64 quotients, for operands up to FLT_MAX and
    products up to FLT_MAX. Also confirms the old Veltkamp split fails on
    the same inputs, so the test would have caught the bug.

  Section 3 — GPU Numerical
    The same mul / div through the plugin. Outputs are f32 (rounded at
    func.return), so the check is: finite, and within 1 ulp of the f64
    result. With DS_RETURN_PAIRS=1 the raw (hi, lo) pair is returned and
    checked against the DS bound.

Not covered (documented limits, unchanged by this fix): results that
overflow f32 (DS has f32's exponent range), and products or quotients below
~1e-30, where lo goes subnormal and accuracy falls toward f32 level.

Usage (inside the container, after ds_setup.sh):
  python3 tests/test_ds_range.py                       # NumPy section only
  PJRT_NAMES_AND_LIBRARY_PATHS="cuda:/src/ds_experiment/pjrt_plugin/build/libds_pjrt_plugin.so" \\
      python3 tests/test_ds_range.py
"""

import os
import sys
from pathlib import Path

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TESTS_DIR.parent
sys.path.insert(0, str(TESTS_DIR))
import ds_ref

PLUGIN_SO = PROJECT_ROOT / "pjrt_plugin" / "build" / "libds_pjrt_plugin.so"

DS_REL_ERR_BOUND = 2.0 ** -40      # same class as the mul/div unit tests
FLT_MAX = float(np.finfo(np.float32).max)
N = 20000

_failures = []


def check(label, cond, detail=""):
    if cond:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label}" + (f"\n         {detail}" if detail else ""))
        _failures.append(label)


def skip(label, reason):
    print(f"  SKIP  {label}  [{reason}]")


def rand_f32(rng, e_lo, e_hi, n):
    """Random f32 with exponents in [e_lo, e_hi), random sign."""
    m = rng.uniform(1.0, 2.0, n)
    e = rng.integers(e_lo, e_hi, n)
    s = rng.choice([-1.0, 1.0], n)
    return (s * np.ldexp(m, e)).astype(np.float32)


def input_sets(rng):
    """(name, op, a, b) with every exact result inside f32's normal range."""
    sets = []
    # mul: one operand above the old split limit (2^116), the other small
    a = rand_f32(rng, 110, 127, N); b = rand_f32(rng, -60, 0, N)
    sets.append(("mul: |a| in [2^110, 2^127], |b| < 1", "mul", a, b))
    sets.append(("mul: same, operands swapped", "mul", b, a))
    # mul: products in [FLT_MAX/4, FLT_MAX] from two mid-size operands
    a = rand_f32(rng, 63, 64, N)
    t = rng.uniform(0.25, 1.0, N) * FLT_MAX / np.abs(a.astype(np.float64))
    b = np.copysign(t, rng.choice([-1.0, 1.0], N)).astype(np.float32)
    keep = np.abs(a.astype(np.float64) * b.astype(np.float64)) <= FLT_MAX
    sets.append(("mul: |a*b| in [FLT_MAX/4, FLT_MAX]", "mul", a[keep], b[keep]))
    # div: large dividend, moderate divisor
    a = rand_f32(rng, 110, 127, N); b = rand_f32(rng, 0, 10, N)
    sets.append(("div: |a| in [2^110, 2^127], |b| in [1, 2^10)", "div", a, b))
    # div: large quotient from a small divisor
    a = rand_f32(rng, 0, 20, N); b = rand_f32(rng, -100, -90, N)
    sets.append(("div: quotient in [2^90, 2^120]", "div", a, b))
    # div: large divisor (two_prod(b_hi, t1) with |b_hi| > 2^116)
    a = rand_f32(rng, 110, 127, N); b = rand_f32(rng, 117, 127, N)
    sets.append(("div: |b| in [2^117, 2^127]", "div", a, b))
    return sets


def exact(op, a, b):
    a64 = a.astype(np.float64); b64 = b.astype(np.float64)
    return a64 * b64 if op == "mul" else a64 / b64


def run_numpy_tests():
    print("\n[Section 1: NumPy Reference]\n")
    rng = np.random.default_rng(20261120)
    fn = {"mul": ds_ref.ds_mul, "div": ds_ref.ds_div}
    for name, op, a, b in input_sets(rng):
        truth = exact(op, a, b)
        res = np.array([fn[op](x, np.float32(0), y, np.float32(0))
                        for x, y in zip(a, b)], dtype=np.float64)
        got = res[:, 0] + res[:, 1]
        rel = np.abs(got - truth) / np.abs(truth)
        n_bad = int(np.sum(~np.isfinite(got)))
        worst = np.nanmax(np.where(np.isfinite(rel), rel, np.inf))
        check(f"{name}: {len(a)} cases, all finite, max rel err {worst:.2e} "
              f"< 2^-40", n_bad == 0 and worst < DS_REL_ERR_BOUND,
              f"{n_bad} non-finite")

    # The old split fails on the same kind of input, so this test would
    # have caught the bug.
    def veltkamp(x):
        with np.errstate(over="ignore", invalid="ignore"):
            c = np.float32(4097.0) * x
            hi = c - (c - x)
            return hi, x - hi
    hi, lo = veltkamp(np.float32(1e35))
    check("old Veltkamp split of 1e35 is non-finite (regression guard)",
          not (np.isfinite(hi) and np.isfinite(lo)), f"got ({hi}, {lo})")
    hi, lo = ds_ref.split(np.float32(1e35))
    check("mask split of 1e35 is exact, 12-bit halves",
          float(hi) + float(lo) == float(np.float32(1e35))
          and (np.asarray(hi).view(np.uint32) & 0xFFF) == 0,
          f"got ({hi}, {lo})")


def run_gpu_tests():
    print("\n[Section 3: GPU Numerical]\n")
    if (not os.environ.get("PJRT_NAMES_AND_LIBRARY_PATHS")
            or os.environ.get("DS_BYPASS") == "1" or not PLUGIN_SO.exists()):
        skip("all GPU numerical tests",
             "PJRT plugin not configured (set PJRT_NAMES_AND_LIBRARY_PATHS)")
        return
    try:
        import jax
        import jax.numpy as jnp
    except ImportError:
        skip("all GPU numerical tests", "JAX not available")
        return

    pairs = os.environ.get("DS_RETURN_PAIRS") == "1"
    # Under DS_RETURN_PAIRS=1 a function returning the *same* SSA value twice
    # gets (hi, lo). `(a * b, a * b)` traces to two multiplies, each returned
    # once, so it would come back as (hi, hi): compute r once.
    def twice(op):
        def f(a, b):
            r = op(a, b)
            return r, r
        return f
    if pairs:
        fns = {"mul": jax.jit(twice(lambda a, b: a * b)),
               "div": jax.jit(twice(lambda a, b: a / b))}
    else:
        fns = {"mul": jax.jit(lambda a, b: a * b),
               "div": jax.jit(lambda a, b: a / b)}
    rng = np.random.default_rng(20261120)
    for name, op, a, b in input_sets(rng):
        truth = exact(op, a, b)
        out = fns[op](jnp.asarray(a), jnp.asarray(b))
        if pairs:
            hi, lo = (np.asarray(x, dtype=np.float64) for x in out)
            got = hi + lo
            bound, what = DS_REL_ERR_BOUND, "2^-40 (pair)"
        else:
            got = np.asarray(out, dtype=np.float64)
            bound, what = 2.0 ** -23, "1 ulp (f32 output)"
        rel = np.abs(got - truth) / np.abs(truth)
        n_bad = int(np.sum(~np.isfinite(got)))
        worst = np.nanmax(np.where(np.isfinite(rel), rel, np.inf))
        check(f"{name}: all finite, max rel err {worst:.2e} < {what}",
              n_bad == 0 and worst < bound, f"{n_bad} non-finite")


if __name__ == "__main__":
    run_numpy_tests()
    run_gpu_tests()
    print()
    if _failures:
        print(f"{len(_failures)} FAILED:")
        for f in _failures:
            print(f"  - {f}")
        sys.exit(1)
    print("All range tests passed.")
