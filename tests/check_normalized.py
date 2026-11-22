"""check_normalized.py — are the DS pairs the pass returns on the GPU normalized?

A pair (hi, lo) is normalized when hi == RN(hi + lo) in f32, i.e. |lo| <= ulp(hi)/2
with ties going to even. The hi-first compare (emitDsCompare) assumes it.

Each op runs through the plugin with DS_RETURN_PAIRS=1 on f64 inputs (which the
pass splits into pairs with a real lo word), returning the raw (hi, lo). Counts
the pairs that are not normalized, and how many of those are exact ties
(|lo| == ulp(hi)/2), which no compare can misorder against a different value.

    PJRT_NAMES_AND_LIBRARY_PATHS=cuda:<plugin> python3 tests/check_normalized.py
"""
import os
os.environ["DS_RETURN_PAIRS"] = "1"
os.environ["JAX_ENABLE_X64"] = "1"
import numpy as np
import jax
import jax.numpy as jnp

rng = np.random.default_rng(3)
N = 1 << 20


def rv(n, e_lo=-20, e_hi=20, pos=False):
    v = rng.uniform(1, 2, n) * 2.0 ** rng.integers(e_lo, e_hi, n)
    return v if pos else v * rng.choice([-1.0, 1.0], n)


def pair(fn):
    def f(*a):
        r = fn(*a)
        return r, r
    return jax.jit(f)


v = rv(N)
CASES = [
    ("add, random", lambda a, b: a + b, (rv(N), rv(N))),
    ("add, near-cancelling", lambda a, b: a + b,
     (v, -v * (1 + rng.integers(-8, 9, N) * 2.0 ** -23))),
    ("sub, near-cancelling", lambda a, b: a - b,
     (v, v * (1 + rng.integers(-8, 9, N) * 2.0 ** -23))),
    ("mul, random", lambda a, b: a * b, (rv(N), rv(N))),
    ("div, random", lambda a, b: a / b, (rv(N), rv(N))),
    ("sqrt", lambda a: jnp.sqrt(a), (rv(N, pos=True),)),
    ("exp, x in [-87, 88]", lambda a: jnp.exp(a), (rng.uniform(-87, 88, N),)),
    ("log, x in [e^-80, e^80]", lambda a: jnp.log(a), (np.exp(rng.uniform(-80, 80, N)),)),
    ("a*b + c (mul feeding add)", lambda a, b, c: a * b + c, (rv(N), rv(N), rv(N))),
]

print(f"device: {jax.devices()[0].device_kind}; DS_SPLIT={os.environ.get('DS_SPLIT', '(default)')} "
      f"DS_MUL_RENORM={os.environ.get('DS_MUL_RENORM', '(default)')} "
      f"DS_ADD_RENORM={os.environ.get('DS_ADD_RENORM', '(default)')}; {N:,} inputs per case")
for name, fn, args in CASES:
    hi, lo = (np.asarray(x).astype(np.float32) for x in pair(fn)(*[jnp.asarray(a) for a in args]))
    fin = np.isfinite(hi) & np.isfinite(lo) & (hi != 0)
    bad = fin & (np.float32(hi + lo) != hi)
    ties = bad & (np.abs(lo) == np.spacing(np.abs(hi)) / 2)
    ratio = np.abs(lo[fin]) / np.spacing(np.abs(hi[fin]))
    print(f"  {name:28s} not normalized: {int(bad.sum()):>8,} ({100 * bad.sum() / fin.sum():.3f}%),"
          f" of which exact ties {int(ties.sum()):>6,};  max |lo|/ulp(hi) {ratio.max():.4f}")
