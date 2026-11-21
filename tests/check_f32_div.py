"""check_f32_div.py — are XLA's native f32 divide and sqrt on this GPU
correctly rounded?

Runs plain f32 a / b and sqrt(a) on the GPU with the DS pass bypassed
(DS_BYPASS=1). The reference is the correctly rounded result, computed
exactly: the f64 quotient (or square root) of the f32 inputs rounded once to
f32. That is correctly rounded because f64 carries 53 >= 2*24 + 2 bits, so
the double rounding cannot change the result; the script also checks that it
equals NumPy's IEEE f32 result on every input. Prints how many GPU results
differ from it and by how many ulps. Inputs: random significands over several
exponent ranges, including the ones in test_ds_range.py.
"""
import os
os.environ["DS_BYPASS"] = "1"
import numpy as np
import jax, jax.numpy as jnp

rng = np.random.default_rng(1)
N = 1 << 20
def rand(e_lo, e_hi):
    m = rng.uniform(1.0, 2.0, N); e = rng.integers(e_lo, e_hi, N)
    return (m * 2.0 ** e * rng.choice([-1.0, 1.0], N)).astype(np.float32)

cases = [("|a|,|b| in [2^-10, 2^10)", rand(-10, 10), rand(-10, 10)),
         ("a in [2^110,2^127], b in [1,2^10)", rand(110, 127), rand(0, 10)),
         ("a in [1,2^20), b in [2^-100,2^-90)", rand(0, 20), rand(-100, -90)),
         ("a in [2^110,2^127], b in [2^117,2^127]", rand(110, 127), rand(117, 127))]
div = jax.jit(lambda a, b: a / b)
print(f"device: {jax.devices()[0].device_kind}, {N:,} pairs per case")
def report(name, got, ref, ref_np):
    ok = np.isfinite(ref) & (ref != 0)
    same_ref = bool(np.array_equal(ref[ok], ref_np[ok]))
    ulps = np.abs(got.view(np.int32).astype(np.int64) - ref.view(np.int32).astype(np.int64))[ok]
    hist = {int(k): int(v) for k, v in zip(*np.unique(ulps, return_counts=True))}
    print(f"  {name:44s} differ from correctly rounded: {int((ulps > 0).sum()):>8,}"
          f"  ({100 * (ulps > 0).mean():.3f}%)  ulp histogram {hist}"
          f"  [reference == NumPy f32: {same_ref}]")

print("divide a / b:")
for name, a, b in cases:
    got = np.asarray(div(jnp.asarray(a), jnp.asarray(b)))
    ref = (a.astype(np.float64) / b.astype(np.float64)).astype(np.float32)
    report(name, got, ref, a / b)

sqrt = jax.jit(lambda a: jnp.sqrt(a))
print("sqrt(a):")
for name, e_lo, e_hi in [("a in [2^-20, 2^20)", -20, 20), ("a in [2^-126, 2^-100)", -126, -100),
                         ("a in [2^100, 2^127)", 100, 127)]:
    a = np.abs(rand(e_lo, e_hi))
    got = np.asarray(sqrt(jnp.asarray(a)))
    ref = np.sqrt(a.astype(np.float64)).astype(np.float32)
    report(name, got, ref, np.sqrt(a))
