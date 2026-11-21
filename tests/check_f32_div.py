"""check_f32_div.py — is XLA's native f32 divide on this GPU correctly rounded?

Runs plain f32 a / b on the GPU with the DS pass bypassed (DS_BYPASS=1) and
compares each result with NumPy's f32 divide (IEEE, correctly rounded).
Prints how many differ and by how many ulps. Inputs: random significands over
several exponent ranges, including the ones in test_ds_range.py.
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
for name, a, b in cases:
    got = np.asarray(div(jnp.asarray(a), jnp.asarray(b)))
    ref = a / b
    ok = np.isfinite(ref) & (ref != 0)
    ulps = np.abs(got.view(np.int32).astype(np.int64) - ref.view(np.int32).astype(np.int64))[ok]
    hist = {int(k): int(v) for k, v in zip(*np.unique(ulps, return_counts=True))}
    print(f"  {name:42s} differ from correctly rounded: {int((ulps > 0).sum()):>8,}"
          f"  ({100 * (ulps > 0).mean():.3f}%)  ulp histogram {hist}")
