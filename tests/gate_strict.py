"""gate_strict.py — every paper workload once through the plugin with DS_STRICT=1.

For each workload, in its own process: it must compile and run (strict mode
aborts on any pass failure or unsupported op consuming a DS value), every
program JAX hands the plugin must be serialized at the pass's StableHLO
version, and the plugin must report no fallback. Prints one line per workload
and exits non-zero if any fails.

    PJRT_NAMES_AND_LIBRARY_PATHS=cuda:<plugin> python3 tests/gate_strict.py
"""
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PASS_VERSION = "StableHLO_v1.16.3"

PRELUDE = r"""
import os, sys
os.environ["JAX_ENABLE_X64"] = "1"
import numpy as np, jax, jax.numpy as jnp, jax.scipy.special
sys.path.insert(0, %r)
rng = np.random.default_rng(3)
""" % str(HERE)

WORKLOADS = {
    "black-scholes 1M": r"""
from bench_blackscholes import _BENCH_CODE
ns = {"np": np}
exec(_BENCH_CODE[_BENCH_CODE.index("INV_SQRT_2PI"):_BENCH_CODE.index("rng = np.random")], ns)
n = 1 << 20
ins = [rng.uniform(lo, hi, n) for lo, hi in [(10., 200.), (10., 200.), (.01, .1), (.05, .65), (.05, 2.)]]
args = [jnp.asarray(a) for a in ins] + [jnp.asarray(rng.integers(0, 2, n).astype(np.int32))]
out = jax.jit(lambda *a: ns["black_scholes"](jnp, *a))(*args)
jax.block_until_ready(out)
""",
    "purification n=1024": r"""
import bench_purification as bp
H = bp.hamiltonian(32)
ne = H.shape[0] // 2
P0 = bp.initial_guess(H, ne)
g = {"jnp": jnp, "iters": 5}
exec("def purify(P, I):" + bp._CODE.split("def purify(P, I):")[1].split("fn = jax.jit")[0], g)
out = jax.jit(g["purify"])(jnp.asarray(P0), jnp.asarray(np.eye(H.shape[0])))
jax.block_until_ready(out)
""",
    "gaussian n=4096 m=64 (DS kernel)": r"""
def f(x, y, w):
    d2 = jnp.sum(x * x, 1)[:, None] + jnp.sum(y * y, 1)[None, :] - 2.0 * (x @ y.T)
    return jnp.exp(-0.5 * jnp.maximum(d2, 0.0)) @ w
x, y = rng.standard_normal((4096, 16)), rng.standard_normal((4096, 16))
jax.block_until_ready(jax.jit(f)(x, y, rng.standard_normal((4096, 64))))
""",
    "gaussian n=4096 m=1024 (emu final)": r"""
def f(x, y, w):
    d2 = jnp.sum(x * x, 1)[:, None] + jnp.sum(y * y, 1)[None, :] - 2.0 * (x @ y.T)
    return jnp.exp(-0.5 * jnp.maximum(d2, 0.0)) @ w
x, y = rng.standard_normal((4096, 16)), rng.standard_normal((4096, 16))
jax.block_until_ready(jax.jit(f)(x, y, rng.standard_normal((4096, 1024))))
""",
    "matmul 2048 (auto -> emu)": r"""
a, b = rng.standard_normal((2048, 2048)), rng.standard_normal((2048, 2048))
jax.block_until_ready(jax.jit(lambda p, q: p @ q)(a, b))
""",
    "math functions (erf, erfc, exp, log, sqrt, div)": r"""
x = rng.uniform(0.1, 3.0, 4097)
f = lambda v: (jax.scipy.special.erf(v) + jax.scipy.special.erfc(v) + jnp.exp(v)
               + jnp.log(v) + jnp.sqrt(v) + 1.0 / v)
jax.block_until_ready(jax.jit(f)(x))
""",
}


def run(name, code):
    env = {k: v for k, v in os.environ.items() if not k.startswith("DS_")}
    env["DS_STRICT"] = "1"
    r = subprocess.run([sys.executable, "-c", PRELUDE + code], env=env, capture_output=True, text=True)
    err = r.stderr
    producers = re.findall(r"\[ds_pjrt\] JAX program serialized by (\S+)", err)
    bad_versions = [p for p in producers if p != PASS_VERSION]
    fallbacks = [l for l in err.splitlines() if re.search(r"fall(ing)? ?back|falls back", l, re.I)
                 and "[ds_pjrt]" in l]
    ok = r.returncode == 0 and producers and not bad_versions and not fallbacks
    detail = f"{len(producers)} programs at {PASS_VERSION}" if not bad_versions else f"versions {sorted(set(bad_versions))}"
    if fallbacks:
        detail += f"; {len(fallbacks)} fallback(s): {fallbacks[0].strip()[:120]}"
    if r.returncode != 0:
        tail = [l for l in err.splitlines() if "ERROR" in l or "rror:" in l][-1:]
        detail += f"; exit {r.returncode} {tail[0].strip()[:160] if tail else ''}"
    print(f"  {'PASS' if ok else 'FAIL'}  {name:<48} {detail}", flush=True)
    return ok


def main():
    if not os.environ.get("PJRT_NAMES_AND_LIBRARY_PATHS"):
        sys.exit("needs PJRT_NAMES_AND_LIBRARY_PATHS (the DS plugin)")
    print(f"[gate: strict mode] DS_STRICT=1, every program must reach the pass at {PASS_VERSION}, no fallback")
    results = [run(name, code) for name, code in WORKLOADS.items()]
    print(f"[gate: strict mode] {sum(results)}/{len(results)} passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
