"""gate_profile.py — one steady-state call of a workload inside a profiler range,
for Nsight Compute's executed-instruction counts (tests/run_gate.sh).

    python3 tests/gate_profile.py <blackscholes|gauss> [size]

Native f64 vs DS is chosen as usual (DS_BYPASS=1 = native f64). Warm-up and
compilation happen before cudaProfilerStart, so `ncu --profile-from-start off`
sees only the measured call.
"""
import ctypes
import os
import sys
from pathlib import Path

os.environ["JAX_ENABLE_X64"] = "1"
import numpy as np  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))


def cudart():
    for name in ("libcudart.so", "libcudart.so.13", "libcudart.so.12", "/usr/local/cuda/lib64/libcudart.so"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    return None


def workload(kind, size):
    rng = np.random.default_rng(42)
    if kind == "blackscholes":
        from bench_blackscholes import _BENCH_CODE
        ns = {"np": np}
        exec(_BENCH_CODE[_BENCH_CODE.index("INV_SQRT_2PI"):_BENCH_CODE.index("rng = np.random")], ns)
        n = size or (1 << 20)
        ins = [rng.uniform(lo, hi, n) for lo, hi in
               [(10., 200.), (10., 200.), (.01, .1), (.05, .65), (.05, 2.)]]
        args = [jnp.asarray(a) for a in ins] + [jnp.asarray(rng.integers(0, 2, n).astype(np.int32))]
        return jax.jit(lambda *a: ns["black_scholes"](jnp, *a)), args, n
    if kind == "gauss":
        n = size or 4096

        def f(x, y, w):
            d2 = jnp.sum(x * x, 1)[:, None] + jnp.sum(y * y, 1)[None, :] - 2.0 * (x @ y.T)
            return jnp.exp(-0.5 * jnp.maximum(d2, 0.0)) @ w
        args = [jnp.asarray(rng.standard_normal(s)) for s in ((n, 16), (n, 16), (n, 64))]
        return jax.jit(f), args, n * n
    sys.exit(f"unknown workload {kind}")


def main():
    kind = sys.argv[1]
    size = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    fn, args, elems = workload(kind, size)
    for _ in range(3):
        jax.block_until_ready(fn(*args))
    rt = cudart()
    if rt is not None:
        rt.cudaProfilerStart()
    jax.block_until_ready(fn(*args))
    if rt is not None:
        rt.cudaProfilerStop()
    mode = "f64" if os.environ.get("DS_BYPASS") == "1" else "DS"
    print(f"[gate_profile] {kind} elements={elems} mode={mode} profiler_range={'yes' if rt else 'NO (whole run)'}")


if __name__ == "__main__":
    main()
