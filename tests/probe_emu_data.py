"""probe_emu_data.py — does cuBLAS FP64 emulation cost depend on the data?

Reviewer's observation (2026-11-25, Blackwell, pasc27-freeze2): at n = 4096 the
backend sweep gives 8.7 ms per emulated product on standard-normal matrices,
so 50 products should take ~0.44 s, but purification with emulation takes
1.35 s; the DS kernel shows no such gap (21 ms x 50 ~ 1.05 s vs 0.99 s).
Hypothesis: cuBLAS's emulation (Ozaki scheme, dynamic mantissa control by
default) picks the number of slices from the spread of exponents in the
inputs, and a density matrix spans many more orders of magnitude than a
random normal matrix.

Test: one product X @ X, timed per backend, for
  - real purification iterates P_k (same Hamiltonian, initial guess and
    update as bench_purification.py; iterates computed in native f64 on the
    GPU), at several k, and the P^2 @ P product's left operand P_k^2;
  - standard-normal (what bench_matmul_backends.py times), uniform [0, 1);
  - "normal, spread 10^-s": standard normal times 10^U(-s, 0) per entry, the
    exponent spread without the structure;
  - "P_k, zeros -> tiny": the iterate with exact zeros replaced by +-1e-300,
    to separate zeros from spread.
Per matrix it prints the share of exact zeros and the spread of nonzero
|entries| (log10 of max / min, and of max / 1st percentile), then per backend
median ms and the error against NumPy f64 over 256 rows (emulation's error
below plain DGEMM's is the sign that it emulated).

Backends: native (DS_BYPASS=1), emu (DS_ELEMENTWISE=0 DS_MATMUL=emu, cuBLAS
default strategy), emu-eager (+ CUBLAS_EMULATION_STRATEGY=eager), ds (DS
matmul kernel), each in its own process; DS_PROBE_BACKENDS=a,b picks some.
MB per backend (native, emu, emu-eager): device memory for one product, one
process per matrix (DS_PROBE_MEM=0 skips it).

    PJRT_NAMES_AND_LIBRARY_PATHS=cuda:<plugin> python3 tests/probe_emu_data.py [L ...]   # default 46 64
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_purification import hamiltonian, initial_guess  # noqa: E402

LATTICES = [int(a) for a in sys.argv[1:]] or [46, 64]
ITERS_KEPT = [0, 1, 3, 6, 12, 24]
WARMUP, REPS = 5, 20
BACKENDS = [("native", {"DS_BYPASS": "1"}),
            ("emu", {"DS_MATMUL": "emu", "DS_ELEMENTWISE": "0"}),
            ("emu-eager", {"DS_MATMUL": "emu", "DS_ELEMENTWISE": "0",
                           "CUBLAS_EMULATION_STRATEGY": "eager"}),
            ("ds", {"DS_MATMUL": "ds"})]
ONLY = os.environ.get("DS_PROBE_BACKENDS")
if ONLY:
    BACKENDS = [b for b in BACKENDS if b[0] in ONLY.split(",")]

# Iterates: the purification update of bench_purification.py, native f64.
ITER_CHILD = r"""
import os, sys
os.environ["JAX_ENABLE_X64"] = "1"
import numpy as np, jax, jax.numpy as jnp
P0 = np.load(sys.argv[1]); keep = set(int(k) for k in sys.argv[2].split(",")); out = sys.argv[3]
def step(P):
    P2 = P @ P; P3 = P2 @ P
    trP, trP2, trP3 = jnp.trace(P), jnp.trace(P2), jnp.trace(P3)
    den = trP - trP2
    safe = den != 0.0
    c = jnp.where(safe, (trP2 - trP3) / jnp.where(safe, den, 1.0), 0.5)
    c = jnp.minimum(jnp.maximum(c, 0.0), 1.0)
    A = ((1.0 + c) * P2 - P3) / jnp.maximum(c, 0.5)
    B = ((1.0 - 2.0 * c) * P + (1.0 + c) * P2 - P3) / jnp.maximum(1.0 - c, 0.5)
    return jnp.where(c >= 0.5, A, B), P2
step = jax.jit(step)
P = jnp.asarray(P0); saved = {}
for k in range(max(keep) + 1):
    Pn, P2 = step(P)
    if k in keep:
        saved[f"P_{k}"] = np.asarray(P); saved[f"P2_{k}"] = np.asarray(P2)
    P = Pn
np.savez(out, **saved)
"""

TIME_CHILD = r"""
import json, os, sys, time
os.environ["JAX_ENABLE_X64"] = "1"
import numpy as np, jax, jax.numpy as jnp
data = np.load(sys.argv[1]); names = sys.argv[2].split(","); warmup, reps = int(sys.argv[3]), int(sys.argv[4])
f = jax.jit(lambda x, y: x @ y)
res = {}
for name in names:
    a = data[name]
    A = jnp.asarray(a); A.block_until_ready()
    for _ in range(warmup):
        f(A, A).block_until_ready()
    t = []
    for _ in range(reps):
        t0 = time.perf_counter(); f(A, A).block_until_ready(); t.append(time.perf_counter() - t0)
    rows = min(a.shape[0], 256)
    y = np.asarray(f(A, A)[:rows]); ref = a[:rows] @ a
    res[name] = {"ms": float(np.median(t)) * 1e3,
                 "err": float(np.linalg.norm(y - ref) / np.linalg.norm(ref))}
print("RESULT " + json.dumps(res))
"""

# Device memory for one product, one matrix per process (cuBLAS keeps its
# workspace after the first call, so later matrices in the same process would
# show nothing). Same definition as bench_matmul_backends.py's memory column:
# XLA preallocation off, platform allocator, cudaMemGetInfo after one call
# minus before it (output buffer included; emu - native = emulation's extra).
MEM_CHILD = r"""
import ctypes, json, os, sys
os.environ["JAX_ENABLE_X64"] = "1"
import numpy as np, jax, jax.numpy as jnp
def used():
    for name in ("libcudart.so.13", "libcudart.so.12", "libcudart.so"):
        try:
            rt = ctypes.CDLL(name); break
        except OSError:
            rt = None
    if rt is None:
        return None
    free, total = ctypes.c_size_t(), ctypes.c_size_t()
    rt.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total))
    return total.value - free.value
A = jnp.asarray(np.load(sys.argv[1])[sys.argv[2]]); A.block_until_ready()
f = jax.jit(lambda x, y: x @ y)
before = used(); f(A, A).block_until_ready(); after = used()
print("RESULT " + json.dumps({"mem": None if before is None else after - before}))
"""
MEM_BACKENDS = ("native", "emu", "emu-eager")
MEASURE_MEM = os.environ.get("DS_PROBE_MEM", "1") != "0"


def env_for(extra):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("DS_") and k != "CUBLAS_EMULATION_STRATEGY"}
    env.update(extra)
    return env


def child(code, args, extra):
    r = subprocess.run([sys.executable, "-c", code, *args], env=env_for(extra),
                       capture_output=True, text=True)
    lines = [l for l in r.stdout.splitlines() if l.startswith("RESULT ")]
    if r.returncode != 0:
        tail = [l for l in r.stderr.splitlines() if l.strip() and "Jax plugin" not in l][-4:]
        raise RuntimeError(" | ".join(tail))
    return json.loads(lines[-1][7:]) if lines else None


def spread(a):
    v = np.abs(a[a != 0])
    if v.size == 0:
        return 1.0, float("nan"), float("nan")
    return (1 - v.size / a.size, float(np.log10(v.max() / v.min())),
            float(np.log10(v.max() / np.percentile(v, 1))))


def main():
    if not os.environ.get("PJRT_NAMES_AND_LIBRARY_PATHS"):
        sys.exit("needs PJRT_NAMES_AND_LIBRARY_PATHS (the DS plugin)")
    print("Emulated-DGEMM cost vs data: one product X @ X per matrix; median of "
          f"{REPS} calls after {WARMUP} warm-up; err = rel Frobenius vs NumPy f64 (256 rows)")
    print("  spread = log10(max|x| / min nonzero |x|); p1 = log10(max|x| / 1st percentile of nonzero |x|)")
    with tempfile.TemporaryDirectory() as tmp:
        for L in LATTICES:
            n = L * L
            H = hamiltonian(L)
            p0 = os.path.join(tmp, "P0.npy")
            np.save(p0, initial_guess(H, n // 2))
            it = os.path.join(tmp, f"iter_{L}.npz")
            subprocess.run([sys.executable, "-c", ITER_CHILD, p0,
                            ",".join(map(str, ITERS_KEPT)), it],
                           env=env_for({"DS_BYPASS": "1"}), check=True, capture_output=True)
            iters = dict(np.load(it))
            rng = np.random.default_rng(9)
            mats = {"normal": rng.standard_normal((n, n)),
                    "uniform [0,1)": rng.uniform(0, 1, (n, n))}
            for s in (4, 8, 16):
                mats[f"normal, spread 10^-{s}"] = (rng.standard_normal((n, n))
                                                   * 10.0 ** rng.uniform(-s, 0, (n, n)))
            for k in ITERS_KEPT:
                mats[f"P_{k}"] = iters[f"P_{k}"]
            mats[f"P2_{ITERS_KEPT[-1]}"] = iters[f"P2_{ITERS_KEPT[-1]}"]
            # Reviewer (25 Nov): is it sparsity, not the entry values? P_0 is
            # 99.9% zeros with nonzeros spanning < 1 decade, yet as slow as
            # spread 10^-16. Unit-magnitude nonzeros at P_0's density: random
            # positions, a band, and P_0's own pattern; plus normal values at
            # random positions, the same density.
            first = iters[f"P_{ITERS_KEPT[0]}"]
            nnz = int(np.count_nonzero(first))
            per_row = max(1, round(nnz / n))
            sign = lambda shape: np.where(rng.random(shape) < 0.5, -1.0, 1.0)
            sp = np.zeros((n, n))
            idx = rng.choice(n * n, nnz, replace=False)
            sp.flat[idx] = sign(nnz)
            mats["sparse +-1 (P_0 density)"] = sp
            sn = np.zeros((n, n))
            sn.flat[idx] = rng.standard_normal(nnz)
            mats["sparse normal (P_0 dens.)"] = sn
            half = per_row // 2
            off = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
            mats[f"banded +-1 (width {2 * half + 1})"] = np.where(off <= half, sign((n, n)), 0.0)
            mats["P_0 pattern, +-1"] = np.where(first != 0, sign((n, n)), 0.0)
            last = iters[f"P_{ITERS_KEPT[-1]}"]
            tiny = np.where(last == 0, 1e-300 * np.sign(rng.standard_normal(last.shape)), last)
            mats[f"P_{ITERS_KEPT[-1]}, zeros -> tiny"] = tiny
            keys = {name: f"m{i}" for i, name in enumerate(mats)}
            mf = os.path.join(tmp, f"mats_{L}.npz")
            np.savez(mf, **{keys[k]: v for k, v in mats.items()})

            res = {}
            for bname, env in BACKENDS:
                try:
                    res[bname] = child(TIME_CHILD, [mf, ",".join(keys.values()), str(WARMUP), str(REPS)], env)
                except RuntimeError as e:
                    print(f"  [{bname} n={n} failed: {e}]")
            mem = {}
            if MEASURE_MEM:
                mem_env = {"XLA_PYTHON_CLIENT_PREALLOCATE": "false",
                           "XLA_PYTHON_CLIENT_ALLOCATOR": "platform"}
                for bname, env in BACKENDS:
                    if bname not in MEM_BACKENDS or bname not in res:
                        continue
                    mem[bname] = {}
                    for key in keys.values():
                        try:
                            m = child(MEM_CHILD, [mf, key], dict(env, **mem_env))
                            mem[bname][key] = m["mem"] if m else None
                        except RuntimeError:
                            mem[bname][key] = None
            print(f"\n  n = {n} (L = {L})")
            if mem:
                print("  MB = device memory for one product, fresh process per matrix "
                      "(output included; emu MB - native MB = emulation workspace)")
            hdr = f"  {'matrix':<28} {'zeros':>6} {'spread':>7} {'p1':>5}"
            hdr += "".join(f" {b + ' ms':>13} {'err':>8}" + (f" {'MB':>6}" if b in mem else "")
                           for b, _ in BACKENDS if b in res)
            ratio_of = [b for b in ("emu", "emu-eager") if b in res]
            hdr += "".join(f" {b + '/normal':>16}" for b in ratio_of)
            print(hdr)
            for name, key in keys.items():
                z, sp, p1 = spread(mats[name])
                line = f"  {name:<28} {100 * z:5.1f}% {sp:7.1f} {p1:5.1f}"
                for b, _ in BACKENDS:
                    if b in res:
                        d = res[b][key]
                        line += f" {d['ms']:13.3f} {d['err']:8.1e}"
                        if b in mem:
                            v = mem[b].get(key)
                            line += f" {v / 2**20:6.0f}" if v is not None else f" {'?':>6}"
                for b in ratio_of:
                    line += f" {res[b][key]['ms'] / res[b][keys['normal']]['ms']:15.2f}x"
                print(line, flush=True)


if __name__ == "__main__":
    main()
