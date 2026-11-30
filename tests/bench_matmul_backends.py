"""bench_matmul_backends.py — f64 matmul through JAX on each backend: time,
error and device memory, to set DS_EMU_MIN_N (the DS kernel / emulation
threshold) and to report emulation's memory use.

Backends (plain A @ B, f64 inputs, each size and backend in its own process):
  native      DS_BYPASS=1                      XLA's own f64 matmul (Triton GEMM)
  xla-cublas  DS_BYPASS=1, Triton GEMM off     XLA calling cuBLAS DGEMM itself; against
                                               'cublas' this isolates the cost of our FFI call
  ds          (default)                        the DS matmul kernel (cpp/ds_gemm)
  emu         DS_MATMUL=emu                    cuBLAS FP64 emulation via emu_dgemm (cuBLAS's
                                               default strategy: it may decline small sizes)
  emu-eager   + CUBLAS_EMULATION_STRATEGY=eager  emulate whenever possible
  cublas      DS_MATMUL=cublas                 the same FFI call, emulation off
DS_MM_BACKENDS=a,b selects some of them.

Time: median of REPS calls after WARMUP. Error: ||C - A B||_F / ||A B||_F
against NumPy f64, over the first 256 rows (so large n stays cheap on the CPU).
A size that does not fit shows ERR with the error's last lines: the timing run
uses XLA's default preallocation (75% of GPU memory reserved for XLA, so
emulation's workspace must fit in the rest), the memory run preallocation off. Memory: a second run of each with XLA preallocation off
and the platform allocator, so XLA holds only what it uses; reports device
memory in use (cudaMemGetInfo) after one call minus before it, which includes
cuBLAS's own workspace for emu/cublas.

    PJRT_NAMES_AND_LIBRARY_PATHS=cuda:<plugin> python3 tests/bench_matmul_backends.py [n ...]
"""
import json
import os
import subprocess
import sys

SIZES = [int(a) for a in sys.argv[1:]] or [512, 1024, 1536, 2048, 3072, 4096, 8192]
BACKENDS = [("native", {"DS_BYPASS": "1"}),
            ("xla-cublas", {"DS_BYPASS": "1", "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false"}),
            ("ds", {"DS_MATMUL": "ds"}), ("emu", {"DS_MATMUL": "emu"}),
            ("emu-eager", {"DS_MATMUL": "emu", "CUBLAS_EMULATION_STRATEGY": "eager"}),
            ("cublas", {"DS_MATMUL": "cublas"})]
ONLY = os.environ.get("DS_MM_BACKENDS")          # e.g. "native,emu": run only these
if ONLY:
    BACKENDS = [b for b in BACKENDS if b[0] in ONLY.split(",")]
WARMUP, REPS = 5, int(os.environ.get("DS_MM_REPS", "20"))   # n <= 8192; above it 1 warm-up and 3 calls (minutes per call natively)
MEASURE_MEM = os.environ.get("DS_MM_MEM", "1") != "0"     # DS_MM_MEM=0 skips the memory runs
SPREAD_OUT = os.environ.get("DS_SPREAD_OUT")             # append per-call times (JSON lines) here

CHILD = r"""
import ctypes, json, os, sys, time
os.environ["JAX_ENABLE_X64"] = "1"
import numpy as np, jax, jax.numpy as jnp
n, mode, warmup, reps = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])

def mem_used():
    for name in ("libcudart.so.13", "libcudart.so.12", "libcudart.so"):
        try:
            rt = ctypes.CDLL(name)
            break
        except OSError:
            rt = None
    if rt is None:
        return None
    free, total = ctypes.c_size_t(), ctypes.c_size_t()
    rt.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total))
    return total.value - free.value

rng = np.random.default_rng(9)
a = rng.standard_normal((n, n)); b = rng.standard_normal((n, n))
f = jax.jit(lambda x, y: x @ y)
A, B = jnp.asarray(a), jnp.asarray(b)
A.block_until_ready(); B.block_until_ready()
if mode == "mem":
    before = mem_used()
    f(A, B).block_until_ready()
    after = mem_used()
    print(json.dumps({"mem_delta": None if before is None else after - before}))
    sys.exit(0)
if n > 8192:
    warmup, reps = 1, 3
for _ in range(warmup):
    f(A, B).block_until_ready()
t = []
for _ in range(reps):
    t0 = time.perf_counter(); f(A, B).block_until_ready(); t.append(time.perf_counter() - t0)
rows = min(n, 256)
y = np.asarray(f(A, B)[:rows])
ref = a[:rows] @ b
print(json.dumps({"ms": float(np.median(t)) * 1e3, "min_ms": float(np.min(t)) * 1e3,
                  "times_ms": [x * 1e3 for x in t],
                  "err": float(np.linalg.norm(y - ref) / np.linalg.norm(ref))}))
"""


def run(n, env_extra, mode):
    env = {k: v for k, v in os.environ.items() if not k.startswith("DS_")}
    env.update(env_extra)
    if mode == "mem":
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        env["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
    r = subprocess.run([sys.executable, "-c", CHILD, str(n), mode, str(WARMUP), str(REPS)],
                       env=env, capture_output=True, text=True)
    out = r.stdout.strip().splitlines()
    if r.returncode != 0 or not out:
        return None, r.stderr
    return json.loads(out[-1]), r.stderr


def main():
    if not os.environ.get("PJRT_NAMES_AND_LIBRARY_PATHS"):
        sys.exit("needs PJRT_NAMES_AND_LIBRARY_PATHS (the DS plugin)")
    print(f"f64 A @ B through JAX; median of {REPS} calls after {WARMUP} warm-up; "
          "err = relative Frobenius vs NumPy f64; mem = device memory in use after one call minus before")
    print(f"  {'n':>6} " + " ".join(f"{b:>27s}" for b, _ in BACKENDS) + "   best")
    print(f"  {'':>6} " + " ".join(f"{'ms     err   mem':>27s}" for _ in BACKENDS))
    registered = None
    for n in SIZES:
        cells, times = [], {}
        for name, env in BACKENDS:
            d, err = run(n, env, "time")
            m, _ = run(n, env, "mem") if MEASURE_MEM else (None, "")
            if d is not None and SPREAD_OUT:
                with open(SPREAD_OUT, "a") as fh:
                    fh.write(json.dumps({"bench": "matmul", "config": f"{name} n={n}",
                                         "times_ms": d["times_ms"]}) + "\n")
            if name == "emu" and registered is None:
                registered = "emulated DGEMM (cuBLAS) registered" in err
            if d is None:
                cells.append(f"{'ERR':>27s}")
                tail = [l for l in err.splitlines() if l.strip() and "Jax plugin" not in l][-3:]
                print(f"         [{name} n={n} failed: {' | '.join(tail)}]")
                continue
            times[name] = d["ms"]
            mem = m.get("mem_delta") if m else None
            mem_s = f"{mem / 2**20:6.0f}MB" if mem is not None else "     ?"
            cells.append(f"{d['ms']:9.3f} ms {d['err']:7.1e} {mem_s}")
        best = min(times, key=times.get) if times else "-"
        nat = times.get("native")
        ratios = "  ".join(f"{k}/native {nat / v:.2f}x" for k, v in times.items() if nat and k != "native")
        print(f"  {n:>6} " + " ".join(cells) + f"   {best}   {ratios}", flush=True)
    if registered is False:
        print("\nNOTE: emu_dgemm was not registered, so 'emu' and 'cublas' ran the DS kernel "
              "(see the plugin log for why).")


if __name__ == "__main__":
    main()
