"""
Compile time, native f64 vs DS: Black-Scholes (16M options) and
purification (n = 4096, 25 unrolled iterations), the paper's two workloads.

Every compile runs in a fresh Python process (no in-process jit cache) with
JAX's persistent compilation cache off and the CUDA driver's JIT cache
disabled (CUDA_CACHE_DISABLE=1). Each child times, separately:

  init     import jax + backend/client creation (jax.devices())
  lower    trace + lower to StableHLO (jax.jit(f).lower(shapes))
  compile  lowered.compile(): for DS this includes the plugin's work
           (serialize, write temp file, run mlir-ds-opt, read back) plus XLA
           compiling the transformed program

Configurations (same plugin in all of them):
  native     DS_BYPASS=1, the frozen runs' f64 baseline
  DS         pass on, DS_STRICT=1 (a fallback would abort, not report native)
             -- purification with DS_MATMUL=ds (the DS kernel)
  DS auto    purification only, default DS_MATMUL=auto

The pass's own time: the plugin runs mlir-ds-opt as a separate process, so
the same command (same binary, pipeline, flags, env) is run by itself on the
same input. The input is captured from a real compile: during one extra,
untimed DS compile per configuration, the parent watches /tmp (inotify) and
copies the plugin's temp files /tmp/ds_in_* (what JAX handed the plugin) and
/tmp/ds_out_* (the pass output the plugin used). Their sizes are checked
against the plugin's "transformed A -> B bytes" log line, and the standalone
run's output is compared byte for byte with the captured output. One more
run with --mlir-timing gives the per-pass breakdown.

Usage (inside container, after ds_setup.sh and a rebuild of mlir-ds-opt):
  PJRT_NAMES_AND_LIBRARY_PATHS="cuda:/src/ds_experiment/pjrt_plugin/build/libds_pjrt_plugin.so" \\
      python3 -u tests/bench_compile_time.py
Environment: COMPILE_REPS (default 5) fresh processes per configuration;
COMPILE_BS_N (16777216), COMPILE_PURIF_N (4096, must be a square).
"""

import ctypes
import json
import math
import os
import re
import select
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TESTS_DIR.parent
OPT_BINARY = PROJECT_ROOT / "stablehlo_pass" / "build" / "mlir-ds-opt"
PASS_STABLEHLO = "1.16.3"
# Copied from pjrt_plugin/ds_pjrt_plugin.cpp (run_command and the default,
# non-FFI pipeline); check_pipeline() below fails if the plugin differs.
PIPELINE = ("builtin.module(vhlo-to-version{target=" + PASS_STABLEHLO + "},vhlo-legalize-to-stablehlo,"
            "func.func(stablehlo-legalize-composite-to-call),inline,func.func(ds-transform),"
            "stablehlo-legalize-to-vhlo)")
PASS_ARGS = [f"--pass-pipeline={PIPELINE}", "--emit-bytecode",
             f"--emit-bytecode-producer=StableHLO_v{PASS_STABLEHLO}"]

REPS = int(os.environ.get("COMPILE_REPS", "5"))
BS_N = int(os.environ.get("COMPILE_BS_N", str(16_777_216)))
PURIF_N = int(os.environ.get("COMPILE_PURIF_N", "4096"))
PURIF_ITERS = 25

# Injected via -c; argv: workload, n
_CHILD = r'''
import sys, os, time, json
t0 = time.perf_counter()
os.environ["JAX_ENABLE_X64"] = "1"
import jax
import jax.numpy as jnp
jax.config.update("jax_enable_compilation_cache", False)
t_import = time.perf_counter()
dev = jax.devices()[0]
t_init = time.perf_counter()

workload, n = sys.argv[1], int(sys.argv[2])
f64 = jnp.float64
INV_SQRT_2PI = 0.39894228040143270286

def cndf(x):                       # tests/bench_blackscholes.py, unchanged
    sign = x < 0.0
    x = jnp.where(sign, -x, x)
    n_prime = jnp.exp(-0.5 * x * x) * INV_SQRT_2PI
    k = 1.0 / (1.0 + 0.2316419 * x)
    k2 = k * k
    k3 = k2 * k
    k4 = k3 * k
    k5 = k4 * k
    local_1 = k * 0.319381530
    local_2 = k2 * -0.356563782
    local_2 = local_2 + k3 * 1.781477937
    local_2 = local_2 + k4 * -1.821255978
    local_2 = local_2 + k5 * 1.330274429
    out = 1.0 - (local_2 + local_1) * n_prime
    return jnp.where(sign, 1.0 - out, out)

def black_scholes(spot, strike, rate, vol, time_, otype):
    sqrt_time = jnp.sqrt(time_)
    log_term = jnp.log(spot / strike)
    d1 = (rate + vol * vol * 0.5) * time_ + log_term
    den = vol * sqrt_time
    d1 = d1 / den
    d2 = d1 - den
    n_d1 = cndf(d1)
    n_d2 = cndf(d2)
    future_value = strike * jnp.exp(-rate * time_)
    call = spot * n_d1 - future_value * n_d2
    put = future_value * (1.0 - n_d2) - spot * (1.0 - n_d1)
    return jnp.where(otype == 0, call, put)

def purify(P, I):                  # tests/bench_purification.py, unchanged
    for _ in range(ITERS):
        P2 = P @ P
        P3 = P2 @ P
        trP = jnp.sum(P * I)
        trP2 = jnp.sum(P2 * I)
        trP3 = jnp.sum(P3 * I)
        den = trP - trP2
        safe = den != 0.0
        c = jnp.where(safe, (trP2 - trP3) / jnp.where(safe, den, 1.0), 0.5)
        c = jnp.minimum(jnp.maximum(c, 0.0), 1.0)
        A = ((1.0 + c) * P2 - P3) / jnp.maximum(c, 0.5)
        B = ((1.0 - 2.0 * c) * P + (1.0 + c) * P2 - P3) / jnp.maximum(1.0 - c, 0.5)
        P = jnp.where(c >= 0.5, A, B)
    return P

ITERS = __ITERS__
if workload == "bs":
    v = jax.ShapeDtypeStruct((n,), f64)
    fn, shapes = black_scholes, [v] * 5 + [jax.ShapeDtypeStruct((n,), jnp.int32)]
else:
    m = jax.ShapeDtypeStruct((n, n), f64)
    fn, shapes = purify, [m, m]

lowered = jax.jit(fn).lower(*shapes)
t_lower = time.perf_counter()
compiled = lowered.compile()
t_compile = time.perf_counter()
print("RESULT " + json.dumps({"import": t_import - t0, "init": t_init - t_import,
                             "lower": t_lower - t_init, "compile": t_compile - t_lower,
                             "device": str(dev)}))
'''.replace("__ITERS__", str(PURIF_ITERS))

CONFIGS = [
    # workload, n,        label,      env
    ("bs",    BS_N,    "native",   {"DS_BYPASS": "1"}),
    ("bs",    BS_N,    "DS",       {"DS_STRICT": "1"}),
    ("purif", PURIF_N, "native",   {"DS_BYPASS": "1"}),
    ("purif", PURIF_N, "DS",       {"DS_STRICT": "1", "DS_MATMUL": "ds"}),
    ("purif", PURIF_N, "DS auto",  {"DS_STRICT": "1"}),
]

TRANSFORMED = re.compile(r"\[ds_pjrt\] transformed (\d+) -> (\d+) bytes")


def check_pipeline():
    src = (PROJECT_ROOT / "pjrt_plugin" / "ds_pjrt_plugin.cpp").read_text()
    flat = re.sub(r'"\s*(?:DS_PASS_STABLEHLO)\s*"', PASS_STABLEHLO, src)
    flat = re.sub(r'"\s+"', "", flat)
    if PIPELINE not in flat:
        sys.exit("pipeline in this script differs from pjrt_plugin/ds_pjrt_plugin.cpp; update PIPELINE")


def child_env(extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("DS_")}
    env.update({"JAX_ENABLE_X64": "1", "CUDA_CACHE_DISABLE": "1",
                "JAX_ENABLE_COMPILATION_CACHE": "false"})
    env.pop("JAX_COMPILATION_CACHE_DIR", None)
    env.update(extra)
    return env


class TmpCapture:
    """Copy the plugin's /tmp/ds_in_* and /tmp/ds_out_* files as they are written.

    Both live until the plugin's compile call returns (after XLA compiles), so
    a copy on each close-write (or rename-into-/tmp) event gets their final
    contents. Only files first seen after start() are kept.
    """
    IN_CLOSE_WRITE, IN_MOVED_TO = 0x8, 0x80

    def __init__(self, dest):
        self.dest, self.files, self.error = dest, {}, None
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        self.fd = libc.inotify_init1(0)
        if self.fd < 0 or libc.inotify_add_watch(self.fd, b"/tmp",
                                                 self.IN_CLOSE_WRITE | self.IN_MOVED_TO) < 0:
            raise OSError(ctypes.get_errno(), "inotify on /tmp failed")
        self.stop = False
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        time.sleep(0.2)
        self.stop = True
        self.thread.join(timeout=2)
        os.close(self.fd)

    def _loop(self):
        while not self.stop:
            if not select.select([self.fd], [], [], 0.05)[0]:
                continue
            buf = os.read(self.fd, 65536)
            i = 0
            while i < len(buf):
                _, _, _, ln = struct.unpack_from("iIII", buf, i)
                name = buf[i + 16:i + 16 + ln].split(b"\0")[0].decode()
                i += 16 + ln
                kind = "in" if name.startswith("ds_in_") else "out" if name.startswith("ds_out_") else None
                if not kind:
                    continue
                dst = os.path.join(self.dest, name)
                try:
                    shutil.copyfile(os.path.join("/tmp", name), dst)
                except OSError:
                    continue
                if os.path.getsize(dst) > 0:      # mkstemp's empty close-write is skipped
                    self.files[name] = (kind, dst)

    def get(self, kind):
        got = [p for k, p in self.files.values() if k == kind]
        return got[0] if len(got) == 1 else None


def run_child(workload, n, env):
    t0 = time.perf_counter()
    r = subprocess.run([sys.executable, "-c", _CHILD, workload, str(n)],
                       env=env, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    res = None
    for line in r.stdout.splitlines():
        if line.startswith("RESULT "):
            res = json.loads(line[7:])
    if r.returncode != 0 or res is None:
        sys.stderr.write(r.stderr[-3000:])
        return None
    res["wall"] = wall
    m = TRANSFORMED.findall(r.stderr)
    res["transformed"] = [(int(a), int(b)) for a, b in m]
    res["fallback"] = "Falling back" in r.stderr
    return res


def time_pass(art, env, reps):
    """Run the plugin's mlir-ds-opt command on `art`.

    Returns (times, output bytes, timing report)."""
    env = dict(env, DS_GEMM_KERNEL_AVAILABLE="1", DS_EMU_GEMM_AVAILABLE="1")
    times, data = [], None
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "out.mlirbc")
        for _ in range(reps):
            t0 = time.perf_counter()
            p = subprocess.run([str(OPT_BINARY), *PASS_ARGS, art, "-o", out],
                               env=env, capture_output=True, text=True)
            times.append(time.perf_counter() - t0)
            if p.returncode != 0:
                return None, None, p.stderr[-2000:]
            data = Path(out).read_bytes()
        p = subprocess.run([str(OPT_BINARY), *PASS_ARGS, "--mlir-timing", art, "-o", out],
                           env=env, capture_output=True, text=True)
    return times, data, p.stderr


def stat(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "n/a"
    return f"{statistics.median(xs):8.3f} ({min(xs):.3f}-{max(xs):.3f})"


def main():
    if not os.environ.get("PJRT_NAMES_AND_LIBRARY_PATHS"):
        sys.exit("needs PJRT_NAMES_AND_LIBRARY_PATHS (the DS plugin)")
    if not OPT_BINARY.exists():
        sys.exit(f"mlir-ds-opt not found at {OPT_BINARY}")
    if math.isqrt(PURIF_N) ** 2 != PURIF_N:
        sys.exit("COMPILE_PURIF_N must be a square (L x L lattice)")
    check_pipeline()
    print(f"Compile time, fresh process per compile, {REPS} processes per configuration; "
          "seconds, median (min-max).")
    print("JAX persistent cache off, CUDA_CACHE_DISABLE=1. Black-Scholes n = "
          f"{BS_N}, purification n = {PURIF_N} ({PURIF_ITERS} iterations unrolled).\n")

    rows, problems = [], []
    pass_rows = []
    for workload, n, label, extra in CONFIGS:
        name = f"{'Black-Scholes' if workload == 'bs' else 'purification'} {label}"
        env = child_env(extra)
        runs = []
        for i in range(REPS):
            r = run_child(workload, n, env)
            if r is None:
                problems.append(f"{name}: run {i + 1} failed")
                continue
            runs.append(r)
        if not runs:
            rows.append((name, None))
            continue
        rows.append((name, runs))
        if "DS_BYPASS" in extra:
            continue
        tr = [t for r in runs for t in r["transformed"]]
        if any(r["fallback"] for r in runs) or len(tr) != len(runs) or len(set(tr)) != 1:
            problems.append(f"{name}: expected the same single transformed program in every run, "
                            f"got {tr} in {len(runs)} runs "
                            f"(fallback={any(r['fallback'] for r in runs)})")
        with tempfile.TemporaryDirectory() as d:
            # One more, untimed compile, to capture the plugin's exact input and output.
            with TmpCapture(d) as cap:
                rc = run_child(workload, n, env)
            cin, cout = cap.get("in"), cap.get("out")
            if rc is None or not cin or not cout:
                problems.append(f"{name}: could not capture the plugin's temp files "
                                f"(got {sorted(cap.files)})")
                continue
            in_b, out_b = os.path.getsize(cin), Path(cout).read_bytes()
            logged = rc["transformed"][0] if rc["transformed"] else None
            if logged != (in_b, len(out_b)):
                problems.append(f"{name}: captured {in_b} -> {len(out_b)} bytes, plugin logged {logged}")
            times, data, report = time_pass(cin, env, REPS)
            if times is None:
                problems.append(f"{name}: standalone pass failed: {report}")
                continue
            same = data == out_b
            if not same:
                problems.append(f"{name}: standalone pass output ({len(data)} bytes) is not "
                                f"byte-identical to the plugin's ({len(out_b)} bytes)")
            pass_rows.append((name, times, in_b, len(data), logged, same, report))

    hdr = f"  {'configuration':<28} {'init':>22} {'lower':>22} {'compile':>22} {'process wall':>22}"
    print(hdr)
    for name, runs in rows:
        if runs is None:
            print(f"  {name:<28} FAILED")
            continue
        print(f"  {name:<28} " + " ".join(f"{stat([r[k] for r in runs]):>22}"
                                          for k in ("init", "lower", "compile", "wall")))
    print("\n  DS compile minus native compile (medians):")
    med = {name: statistics.median(r["compile"] for r in runs) for name, runs in rows if runs}
    for w in ("Black-Scholes", "purification"):
        base = med.get(f"{w} native")
        for name, v in med.items():
            if name.startswith(w) and not name.endswith("native") and base is not None:
                print(f"    {name:<26} {v - base:+8.3f} s  ({v / base:.2f}x native)")

    print("\nThe pass alone (plugin's mlir-ds-opt command on the plugin's captured input, "
          "run by itself; fresh process each run):")
    for name, times, a, b, tr, ok, report in pass_rows:
        print(f"  {name:<28} {stat(times)} s   {a} -> {b} bytes (plugin logged {tr}); output "
              f"{'byte-identical to' if ok else 'DIFFERS from'} the plugin's")
    for name, times, a, b, tr, ok, report in pass_rows:
        print(f"\n  --mlir-timing, {name}:")
        for line in report.splitlines():
            if line.strip() and not line.startswith("[ds") and "Jax plugin" not in line:
                print("    " + line)

    print()
    if problems:
        print("[compile_time] PROBLEMS:")
        for p in problems:
            print("  " + p)
        sys.exit(1)
    print("[compile_time] OK")


if __name__ == "__main__":
    main()
