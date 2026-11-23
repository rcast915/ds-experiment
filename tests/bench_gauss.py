"""bench_gauss.py — the Gaussian-kernel workload: accuracy on clustered points,
sizing (elementwise share of native f64 time), backend timing, and the
rectangular Gram-product threshold.

Workload (as people write it; check_gauss_coverage.py shows the pass takes it
in strict mode):
    d2  = ||x||^2 (column) + ||y||^2 (row) - 2 x @ y.T        x: n x d, y: n x d
    K   = exp(-gamma * max(d2, 0))
    out = K @ w                                               w: n x m, m = n/4
With m = n/4 the final product crosses DS_EMU_MIN_N under the default rule
(DS_MATMUL=auto) while the skinny Gram product (K = d) stays on the DS kernel.

Points: C clusters, centers standard normal, points = center + sigma * N(0,1),
so same-cluster ("close") pairs have d2 ~ 2 d sigma^2 against norms ~ d: the
identity cancels and f32 loses the close pairs. gamma = 1 / (2 d sigma^2), so a
close pair's exp argument is ~ -1 and its kernel value depends on d2's digits.

Reference: d2 from direct differences sum((x_i - y_j)^2) in f64 (no
cancellation: same-cluster components differ by ~sigma and subtract exactly),
computed from the actual input values of each run (f64, or f32-rounded for
the f32 run); K_ref = exp(-gamma d2_ref), out_ref = K_ref @ w in f64.

Reported per configuration and sigma:
  close pairs: fraction with d2 < 0 (before the clamp), median and max relative
  error of d2 and of K; all pairs: relative Frobenius error of out.

    PJRT_NAMES_AND_LIBRARY_PATHS=cuda:<plugin> python3 tests/bench_gauss.py
Environment: GAUSS_ACC_N (default 2048), GAUSS_SIGMAS ("1e-2 1e-3 1e-4"),
GAUSS_TIME_N ("4096 8192"), GAUSS_TIME_M ("n/4"; e.g. "64 256 n/4"), GAUSS_GRAM_N ("2048 4096 8192"), GAUSS_GRAM_D
("16 64 256"), GAUSS_D (16), GAUSS_SECTIONS ("acc time gram"; "final" adds the
final-product shape A[n,n] @ B[n,m] over GAUSS_FINAL_N x GAUSS_FINAL_M).
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

D = int(os.environ.get("GAUSS_D", "16"))
ACC_N = int(os.environ.get("GAUSS_ACC_N", "2048"))
SIGMAS = [float(s) for s in os.environ.get("GAUSS_SIGMAS", "1e-2 1e-3 1e-4").split()]
TIME_N = [int(s) for s in os.environ.get("GAUSS_TIME_N", "4096 8192").split()]
# Widths m of w for the timing section: integers, or "n/4" (default).
TIME_M = os.environ.get("GAUSS_TIME_M", "n/4").split()
GRAM_N = [int(s) for s in os.environ.get("GAUSS_GRAM_N", "2048 4096 8192").split()]
GRAM_D = [int(s) for s in os.environ.get("GAUSS_GRAM_D", "16 64 256").split()]
FINAL_N = [int(s) for s in os.environ.get("GAUSS_FINAL_N", "4096 8192 16384").split()]
FINAL_M = [int(s) for s in os.environ.get("GAUSS_FINAL_M", "64 128 256 512 1024 2048").split()]
SECTIONS = os.environ.get("GAUSS_SECTIONS", "acc time gram").split()   # also: final
CLUSTER_SIZE = 64            # points of x (and of y) per cluster
EMU_MIN_N = 1536

CONFIGS = [  # name, env, dtype
    ("native f64", {"DS_BYPASS": "1"}, "float64"),
    ("native f32", {"DS_BYPASS": "1"}, "float32"),
    ("DS auto (default rule)", {"DS_MATMUL": "auto", "DS_STRICT": "1"}, "float64"),
    ("DS, DS kernel only", {"DS_MATMUL": "ds", "DS_STRICT": "1"}, "float64"),
    ("DS, emulation forced", {"DS_MATMUL": "emu-eager", "DS_STRICT": "1"}, "float64"),
    ("emulation alone, auto", {"DS_ELEMENTWISE": "0", "DS_MATMUL": "auto"}, "float64"),
    ("emulation alone, forced", {"DS_ELEMENTWISE": "0", "DS_MATMUL": "emu-eager"}, "float64"),
]
GRAM_CONFIGS = [
    ("native f64", {"DS_BYPASS": "1"}),
    ("DS kernel", {"DS_MATMUL": "ds"}),
    ("emu (default strategy)", {"DS_MATMUL": "emu"}),
    ("emu forced (eager)", {"DS_MATMUL": "emu-eager"}),
]


def points(n, d, sigma, seed):
    """x, y: n x d each, CLUSTER_SIZE points of each per cluster; labels."""
    rng = np.random.default_rng(seed)
    c = n // CLUSTER_SIZE
    centers = rng.standard_normal((c, d))
    lab = np.repeat(np.arange(c), CLUSTER_SIZE)
    x = centers[lab] + sigma * rng.standard_normal((n, d))
    y = centers[lab] + sigma * rng.standard_normal((n, d))
    w = rng.standard_normal((n, n // 4))
    return x, y, w, lab


def gamma_for(sigma, d):
    return 1.0 / (2.0 * d * sigma * sigma)


def direct_d2(x, y, block=128):
    out = np.empty((x.shape[0], y.shape[0]))
    for i in range(0, x.shape[0], block):
        diff = x[i:i + block, None, :] - y[None, :, :]
        out[i:i + block] = np.einsum("ijk,ijk->ij", diff, diff)
    return out


def make_refs(tmp):
    """Inputs and references for the accuracy section, one file per (sigma, dtype)."""
    files = {}
    for k, sigma in enumerate(SIGMAS):
        x, y, w, lab = points(ACC_N, D, sigma, seed=100 + k)
        g = gamma_for(sigma, D)
        for dt in ("float64", "float32"):
            xs, ys, ws = (a.astype(dt).astype(np.float64) for a in (x, y, w))
            d2 = direct_d2(xs, ys)
            K = np.exp(-g * d2)
            path = os.path.join(tmp, f"ref_{k}_{dt}.npz")
            np.savez(path, x=xs, y=ys, w=ws, lab=lab, d2=d2, K=K, out=K @ ws, gamma=g, sigma=sigma)
            files[(sigma, dt)] = path
    return files


CHILD = r"""
import json, os, sys, time
os.environ["JAX_ENABLE_X64"] = "1"
import numpy as np, jax, jax.numpy as jnp
tasks, dt = json.loads(sys.argv[1]), sys.argv[2]
CLUSTER_SIZE = int(sys.argv[3])

def workload(gamma, ret_all):
    def f(x, y, w):
        xx = jnp.sum(x * x, axis=1)
        yy = jnp.sum(y * y, axis=1)
        d2 = xx[:, None] + yy[None, :] - 2.0 * (x @ y.T)
        K = jnp.exp(-gamma * jnp.maximum(d2, 0.0))
        out = K @ w
        return (d2, K, out) if ret_all else out
    return f

def elementwise(gamma):
    def f(xx, yy, g):
        d2 = xx[:, None] + yy[None, :] - 2.0 * g
        return jnp.exp(-gamma * jnp.maximum(d2, 0.0))
    return f

def timed(f, args, warmup, reps):
    for _ in range(warmup):
        jax.block_until_ready(f(*args))
    t = []
    for _ in range(reps):
        t0 = time.perf_counter(); jax.block_until_ready(f(*args)); t.append(time.perf_counter() - t0)
    return float(np.median(t)) * 1e3

def rnd(n, d, seed):
    rng = np.random.default_rng(seed)
    c = n // CLUSTER_SIZE
    lab = np.repeat(np.arange(c), CLUSTER_SIZE)
    x = rng.standard_normal((c, d))[lab] + 1e-4 * rng.standard_normal((n, d))
    y = x + 1e-4 * rng.standard_normal((n, d))
    return x, y

def rel(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.abs(a - b) / np.abs(b)

for t in tasks:
    try:
        if t["kind"] == "acc":
            r = np.load(t["ref"])
            g = float(r["gamma"])
            args = [jnp.asarray(r[k].astype(dt)) for k in ("x", "y", "w")]
            d2, K, out = (np.asarray(a, dtype=np.float64) for a in jax.jit(workload(g, True))(*args))
            lab = r["lab"]
            close = lab[:, None] == lab[None, :]
            d2c, Kc = d2[close], K[close]
            ed2, eK = rel(d2c, r["d2"][close]), rel(Kc, r["K"][close])
            res = {"neg": float(np.mean(d2c < 0)), "d2_med": float(np.median(ed2)),
                   "d2_max": float(np.max(ed2)), "K_med": float(np.median(eK)), "K_max": float(np.max(eK)),
                   "out": float(np.linalg.norm(out - r["out"]) / np.linalg.norm(r["out"]))}
        elif t["kind"] == "time":
            n, d = t["n"], t["d"]
            x, y = rnd(n, d, 7)
            w = np.random.default_rng(8).standard_normal((n, t["m"]))
            g = 1.0 / (2.0 * d * 1e-8)
            warm, reps = (2, 5) if n > 4096 else (3, 10)
            X, Y, W = (jnp.asarray(a.astype(dt)) for a in (x, y, w))
            res = {"full": timed(jax.jit(workload(g, False)), (X, Y, W), warm, reps)}
            if t.get("pieces"):
                G = jax.jit(lambda a, b: a @ b.T)
                res["gram"] = timed(G, (X, Y), warm, reps)
                xx, yy = jnp.sum(X * X, axis=1), jnp.sum(Y * Y, axis=1)
                Kmat = jax.jit(elementwise(g))(xx, yy, G(X, Y))
                res["elem"] = timed(jax.jit(elementwise(g)), (xx, yy, G(X, Y)), warm, reps)
                res["final"] = timed(jax.jit(lambda k, v: k @ v), (Kmat, W), warm, reps)
        elif t["kind"] == "gram":
            n, d = t["n"], t["d"]
            x, y = rnd(n, d, 9)
            X, Y = jnp.asarray(x), jnp.asarray(y)
            f = jax.jit(lambda a, b: a @ b.T)
            warm, reps = (2, 5) if n > 4096 else (3, 10)
            ms = timed(f, (X, Y), warm, reps)
            gref = x[:256] @ y.T
            err = float(np.linalg.norm(np.asarray(f(X, Y))[:256] - gref) / np.linalg.norm(gref))
            res = {"ms": ms, "err": err}
        elif t["kind"] == "final":
            n, m = t["n"], t["m"]
            rng = np.random.default_rng(10)
            a = np.exp(-rng.random((n, n)) * 4.0); b = rng.standard_normal((n, m))
            A, B = jnp.asarray(a), jnp.asarray(b)
            f = jax.jit(lambda p, q: p @ q)
            warm, reps = (2, 5) if n > 4096 else (3, 10)
            ms = timed(f, (A, B), warm, reps)
            ref = a[:256] @ b
            err = float(np.linalg.norm(np.asarray(f(A, B))[:256] - ref) / np.linalg.norm(ref))
            res = {"ms": ms, "err": err}
        print(json.dumps({"task": t, "res": res}), flush=True)
    except Exception as e:
        print(json.dumps({"task": t, "error": f"{type(e).__name__}: {str(e)[:200]}"}), flush=True)
"""


def child(env_extra, dtype, tasks):
    env = {k: v for k, v in os.environ.items() if not k.startswith("DS_")}
    env.update(env_extra)
    r = subprocess.run([sys.executable, "-c", CHILD, json.dumps(tasks), dtype, str(CLUSTER_SIZE)],
                       env=env, capture_output=True, text=True)
    out = []
    for line in r.stdout.splitlines():
        if line.startswith("{"):
            out.append(json.loads(line))
    if r.returncode != 0 and len(out) < len(tasks):
        tail = [l for l in r.stderr.splitlines() if l.strip() and "Jax plugin" not in l][-3:]
        out.append({"task": None, "error": f"exit {r.returncode}: " + " | ".join(tail)[:300]})
    return out


def cube_root_work(m, k, n):
    return (m * k * n) ** (1 / 3)


def auto_pick(m, k, n):
    """The pass's DS_MATMUL=auto rule for A[m,k] @ B[k,n] (defaults; DsTransformPass.cpp pickMatmul)."""
    emu = cube_root_work(m, k, n) >= EMU_MIN_N and k >= 512 and m >= 512 and n >= 512
    return "emu" if emu else "DS kernel"


def main():
    if not os.environ.get("PJRT_NAMES_AND_LIBRARY_PATHS"):
        sys.exit("needs PJRT_NAMES_AND_LIBRARY_PATHS (the DS plugin)")
    print(f"Gaussian kernel: x, y n x {D} in clusters of {CLUSTER_SIZE}, w n x n/4; "
          f"gamma = 1/(2 d sigma^2); DS configs run with DS_STRICT=1")

    if "acc" in SECTIONS:
        print(f"\n[accuracy] n = {ACC_N}; close = same-cluster pairs "
              f"({CLUSTER_SIZE}x{CLUSTER_SIZE} per cluster, {ACC_N // CLUSTER_SIZE} clusters); "
              "reference from direct differences in f64")
        with tempfile.TemporaryDirectory() as tmp:
            refs = make_refs(tmp)
            hdr = (f"  {'config':<26} {'sigma':>6} {'d2<0':>7} {'d2 err med':>11} {'d2 err max':>11} "
                   f"{'K err med':>10} {'K err max':>10} {'out err':>9}")
            print(hdr)
            rows = {}
            for name, env, dt in CONFIGS:
                tasks = [{"kind": "acc", "ref": refs[(s, dt)], "sigma": s} for s in SIGMAS]
                rows[name] = child(env, dt, tasks)
            for s in SIGMAS:
                for name, _, _ in CONFIGS:
                    hit = [o for o in rows[name] if o.get("task") and o["task"]["sigma"] == s]
                    if not hit or "error" in hit[0]:
                        err = hit[0]["error"] if hit else (rows[name][-1].get("error", "missing") if rows[name] else "missing")
                        print(f"  {name:<26} {s:>6.0e}  ERROR {err}")
                        continue
                    r = hit[0]["res"]
                    print(f"  {name:<26} {s:>6.0e} {100 * r['neg']:>6.2f}% {r['d2_med']:>11.2e} {r['d2_max']:>11.2e} "
                          f"{r['K_med']:>10.2e} {r['K_max']:>10.2e} {r['out']:>9.2e}")
                print()

    if "time" in SECTIONS:
        print("[time] whole workload, median ms (the input pass and output recombine included); "
              "pieces for native f64 only")
        shapes = [(n, n // 4 if m == "n/4" else int(m)) for n in TIME_N for m in TIME_M]
        for n, m in shapes:
            g, f = cube_root_work(n, D, n), cube_root_work(n, n, m)
            print(f"  n = {n}, m = {m}: (MNK)^(1/3) Gram {g:.0f} -> {auto_pick(n, D, n)}, "
                  f"final {f:.0f} -> {auto_pick(n, n, m)} under auto")
        res = {}
        for name, env, dt in CONFIGS:
            tasks = [{"kind": "time", "n": n, "m": m, "d": D, "pieces": name.startswith("native")}
                     for n, m in shapes]
            res[name] = child({k: v for k, v in env.items() if k != "DS_STRICT"}, dt, tasks)
        for n, m in shapes:
            base = None
            print(f"\n  n = {n}, m = {m}")
            for name, _, _ in CONFIGS:
                hit = [o for o in res[name] if o.get("task") and o["task"]["n"] == n and o["task"]["m"] == m]
                if not hit or "error" in hit[0]:
                    err = hit[0]["error"] if hit else (res[name][-1].get("error", "missing") if res[name] else "missing")
                    print(f"    {name:<26} ERROR {err}")
                    continue
                r = hit[0]["res"]
                if name == "native f64":
                    base = r["full"]
                ratio = f"{base / r['full']:.2f}x vs f64" if base else ""
                line = f"    {name:<26} {r['full']:>10.3f} ms  {ratio}"
                if "gram" in r:
                    share = 1 - (r["gram"] + r["final"]) / r["full"]
                    line += (f"   [Gram {r['gram']:.3f}, elementwise {r['elem']:.3f} "
                             f"({100 * r['elem'] / r['full']:.0f}% of whole), final {r['final']:.3f}; "
                             f"1 - matmuls/whole = {100 * share:.0f}%]")
                print(line)
        print()

    if "gram" in SECTIONS:
        print("[gram] rectangular threshold: x @ y.T, x and y n x d f64, median ms (err = rel Frobenius vs NumPy, 256 rows)")
        res = {name: child(env, "float64", [{"kind": "gram", "n": n, "d": d} for n in GRAM_N for d in GRAM_D])
               for name, env in GRAM_CONFIGS}
        print(f"  {'n':>6} {'d':>4} {'(MNK)^1/3':>9} " + " ".join(f"{name:>26}" for name, _ in GRAM_CONFIGS))
        for n in GRAM_N:
            for d in GRAM_D:
                cells = []
                for name, _ in GRAM_CONFIGS:
                    hit = [o for o in res[name] if o.get("task") and o["task"]["n"] == n and o["task"]["d"] == d]
                    if not hit or "error" in hit[0]:
                        cells.append(f"{'ERR':>26}")
                    else:
                        r = hit[0]["res"]
                        cells.append(f"{r['ms']:>12.3f} ms {r['err']:>9.1e}")
                print(f"  {n:>6} {d:>4} {cube_root_work(n, d, n):>9.0f} " + " ".join(cells))
        for name, _ in GRAM_CONFIGS:
            for o in res[name]:
                if "error" in o:
                    print(f"  [{name}: {o['error']}]")
                    break

    if "final" in SECTIONS:
        print("\n[final] final-product shape: A[n,n] @ B[n,m] f64, median ms (err = rel Frobenius vs NumPy, 256 rows; "
              "emu default err = native err means cuBLAS declined)")
        res = {name: child(env, "float64", [{"kind": "final", "n": n, "m": m} for n in FINAL_N for m in FINAL_M])
               for name, env in GRAM_CONFIGS}
        print(f"  {'n':>6} {'m':>5} {'(MNK)^1/3':>9} " + " ".join(f"{name:>26}" for name, _ in GRAM_CONFIGS))
        for n in FINAL_N:
            for m in FINAL_M:
                cells = []
                for name, _ in GRAM_CONFIGS:
                    hit = [o for o in res[name] if o.get("task") and o["task"]["n"] == n and o["task"]["m"] == m]
                    if not hit or "error" in hit[0]:
                        cells.append(f"{'ERR':>26}")
                    else:
                        r = hit[0]["res"]
                        cells.append(f"{r['ms']:>12.3f} ms {r['err']:>9.1e}")
                print(f"  {n:>6} {m:>5} {cube_root_work(n, n, m):>9.0f} " + " ".join(cells))
        for name, _ in GRAM_CONFIGS:
            for o in res[name]:
                if "error" in o:
                    print(f"  [{name}: {o['error']}]")
                    break


if __name__ == "__main__":
    main()
