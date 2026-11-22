"""check_fallback.py — which math functions does the pass transform, and what
precision does a function it does not transform run at?

For each function, on f64 inputs:
  - the ops in the lowered program (what the plugin hands the pass),
  - the ops DS_WARN_UNSUPPORTED=1 reports as consuming a DS value untransformed,
  - the max relative error through the plugin against an exact reference
    (Python's math module in f64, on the same f64 inputs), next to native f64
    and native f32 run on the same GPU,
  - whether DS_STRICT=1 aborts the compile.

Error classes: ~1e-16 = native f64, ~1e-14 = DS, ~1e-7 = f32. A function that
falls back runs natively in the program's own type, so for an f64 program its
error should be f64-class, and its cost native-f64.

    PJRT_NAMES_AND_LIBRARY_PATHS=cuda:<plugin> python3 tests/check_fallback.py
"""
import json
import math
import os
import re
import subprocess
import sys

ONLY = os.environ.get("CHECK_FALLBACK_ONLY")   # e.g. "erfc": run just these (comma-separated)

FUNCS = {
    # name: (jax expression, math reference, input range)
    "erf":   ("jax.scipy.special.erf(x)", math.erf,   (-3.0, 3.0)),
    "erfc":  ("jax.scipy.special.erfc(x)", math.erfc, (-3.0, 3.0)),
    "log1p": ("jnp.log1p(x)",  math.log1p, (-0.5, 2.0)),
    "expm1": ("jnp.expm1(x)",  math.expm1, (-2.0, 2.0)),
    "tanh":  ("jnp.tanh(x)",   math.tanh,  (-3.0, 3.0)),
    "sin":   ("jnp.sin(x)",    math.sin,   (-3.0, 3.0)),
    "cos":   ("jnp.cos(x)",    math.cos,   (-3.0, 3.0)),
    "pow":   ("x ** 1.7",      lambda v: v ** 1.7, (0.1, 4.0)),
    "rsqrt": ("jax.lax.rsqrt(x)", lambda v: 1 / math.sqrt(v), (0.1, 4.0)),
    "exp":   ("jnp.exp(x)",    math.exp,   (-3.0, 3.0)),
    "log":   ("jnp.log(x)",    math.log,   (0.1, 4.0)),
    "sqrt":  ("jnp.sqrt(x)",   math.sqrt,  (0.1, 4.0)),
}

CHILD = r"""
import json, os, re, sys
os.environ["JAX_ENABLE_X64"] = "1"
import numpy as np, jax, jax.numpy as jnp, jax.scipy.special
expr, lo, hi, dtype = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
x = np.linspace(lo, hi, 4097).astype(dtype)
f = jax.jit(eval("lambda x: " + expr))
text = f.lower(jnp.asarray(x)).as_text()
ops = sorted(set(re.findall(r"\b((?:stablehlo|chlo|mhlo)\.[a-z_]+)", text)))
comps = sorted(set(re.findall(r'stablehlo\.composite\s+"([^"]+)"', text)))
y = np.asarray(f(jnp.asarray(x)), dtype=np.float64)
print(json.dumps({"ops": ops, "composites": comps, "x": x.astype(np.float64).tolist(), "y": y.tolist()}))
"""


def run(expr, rng, dtype, extra_env):
    env = dict(os.environ, **extra_env)
    r = subprocess.run([sys.executable, "-c", CHILD, expr, str(rng[0]), str(rng[1]), dtype],
                       env=env, capture_output=True, text=True)
    out = r.stdout.strip().splitlines()
    data = json.loads(out[-1]) if r.returncode == 0 and out else None
    unsupported = sorted(set(re.findall(r"unsupported op '([^']+)'", r.stderr)))
    run.last_stderr = r.stderr
    return data, unsupported, r.returncode


def max_rel(data, ref):
    worst = 0.0
    for xv, yv in zip(data["x"], data["y"]):
        t = ref(xv)
        if t != 0 and math.isfinite(t):
            worst = max(worst, abs(yv - t) / abs(t))
    return worst


def main():
    if not os.environ.get("PJRT_NAMES_AND_LIBRARY_PATHS"):
        sys.exit("needs PJRT_NAMES_AND_LIBRARY_PATHS (the DS plugin)")
    print(f"{'fn':6s} {'DS err':>9s} {'f64 err':>9s} {'f32 err':>9s}  {'strict':>14s}  "
          f"unsupported ops (DS_WARN_UNSUPPORTED)  |  composites  |  ops in the lowered program")
    for name, (expr, ref, rng) in FUNCS.items():
        if ONLY and name not in ONLY.split(","):
            continue
        ds, unsup, _ = run(expr, rng, "float64", {"DS_WARN_UNSUPPORTED": "1"})
        ds_err = run.last_stderr
        f64, _, _ = run(expr, rng, "float64", {"DS_BYPASS": "1"})
        f32, _, _ = run(expr, rng, "float32", {"DS_BYPASS": "1"})
        _, _, rc_strict = run(expr, rng, "float64", {"DS_STRICT": "1"})
        strict = "ok" if rc_strict == 0 else (f"aborted ({rc_strict})" if rc_strict < 0 else f"exit {rc_strict}")
        e = lambda d: f"{max_rel(d, ref):9.2e}" if d else f"{'ERR':>9s}"
        ops = [o.split(".", 1)[1] if o.startswith("stablehlo.") else o for o in (ds or {}).get("ops", [])]
        print(f"{name:6s} {e(ds)} {e(f64)} {e(f32)}  {strict:>14s}  {', '.join(unsup) or '-'}  |  "
              f"{', '.join((ds or {}).get('composites', [])) or '-'}  |  {' '.join(ops)}", flush=True)
        if ds is None:
            lines = [l for l in ds_err.splitlines()
                     if l.strip() and not re.search(r"Jax plugin configuration|xla_cuda13|_check_cuda|plugin_module|"
                                                    r"assert cuda_versions|^\s*\^+$|AssertionError|discover_pjrt", l)]
            print("       DS run failed; last stderr lines:\n         " + "\n         ".join(lines[-25:]))


if __name__ == "__main__":
    main()
