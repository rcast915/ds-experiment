"""check_gauss_coverage.py — what the Gaussian-kernel workload asks of the pass.

The workload: K[i,j] = exp(-gamma * ||x_i - y_j||^2), out = K @ w, with the
squared distance by the identity ||x||^2 + ||y||^2 - 2 x.y (clamped at 0).
Run once before sizing or timing anything; the unsupported-op list is the
to-do list for the pass.

Section 1 (structural, no GPU; plugin availability flags set by hand):
  for each formulation, the ops JAX lowers it to, the ops the pass reports as
  unsupported (DS_WARN_UNSUPPORTED=1), whether DS_STRICT=1 accepts it, and
  which matmul call each dot_general became under each DS_MATMUL setting.
Section 2 (GPU, through the plugin): DS_STRICT=1 compile, and the relative
  Frobenius error of `out` against NumPy f64 for native f64, f32, DS (DS
  kernel), DS + emu, auto and emulation alone.

    PJRT_NAMES_AND_LIBRARY_PATHS=cuda:<plugin> python3 tests/check_gauss_coverage.py
"""
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ds_ir import OPT_BINARY, pass_ready  # noqa: E402

N, M, D, W = 2048, 2048, 16, 8          # x: N x D, y: M x D, w: M x W
SMALL = 128                             # for the rank-3 direct-difference form

# Each formulation: (description, function source). Arguments x, y, w; y_t is
# y already transposed (D x M), for the form whose Gram product is a plain
# A[M,K] @ B[K,N] matmul.
FORMS = {
    "identity": ("x @ y.T Gram, row norms by sum(axis=1), [:, None] / [None, :]",
                 """
def f(x, y, w):
    xx = jnp.sum(x * x, axis=1)
    yy = jnp.sum(y * y, axis=1)
    d2 = jnp.maximum(xx[:, None] + yy[None, :] - 2.0 * (x @ y.T), 0.0)
    return jnp.exp(-GAMMA * d2) @ w
"""),
    "identity_yt": ("same, with y passed pre-transposed (Gram is a plain matmul)",
                    """
def f(x, y_t, w):
    xx = jnp.sum(x * x, axis=1)
    yy = jnp.sum(y_t * y_t, axis=0)
    d2 = jnp.maximum(xx[:, None] + yy[None, :] - 2.0 * (x @ y_t), 0.0)
    return jnp.exp(-GAMMA * d2) @ w
"""),
    "identity_reshape": ("x @ y.T Gram, norms placed with reshape(-1, 1) / reshape(1, -1)",
                         """
def f(x, y, w):
    xx = jnp.sum(x * x, axis=1).reshape(-1, 1)
    yy = jnp.sum(y * y, axis=1).reshape(1, -1)
    d2 = jnp.maximum(xx + yy - 2.0 * (x @ y.T), 0.0)
    return jnp.exp(-GAMMA * d2) @ w
"""),
    "direct": ("rank-3 difference x[:, None, :] - y[None, :, :], sum over the last axis",
               """
def f(x, y, w):
    d2 = jnp.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=-1)
    return jnp.exp(-GAMMA * d2) @ w
"""),
}
GAMMA = 1.0 / (2.0 * D)   # typical exp argument ~ -1 for standard-normal inputs

PRELUDE = f"""
import json, os, sys
os.environ["JAX_ENABLE_X64"] = "1"
import numpy as np, jax, jax.numpy as jnp
GAMMA = {GAMMA!r}
"""

LOWER = PRELUDE + r"""
form, n, m, d, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
exec(sys.argv[6])
S = lambda *s: jax.ShapeDtypeStruct(s, jnp.float64)
ys = S(d, m) if form == "identity_yt" else S(m, d)
print(jax.jit(f).lower(S(n, d), ys, S(m, w)).compiler_ir())
"""

GPU_CHILD = PRELUDE + r"""
form, n, m, d, w, dtype = (sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]),
                           int(sys.argv[5]), sys.argv[7])
exec(sys.argv[6])
rng = np.random.default_rng(11)
x = rng.standard_normal((n, d)); y = rng.standard_normal((m, d)); wt = rng.standard_normal((m, w))
d2 = np.maximum((x * x).sum(1)[:, None] + (y * y).sum(1)[None, :] - 2.0 * (x @ y.T), 0.0)
ref = np.exp(-GAMMA * d2) @ wt
yarg = y.T.copy() if form == "identity_yt" else y
args = [jnp.asarray(a.astype(dtype)) for a in (x, yarg, wt)]
out = np.asarray(jax.jit(f)(*args), dtype=np.float64)
print(json.dumps({"err": float(np.linalg.norm(out - ref) / np.linalg.norm(ref))}))
"""

AVAIL = {"DS_GEMM_KERNEL_AVAILABLE": "1", "DS_EMU_GEMM_AVAILABLE": "1"}


def clean_env(extra):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("DS_") and k != "PJRT_NAMES_AND_LIBRARY_PATHS"}
    env.update(extra)
    return env


def sizes(form):
    return (SMALL, SMALL, D, W) if form == "direct" else (N, M, D, W)


def lower(form):
    env = clean_env({"JAX_PLATFORMS": "cpu"})
    r = subprocess.run([sys.executable, "-c", LOWER, form, *map(str, sizes(form)), FORMS[form][1]],
                       env=env, capture_output=True, text=True)
    if r.returncode != 0:
        return None, r.stderr[-800:]
    return pass_ready(r.stdout), ""


def run_pass(text, extra):
    with tempfile.NamedTemporaryFile("w", suffix=".mlir", delete=False) as f:
        f.write(text)
    p = subprocess.run([str(OPT_BINARY), "--pass-pipeline=builtin.module(inline,func.func(ds-transform))",
                        f.name], env=clean_env(extra), capture_output=True, text=True)
    os.unlink(f.name)
    return p.returncode, p.stdout, p.stderr


def op_names(text):
    return sorted(set(re.findall(r"\b((?:stablehlo|chlo)\.[a-z_]+)", text)))


def unsupported(stderr):
    return sorted(set(re.findall(r"unsupported op '([^']+)'", stderr)))


def matmul_summary(out):
    calls = re.findall(r"custom_call @(\w+)", out)
    dots = re.findall(r"stablehlo\.dot_general[^\n]*contracting_dims = \[([0-9, ]*)\] x \[([0-9, ]*)\]"
                      r"[^\n]*:\s*\(([^)]*)\)", out)
    parts = [f"{c}" for c in calls if c in ("ds_gemm", "emu_dgemm")]
    for lc, rc, types in dots:
        f64 = "f64" in types
        parts.append(f"native dot_general{' f64' if f64 else ' f32'} (contract lhs {lc} / rhs {rc})")
    return ", ".join(parts) or "no matmul"


def structural():
    print("\n[Section 1: structural — what the pass makes of each formulation]\n")
    if not OPT_BINARY.exists():
        print(f"  SKIP  mlir-ds-opt not found at {OPT_BINARY}")
        return
    print(f"  sizes: x {N}x{D}, y {M}x{D}, w {M}x{W} (direct form: {SMALL}x{D}); gamma = {GAMMA:g}")
    for form, (desc, _) in FORMS.items():
        print(f"\n  == {form}: {desc}")
        text, err = lower(form)
        if text is None:
            print(f"     lowering failed: {err}")
            continue
        print(f"     lowered ops: {' '.join(op_names(text))}")
        rc, out, se = run_pass(text, dict(AVAIL, DS_WARN_UNSUPPORTED="1"))
        bad = unsupported(se)
        print(f"     unsupported (consume a DS value, run native): {', '.join(bad) or 'none'}")
        rc, _, se = run_pass(text, dict(AVAIL, DS_STRICT="1"))
        first = next((l for l in se.splitlines() if "ERROR" in l), "")
        print(f"     DS_STRICT=1: {'accepted' if rc == 0 else 'REJECTED'}"
              + (f"  [{first.strip()[:160]}]" if rc != 0 and first else ""))
        for mode in ("ds", "emu", "auto"):
            rc, out, se = run_pass(text, dict(AVAIL, DS_MATMUL=mode))
            print(f"     DS_MATMUL={mode:<4}: " + (matmul_summary(out) if rc == 0 else "PASS ERROR " + se[-200:]))


CONFIGS = [("native f64", {"DS_BYPASS": "1"}, "float64"),
           ("native f32", {"DS_BYPASS": "1"}, "float32"),
           ("DS (DS kernel)", {"DS_MATMUL": "ds"}, "float64"),
           ("DS + emu", {"DS_MATMUL": "emu"}, "float64"),
           ("DS auto", {"DS_MATMUL": "auto"}, "float64"),
           ("emu alone", {"DS_ELEMENTWISE": "0"}, "float64")]


def gpu():
    print("\n[Section 2: GPU — strict-mode compile and error of out vs NumPy f64]\n")
    if not os.environ.get("PJRT_NAMES_AND_LIBRARY_PATHS"):
        print("  SKIP  PJRT plugin not configured")
        return
    for form in FORMS:
        print(f"  == {form} ({'x'.join(map(str, sizes(form)))})")
        for name, extra, dtype in CONFIGS:
            for strict in ("1", "0"):
                env = {k: v for k, v in os.environ.items() if not k.startswith("DS_")}
                env.update(extra)
                if strict == "1":
                    env["DS_STRICT"] = "1"
                r = subprocess.run([sys.executable, "-c", GPU_CHILD, form, *map(str, sizes(form)),
                                    FORMS[form][1], dtype], env=env, capture_output=True, text=True)
                lines = r.stdout.strip().splitlines()
                if r.returncode == 0 and lines:
                    res = f"err {json.loads(lines[-1])['err']:.2e}"
                else:
                    why = [l for l in r.stderr.splitlines() if "ERROR" in l or "rror:" in l][-1:]
                    res = "FAILED " + (why[0].strip()[:150] if why else f"exit {r.returncode}")
                tag = "strict" if strict == "1" else "lenient"
                print(f"     {name:<15} {tag:<8} {res}")
                if strict == "1" and extra.get("DS_BYPASS"):
                    break        # strict mode is meaningless with the pass bypassed


if __name__ == "__main__":
    structural()
    gpu()
