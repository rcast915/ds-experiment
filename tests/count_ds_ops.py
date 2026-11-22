"""count_ds_ops.py — StableHLO op counts the pass emits, per primitive and for
Black-Scholes, under each pass configuration.

Counts ops in the pass's output (lowered on CPU, so no GPU needed), the same
way bench_fma_bound.py does: every `stablehlo.*` op, constants included. The
per-primitive count is the marginal cost of one DS op on DS operands (the op
applied twice minus applied once); bitcasts are listed separately since they
cost nothing.

    python3 tests/count_ds_ops.py        (inside the container, after a build)

Configurations: old = Veltkamp, no renormalization (what the paper's earlier
counts were taken with: Black-Scholes DS 3,094, DS+FMA* 2,057, native 135);
the current default; and the default plus DS_ADD_RENORM=1.
"""
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_fma_bound as fb          # noqa: E402
from ds_ir import pass_ready          # noqa: E402

CONFIGS = [
    ("old (veltkamp, no renorm)", {"DS_SPLIT": "veltkamp", "DS_MUL_RENORM": "0", "DS_ADD_RENORM": "0"}),
    ("default (mask, mul renorm)", {}),
    ("default + add renorm", {"DS_ADD_RENORM": "1"}),
]
VARS = ("DS_SPLIT", "DS_MUL_RENORM", "DS_ADD_RENORM", "DS_FAKE_FMA_TIMING")

# Marginal cost of one DS op on DS operands: ops(op applied twice) minus
# ops(op applied once), so the input splits and output recombination cancel.
PRIMS = {
    "add":  ("lambda a, b: a + b",            "lambda a, b: (a + b) + b"),
    "mul":  ("lambda a, b: a * b",            "lambda a, b: (a * b) * b"),
    "div":  ("lambda a, b: a / b",            "lambda a, b: (a / b) / b"),
    "sqrt": ("lambda a, b: jnp.sqrt(a)",      "lambda a, b: jnp.sqrt(jnp.sqrt(a))"),
    "exp":  ("lambda a, b: jnp.exp(a)",       "lambda a, b: jnp.exp(jnp.exp(a))"),
    "log":  ("lambda a, b: jnp.log(a)",       "lambda a, b: jnp.log(jnp.log(a))"),
}
LOWER = """
import os
os.environ['JAX_ENABLE_X64'] = '1'
import jax, jax.numpy as jnp
s = jax.ShapeDtypeStruct((1024,), jnp.float64)
print(jax.jit({fn}).lower(s, s).compiler_ir())
"""


def env_for(cfg, fake="0"):
    env = {k: v for k, v in os.environ.items() if k not in VARS and k != "PJRT_NAMES_AND_LIBRARY_PATHS"}
    env.update(cfg)
    env["DS_FAKE_FMA_TIMING"] = fake
    env["JAX_PLATFORMS"] = "cpu"
    return env


def run_pass(text, env):
    with tempfile.NamedTemporaryFile("w", suffix=".mlir", delete=False) as f:
        f.write(text)
    p = subprocess.run([str(fb.OPT_BINARY), "--pass-pipeline=builtin.module(inline,func.func(ds-transform))", f.name],
                       env=env, capture_output=True, text=True)
    os.unlink(f.name)
    return p.stdout if p.returncode == 0 else None


def count(text):
    ops = re.findall(r"=\s*\"?stablehlo\.([a-z_]+)", text)
    return len(ops), ops.count("bitcast_convert")


def main():
    lowered = {}
    for name, fns in PRIMS.items():
        for k, fn in zip(("once", "twice"), fns):
            r = subprocess.run([sys.executable, "-c", LOWER.format(fn=fn)], env=env_for({}),
                               capture_output=True, text=True)
            lowered[(name, k)] = pass_ready(r.stdout) if r.returncode == 0 else None

    print("Per primitive: marginal StableHLO ops for one DS op on DS operands "
          "[of which bitcasts, free] / with the FMA stand-in")
    print(f"  {'config':30s} " + " ".join(f"{n:>16s}" for n in PRIMS))
    for label, cfg in CONFIGS:
        cells = []
        for name in PRIMS:
            once, twice = lowered[(name, "once")], lowered[(name, "twice")]
            if once is None or twice is None:
                cells.append(f"{'lower ERR':>16s}"); continue
            o1, o2 = run_pass(once, env_for(cfg)), run_pass(twice, env_for(cfg))
            f1, f2 = run_pass(once, env_for(cfg, "1")), run_pass(twice, env_for(cfg, "1"))
            if o1 is None or o2 is None:
                cells.append(f"{'pass ERR':>16s}"); continue
            (n1, b1), (n2, b2) = count(o1), count(o2)
            nf = (count(f2)[0] - count(f1)[0]) if (f1 and f2) else -1
            cells.append(f"{n2 - n1:>6d} [{b2 - b1}] /{nf:>5d}")
        print(f"  {label:30s} " + " ".join(cells))

    print("\nBlack-Scholes kernel (bench_fma_bound.count_ops): native / DS / DS+FMA*")
    for label, cfg in CONFIGS:
        saved = {k: os.environ.get(k) for k in VARS}
        for k in VARS:
            os.environ.pop(k, None)
        os.environ.update(cfg)
        c = fb.count_ops()
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        print(f"  {label:30s} {c}")


if __name__ == "__main__":
    main()
