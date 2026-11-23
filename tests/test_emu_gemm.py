"""test_emu_gemm.py — the emulated-DGEMM matmul backend (DS_MATMUL, DS_ELEMENTWISE).

Section 2 (structural, no GPU): which call the pass emits for an f64 matmul
under each setting, with the plugin's availability flags set by hand.
Section 3 (GPU, through the plugin): every backend's error against a NumPy f64
product, for a plain matmul and for (A*A)@B + A, which mixes elementwise DS
with the matmul; and that emulation-alone mode leaves the elementwise ops
native (bitwise equal to native f64 on an elementwise-only program).

    PJRT_NAMES_AND_LIBRARY_PATHS=cuda:<plugin> python3 tests/test_emu_gemm.py
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ds_ir import OPT_BINARY, pass_ready  # noqa: E402

_failures = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}")
    if not cond:
        if detail:
            print(f"         {detail}")
        _failures.append(label)


def skip(label, reason):
    print(f"  SKIP  {label}  [{reason}]")


LOWER = """
import os
os.environ["JAX_ENABLE_X64"] = "1"
import jax, jax.numpy as jnp
fns = {{"mm": lambda a, b: a @ b, "mix": lambda a, b: (a * a) @ b + a,
        "batched": lambda a, b: jnp.einsum("bij,bjk->bik", a, b)}}
n = {n}
s = jax.ShapeDtypeStruct((n, n), jnp.float64)
s3 = jax.ShapeDtypeStruct((2, n, n), jnp.float64)
args = (s3, s3) if "{fn}" == "batched" else (s, s)
print(jax.jit(fns["{fn}"]).lower(*args).compiler_ir())
"""


LOWER_RECT = """
import os
os.environ["JAX_ENABLE_X64"] = "1"
import jax, jax.numpy as jnp
m, k, n = {m}, {k}, {n}
print(jax.jit(lambda a, b: a @ b).lower(jax.ShapeDtypeStruct((m, k), jnp.float64),
                                        jax.ShapeDtypeStruct((k, n), jnp.float64)).compiler_ir())
"""


def lowered_rect(m, k, n):
    env = {k2: v for k2, v in os.environ.items() if k2 != "PJRT_NAMES_AND_LIBRARY_PATHS"}
    env["JAX_PLATFORMS"] = "cpu"
    r = subprocess.run([sys.executable, "-c", LOWER_RECT.format(m=m, k=k, n=n)], env=env,
                       capture_output=True, text=True)
    return pass_ready(r.stdout) if r.returncode == 0 else None


def lowered(fn, n):
    env = {k: v for k, v in os.environ.items() if k != "PJRT_NAMES_AND_LIBRARY_PATHS"}
    env["JAX_PLATFORMS"] = "cpu"
    r = subprocess.run([sys.executable, "-c", LOWER.format(fn=fn, n=n)], env=env,
                       capture_output=True, text=True)
    return pass_ready(r.stdout) if r.returncode == 0 else None


def run_pass(text, env_extra):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("DS_") and k != "PJRT_NAMES_AND_LIBRARY_PATHS"}
    env.update(env_extra)
    with tempfile.NamedTemporaryFile("w", suffix=".mlir", delete=False) as f:
        f.write(text)
    p = subprocess.run([str(OPT_BINARY), "--pass-pipeline=builtin.module(inline,func.func(ds-transform))",
                        f.name], env=env, capture_output=True, text=True)
    os.unlink(f.name)
    return p.stdout if p.returncode == 0 else "PASS ERROR: " + p.stderr[-300:]


def structural():
    print("\n[Section 2: MLIR structural]\n")
    if not OPT_BINARY.exists():
        skip("all structural tests", f"mlir-ds-opt not found at {OPT_BINARY}")
        return
    both = {"DS_GEMM_KERNEL_AVAILABLE": "1", "DS_EMU_GEMM_AVAILABLE": "1"}
    mm1k, mm2k, mix, bat = lowered("mm", 1024), lowered("mm", 2048), lowered("mix", 256), lowered("batched", 64)
    if None in (mm1k, mm2k, mix, bat):
        skip("all structural tests", "lowering failed")
        return
    has = lambda t, s: s in t
    out = run_pass(mm1k, both)
    check("default (DS_MATMUL unset): DS kernel, no emu_dgemm",
          has(out, "@ds_gemm") or has(out, '"ds_gemm"'), out[:200])
    check("default: no emu_dgemm", not has(out, "emu_dgemm"))
    out = run_pass(mm2k, both)
    check("default (DS_MATMUL unset) is auto: n=2048 -> emu_dgemm, default strategy (emulate = 1)", has(out, "emu_dgemm") and has(out, "emulate = 1"))
    out = run_pass(mm2k, dict(both, DS_MATMUL="ds"))
    check("DS_MATMUL=ds: n=2048 -> DS kernel", "ds_gemm" in out and "emu_dgemm" not in out)
    out = run_pass(mm1k, dict(both, DS_MATMUL="emu"))
    check("DS_MATMUL=emu: emu_dgemm call, no dot_general left",
          has(out, "emu_dgemm") and not has(out, "dot_general"), out[:300])
    check("DS_MATMUL=emu: emulate = 1", has(out, "emulate = 1"))
    out = run_pass(mm1k, dict(both, DS_MATMUL="emu-eager"))
    check("DS_MATMUL=emu-eager: emu_dgemm with emulate = 2 (eager: every size)",
          has(out, "emu_dgemm") and has(out, "emulate = 2") and not has(out, "dot_general"), out[:300])
    out = run_pass(mix, dict(both, DS_MATMUL="emu-eager", DS_ELEMENTWISE="0"))
    check("DS_MATMUL=emu-eager, DS_ELEMENTWISE=0: emulate = 2", has(out, "emulate = 2"))
    out = run_pass(mm1k, dict(both, DS_MATMUL="cublas"))
    check("DS_MATMUL=cublas: emu_dgemm with emulate = 0", has(out, "emu_dgemm") and has(out, "emulate = 0"))
    out = run_pass(mm1k, {"DS_GEMM_KERNEL_AVAILABLE": "1", "DS_MATMUL": "emu"})
    check("DS_MATMUL=emu without the target registered: falls back to the DS kernel",
          not has(out, "emu_dgemm") and "ds_gemm" in out)
    out1, out2 = run_pass(mm1k, dict(both, DS_MATMUL="auto")), run_pass(mm2k, dict(both, DS_MATMUL="auto"))
    check("DS_MATMUL=auto: n=1024 below DS_EMU_MIN_N=1536 -> DS kernel",
          "ds_gemm" in out1 and "emu_dgemm" not in out1)
    check("DS_MATMUL=auto: n=2048 -> emu_dgemm", "emu_dgemm" in out2)
    check("DS_MATMUL=auto: emulation uses cuBLAS's default strategy (emulate = 1)", "emulate = 1" in out2)
    # Rectangular rule (min K and min M, N as well as the cube root).
    for (m, k, n), want, why in [((4096, 128, 4096), "ds_gemm", "Gram K=128 < DS_EMU_MIN_K=512"),
                                 ((4096, 256, 4096), "ds_gemm", "Gram K=256 < DS_EMU_MIN_K=512"),
                                 ((4096, 512, 4096), "emu_dgemm", "Gram K=512"),
                                 ((8192, 8192, 256), "ds_gemm", "final N=256 < DS_EMU_MIN_MN=512"),
                                 ((4096, 4096, 512), "emu_dgemm", "final N=512"),
                                 ((256, 8192, 8192), "ds_gemm", "M=256 < DS_EMU_MIN_MN"),
                                 ((1024, 1024, 1024), "ds_gemm", "K=1024 but (MNK)^(1/3)=1024 < 1536")]:
        t = lowered_rect(m, k, n)
        if t is None:
            check(f"auto {m}x{k}.{k}x{n}: lowering", False)
            continue
        o = run_pass(t, dict(both, DS_MATMUL="auto"))
        got = "emu_dgemm" if "emu_dgemm" in o else ("ds_gemm" if "ds_gemm" in o else "other")
        check(f"DS_MATMUL=auto {m}x{k} . {k}x{n} ({why}) -> {want}", got == want, f"got {got}")
    t = lowered_rect(8192, 128, 8192)          # (MNK)^(1/3) = 2048: only K decides
    if t:
        o = run_pass(t, dict(both, DS_MATMUL="auto"))
        check("DS_MATMUL=auto 8192x128 . 128x8192 (cube root 2048, K=128) -> ds_gemm", "ds_gemm" in o and "emu_dgemm" not in o)
        o = run_pass(t, dict(both, DS_MATMUL="auto", DS_EMU_MIN_K="64"))
        check("DS_EMU_MIN_K=64: same shape -> emu_dgemm", "emu_dgemm" in o)
    out = run_pass(mm1k, dict(both, DS_MATMUL="auto", DS_EMU_MIN_N="512"))
    check("DS_EMU_MIN_N=512: n=1024 -> emu_dgemm", "emu_dgemm" in out)
    out = run_pass(bat, dict(both, DS_MATMUL="emu"))
    check("batched matmul is not a plain matmul: stays native", "emu_dgemm" not in out and "dot_general" in out)
    # Emulation alone: the matmul changes, nothing else does.
    out = run_pass(mix, dict(both, DS_ELEMENTWISE="0"))
    check("DS_ELEMENTWISE=0: emu_dgemm call", "emu_dgemm" in out, out[:300])
    check("DS_ELEMENTWISE=0: no DS split (no reduce_precision, no f32 values)",
          "reduce_precision" not in out and "xf32" not in out)
    n_mul = lambda t: t.count("stablehlo.multiply")
    check("DS_ELEMENTWISE=0: the elementwise multiply is unchanged (1)", n_mul(out) == 1,
          f"multiply count {n_mul(out)}")
    out = run_pass(mix, dict(both, DS_MATMUL="emu"))
    check("DS + emu: elementwise ops DS (reduce_precision split present) and emu_dgemm",
          "reduce_precision" in out and "emu_dgemm" in out)


GPU_CHILD = r"""
import json, os, sys, time
os.environ["JAX_ENABLE_X64"] = "1"
import numpy as np, jax, jax.numpy as jnp
n, which = int(sys.argv[1]), sys.argv[2]
rng = np.random.default_rng(5)
a = rng.standard_normal((n, n)); b = rng.standard_normal((n, n))
f = {"mm": lambda a, b: a @ b, "mix": lambda a, b: (a * a) @ b + a,
     "ew": lambda a, b: a * b + a / (b * b + 1.0)}[which]
ref = {"mm": lambda: a @ b, "mix": lambda: (a * a) @ b + a,
       "ew": lambda: a * b + a / (b * b + 1.0)}[which]()
g = jax.jit(f); A, B = jnp.asarray(a), jnp.asarray(b)
y = np.asarray(g(A, B))
print(json.dumps({"err": float(np.linalg.norm(y - ref) / np.linalg.norm(ref)),
                  "y_head": y.ravel()[:4096].tolist()}))
"""


def gpu_run(n, which, env_extra):
    env = {k: v for k, v in os.environ.items() if not (k.startswith("DS_") and k != "DS_STRICT")}
    env.update(env_extra)
    r = subprocess.run([sys.executable, "-c", GPU_CHILD, str(n), which], env=env,
                       capture_output=True, text=True)
    out = r.stdout.strip().splitlines()
    if r.returncode != 0 or not out:
        return None, r.stderr[-600:]
    return json.loads(out[-1]), r.stderr


def gpu():
    print("\n[Section 3: GPU numerical]\n")
    if not os.environ.get("PJRT_NAMES_AND_LIBRARY_PATHS"):
        skip("all GPU tests", "PJRT plugin not configured")
        return
    configs = [("native f64", {"DS_BYPASS": "1"}), ("DS (DS kernel)", {"DS_MATMUL": "ds"}),
               ("DS + emu", {"DS_MATMUL": "emu"}), ("DS + cuBLAS FFI", {"DS_MATMUL": "cublas"}),
               ("DS + emu-eager", {"DS_MATMUL": "emu-eager"}),
               ("emu alone", {"DS_ELEMENTWISE": "0"}),
               ("emu-eager alone", {"DS_ELEMENTWISE": "0", "DS_MATMUL": "emu-eager"})]
    for which in ("mm", "mix"):
        for n in (512, 2048):
            for name, env in configs:
                d, err = gpu_run(n, which, env)
                if d is None:
                    check(f"{which} n={n} {name}: ran", False, err)
                    continue
                if "emu" in name:
                    registered = "emulated DGEMM (cuBLAS) registered" in err
                    if not registered:
                        skip(f"{which} n={n} {name}", "emu_dgemm not registered (see plugin log)")
                        continue
                bound = 1e-12 if name.startswith("DS (") else 1e-13
                check(f"{which} n={n} {name}: rel err {d['err']:.2e} < {bound:g}", d["err"] < bound)
    # Eager emulation must actually emulate, even where cuBLAS's default
    # heuristic declines (every size on the H100): its product differs from
    # plain cuBLAS DGEMM on the same handle path.
    plain, _ = gpu_run(512, "mm", {"DS_ELEMENTWISE": "0", "DS_MATMUL": "cublas"})
    eager, err = gpu_run(512, "mm", {"DS_ELEMENTWISE": "0", "DS_MATMUL": "emu-eager"})
    if plain and eager:
        check(f"emu-eager n=512 emulates: result differs from plain DGEMM "
              f"(err {eager['err']:.2e} vs {plain['err']:.2e})", plain["y_head"] != eager["y_head"])
    else:
        check("emu-eager n=512 vs plain DGEMM: ran", False, err)
    ref, _ = gpu_run(512, "ew", {"DS_BYPASS": "1"})
    alone, err = gpu_run(512, "ew", {"DS_ELEMENTWISE": "0"})
    if ref and alone:
        check("emu alone, elementwise-only program: bitwise equal to native f64",
              ref["y_head"] == alone["y_head"])
    else:
        check("emu alone, elementwise-only program: ran", False, err)


if __name__ == "__main__":
    structural()
    gpu()
    print()
    if _failures:
        print(f"{len(_failures)} FAILED:")
        for f in _failures:
            print(f"  - {f}")
        sys.exit(1)
    print("All emulated-DGEMM backend tests passed.")
