# Double-Single Arithmetic for JAX via StableHLO

Automatically upgrades float arithmetic in JAX programs to
**double-single (DS) precision** — near-float64 accuracy using only float32
operations — without any changes to user code.

---

## Overview

### The problem

Float32 arithmetic is fast but its 24-bit mantissa causes significant
rounding errors in numerically sensitive computations.  Float64 fixes this
(53-bit mantissa) but is slow or absent on many GPU targets: consumer GPUs
limit f64 to 1/32–1/64 of f32 throughput, embedded and mobile GPUs often
omit it entirely, and even on HPC GPUs f64 consumes more memory bandwidth
than f32.

### The solution: DS-f32

**Double-single (DS) arithmetic** achieves ~48 bits of effective mantissa
using only f32 operations by representing each value as a pair
`(hi, lo)` of f32 numbers whose exact sum equals the true value:

```
x  ≈  hi_f32 + lo_f32
```

Elementary operations on DS pairs are implemented via the classical
**two_sum** and **two_prod** error-free transforms, which carry the
rounding residual forward in the `lo` component through all subsequent ops.

### What this gives you

The core claim is: **DS-f32 achieves near-f64 numerical accuracy at
approximately f32 hardware cost.**  What "f32 cost" means in practice
depends on the target:

- **Where f64 is expensive, DS can beat it at f64-class accuracy.** On an
  NVIDIA L40S, DS runs a Black-Scholes kernel (PARSEC) 1.08×–1.89× faster
  than native f64 for 1M–64M options, with price errors of about 2–4e-10
  against 1e-11 for f64 and 1e-2 for f32, reproducible to within 1% across
  runs (`handoff_history.md` sections 12–13).
- **Where f64 is cheap, it can't.** On an H100, which has strong f64
  hardware, the same kernel runs at about 0.16× of native f64. Whether DS
  wins comes down to how much more a GPU charges for f64 than for f32,
  compared with DS's own cost over f32.
- **Matmul is the exception.** The 4-GEMM DS decomposition is fast on
  GPUs with weak f64 (up to ~13× over f64 on L40S at 2048²) but only
  f32-accurate, because the f32 library GEMMs round every product and
  partial sum to f32 (`tests/diag_f64_matmul.py`). f64 matmuls therefore
  run as native f64 by default; `DS_F32_MATMUL=1` opts into the fast,
  f32-accurate version. Earlier matmul speedups in this README compare that
  f32-accurate result against f64 and are not like-for-like.
- In **all cases**, DS-f32 is substantially more accurate than plain f32:
  measured **8× lower error** for large reductions (~1.49e-05 vs ~1.22e-04
  for a 10,000-element reduction).

### Why a compiler pass — not hand-written kernels

Early experiments used hand-written FFI custom calls to implement DS
operations on the GPU.  These performed well for single fused kernels, but
performance degraded steeply as arithmetic intensity increased: XLA cannot
fuse across `custom_call` boundaries, so each DS operation became a
separate kernel launch with no cross-op optimization.  Fusing entire
recurrences into a single internally-looped custom call helped, but
required manual kernel authoring for every operation pattern.

The compiler pass solves this structurally.  By emitting DS sequences as
**native StableHLO ops**, the pass hands XLA a single expanded program
with no opaque boundaries — XLA schedules, fuses, and register-allocates
across the entire kernel exactly as it would for hand-written f32 code.
The arithmetic-intensity slowdown disappears, and no hand-written CUDA
kernels are needed.

### How it works (transparently)

The system intercepts JAX's compiled bytecode at the PJRT boundary, runs a
StableHLO pass that splits each float argument into a DS pair at function
entry, replaces all arithmetic with DS sequences, and recombines at
function exit.  The caller sees no type changes — no user code modifications
required.

**For f64 inputs:** requires `JAX_ENABLE_X64=1` — without it JAX silently
downcasts f64 to f32 before the pass sees it.

**For f32 inputs:** works automatically with no extra configuration.

---

## System Architecture

The system has three layers:

```
JAX / Python
    │  jit-compiled function → VHLO bytecode
    ▼
PJRT Proxy Plugin  (pjrt_plugin/ds_pjrt_plugin.cpp)
    │  intercepts compile call, writes bytecode to /tmp
    ▼
mlir-ds-opt  (stablehlo_pass/)
    │  VHLO → StableHLO → DS-expanded StableHLO → VHLO
    ▼
Real CUDA PJRT Backend  (XLA / cuBLAS / PTXAS)
    │  compiles expanded ops as native float32 — XLA can fuse freely
    ▼
GPU Execution
```

### The DS Transform Pass (`stablehlo_pass/DsTransformPass.cpp`)

The pass walks each function's ops and maintains a map from original float
values to their DS pair `(hi, lo)`. Transformations:

| StableHLO op | DS expansion |
|---|---|
| **Function arguments** | Split via `emitFromFloat`: **f64 → `(f32_hi, f32_lo)`** (exact split); f32 → `(v, 0)` |
| `stablehlo.constant` | Entered into dsMap as `(constant, 0)` — enables DS arithmetic with scalar constants |
| `stablehlo.broadcast_in_dim` | DS pair cloned through the broadcast (result type updated to f32) |
| `stablehlo.add` | `two_sum(a_hi, b_hi)` + `two_sum(a_lo, b_lo)` cascade |
| `stablehlo.subtract` | Negate `b`, delegate to DS add |
| `stablehlo.multiply` | `two_prod(a_hi, b_hi)` + cross terms; operands split into 12-bit halves by masking the low 12 significand bits (no multiply, so no overflow for large operands) |
| `stablehlo.divide` | f32 quotient estimate, `two_prod` residual, one correction division, `fast_two_sum` (from double-single-lib's `double_binary32_div`, with its dropped residual term restored) |
| `stablehlo.sqrt` | f32 `sqrt` estimate refined by one DS-by-scalar division (from `double_binary32_sqrt`) |
| `stablehlo.exponential` | Argument reduction `x = k·2⁻⁸·log 2 + r`, degree-4 polynomial for `eʳ`, 256-entry table for `2^(idx/256)`, scaling by `2ⁿ` (from double-single-libm's `expds`) |
| `stablehlo.log` | Scale to `√2/2 < z < √2`, 182-entry reciprocal and `-log(w)` tables, degree-5 double-single polynomial for `log(1+r)`, plus `E·log 2` (from double-single-libm's `logds`) |
| `stablehlo.negate` | Negate both components |
| `stablehlo.abs` | Negate both components where `hi + lo < 0` (tested as `hi >= -lo`, not `sign(hi)`) |
| `stablehlo.compare` | Lexicographic: `hi` first, `lo` breaks ties; result is a plain boolean tensor |
| `stablehlo.select` | Same predicate applied to `hi` and `lo` |
| `stablehlo.maximum` / `stablehlo.minimum` | DS compare + select |
| `stablehlo.reduce` (single-input, add/sub/mul body) | New 4-arg f32 reduce body using the DS version of the body op |
| `stablehlo.dot_general` | **f64, plain `A[M,K]@B[K,N]`:** `custom_call @ds_gemm`, the DS matmul kernel in `cpp/ds_gemm` (registered by the plugin; ~5e-14 accuracy, ~3× native f64 on L40S standalone). **Other f64 forms, or kernel unavailable:** native f64 matmul (operands recombined to f64, result split back to DS). **f32, or f64 with `DS_F32_MATMUL=1`:** 4 f32 sub-matmuls `dot(hi,hi)`, `dot(hi,lo)`, `dot(lo,hi)`, `dot(lo,lo)`, then `two_sum` — f32-accurate |
| **`func.return`** | Recombine via `emitToFloat`: **`cast(hi, f64) + cast(lo, f64)`** → f64 output |

All expanded ops are native StableHLO, so XLA sees a single fused kernel
with no boundaries — no performance cliff from custom dispatch.

`exp` and `log` need bit-level access to f32 values and table reads, which
are emitted as `stablehlo.bitcast_convert`, integer shift/and ops, and
`stablehlo.gather` from constant tables (`stablehlo_pass/libmds/`). Their
special cases (NaN, ±Inf, overflow, underflow, non-positive `log`
arguments) are handled with `stablehlo.select`, so both the main path and
the special-case value are computed for every element.

Any other float op is left untouched: a DS-tracked value flowing into it
is not rewritten, and precision from that point on is native f32. Set
`DS_WARN_UNSUPPORTED=1` to have the pass report each such op.

### The PJRT Proxy Plugin (`pjrt_plugin/ds_pjrt_plugin.cpp`)

Loaded by JAX instead of the real CUDA plugin via
`PJRT_NAMES_AND_LIBRARY_PATHS`. On each compile call it:
1. Writes the incoming VHLO bytecode to a temp file unique to that call
   (`/tmp/ds_in_XXXXXX`, created with `mkstemp`)
2. Runs `mlir-ds-opt` with the full pipeline (see table below), writing to
   a second unique file and forwarding the pass's stderr
3. Reads the transformed bytecode, passes it to the real CUDA backend, and
   removes the temp files

Per-call file names matter because one `jax.jit` triggers several
compilations and separate processes on a node share `/tmp`; with fixed
paths, overlapping compiles could read each other's programs.

The real CUDA plugin must be renamed so the proxy can claim the `cuda` slot:

```
jax_plugins/xla_cuda12  →  jax_plugins/xla_cuda12_disabled
jax_cuda12_plugin       →  jax_cuda12_plugin_disabled
```

`ds_setup.sh` does this automatically each session.

### Pass pipeline (GPU)

```
vhlo-to-version{target=1.16.3}   # upgrade to current VHLO version
vhlo-legalize-to-stablehlo        # convert to StableHLO dialect  ← required before ds-transform
inline                            # remove func.call boundaries (e.g. JAX's outlined jnp.where)
func.func(ds-transform)           # expand arithmetic into DS sequences
stablehlo-legalize-to-vhlo        # convert back to VHLO for XLA
```

### Environment variables

| Variable | Effect |
|---|---|
| `PJRT_NAMES_AND_LIBRARY_PATHS="cuda:<path>"` | Load the DS proxy plugin |
| `DS_BYPASS=1` | Skip all transformation; pure passthrough to real backend |
| `DS_TEST_PASSTHROUGH=1` | Run DS pass but send original bytecode to backend |
| `DS_PASS_MODE=ffi` | Use FFI pass instead of inline pass (for debugging only) |
| `DS_RETURN_PAIRS=1` | Skip recombination at `func.return` for a value returned exactly twice, exposing the raw `(hi, lo)` pair instead of the recombined f32/f64 result. Off by default; used by the pair-accuracy sections of `tests/test_ds_divide.py`, `tests/test_ds_sqrt.py` and `tests/test_ds_exp_log.py` |
| `DS_WARN_UNSUPPORTED=1` | Report (via the plugin's stderr) every op that consumes a DS-tracked value but is not transformed |
| `DS_GEMM_KERNEL=0` | Don't register the DS matmul kernel; f64 matmuls then run as native f64. (On GPUs with full-rate f64, such as H100, native is faster — but there the whole DS rewrite is slower than native f64, so the plugin isn't meant for them.) |
| `DS_F32_MATMUL=1` | Rewrite f64 matmuls into the 4-GEMM DS decomposition (fast, f32-accurate) instead of keeping them native f64 |
| `DS_FAKE_FMA_TIMING=1` | Timing only, results wrong: give each error-free product the cost of an FMA (`tests/bench_fma_bound.py`) |

---

## Experimental Results

> **Note (2026-07-10):** the H100 and L40S numbers directly below were
> measured at default matmul precision. Re-measurement at
> `precision=HIGHEST` — the setting this project's own accuracy claims
> are validated under — tells a substantially different story on both
> GPUs, though not the *same* story on each (H100's speedup reverses
> outright; L40S's shrinks but survives). **Read "Matched-precision
> results" at the end of this section before citing any speedup number
> below as a headline.**

### H100 (Punakha HPC, `hopper001`) — 2026-06-23

Full notes: `python/ds_results_h100.txt`, `python/ds_results_compiler_pass_h100.txt`.

#### FFI prototype (early experiments)

The initial implementation used hand-written FFI custom calls to dispatch DS
operations on the GPU.  Key findings:

- **Single fused kernel:** competitive with native f64 — within a few percent
  for large vectors, under 2× the cost of f32.
- **Cancellation sensitivity:** DS preserved small perturbations far better
  than f32 and often better than naive f64 evaluation of the same numerically
  unstable formula.
- **Fusion bottleneck:** as arithmetic intensity increased (more DS ops per
  kernel), performance degraded steeply because XLA cannot fuse across
  `custom_call` boundaries.  This identified the need for a compiler pass.

#### Compiler pass — H100

The inline DS pass emits native StableHLO, eliminating the fusion boundary
entirely.  Results on H100:

| Workload | DS-f32 vs f64 | DS-f32 vs f32 |
|---|---|---|
| Element-wise (A\*A+B), 1K–1M elements | within 10% | ~2× slower |
| `jnp.sum` reduction, 1K–1M elements | within 10% | ~2× slower |
| `jnp.matmul` 2048×2048 | 1.13× faster | 3.3× slower |
| `jnp.matmul` 256×256 | 0.72× (4 launches vs 1) | 1.1× slower |

**Why DS-f32 ≈ f64 speed on H100:** the H100 has native FP64 tensor cores
(~51 TFLOPS PCIe), so f64 GEMM is hardware-accelerated and competitive with
f32.  The large speedup only appears on GPUs without dedicated FP64 units.

**Precision:** for a 10,000-element reduction, DS-f32 error is 1.49e-05 vs
f32 error of 1.22e-04 — an **8× improvement**, consistent with DS-f32's
effective ~48-bit mantissa.

**FMA safety confirmed:** PTX inspection on H100 shows zero `fma.rn.f32`
instructions in the (then Veltkamp) split sequence.  Per-instruction IEEE `.rn`
rounding prevents contraction at the PTX assembler level. The split is now a
bit mask with no multiply, and every partial product in two_prod is exact, so
a contraction could not change the result anyway.

---

### L40S (Bridges-2, PSC) — 2026-06-26

All 3 test suites passed.  Full output: `python/ds_results_l40s.txt`.

The L40S has no native FP64 tensor cores — f64 GEMM runs on CUDA cores at
roughly 1/64 of f32 throughput.  This is the hardware where the experiment's
main claim shows up directly.

#### f64 vs DS-f32 (primary result)

| Workload | f64 (ms) | DS-f32 (ms) | Speedup |
|---|---|---|---|
| Element-wise A\*A+B, n=1M | 0.053 | 0.076 | 0.69× |
| `jnp.sum`, n=1M | 0.056 | 0.061 | 0.92× |
| `jnp.matmul` 256×256 | 0.09 | 0.07 | 1.21× |
| `jnp.matmul` 512×512 | 0.28 | 0.08 | **3.25×** |
| `jnp.matmul` 1024×1024 | 1.65 | 0.16 | **10.17×** |
| `jnp.matmul` 2048×2048 | 12.19 | 0.95 | **12.87×** |

At 2048×2048, native f64 achieves only ~1.4 TFLOPS while DS-f32 achieves
~18 TFLOPS — DS-f32 is **nearly 13× faster**, but this DS matmul is only
f32-accurate (measured later, `tests/diag_f64_matmul.py`), so it is not an
accuracy-matched comparison. f64 matmuls now run as native f64 by default.

Element-wise and reduction workloads show little or no speedup because those
are memory-bandwidth-bound: both f64 and DS-f32 saturate memory bandwidth,
not compute.  The speedup is concentrated in compute-bound matmul where the
f64 CUDA-core bottleneck is most severe.

#### DS-f32 vs f32 overhead on L40S

| Workload | Overhead (mean) | Overhead (max) |
|---|---|---|
| Dot product `dot(a*a, b)` | 1.07× | 1.26× |
| Matmul (A\*A)@B | 1.73× | 3.29× (2048²) |
| Matmul A@B (standalone) | 1.80× | 3.32× (2048²) |

The matmul overhead grows with size because DS runs 4 sub-matmuls vs 1.
At small sizes (≤512²) the overhead is modest (1.1–1.5×); at 2048² it
reaches ~3.3×.  This is the cost of the precision improvement.

### Matched-precision results

The matmul numbers above were measured at default matmul precision, while
accuracy validation elsewhere uses `precision=HIGHEST`. Re-measured with
both sides at `precision=HIGHEST`:

**H100 (2026-07-09) — the speedup reverses.**
DS-f32 goes from 1.10× faster than f64 at 2048² (default precision —
matches the H100 table above) to **0.24× — 4× slower** than f64. This is
confirmed directly, not inferred: the dumped HLO shows a genuine
`custom_call_target="__cublas$lt$matmul"`, and cuBLAS selects a
different algorithm depending on precision (`"selected_algorithm":"3"`
at default vs. `"0"` at highest) — a different, much slower code path,
not measurement noise. The reduction-accuracy result got *stronger*:
DS-f32's internal precision sits at ~2 ULPs of f64 (essentially
f64-exact) once the raw `(hi, lo)` pair is read before the final f32
rounding — the error seen in an f32-returned result is bottlenecked by
output quantization at the return boundary, not by DS arithmetic error.

**L40S (2026-07-10) — the speedup shrinks but survives.**
Default precision reproduces the table above (12.76× at 2048² vs. 12.87×).
At `precision=HIGHEST`: **6.87×** — down from 12.76×, but still a clear,
real speedup, unlike H100's outright reversal. Default and HIGHEST
precision don't share a dispatch mechanism on this GPU — default routes
through XLA's Triton fusion (`"kind":"__triton_nested_gemm_fusion"`, no
`custom-call`), HIGHEST routes through genuine cuBLASLt
(`custom_call_target="__cublas$lt$matmul"`). The reduction-accuracy
numbers are bit-identical to H100's (2.980e-06 / 2.842e-14 / 3.815e-06) —
expected, since that computation never touches matmul or tensor cores.

**Overall picture:** DS-f32's speedup over f64 is real but
architecture-dependent, roughly tracking whether the GPU has native f64
tensor cores — present and large without them (L40S: ~7× at matched
precision), absent and reversed with them (H100: 4× slower at matched
precision).

---

## Repository Structure

```
ds_experiment/
├── Dockerfile                        # Container image definition
├── build_docker.sh                   # SLURM batch job to rebuild the image (~1 hour)
├── ds_setup.sh                       # Per-session setup: rename plugins, build PJRT, verify
├── submit_l40s.sh                    # SLURM/Apptainer batch job: tests/run_tests.sh --bench on Bridges-2
│
├── stablehlo_pass/                   # MLIR/StableHLO DS pass
│   ├── DsTransformPass.cpp           # Inline DS pass (PRIMARY) — expands to native StableHLO ops
│   ├── DsFFIPass.cpp                 # FFI pass — emits custom_call ops (reference / debug only)
│   ├── mlir-ds-opt.cpp               # Entry point → mlir-ds-opt binary (inline pass)
│   ├── mlir-ds-ffi-opt.cpp           # Entry point → mlir-ds-ffi-opt binary (FFI pass)
│   ├── libmds/                       # exp/log lookup tables, copied from double-single-libm
│   └── CMakeLists.txt
│
├── pjrt_plugin/                      # PJRT proxy plugin
│   ├── ds_pjrt_plugin.cpp            # Intercepts JAX compile calls, runs mlir-ds-opt
│   └── CMakeLists.txt
│
├── cpp/                              # FFI CUDA kernels → libds_ffi.so
│   ├── ds_add.cpp / ds_sub.cpp / ds_mul.cpp
│   ├── ds_from_f32.cpp / ds_to_f32.cpp / ds_from_f64.cpp / ds_to_f64.cpp
│   ├── ds_fused_add_mul.cpp / ds_fused_add_mul_to_f64.cpp / ds_fused_axpy.cpp
│   ├── ds_fused_add_mul_to_f64_cuda.cu / ds_fused_add_sub_to_f64_cuda.cu
│   ├── ds_recurrence_add_mul_to_f64_cuda.cu
│   └── CMakeLists.txt
│
├── tests/                            # Automated test suite
│   ├── run_tests.sh                  # Master runner: bash tests/run_tests.sh [--bench] [--cpu-only]
│   ├── ds_ref.py                     # Pure-NumPy DS reference (no JAX/CUDA dependency)
│   ├── test_dot_product.py           # Accuracy: numpy ref + MLIR structural + GPU numerical
│   ├── test_matmul.py                # Accuracy: same structure for matrix multiply
│   ├── test_ds_trivial_ops.py        # Accuracy: negate / abs / compare / select / max / min
│   ├── test_ds_divide.py             # Accuracy: divide
│   ├── test_ds_sqrt.py               # Accuracy: sqrt
│   ├── test_ds_exp_log.py            # Accuracy: exp / log
│   ├── test_f64_ds.py                # Accuracy: f64 inputs through the plugin
│   ├── bench_dot_product.py          # Timing + GFLOPS: DS vs f32 subprocess baseline
│   ├── bench_matmul.py               # Timing + TFLOPS: (A*A)@B and A@B suites
│   ├── bench_f64_vs_ds.py            # Timing: native f64 vs DS-f32
│   └── bench_blackscholes.py         # Timing + accuracy: Black-Scholes, f64 vs DS-f32 vs f32
│
├── python/
│   ├── test_pass_correctness.py      # Canonical correctness test for the inline pass
│   ├── test_*.py                     # Additional tests (many target the FFI path)
│   ├── benchmark_*.py                # GPU performance benchmarks
│   └── plot_*.py                     # Visualization / figure generation
│
├── double_single_ray/                # Prior approach: LLVM IR pass (reference only)
│   ├── skeleton/Skeleton.cpp         # LLVM module pass — structural analog to DsTransformPass.cpp
│   ├── rtlib.c                       # C runtime library with DS arithmetic functions
│   └── llvm-accuracy-analysis-k-test/  # DS accuracy test harness
│
├── blackscholes/                     # PARSEC Black-Scholes in PyTorch + StableHLO exports (reference workload)
│
└── logs/                             # SLURM build job logs (output/ and error/)
```

### Component roles at a glance

| Component | Role |
|---|---|
| `stablehlo_pass/DsTransformPass.cpp` | Core DS transform — the main algorithmic contribution |
| `pjrt_plugin/ds_pjrt_plugin.cpp` | Transparent intercept layer; wires JAX to the pass |
| `tests/` | Automated accuracy + performance test suite (`bash tests/run_tests.sh`) |
| `python/test_pass_correctness.py` | Canonical correctness verification (CPU-only, no CUDA dep) |
| `cpp/` + FFI pass | Earlier FFI-based path; kept for comparison and as a fallback |
| `double_single_ray/` | Predecessor LLVM approach; documents the intellectual lineage |

---

## Environment

**Container working directory:** `/src/ds_experiment`  
**Versions (baked into Docker image):** CUDA 12.9.1 · Python 3.12 · JAX 0.10.1 · StableHLO 1.16.3

> **Results** collected on two systems:
> - Punakha HPC (`hopper001`, H100): `python/ds_results_h100.txt`, `python/ds_results_compiler_pass_h100.txt`
> - Bridges-2 PSC (L40S): `python/ds_results_l40s.txt`

---

## Quick Start

### 1. Get an interactive GPU node (cluster-specific)

Adapt to your cluster's scheduler. Example for a SLURM cluster with rootless Docker:

```bash
# Load Docker and request a GPU node — adjust flags for your cluster
module load docker/27.3.1/rootless-docker
srun --gres=gpu:1 --pty bash
start_rootless_docker.sh --quiet   # or your cluster's equivalent
```

### 2. Build the Docker image (first time only, ~1 hour)

```bash
cd /path/to/ds_experiment   # adjust to wherever you placed the project
docker build -t ds-experiment .
```

On a SLURM cluster with a `build_docker.sh` batch script:

```bash
sbatch build_docker.sh
tail -f logs/output/build_<JOBID>.out
```

### 3. Run the container

```bash
cd /path/to/ds_experiment
docker run --gpus all -it --volume $(pwd):/src/ds_experiment --rm ds-experiment
```

> **Note:** Do not add `--network host` or `--ipc=host` if your HPC security policy prohibits it.

### 4. Per-session setup (inside the container)

```bash
cd /src/ds_experiment
bash ds_setup.sh
```

This renames the two JAX CUDA registration paths, builds the PJRT plugin from
source, and verifies with a `[2. 4. 6. 8.]` sanity check. The rename steps
are no-ops once the Dockerfile has been rebuilt with them baked in.

### 5. Activate DS for any script

```bash
PJRT_NAMES_AND_LIBRARY_PATHS="cuda:/src/ds_experiment/pjrt_plugin/build/libds_pjrt_plugin.so" \
python3 your_script.py
```

---

## Running Tests

All commands below assume you are inside the container at `/src/ds_experiment`
and have already run `bash ds_setup.sh` this session.

### Option A — Full automated test suite (recommended)

```bash
bash tests/run_tests.sh              # accuracy tests only (GPU auto-detected)
bash tests/run_tests.sh --bench      # accuracy + performance benchmarks
bash tests/run_tests.sh --cpu-only   # skip GPU even if plugin is present
```

Runs the accuracy suites: dot product, matrix multiply,
negate/abs/compare/select/max/min, divide, sqrt, exp/log, and f64→DS. All
must pass. Benchmarks (including Black-Scholes) are informational and do
not affect pass/fail.

### Option B — Canonical correctness test (no GPU required)

```bash
JAX_PLATFORMS=cpu python3 python/test_pass_correctness.py
```

Verifies the inline DS pass structurally (MLIR op counts) and numerically
against a pure-NumPy DS reference. Expected output: **all 3 tests pass** with
~1.8M× error improvement on catastrophic cancellation.

### Option C — Quick GPU sanity check

```bash
PJRT_NAMES_AND_LIBRARY_PATHS="cuda:/src/ds_experiment/pjrt_plugin/build/libds_pjrt_plugin.so" \
python3 -c "
import jax, jax.numpy as jnp
x = jnp.array([1e8, 1e10, 1e12], dtype=jnp.float32)
y = jnp.array([1e-2, 1e-3, 1e-4], dtype=jnp.float32)
@jax.jit
def fn(x, y): return (x + y) - x
print(fn(x, y))  # DS:  [0.01  0.001  0.0001]
                 # f32: [0.    0.     0.    ]
"
```

---

## Building from Source (inside container)

The PJRT plugin must be built every session because the container is
ephemeral (`--rm`). The other components are pre-built into the image.

```bash
# Required every session:
cmake -GNinja -S pjrt_plugin -B pjrt_plugin/build && ninja -C pjrt_plugin/build

# Only if source files changed:
cmake -GNinja -S cpp -B cpp/build && ninja -C cpp/build
cmake -GNinja -S stablehlo_pass -B stablehlo_pass/build -DCMAKE_CXX_FLAGS="-fno-rtti" && ninja -C stablehlo_pass/build
```

---

## Verification

### Correctness test (CPU, no GPU required)

```bash
JAX_PLATFORMS=cpu python3 python/test_pass_correctness.py
# Expected: all 3 tests pass — ~1.8M× error improvement on catastrophic cancellation
```

Tests 1 and 2 count the expanded DS ops in the MLIR output (structural
verification). Test 3 compares numerically against a pure-NumPy DS reference
implementation to avoid any CUDA dependency.

### Basic GPU sanity check

```bash
PJRT_NAMES_AND_LIBRARY_PATHS="cuda:/src/ds_experiment/pjrt_plugin/build/libds_pjrt_plugin.so" \
python3 -c "
import jax, jax.numpy as jnp
x = jnp.array([1e8, 1e10, 1e12], dtype=jnp.float32)
y = jnp.array([1e-2, 1e-3, 1e-4], dtype=jnp.float32)
@jax.jit
def fn(x, y): return (x + y) - x
print(fn(x, y))  # DS:  [0.01  0.001  0.0001]
                 # f32: [0.    0.     0.    ]
"
```

### Reduction precision (10,000 elements)

```bash
# DS run
PJRT_NAMES_AND_LIBRARY_PATHS="cuda:/src/ds_experiment/pjrt_plugin/build/libds_pjrt_plugin.so" \
JAX_ENABLE_X64=1 python3 -c "
import jax, jax.numpy as jnp, numpy as np
n = 10000
a = jnp.full((n,), 0.1, dtype=jnp.float32)
@jax.jit
def fn(a): return jnp.sum(a * a)
result = fn(a)
truth = float(np.sum(np.full(n, 0.1, np.float32).astype(np.float64) ** 2))
print(f'DS  result: {float(result):.10f}')   # 100.0000000000  (bit-perfect)
print(f'f64 truth : {truth:.10f}')            # 100.0000029802
print(f'DS  error : {abs(float(result)-truth):.3e}')   # 2.980e-06
"

# f32 baseline (DS_BYPASS=1)
DS_BYPASS=1 \
PJRT_NAMES_AND_LIBRARY_PATHS="cuda:/src/ds_experiment/pjrt_plugin/build/libds_pjrt_plugin.so" \
JAX_ENABLE_X64=1 python3 -c "
import jax, jax.numpy as jnp, numpy as np
n = 10000
a = jnp.full((n,), 0.1, dtype=jnp.float32)
@jax.jit
def fn(a): return jnp.sum(a * a)
result = fn(a)
truth = float(np.sum(np.full(n, 0.1, np.float32).astype(np.float64) ** 2))
print(f'f32 result: {float(result):.10f}')   # 100.0000076294  (overshoots by 1 ULP)
print(f'f32 error : {abs(float(result)-truth):.3e}')   # 4.649e-06
"
```

---

## Key Design Decisions

### Inline pass vs. FFI kernels

Two pass implementations exist:

- **Inline pass** (`ds-transform`, default): Expands each op into native
  StableHLO arithmetic. XLA sees the full expanded sequence and can fuse,
  schedule, and register-allocate across the entire kernel. This is the
  primary path.

- **FFI pass** (`ds-ffi-transform`): Replaces each op with a
  `stablehlo.custom_call` dispatching to hand-written CUDA kernels in
  `cpp/`. XLA cannot fuse across `custom_call` boundaries, so kernel launch
  overhead accumulates with arithmetic intensity. Use only for debugging or
  as a reference implementation.

The FFI pass is currently behind the inline pass in capability — it handles
only `add`, `sub`, `mul`, and entry/exit conversion. It is missing
`stablehlo.constant`, `stablehlo.broadcast_in_dim`, `stablehlo.reduce`, and
`stablehlo.dot_general`, and the corresponding CUDA kernels do not exist yet.
Bringing it to parity is a potential future direction: FFI kernels are simpler
to write and maintain than MLIR C++ patterns, and for matmul-heavy workloads
the fusion loss may be acceptable. See `Possible Next Steps` in `handoff_history.md`.

### FMA safety

XLA/PTXAS did not fuse the former Veltkamp split sequence (`mul.rn.f32`,
`sub.rn.f32`, `sub.rn.f32`) into `fma.rn.f32` instructions on H100
(sm_9.0a). The split is now a bit mask (`and.b32`, `sub.rn.f32`) with no
multiply, and two_prod's partial products are all exact, so contraction
cannot change the result. The `.rn` IEEE-754 round-to-nearest suffix on each PTX instruction
prevents contraction. Confirmed by inspecting XLA-dumped PTX — zero
`fma.rn.f32` instructions across all kernels.

### Why `jax.jit` is required

Eager (non-JIT) ops each compile as a separate module. The DS `lo` component
is materialized back to f32 at module boundaries, losing precision at every
op. Inside a `jax.jit` block the entire function is one module, so DS pairs
propagate through all operations before the final f32 output.

### dot_general: native f64 by default

The DS decomposition of a matmul calls the f32 GEMM library four times
(`hi·hi`, `hi·lo`, `lo·hi`, `lo·lo`). The library rounds every product and
every partial sum to f32, and nothing captures that rounding, so the result
is f32-accurate even though the inputs are carried exactly. Measured on H100
and L40S at 2048²: 4.7e-7 to 8.1e-7 relative error at `precision=HIGHEST`,
2.9e-4 at default precision (TF32), against ~1e-15 for native f64.

So for f64 programs the pass calls a dedicated DS matmul kernel instead
(`cpp/ds_gemm`): every multiply-add is done in DS with real FMA and the
accumulators are kept as DS pairs, giving ~5e-14 relative error at 2048²
and, standalone on an L40S, about 3× the speed of cuBLAS's native f64
(`handoff_history.md` section 14). The proxy plugin loads it and registers it with
XLA as the FFI target `ds_gemm`, so no user code is involved. It handles
plain `A[M,K] @ B[K,N]`; for any other form, or if the kernel isn't
registered, the pass leaves `dot_general` as a native f64 matmul:
DS operands are recombined to f64, the matmul runs in f64, and its result is
split back into a DS pair for the ops that follow. `DS_F32_MATMUL=1`
restores the 4-GEMM version for f64 inputs (fast where f64 is weak, but
f32-accurate). f32 matmuls always use the decomposition, which is no less
accurate than the original f32 matmul. An f64-accurate *and* fast matmul
would need a DS GEMM kernel with real FMA, or an Ozaki-style scheme on
integer tensor cores; neither exists here yet.

---

## Known Limitations

| Case | Status |
|---|---|
| **f64 inputs (`JAX_ENABLE_X64=1` required)** | |
| Element-wise `add` / `sub` / `mul` / `divide` / `sqrt` / `exp` / `log` inside `jax.jit` (f64) | ✅ Working |
| `negate`, `abs`, comparisons, `select` / `jnp.where`, `maximum` / `minimum` (f64) | ✅ Working |
| `jnp.sum`, `jnp.mean` (reduce with single add/sub/mul body, f64) | ✅ Working |
| `jnp.matmul` / `@` (f64 inputs) | ✅ Native f64 by default (f64-accurate, f64 speed); `DS_F32_MATMUL=1` → 4 f32 GEMMs (fast, f32-accurate) |
| Arithmetic with scalar f64 constants | ✅ Working |
| **f32 inputs (precision improvement mode)** | |
| Element-wise `add` / `sub` / `mul` / `divide` / `sqrt` / `exp` / `log` inside `jax.jit` (f32) | ✅ Working |
| `negate`, `abs`, comparisons, `select` / `jnp.where`, `maximum` / `minimum` (f32) | ✅ Working |
| Arithmetic with scalar f32 constants | ✅ Working |
| `jnp.sum`, `jnp.mean` (f32) | ✅ Working |
| `jnp.matmul` f32 preceded by DS ops in same JIT | ✅ Working (use `precision=HIGHEST`) |
| `jnp.matmul` f32 standalone (no prior DS ops) | ⚠️ No benefit (lo = 0) |
| **Edge semantics that differ from plain IEEE** | |
| `sqrt(0)` | ⚠️ NaN, not 0 (the refinement step divides 0 by 0; same as the reference library) |
| `x / 0` | ⚠️ NaN, not ±Inf (the residual step computes 0·Inf; same as the reference library) |
| `exp` results below ~1e-30 | ⚠️ Accuracy falls toward f32 level as the `lo` word becomes subnormal |
| `log` of arguments within ~1% of 1 | ⚠️ Relative error up to ~2⁻³⁸ (elsewhere ~2⁻⁴⁷ or better) |
| **Not yet handled** | |
| Any other float op (`tanh`, `sin`, `power`, `erf`, `floor`, `reshape`, `concatenate`, …) | ❌ Passes through untransformed; DS precision is lost from that op on (`DS_WARN_UNSUPPORTED=1` reports it) |
| Multi-input reductions | ❌ |
| Nested regions (scan, map, while) | ❌ |
| Eager (non-JIT) ops | ❌ lo recombined to f32/f64 at every module boundary |

---

## Reference: Prior LLVM Approach (`double_single_ray/`)

`double_single_ray/skeleton/Skeleton.cpp` is an LLVM module pass that
performs the same DS transformation at the LLVM IR level, operating on
compiled C/C++ programs rather than JAX/StableHLO. It serves as the
algorithmic predecessor and structural reference for `DsTransformPass.cpp`.
The two passes share the same mathematical core (two_sum, two_prod, Veltkamp
split; the StableHLO pass now splits by bit mask instead) but differ in IR dialect, target, and integration mechanism.

See `double_single_ray/README.md` for build and usage instructions for the
LLVM pass.
