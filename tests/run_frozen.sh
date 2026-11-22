#!/usr/bin/env bash
# run_frozen.sh — the paper's measurements at the frozen tag, in the reviewer's
# order (2026-11-22). Same list on every GPU; FROZEN_SECTIONS picks a subset.
#
#   FROZEN_SECTIONS="gate purif" DS_JOB_SCRIPT=tests/run_frozen.sh setsid nohup bash submit_blackwell.sh \
#       > logs/output/frozen1_stravinsky.out 2>&1 < /dev/null &                 # Stravinsky
#   DS_JOB_SCRIPT=tests/run_frozen.sh sbatch --account=... --partition=dgx \
#       --qos=... --gres=gpu:1 --time=4:00:00 submit_apptainer.sh                # punakha H100
#
# Sections (default: all, in this order):
#   gate      tests/run_gate.sh: versions, tests, strict mode, bypass baseline,
#             coverage, Nsight FP64/FFMA counts
#   purif     four-way purification (f64, DS kernel, DS auto, DS native matmul,
#             DS + emu, emu alone, f32)        <- the table the paper still lacks
#   accuracy  per-op table: math functions vs exact reference (erf, erfc, exp,
#             log, sqrt + the native fallbacks), per-op f64 diagnostics,
#             range sweep (mul/div up to FLT_MAX, also with DS_RETURN_PAIRS=1)
#   bs        Black-Scholes f64 / DS / f32 at 1K-16M (error vs reference), and
#             rotated-order timing + bytes/option at 16M and 64M
#   gauss     Gaussian kernel: accuracy on clustered points; the paper pair
#             n = 16384, m = 64 and m = 4096
#   emu       matmul backend sweep (native, XLA-cuBLAS, DS kernel, emu, eager, cuBLAS)
#   fma       FMA-cost stand-in (bench_fma_bound.py) with recounted ops (count_ds_ops.py)
#
# Output: results/frozen_<gpu>_<label>.txt. Refuses to label results frozen
# unless HEAD is the clean tag (it still runs, with a warning).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
LABEL="${1:-manual}"
gpu="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
[[ -z "$gpu" ]] && gpu="$(grep -h -m1 '^Model:' /proc/driver/nvidia/gpus/*/information 2>/dev/null \
                          | head -1 | sed 's/^Model:[[:space:]]*//')"
gpu="$(echo "${gpu:-unknown-gpu}" | tr -c 'A-Za-z0-9\n' '-')"
OUT="results/frozen_${gpu}_${LABEL}.txt"
mkdir -p results
PJRT="cuda:$PWD/pjrt_plugin/build/libds_pjrt_plugin.so"
SECTIONS="${FROZEN_SECTIONS:-gate purif accuracy bs gauss emu fma}"
FAILED=()

step() {
    local name="$1"; shift
    echo; echo "######## [$(date -u +%H:%M:%S) UTC] $name"
    if "$@"; then echo "[frozen] OK: $name"
    else echo "[frozen] FAILED (exit $?): $name"; FAILED+=("$name"); fi
}
has() { [[ " $SECTIONS " == *" $1 "* ]]; }
P() { env PJRT_NAMES_AND_LIBRARY_PATHS="$PJRT" "$@"; }

{
tag="$(git describe --exact-match --tags HEAD 2>/dev/null || true)"
if [[ -n "$tag" ]] && git diff --quiet 2>/dev/null; then
    echo "frozen   : YES, tag $tag ($(git rev-parse --short HEAD)), clean tree"
else
    echo "frozen   : NO -- $(git rev-parse --short HEAD)$(git diff --quiet || echo ' + uncommitted changes'); results are NOT frozen numbers"
fi
echo "sections : $SECTIONS"
bash tests/run_metadata.sh

if has gate; then
    # run_gate.sh does its own setup and build and writes results/gate_<gpu>_<label>.txt
    step "gate (tests/run_gate.sh)" bash tests/run_gate.sh "$LABEL"
else
    step "setup: ds_setup.sh" bash -c 'bash ds_setup.sh > /tmp/ds_setup.log 2>&1 || { tail -40 /tmp/ds_setup.log; false; }'
    step "build: mlir-ds-opt" bash -c 'cmake -GNinja -S stablehlo_pass -B stablehlo_pass/build \
            -DCMAKE_CXX_FLAGS="-fno-rtti" > /tmp/ds_build.log 2>&1 \
            && ninja -C stablehlo_pass/build mlir-ds-opt >> /tmp/ds_build.log 2>&1 || { tail -40 /tmp/ds_build.log; false; }'
fi

if has purif; then
    step "four-way purification (bench_purification.py)" P python3 -u tests/bench_purification.py
fi

if has accuracy; then
    step "per-op: math functions vs exact reference (check_fallback.py)" P python3 tests/check_fallback.py
    step "per-op: f64 diagnostics (diag_f64_ops.py)" P python3 tests/diag_f64_ops.py
    step "range sweep: mul/div to FLT_MAX (test_ds_range.py)" P python3 tests/test_ds_range.py
    step "range sweep, pairs (DS_RETURN_PAIRS=1)" P env DS_RETURN_PAIRS=1 python3 tests/test_ds_range.py
fi

if has bs; then
    step "Black-Scholes f64 / DS / f32 (bench_blackscholes.py)" P env JAX_ENABLE_X64=1 python3 tests/bench_blackscholes.py
    step "Black-Scholes rotated timing + bytes/option (bench_variants.py, default build)" \
        P python3 tests/bench_variants.py "${DS_VARIANT_ROUNDS:-5}" "${DS_VARIANT_SIZES:-16777216,67108864}" \
            default=DS_SPLIT=mask
fi

if has gauss; then
    step "Gaussian kernel: accuracy + paper pair (bench_gauss.py)" \
        P env GAUSS_SECTIONS="acc time" GAUSS_TIME_N="${GAUSS_TIME_N:-16384}" GAUSS_TIME_M="${GAUSS_TIME_M:-64 4096}" \
            python3 tests/bench_gauss.py
fi

if has emu; then
    step "matmul backend sweep (bench_matmul_backends.py)" P python3 tests/bench_matmul_backends.py ${DS_EMU_SIZES:-}
fi

if has fma; then
    step "op counts (count_ds_ops.py)" P python3 tests/count_ds_ops.py
    step "FMA-cost stand-in (bench_fma_bound.py)" P env JAX_ENABLE_X64=1 python3 tests/bench_fma_bound.py
fi

echo
if [[ ${#FAILED[@]} -gt 0 ]]; then
    echo "[frozen] ${#FAILED[@]} FAILED:"; printf '  - %s\n' "${FAILED[@]}"
else
    echo "[frozen] all passed ($SECTIONS)"
fi
} 2>&1 | grep -vE "^\[ds_pjrt\] (JAX program|transformed|Dispatching|StableHLO)" | tee "$OUT"
