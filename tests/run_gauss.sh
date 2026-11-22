#!/usr/bin/env bash
# run_gauss.sh — the Gaussian-kernel workload: build, the emulation tests
# (incl. DS_MATMUL=emu-eager), the coverage probe, then tests/bench_gauss.py
# (accuracy on clustered points, sizing, timing, rectangular Gram threshold).
#
#   DS_JOB_SCRIPT=tests/run_gauss.sh sbatch --account=... --partition=dgx \
#       --qos=... --gres=gpu:1 --time=1:30:00 submit_apptainer.sh            # punakha H100
#   DS_JOB_SCRIPT=tests/run_gauss.sh setsid nohup bash submit_blackwell.sh \
#       > logs/output/gauss_stravinsky.out 2>&1 < /dev/null &               # Stravinsky
#
# GAUSS_* variables (see bench_gauss.py) pass through. Output: results/gauss_<label>.txt
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
LABEL="${1:-manual}"
OUT="results/gauss_$LABEL.txt"
mkdir -p results
PJRT="cuda:$PWD/pjrt_plugin/build/libds_pjrt_plugin.so"
FAILED=()

step() {
    local name="$1"; shift
    echo; echo "######## $name"
    if "$@"; then echo "[gauss] OK: $name"
    else echo "[gauss] FAILED (exit $?): $name"; FAILED+=("$name"); fi
}

{
echo "commit: $(git rev-parse --short HEAD 2>/dev/null)$(git diff --quiet 2>/dev/null || echo ' + uncommitted changes')"
bash tests/run_metadata.sh
step "setup: ds_setup.sh" bash -c 'bash ds_setup.sh > /tmp/ds_setup.log 2>&1 || { tail -40 /tmp/ds_setup.log; false; }'
step "build: mlir-ds-opt" bash -c 'cmake -GNinja -S stablehlo_pass -B stablehlo_pass/build \
        -DCMAKE_CXX_FLAGS="-fno-rtti" > /tmp/ds_build.log 2>&1 \
        && ninja -C stablehlo_pass/build mlir-ds-opt >> /tmp/ds_build.log 2>&1 || { tail -40 /tmp/ds_build.log; false; }'
if [[ ${#FAILED[@]} -gt 0 ]]; then echo "[gauss] setup/build failed, stopping"; exit 1; fi

step "test_emu_gemm.py" env PJRT_NAMES_AND_LIBRARY_PATHS="$PJRT" python3 tests/test_emu_gemm.py
step "check_gauss_coverage.py" env PJRT_NAMES_AND_LIBRARY_PATHS="$PJRT" python3 tests/check_gauss_coverage.py
step "bench_gauss.py" env PJRT_NAMES_AND_LIBRARY_PATHS="$PJRT" python3 tests/bench_gauss.py

echo
if [[ ${#FAILED[@]} -gt 0 ]]; then
    echo "[gauss] ${#FAILED[@]} FAILED:"; printf '  - %s\n' "${FAILED[@]}"
else
    echo "[gauss] all passed"
fi
} 2> >(grep -vE "^\[ds_pjrt\] (JAX program|transformed|Dispatching|StableHLO)" >&2) | tee "$OUT"
