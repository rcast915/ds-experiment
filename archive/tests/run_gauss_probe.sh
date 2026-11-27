#!/usr/bin/env bash
# run_gauss_probe.sh — build the pass and run tests/check_gauss_coverage.py:
# what the Gaussian-kernel workload asks of the pass (unsupported ops, strict
# mode, which matmul call each product gets), before sizing or timing it.
#
#   DS_JOB_SCRIPT=tests/run_gauss_probe.sh sbatch --account=... --partition=dgx \
#       --qos=... --gres=gpu:1 --time=0:45:00 submit_apptainer.sh            # punakha H100
#
# Output: results/gauss_probe_<label>.txt
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
LABEL="${1:-manual}"
OUT="results/gauss_probe_$LABEL.txt"
mkdir -p results
PJRT="cuda:$PWD/pjrt_plugin/build/libds_pjrt_plugin.so"

{
echo "commit: $(git rev-parse --short HEAD 2>/dev/null)$(git diff --quiet 2>/dev/null || echo ' + uncommitted changes')"
bash tests/run_metadata.sh
bash ds_setup.sh > /tmp/ds_setup.log 2>&1 || { tail -40 /tmp/ds_setup.log; exit 1; }
cmake -GNinja -S stablehlo_pass -B stablehlo_pass/build -DCMAKE_CXX_FLAGS="-fno-rtti" > /tmp/ds_build.log 2>&1 \
    && ninja -C stablehlo_pass/build mlir-ds-opt >> /tmp/ds_build.log 2>&1 \
    || { tail -40 /tmp/ds_build.log; exit 1; }
echo "[gauss] setup and build OK"
PJRT_NAMES_AND_LIBRARY_PATHS="$PJRT" python3 tests/check_gauss_coverage.py
if [[ "${DS_GAUSS_REGRESSION:-0}" == 1 ]]; then
    # Regression after a pass change: the accuracy suite and the matmul-backend tests.
    rc=0
    bash tests/run_tests.sh || rc=1
    PJRT_NAMES_AND_LIBRARY_PATHS="$PJRT" python3 tests/test_emu_gemm.py || rc=1
    echo "[gauss] regression: $([[ $rc == 0 ]] && echo all passed || echo FAILURES)"
fi
} 2> >(grep -vE "^\[ds_pjrt\] (JAX program|transformed|Dispatching|StableHLO)" >&2) | tee "$OUT"
