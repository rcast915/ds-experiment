#!/usr/bin/env bash
# run_exact_ref.sh — the exact-reference (50-digit) accuracy diagnostics that
# tests/run_frozen.sh does not include, at the frozen tag:
#   diag_ds_ops_mp.py  per-op error (add, mul, div, sqrt, exp, log), ~1M random
#                      inputs per op across the exponent range + edge sets
#                      (exp to x = 88.7, log near 1), vs Python decimal
#   diag_bs_floor.py   Black-Scholes error by stage vs a 50-digit reference
#
# Inside the container, from the repo root:  bash tests/run_exact_ref.sh [label]
# Batch (punakha H100):
#   DS_JOB_SCRIPT=tests/run_exact_ref.sh sbatch --job-name=ds-exactref \
#     --account=punakha_partner_sdriver --partition=dgx --qos=punakha_dgx2_general \
#     --gres=gpu:1 --time=3:00:00 submit_apptainer.sh
# Writes results/exactref_<gpu>_<label>.txt.

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

gpu="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
[[ -z "$gpu" ]] && gpu="$(grep -h -m1 '^Model:' /proc/driver/nvidia/gpus/*/information 2>/dev/null \
                         | head -1 | sed 's/^Model:[[:space:]]*//')"
LABEL="${1:-$(date +%Y%m%d-%H%M%S)}"
mkdir -p results
OUT="results/exactref_$(echo "${gpu:-unknown-gpu}" | tr -c 'A-Za-z0-9\n' '-')_${LABEL}.txt"
export PJRT_NAMES_AND_LIBRARY_PATHS="cuda:$PWD/pjrt_plugin/build/libds_pjrt_plugin.so"

FAILED=()
step() {
    local name="$1"; shift
    echo; echo "######## [$(date -u +%H:%M:%S) UTC] $name"
    if "$@"; then echo "[exactref] OK: $name"
    else echo "[exactref] FAILED (exit $?): $name"; FAILED+=("$name"); fi
}

{
    bash tests/run_metadata.sh
    step "setup: ds_setup.sh" bash ds_setup.sh
    step "build: mlir-ds-opt" bash -c 'cmake -GNinja -S stablehlo_pass -B stablehlo_pass/build \
        -DCMAKE_CXX_FLAGS="-fno-rtti" > /dev/null && ninja -C stablehlo_pass/build'
    if [[ ${#FAILED[@]} -eq 0 ]]; then
        step "per-op vs 50-digit reference (diag_ds_ops_mp.py)" python3 -u tests/diag_ds_ops_mp.py
        step "per-op vs 50-digit reference, binned by result (diag_ds_ops_binned.py)" python3 -u tests/diag_ds_ops_binned.py
        step "Black-Scholes by stage vs 50-digit reference, 1K and 64K (diag_bs_floor.py)" \
            python3 -u tests/diag_bs_floor.py 1024 65536
        step "Black-Scholes by stage vs 50-digit reference, 1M (diag_bs_floor.py)" \
            python3 -u tests/diag_bs_floor.py 1048576
    fi
    echo
    if [[ ${#FAILED[@]} -eq 0 ]]; then echo "[exactref] all passed"
    else echo "[exactref] failed: ${FAILED[*]}"; fi
    [[ ${#FAILED[@]} -eq 0 ]]
} 2>&1 | tee "$OUT"
exit "${PIPESTATUS[0]}"
