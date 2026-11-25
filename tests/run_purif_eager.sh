#!/usr/bin/env bash
# run_purif_eager.sh — bench_purification.py with every cuBLAS emulation call
# forced to the eager strategy (CUBLAS_EMULATION_STRATEGY=eager), so that on
# the H100 (whose default strategy never emulates) "emu alone" and "DS + emu"
# really emulate. Compares the whole-loop time with 50 x the per-product time
# from tests/probe_emu_data.py (reviewer's 3x gap, 2026-11-25).
#   DS_JOB_SCRIPT=tests/run_purif_eager.sh sbatch --job-name=ds-purif-eager \
#     --account=punakha_partner_sdriver --partition=dgx --qos=punakha_dgx2_general \
#     --gres=gpu:1 --time=1:00:00 submit_apptainer.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
LABEL="${1:-$(date +%Y%m%d-%H%M%S)}"
mkdir -p results
OUT="results/purif_eager_${LABEL}.txt"
export PJRT_NAMES_AND_LIBRARY_PATHS="cuda:$PWD/pjrt_plugin/build/libds_pjrt_plugin.so"
export CUBLAS_EMULATION_STRATEGY=eager
{
    bash tests/run_metadata.sh
    echo "CUBLAS_EMULATION_STRATEGY=$CUBLAS_EMULATION_STRATEGY"
    bash ds_setup.sh && cmake -GNinja -S stablehlo_pass -B stablehlo_pass/build \
        -DCMAKE_CXX_FLAGS="-fno-rtti" > /dev/null && ninja -C stablehlo_pass/build > /dev/null \
        && python3 -u tests/bench_purification.py 46 64
} 2>&1 | tee "$OUT"
exit "${PIPESTATUS[0]}"
