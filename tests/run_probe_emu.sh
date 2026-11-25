#!/usr/bin/env bash
# run_probe_emu.sh — tests/probe_emu_data.py (does emulated-DGEMM cost depend
# on the data?) in a container job. Batch on punakha:
#   DS_JOB_SCRIPT=tests/run_probe_emu.sh sbatch --job-name=ds-probe-emu \
#     --account=punakha_partner_sdriver --partition=dgx --qos=punakha_dgx2_general \
#     --gres=gpu:1 --time=1:00:00 submit_apptainer.sh
# Blackwell: DS_JOB_SCRIPT=tests/run_probe_emu.sh ... submit_blackwell.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
gpu="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
[[ -z "$gpu" ]] && gpu="$(grep -h -m1 '^Model:' /proc/driver/nvidia/gpus/*/information 2>/dev/null \
                         | head -1 | sed 's/^Model:[[:space:]]*//')"
LABEL="${1:-$(date +%Y%m%d-%H%M%S)}"
mkdir -p results
OUT="results/probe_emu_$(echo "${gpu:-unknown-gpu}" | tr -c 'A-Za-z0-9\n' '-')_${LABEL}.txt"
export PJRT_NAMES_AND_LIBRARY_PATHS="cuda:$PWD/pjrt_plugin/build/libds_pjrt_plugin.so"
{
    bash tests/run_metadata.sh
    bash ds_setup.sh && cmake -GNinja -S stablehlo_pass -B stablehlo_pass/build \
        -DCMAKE_CXX_FLAGS="-fno-rtti" > /dev/null && ninja -C stablehlo_pass/build > /dev/null \
        && python3 -u tests/probe_emu_data.py
} 2>&1 | tee "$OUT"
exit "${PIPESTATUS[0]}"
