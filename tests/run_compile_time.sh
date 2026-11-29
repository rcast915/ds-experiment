#!/usr/bin/env bash
# run_compile_time.sh — tests/bench_compile_time.py (compile time, native vs
# DS, Black-Scholes 16M and purification n = 4096; the pass timed alone) in a
# container job. Code under test = pasc27-freeze2 (pjrt_plugin/ and
# stablehlo_pass/ are unchanged on main); this script and the benchmark are
# post-tag measurement scripts.
#
#   Punakha:  DS_JOB_SCRIPT=tests/run_compile_time.sh sbatch --job-name=ds-compile \
#               --account=punakha_partner_sdriver --partition=dgx \
#               --qos=punakha_dgx2_general --gres=gpu:1 --time=1:00:00 submit_apptainer.sh
#   AWS G7e:  same DS_JOB_SCRIPT through the runner used for the frozen jobs.
#
# Output: results/compile_time_<gpu>_<label>.txt
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
gpu="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
[[ -z "$gpu" ]] && gpu="$(grep -h -m1 '^Model:' /proc/driver/nvidia/gpus/*/information 2>/dev/null \
                         | head -1 | sed 's/^Model:[[:space:]]*//')"
LABEL="${1:-$(date +%Y%m%d-%H%M%S)}"
mkdir -p results
OUT="results/compile_time_$(echo "${gpu:-unknown-gpu}" | tr -c 'A-Za-z0-9\n' '-')_${LABEL}.txt"
export PJRT_NAMES_AND_LIBRARY_PATHS="cuda:$PWD/pjrt_plugin/build/libds_pjrt_plugin.so"
{
    bash tests/run_metadata.sh
    echo "CPU: $(grep -m1 'model name' /proc/cpuinfo | sed 's/.*: //'), $(nproc) cores available"
    bash ds_setup.sh && cmake -GNinja -S stablehlo_pass -B stablehlo_pass/build \
        -DCMAKE_CXX_FLAGS="-fno-rtti" > /dev/null && ninja -C stablehlo_pass/build > /dev/null \
        && python3 -u tests/bench_compile_time.py
} 2>&1 | tee "$OUT"
exit "${PIPESTATUS[0]}"
