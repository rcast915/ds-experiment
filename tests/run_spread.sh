#!/usr/bin/env bash
# run_spread.sh — run-to-run spread of the headline timings, per call.
#
# The frozen runs report medians only. This reruns the headline
# configurations with every per-call time saved:
#   matmul 8192^2, every backend          (bench_matmul_backends.py, 5 warm-up + DS_MM_REPS calls)
#   Black-Scholes 16M, f64 / DS / f32     (bench_blackscholes.py, 5 warm-up + BS_REPS calls)
#   purification n = 4096, every mode     (bench_purification.py, 2 warm-up + PURIF_REPS runs)
# Code under test = pasc27-freeze2 (pjrt_plugin/, stablehlo_pass/, cpp/ unchanged);
# the benchmarks only gained opt-in per-call output (DS_SPREAD_OUT), defaults unchanged.
#
#   Punakha:  DS_JOB_SCRIPT=tests/run_spread.sh sbatch --job-name=ds-spread \
#               --account=punakha_partner_sdriver --partition=dgx \
#               --qos=punakha_dgx2_general --gres=gpu:1 --time=2:00:00 submit_apptainer.sh
#   AWS:      DS_JOB_SCRIPT=tests/run_spread.sh setsid nohup bash submit_blackwell.sh ...
#
# Output: results/spread_<gpu>_<label>.txt (summary) and .jsonl (every call).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
gpu="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
[[ -z "$gpu" ]] && gpu="$(grep -h -m1 '^Model:' /proc/driver/nvidia/gpus/*/information 2>/dev/null \
                         | head -1 | sed 's/^Model:[[:space:]]*//')"
LABEL="${1:-$(date +%Y%m%d-%H%M%S)}"
mkdir -p results
BASE="results/spread_$(echo "${gpu:-unknown-gpu}" | tr -c 'A-Za-z0-9\n' '-')_${LABEL}"
export DS_SPREAD_OUT="$PWD/$BASE.jsonl"
rm -f "$DS_SPREAD_OUT"
export PJRT_NAMES_AND_LIBRARY_PATHS="cuda:$PWD/pjrt_plugin/build/libds_pjrt_plugin.so"
rc=0
{
    bash tests/run_metadata.sh
    bash ds_setup.sh && cmake -GNinja -S stablehlo_pass -B stablehlo_pass/build \
        -DCMAKE_CXX_FLAGS="-fno-rtti" > /dev/null && ninja -C stablehlo_pass/build > /dev/null || exit 1
    echo; echo "######## [$(date -u +%T) UTC] matmul 8192, per call"
    DS_MM_MEM=0 DS_MM_REPS="${DS_MM_REPS:-30}" python3 -u tests/bench_matmul_backends.py 8192 || rc=1
    echo; echo "######## [$(date -u +%T) UTC] Black-Scholes 16M, per call"
    BS_SIZES=16777216 BS_REPS="${BS_REPS:-50}" python3 -u tests/bench_blackscholes.py || rc=1
    echo; echo "######## [$(date -u +%T) UTC] purification n = 4096, per run"
    PURIF_REPS="${PURIF_REPS:-20}" python3 -u tests/bench_purification.py 64 || rc=1
    echo; echo "######## [$(date -u +%T) UTC] spread summary"
    python3 tests/summarize_spread.py "$DS_SPREAD_OUT" || rc=1
    [[ $rc -eq 0 ]] && echo "[spread] OK" || echo "[spread] FAILED"
    exit $rc
} 2>&1 | tee "$BASE.txt"
exit "${PIPESTATUS[0]}"
