#!/usr/bin/env bash
# run_kernel_checks.sh — two checks on the DS matmul for the paper's kernel section.
#
#  1. Four f32 matmuls vs the DS kernel, on the frozen build
#     (tests/diag_f64_matmul.py: DS_F32_MATMUL=1 4-GEMM at default and HIGHEST
#     precision, the ds_gemm kernel, native f64 and f32).
#  2. Renormalization interval of the ds_gemm kernel: 4, 8 (frozen), 16, 32, 64
#     terms, and 0 (once at the end only). Built from a patched COPY of the kernel
#     in experiments/renorm_interval/ with the standalone benchmark; the frozen
#     kernel in cpp/ds_gemm/ is not touched. Error vs cuBLAS DGEMM, median of 10.
#
#   Punakha:  DS_JOB_SCRIPT=tests/run_kernel_checks.sh sbatch --job-name=ds-kernel \
#               --account=punakha_partner_sdriver --partition=dgx \
#               --qos=punakha_dgx2_general --gres=gpu:1 --time=1:00:00 submit_apptainer.sh
#
# Output: results/kernel_checks_<gpu>_<label>.txt
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
gpu="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
[[ -z "$gpu" ]] && gpu="$(grep -h -m1 '^Model:' /proc/driver/nvidia/gpus/*/information 2>/dev/null \
                         | head -1 | sed 's/^Model:[[:space:]]*//')"
LABEL="${1:-$(date +%Y%m%d-%H%M%S)}"
mkdir -p results
OUT="results/kernel_checks_$(echo "${gpu:-unknown-gpu}" | tr -c 'A-Za-z0-9\n' '-')_${LABEL}.txt"
export PJRT_NAMES_AND_LIBRARY_PATHS="cuda:$PWD/pjrt_plugin/build/libds_pjrt_plugin.so"
SIZES="${RENORM_SIZES:-1024 2048 4096 8192 16384}"
{
    rc=0
    bash tests/run_metadata.sh
    bash ds_setup.sh && cmake -GNinja -S stablehlo_pass -B stablehlo_pass/build \
        -DCMAKE_CXX_FLAGS="-fno-rtti" > /dev/null && ninja -C stablehlo_pass/build > /dev/null || exit 1

    echo; echo "######## [$(date -u +%T) UTC] four f32 matmuls vs DS kernel (diag_f64_matmul.py, frozen build)"
    python3 -u tests/diag_f64_matmul.py || rc=1

    echo; echo "######## [$(date -u +%T) UTC] ds_gemm renormalization interval (experiments/renorm_interval)"
    BIN="$(mktemp -d)"
    for R in 4 8 16 32 64 0; do
        nvcc -O3 -std=c++17 -arch=native -DDS_RENORM_EVERY=$R \
            -o "$BIN/bench_$R" experiments/renorm_interval/ds_gemm_bench.cu -lcublas || { rc=1; continue; }
    done
    for R in 4 8 16 32 64 0; do
        [[ -x "$BIN/bench_$R" ]] || continue
        echo; echo "=== renormalize every $R terms$([[ $R == 0 ]] && echo ' (0 = only once, at the end)')$([[ $R == 8 ]] && echo ' (= frozen kernel)')"
        "$BIN/bench_$R" $SIZES || rc=1
    done
    [[ $rc -eq 0 ]] && echo "[kernel_checks] OK" || echo "[kernel_checks] FAILED"
    exit $rc
} 2>&1 | tee "$OUT"
exit "${PIPESTATUS[0]}"
