#!/usr/bin/env bash
# run_emu.sh — the emulated-DGEMM backend: build it, test it, and run the
# matmul head-to-head (DS kernel vs cuBLAS emulation vs plain cuBLAS vs XLA)
# that sets DS_EMU_MIN_N, with memory use. On the H100 this also shows
# whether cuBLAS's emulation engages at all on a GPU with full-rate FP64.
#
#   DS_JOB_SCRIPT=tests/run_emu.sh sbatch --account=... --partition=dgx \
#       --qos=... --gres=gpu:1 --time=1:00:00 submit_apptainer.sh            # punakha H100
#   DS_JOB_SCRIPT=tests/run_emu.sh setsid nohup bash submit_blackwell.sh \
#       > logs/output/emu_$(hostname -s).out 2>&1 < /dev/null &             # Stravinsky
#
# DS_EMU_SIZES overrides the head-to-head sizes. Output: results/emu_<label>.txt
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
LABEL="${1:-manual}"
OUT="results/emu_$LABEL.txt"
mkdir -p results
PJRT="cuda:$PWD/pjrt_plugin/build/libds_pjrt_plugin.so"
FAILED=()

step() {
    local name="$1"; shift
    echo; echo "######## $name"
    if "$@"; then echo "[emu] OK: $name"
    else echo "[emu] FAILED (exit $?): $name"; FAILED+=("$name"); fi
}

{
echo "commit: $(git rev-parse --short HEAD 2>/dev/null)$(git diff --quiet 2>/dev/null || echo ' + uncommitted changes')"
bash tests/run_metadata.sh
# ds_setup builds the plugin, the DS kernel and the emulation library; show
# its output here, since the emulation build is new.
step "setup: ds_setup.sh (plugin, DS kernel, emulation library)" bash ds_setup.sh
step "build: mlir-ds-opt" bash -c 'cmake -GNinja -S stablehlo_pass -B stablehlo_pass/build \
        -DCMAKE_CXX_FLAGS="-fno-rtti" > /tmp/ds_build.log 2>&1 \
        && ninja -C stablehlo_pass/build mlir-ds-opt >> /tmp/ds_build.log 2>&1 || { tail -40 /tmp/ds_build.log; false; }'
if [[ ${#FAILED[@]} -gt 0 ]]; then echo "[emu] setup/build failed, stopping"; exit 1; fi

step "plugin registers both FFI targets" bash -c \
    "PJRT_NAMES_AND_LIBRARY_PATHS='$PJRT' JAX_ENABLE_X64=1 python3 -c 'import jax.numpy as jnp; print(jnp.ones(2) + 1)' 2>&1 \
     | grep -E 'registered|not registered|disabled'"
step "test_emu_gemm.py" env PJRT_NAMES_AND_LIBRARY_PATHS="$PJRT" python3 tests/test_emu_gemm.py
step "test_f64_ds.py (default matmul path unchanged)" env PJRT_NAMES_AND_LIBRARY_PATHS="$PJRT" python3 tests/test_f64_ds.py
step "matmul head-to-head: native / DS kernel / emulation / cuBLAS FFI" \
    env PJRT_NAMES_AND_LIBRARY_PATHS="$PJRT" python3 tests/bench_matmul_backends.py ${DS_EMU_SIZES:-}

echo
if [[ ${#FAILED[@]} -gt 0 ]]; then
    echo "[emu] ${#FAILED[@]} FAILED:"; printf '  - %s\n' "${FAILED[@]}"
else
    echo "[emu] all passed"
fi
} 2> >(grep -vE "^\[ds_pjrt\] (JAX program|transformed|Dispatching|StableHLO)" >&2) | tee "$OUT"
