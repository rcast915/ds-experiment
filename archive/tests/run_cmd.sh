#!/usr/bin/env bash
# run_cmd.sh — build the plugin and the pass, then run "$DS_CMD" (bash) inside
# the container, with PJRT pointing at the DS plugin. For one-off diagnostics:
#
#   DS_CMD='CHECK_FALLBACK_ONLY=erfc python3 tests/check_fallback.py' \
#   DS_JOB_SCRIPT=tests/run_cmd.sh sbatch ... submit_apptainer.sh
#
# Output: results/cmd_<label>.txt
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
LABEL="${1:-manual}"
OUT="results/cmd_$LABEL.txt"
mkdir -p results
export PJRT_NAMES_AND_LIBRARY_PATHS="cuda:$PWD/pjrt_plugin/build/libds_pjrt_plugin.so"
{
echo "commit: $(git rev-parse --short HEAD 2>/dev/null)$(git diff --quiet 2>/dev/null || echo ' + uncommitted changes')"
echo "cmd: ${DS_CMD:?set DS_CMD}"
bash ds_setup.sh > /tmp/ds_setup.log 2>&1 || { tail -40 /tmp/ds_setup.log; exit 1; }
cmake -GNinja -S stablehlo_pass -B stablehlo_pass/build -DCMAKE_CXX_FLAGS="-fno-rtti" > /tmp/ds_build.log 2>&1 \
    && ninja -C stablehlo_pass/build mlir-ds-opt >> /tmp/ds_build.log 2>&1 \
    || { tail -40 /tmp/ds_build.log; exit 1; }
echo "[cmd] setup and build OK"
bash -c "$DS_CMD"
echo "[cmd] exit $?"
} 2>&1 | grep -vE "^\[ds_pjrt\] (JAX program|transformed|Dispatching|StableHLO)" | tee "$OUT"
