#!/usr/bin/env bash
# run_range_check.sh — short GPU check of the mask-split change to two_prod
# (emitSplit in DsTransformPass.cpp): rebuild the pass, then run the new
# mul/div range test and the existing per-op accuracy tests, each normally
# and with DS_RETURN_PAIRS=1. About 10 minutes after setup.
#
# Inside the container, from /src/ds_experiment:
#   bash tests/run_range_check.sh [label]
# From the host (H100 on punakha):
#   DS_JOB_SCRIPT=tests/run_range_check.sh sbatch --account=... --partition=dgx \
#       --qos=... --gres=gpu:1 --time=1:00:00 submit_apptainer.sh

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PLUGIN_SO="$PWD/pjrt_plugin/build/libds_pjrt_plugin.so"
PJRT="PJRT_NAMES_AND_LIBRARY_PATHS=cuda:$PLUGIN_SO"
FAILED=()
step() {
    local name="$1"; shift
    echo; echo "######## $name"
    if "$@"; then echo "[range_check] OK: $name"
    else echo "[range_check] FAILED (exit $?): $name"; FAILED+=("$name"); fi
}

echo "commit: $(git rev-parse --short HEAD 2>/dev/null)$(git diff --quiet 2>/dev/null || echo ' + uncommitted changes')"
bash tests/run_metadata.sh
step "setup: ds_setup.sh" bash ds_setup.sh
step "build: mlir-ds-opt" bash -c 'cmake -GNinja -S stablehlo_pass -B stablehlo_pass/build \
        -DCMAKE_CXX_FLAGS="-fno-rtti" > /dev/null && ninja -C stablehlo_pass/build'
if [[ ${#FAILED[@]} -gt 0 ]]; then echo "[range_check] setup/build failed, stopping"; exit 1; fi

for t in test_ds_range.py test_ds_divide.py test_ds_sqrt.py test_ds_exp_log.py \
         test_dot_product.py test_matmul.py test_f64_ds.py; do
    step "$t" env "$PJRT" python3 "tests/$t"
done
for t in test_ds_range.py test_ds_divide.py test_ds_sqrt.py test_ds_exp_log.py; do
    step "$t (DS_RETURN_PAIRS=1)" env "$PJRT" DS_RETURN_PAIRS=1 python3 "tests/$t"
done

echo
if [[ ${#FAILED[@]} -gt 0 ]]; then
    echo "[range_check] ${#FAILED[@]} FAILED:"; printf '  - %s\n' "${FAILED[@]}"; exit 1
fi
echo "[range_check] all passed"
