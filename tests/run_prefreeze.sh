#!/usr/bin/env bash
# run_prefreeze.sh — the last checks before the freeze (reviewer round of
# 2026-11-22): op counts per primitive and for Black-Scholes, normalization of
# the pairs each op returns on the GPU, the erfc compile failure, accuracy
# with DS_ADD_RENORM=1, and its cost (HLO bytes/option + timing).
#
#   DS_JOB_SCRIPT=tests/run_prefreeze.sh sbatch --account=... --partition=dgx \
#       --qos=... --gres=gpu:1 --time=1:30:00 submit_apptainer.sh            # punakha H100
#   DS_JOB_SCRIPT=tests/run_prefreeze.sh setsid nohup bash submit_blackwell.sh \
#       > logs/output/prefreeze_$(hostname -s).out 2>&1 < /dev/null &      # Stravinsky
#
# Output: results/prefreeze_<label>.txt
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
LABEL="${1:-manual}"
OUT="results/prefreeze_$LABEL.txt"
mkdir -p results
PJRT="cuda:$PWD/pjrt_plugin/build/libds_pjrt_plugin.so"
FAILED=()

step() {
    local name="$1"; shift
    echo; echo "######## $name"
    if "$@"; then echo "[prefreeze] OK: $name"
    else echo "[prefreeze] FAILED (exit $?): $name"; FAILED+=("$name"); fi
}

{
echo "commit: $(git rev-parse --short HEAD 2>/dev/null)$(git diff --quiet 2>/dev/null || echo ' + uncommitted changes')"
bash tests/run_metadata.sh
step "setup: ds_setup.sh" bash -c 'bash ds_setup.sh > /dev/null'
step "build: mlir-ds-opt" bash -c 'cmake -GNinja -S stablehlo_pass -B stablehlo_pass/build \
        -DCMAKE_CXX_FLAGS="-fno-rtti" > /tmp/ds_build.log 2>&1 \
        && ninja -C stablehlo_pass/build mlir-ds-opt >> /tmp/ds_build.log 2>&1 || { tail -40 /tmp/ds_build.log; false; }'
if [[ ${#FAILED[@]} -gt 0 ]]; then echo "[prefreeze] setup/build failed, stopping"; exit 1; fi

step "op counts: per primitive and Black-Scholes" python3 tests/count_ds_ops.py
for v in "" "DS_ADD_RENORM=1" "DS_MUL_RENORM=0"; do
    step "normalized pairs on the GPU [${v:-default}]" \
        env PJRT_NAMES_AND_LIBRARY_PATHS="$PJRT" $v python3 tests/check_normalized.py
done
step "erfc through the plugin (error output)" \
    env PJRT_NAMES_AND_LIBRARY_PATHS="$PJRT" CHECK_FALLBACK_ONLY=erfc,erf python3 tests/check_fallback.py

v="DS_ADD_RENORM=1"
for t in test_ds_range.py test_ds_divide.py test_ds_sqrt.py test_ds_exp_log.py test_dot_product.py \
         test_matmul.py test_f64_ds.py test_ds_trivial_ops.py; do
    step "$t [$v]" env PJRT_NAMES_AND_LIBRARY_PATHS="$PJRT" $v python3 "tests/$t"
done
for t in test_ds_range.py test_ds_divide.py test_ds_sqrt.py test_ds_exp_log.py; do
    step "$t, pairs [$v]" env PJRT_NAMES_AND_LIBRARY_PATHS="$PJRT" $v DS_RETURN_PAIRS=1 python3 "tests/$t"
done

step "Black-Scholes: cost of DS_ADD_RENORM (HLO traffic and timing)" \
    env PJRT_NAMES_AND_LIBRARY_PATHS="$PJRT" python3 tests/bench_variants.py \
        "${DS_VARIANT_ROUNDS:-5}" "${DS_VARIANT_SIZES:-1048576,16777216,67108864}" \
        veltkamp-old=DS_SPLIT=veltkamp,DS_MUL_RENORM=0,DS_ADD_RENORM=0 \
        default=DS_SPLIT=mask,DS_MUL_RENORM=1,DS_ADD_RENORM=0 \
        default+addrenorm=DS_SPLIT=mask,DS_MUL_RENORM=1,DS_ADD_RENORM=1

echo
if [[ ${#FAILED[@]} -gt 0 ]]; then
    echo "[prefreeze] ${#FAILED[@]} FAILED:"; printf '  - %s\n' "${FAILED[@]}"
else
    echo "[prefreeze] all passed"
fi
} 2> >(grep -vE "^\[ds_pjrt\]" >&2) | tee "$OUT"
