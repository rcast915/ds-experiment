#!/usr/bin/env bash
# run_variants.sh — the pre-freeze measurements: pass variants (split and
# mul renormalization) on Black-Scholes, accuracy under each candidate, the
# f32 divide/sqrt check, and which math functions fall back.
#
#   DS_JOB_SCRIPT=tests/run_variants.sh sbatch --account=... --partition=dgx \
#       --qos=... --gres=gpu:1 --time=2:00:00 submit_apptainer.sh            # punakha H100
#   DS_JOB_SCRIPT=tests/run_variants.sh setsid nohup bash submit_blackwell.sh \
#       > logs/output/variants_$(hostname -s).out 2>&1 < /dev/null &        # Stravinsky
#
# DS_VARIANT_ROUNDS (default 5) and DS_VARIANT_SIZES (default 1M,16M,64M)
# override the timing part. Output: results/variants_<label>.txt
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
LABEL="${1:-manual}"
OUT="results/variants_$LABEL.txt"
mkdir -p results
PJRT="cuda:$PWD/pjrt_plugin/build/libds_pjrt_plugin.so"
FAILED=()

step() {
    local name="$1"; shift
    echo; echo "######## $name"
    if "$@"; then echo "[variants] OK: $name"
    else echo "[variants] FAILED (exit $?): $name"; FAILED+=("$name"); fi
}

{
echo "commit: $(git rev-parse --short HEAD 2>/dev/null)$(git diff --quiet 2>/dev/null || echo ' + uncommitted changes')"
bash tests/run_metadata.sh
step "setup: ds_setup.sh" bash -c 'bash ds_setup.sh > /dev/null'
step "build: mlir-ds-opt" bash -c 'cmake -GNinja -S stablehlo_pass -B stablehlo_pass/build \
        -DCMAKE_CXX_FLAGS="-fno-rtti" > /tmp/ds_build.log 2>&1 \
        && ninja -C stablehlo_pass/build mlir-ds-opt >> /tmp/ds_build.log 2>&1 || { tail -40 /tmp/ds_build.log; false; }'
if [[ ${#FAILED[@]} -gt 0 ]]; then echo "[variants] setup/build failed, stopping"; exit 1; fi

step "native f32 divide and sqrt vs correctly rounded" \
    env PJRT_NAMES_AND_LIBRARY_PATHS="$PJRT" python3 tests/check_f32_div.py
step "math functions: transformed or fallback, and their precision" \
    env PJRT_NAMES_AND_LIBRARY_PATHS="$PJRT" python3 tests/check_fallback.py

# Accuracy under each candidate. The range test for every split; the per-op
# suites for the configurations that could be frozen.
for split in veltkamp scaled mask; do
    for renorm in 0 1; do
        v="DS_SPLIT=$split DS_MUL_RENORM=$renorm"
        step "range test [$v]" env PJRT_NAMES_AND_LIBRARY_PATHS="$PJRT" $v python3 tests/test_ds_range.py
        step "range test, pairs [$v]" env PJRT_NAMES_AND_LIBRARY_PATHS="$PJRT" $v DS_RETURN_PAIRS=1 \
            python3 tests/test_ds_range.py
    done
done
for v in "DS_SPLIT=scaled DS_MUL_RENORM=1" "DS_SPLIT=mask DS_MUL_RENORM=1" "DS_SPLIT=veltkamp DS_MUL_RENORM=1"; do
    for t in test_ds_divide.py test_ds_sqrt.py test_ds_exp_log.py test_dot_product.py test_matmul.py test_f64_ds.py; do
        step "$t [$v]" env PJRT_NAMES_AND_LIBRARY_PATHS="$PJRT" $v python3 "tests/$t"
    done
    for t in test_ds_divide.py test_ds_sqrt.py test_ds_exp_log.py; do
        step "$t, pairs [$v]" env PJRT_NAMES_AND_LIBRARY_PATHS="$PJRT" $v DS_RETURN_PAIRS=1 python3 "tests/$t"
    done
done

step "Black-Scholes variants: HLO traffic and timing" \
    env PJRT_NAMES_AND_LIBRARY_PATHS="$PJRT" python3 tests/bench_variants.py \
        "${DS_VARIANT_ROUNDS:-5}" "${DS_VARIANT_SIZES:-1048576,16777216,67108864}" \
        veltkamp=DS_SPLIT=veltkamp,DS_MUL_RENORM=0 \
        mask=DS_SPLIT=mask,DS_MUL_RENORM=0 \
        scaled=DS_SPLIT=scaled,DS_MUL_RENORM=0 \
        veltkamp+renorm=DS_SPLIT=veltkamp,DS_MUL_RENORM=1 \
        mask+renorm=DS_SPLIT=mask,DS_MUL_RENORM=1 \
        scaled+renorm=DS_SPLIT=scaled,DS_MUL_RENORM=1

echo
if [[ ${#FAILED[@]} -gt 0 ]]; then
    echo "[variants] ${#FAILED[@]} FAILED:"; printf '  - %s\n' "${FAILED[@]}"
else
    echo "[variants] all passed"
fi
} 2> >(grep -vE "^\[ds_pjrt\]" >&2) | tee "$OUT"
