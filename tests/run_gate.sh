#!/usr/bin/env bash
# run_gate.sh — the per-GPU gate for the frozen build: run it once on each GPU
# before (or alongside) the frozen measurements, and keep its output with them.
#
#   DS_JOB_SCRIPT=tests/run_gate.sh sbatch --account=... --partition=dgx \
#       --qos=... --gres=gpu:1 --time=1:30:00 submit_apptainer.sh            # punakha H100
#   DS_JOB_SCRIPT=tests/run_gate.sh setsid nohup bash submit_blackwell.sh \
#       > logs/output/gate_stravinsky.out 2>&1 < /dev/null &                # Stravinsky
#   sbatch --export=ALL,DS_JOB_SCRIPT=tests/run_gate.sh submit_l40s.sh      # Bridges-2 L40S
#
# Sections:
#   1. Version log: GPU, driver, image, commit, and whether HEAD is a clean,
#      tagged (frozen) commit.
#   2. Build, then the test suites (run_tests.sh, test_emu_gemm.py).
#   3. Strict mode: every paper workload with DS_STRICT=1 (tests/gate_strict.py):
#      compiles, runs, StableHLO version negotiated, no fallback.
#   4. Coverage: tests/check_fallback.py (math functions transformed or native)
#      and tests/check_gauss_coverage.py (Gaussian formulations).
#   5. Executed instructions (Nsight Compute): FP64 and FP32 add/mul/fma counts
#      per element for Black-Scholes and the Gaussian kernel, native f64 vs DS.
#      In DS the FP64 count should be confined to the f64<->DS split and
#      recombination at the program's inputs and outputs; the FFMA count shows
#      how much of the DS arithmetic XLA contracted into FMAs.
#
# Output: results/gate_<gpu>_<label>.txt (+ ncu CSVs in results/gate_<gpu>_<label>/).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
LABEL="${1:-manual}"
gpu="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
[[ -z "$gpu" ]] && gpu="$(grep -h -m1 '^Model:' /proc/driver/nvidia/gpus/*/information 2>/dev/null \
                          | head -1 | sed 's/^Model:[[:space:]]*//')"
gpu="$(echo "${gpu:-unknown-gpu}" | tr -c 'A-Za-z0-9\n' '-')"
OUT="results/gate_${gpu}_${LABEL}.txt"
DIR="results/gate_${gpu}_${LABEL}"
mkdir -p "$DIR"
export PJRT_NAMES_AND_LIBRARY_PATHS="cuda:$PWD/pjrt_plugin/build/libds_pjrt_plugin.so"
FAILED=()

step() {
    local name="$1"; shift
    echo; echo "######## $name"
    if "$@"; then echo "[gate] OK: $name"
    else echo "[gate] FAILED (exit $?): $name"; FAILED+=("$name"); fi
}

find_tool() {
    local name="$1" p
    p="$(command -v "$name" 2>/dev/null)" && { echo "$p"; return; }
    for p in /usr/local/cuda/bin/"$name" /opt/nvidia/nsight-*/*/bin/"$name" \
             /opt/nvidia/nsight-*/bin/"$name" /usr/local/cuda-*/bin/"$name"; do
        [[ -x "$p" ]] && { echo "$p"; return; }
    done
    return 1
}

METRICS="sm__sass_thread_inst_executed_op_dadd_pred_on.sum,sm__sass_thread_inst_executed_op_dmul_pred_on.sum,\
sm__sass_thread_inst_executed_op_dfma_pred_on.sum,sm__sass_thread_inst_executed_op_fadd_pred_on.sum,\
sm__sass_thread_inst_executed_op_fmul_pred_on.sum,sm__sass_thread_inst_executed_op_ffma_pred_on.sum"

ncu_counts() {   # ncu_counts <ncu> <workload> <mode f64|DS>
    local ncu="$1" w="$2" mode="$3" csv="$DIR/ncu_${2}_${3}.csv" elems
    local envs=(); [[ "$mode" == f64 ]] && envs=(DS_BYPASS=1)
    env "${envs[@]}" "$ncu" --profile-from-start off --target-processes all --csv --page raw \
        --metrics "$METRICS" python3 tests/gate_profile.py "$w" > "$csv.raw" 2> "$DIR/ncu_${w}_${mode}.err" || {
        tail -5 "$DIR/ncu_${w}_${mode}.err"; return 1; }
    elems="$(grep -o 'elements=[0-9]*' "$csv.raw" | head -1 | cut -d= -f2)"
    grep '^"' "$csv.raw" > "$csv"
    python3 - "$csv" "$w" "$mode" "${elems:-0}" <<'EOF'
import csv, sys
path, w, mode, elems = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
rows = list(csv.reader(open(path)))
if len(rows) < 3:
    print(f"  {w:<13} {mode:<4} no kernels recorded"); sys.exit(1)
hdr = rows[0]
col = {h: i for i, h in enumerate(hdr)}
ops = ["dadd", "dmul", "dfma", "fadd", "fmul", "ffma"]
keys = {o: f"sm__sass_thread_inst_executed_op_{o}_pred_on.sum" for o in ops}
tot = {o: 0.0 for o in ops}
fp64_kernels = []
data = [r for r in rows[2:] if len(r) == len(hdr)]
for r in data:
    vals = {}
    for o in ops:
        try:
            vals[o] = float(r[col[keys[o]]].replace(",", ""))
        except (KeyError, ValueError):
            vals[o] = 0.0
        tot[o] += vals[o]
    d = vals["dadd"] + vals["dmul"] + vals["dfma"]
    if d > 0:
        fp64_kernels.append((d, r[col.get("Kernel Name", 0)][:70]))
e = max(elems, 1)
fp64 = tot["dadd"] + tot["dmul"] + tot["dfma"]
fp32 = tot["fadd"] + tot["fmul"] + tot["ffma"]
print(f"  {w:<13} {mode:<4} kernels {len(data):>3}  FP64/elem {fp64 / e:>9.2f} (dadd {tot['dadd'] / e:.2f} dmul {tot['dmul'] / e:.2f} "
      f"dfma {tot['dfma'] / e:.2f})  FP32/elem {fp32 / e:>9.2f} (ffma {tot['ffma'] / e:.2f}, "
      f"{100 * tot['ffma'] / max(fp32, 1):.0f}% of FP32)")
for d, name in sorted(fp64_kernels, reverse=True)[:4]:
    print(f"      FP64 {d / e:8.2f}/elem in {name}")
EOF
}

{
echo "commit : $(git rev-parse --short HEAD 2>/dev/null)$(git diff --quiet 2>/dev/null || echo ' + uncommitted changes')"
tag="$(git describe --exact-match --tags HEAD 2>/dev/null || true)"
if [[ -n "$tag" ]] && git diff --quiet 2>/dev/null; then
    echo "frozen : YES, tag $tag, clean tree"
else
    echo "frozen : NO ($([[ -z "$tag" ]] && echo 'HEAD is not tagged' || echo "tag $tag but the tree has changes")) -- results are provisional"
fi
bash tests/run_metadata.sh

step "setup: ds_setup.sh" bash -c 'bash ds_setup.sh > /tmp/ds_setup.log 2>&1 || { tail -40 /tmp/ds_setup.log; false; }'
step "build: mlir-ds-opt" bash -c 'cmake -GNinja -S stablehlo_pass -B stablehlo_pass/build \
        -DCMAKE_CXX_FLAGS="-fno-rtti" > /tmp/ds_build.log 2>&1 \
        && ninja -C stablehlo_pass/build mlir-ds-opt >> /tmp/ds_build.log 2>&1 || { tail -40 /tmp/ds_build.log; false; }'
if [[ ${#FAILED[@]} -gt 0 ]]; then echo "[gate] setup/build failed, stopping"; exit 1; fi

step "tests: run_tests.sh" bash tests/run_tests.sh
step "tests: test_emu_gemm.py" python3 tests/test_emu_gemm.py
step "strict mode: gate_strict.py" python3 tests/gate_strict.py
step "coverage: check_fallback.py" python3 tests/check_fallback.py
step "coverage: check_gauss_coverage.py" python3 tests/check_gauss_coverage.py

echo; echo "######## executed instructions (Nsight Compute)"
NCU="$(find_tool ncu)" || NCU=""
if [[ -z "$NCU" ]]; then
    echo "[gate] ncu not found in the container: instruction counts skipped"
    FAILED+=("ncu missing")
else
    echo "ncu: $NCU   (per element: per option for Black-Scholes, per kernel-matrix entry for the Gaussian)"
    for w in blackscholes gauss; do
        for mode in f64 DS; do
            ncu_counts "$NCU" "$w" "$mode" || FAILED+=("ncu $w $mode")
        done
    done
fi

echo
if [[ ${#FAILED[@]} -gt 0 ]]; then
    echo "[gate] ${#FAILED[@]} FAILED:"; printf '  - %s\n' "${FAILED[@]}"
else
    echo "[gate] all passed"
fi
} 2>&1 | grep -vE "^\[ds_pjrt\] (transformed|Dispatching|StableHLO)" | tee "$OUT"
