#!/usr/bin/env bash
# run_split_ab.sh — is the mask split (54f461b) slower than Veltkamp on
# Black-Scholes? Builds mlir-ds-opt from both versions and alternates them on
# the same node (tests/bench_split_ab.py). Leaves the current (mask) build in place.
#
#   DS_JOB_SCRIPT=tests/run_split_ab.sh sbatch ... submit_apptainer.sh           # punakha
#   DS_JOB_SCRIPT=tests/run_split_ab.sh setsid nohup bash submit_blackwell.sh \
#       > logs/output/ab_$(hostname -s).out 2>&1 < /dev/null &                   # Stravinsky
# DS_AB_HLO=1 compares the optimized HLO (kernels, fusions) instead of timing.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
LABEL="${1:-manual}"
BUILD=stablehlo_pass/build
OLD_SRC="$BUILD/ab_old_src"
OUT="results/split_ab_$LABEL.txt"
mkdir -p results

bash ds_setup.sh > /dev/null || { echo "ds_setup failed"; exit 1; }
cmake -GNinja -S stablehlo_pass -B "$BUILD" -DCMAKE_CXX_FLAGS="-fno-rtti" > /dev/null \
    && ninja -C "$BUILD" > /dev/null || { echo "build (mask) failed"; exit 1; }
cp "$BUILD/mlir-ds-opt" "$BUILD/mlir-ds-opt.mask"

# Old pass: same tree with DsTransformPass.cpp from before 54f461b.
rm -rf "$OLD_SRC"; mkdir -p "$OLD_SRC"
cp stablehlo_pass/CMakeLists.txt stablehlo_pass/*.cpp "$OLD_SRC"/
cp -r stablehlo_pass/libmds "$OLD_SRC"/      # headers DsTransformPass.cpp includes
git show 54f461b^:stablehlo_pass/DsTransformPass.cpp > "$OLD_SRC/DsTransformPass.cpp" \
    || { echo "cannot read old DsTransformPass.cpp from git"; exit 1; }
cmake -GNinja -S "$OLD_SRC" -B "$OLD_SRC/build" -DCMAKE_CXX_FLAGS="-fno-rtti" > "$OLD_SRC/build.log" 2>&1 \
    && ninja -C "$OLD_SRC/build" mlir-ds-opt >> "$OLD_SRC/build.log" 2>&1 \
    || { echo "build (veltkamp) failed:"; tail -30 "$OLD_SRC/build.log"; exit 1; }
cp "$OLD_SRC/build/mlir-ds-opt" "$BUILD/mlir-ds-opt.veltkamp"
grep -c 4097 "$OLD_SRC/DsTransformPass.cpp" > /dev/null || echo "WARNING: old source has no 4097 constant"

trap 'cp "$BUILD/mlir-ds-opt.mask" "$BUILD/mlir-ds-opt"' EXIT
PJRT="cuda:$PWD/pjrt_plugin/build/libds_pjrt_plugin.so"

# DS_AB_HLO=1: instead of timing, compile Black-Scholes (16M) with each pass
# and compare what XLA made of it: kernel count, fusion kinds, op counts.
if [[ "${DS_AB_HLO:-0}" == 1 ]]; then
    DUMP="results/split_hlo_$LABEL"; rm -rf "$DUMP"
    for v in veltkamp mask; do
        cp "$BUILD/mlir-ds-opt.$v" "$BUILD/mlir-ds-opt"
        mkdir -p "$DUMP/$v"
        PJRT_NAMES_AND_LIBRARY_PATHS="$PJRT" XLA_FLAGS="--xla_dump_to=$DUMP/$v" python3 -c "
import sys; sys.path.insert(0, 'tests'); import bench_blackscholes as bs
bs.WARMUP_REPS, bs.BENCH_REPS = 1, 3
d = bs.run_bench(16_777_216, 'float64', bypass=False)
print('$v: median %.3f ms, rel err %.2e' % (d['median'] * 1e3, d['max_rel_err']))" 2> /dev/null
    done
    {
        echo "commit: $(git rev-parse --short HEAD)"
        for v in veltkamp mask; do
            # The Black-Scholes module is the largest optimized HLO in the dump.
            hlo=$(ls -S "$DUMP/$v"/*after_optimizations.txt | head -1)
            base=${hlo%.sm_*}
            echo; echo "=== $v: $(basename "$base")"
            echo "kernels (thunk sequence): $(grep -ciE "kernel" "$base"*thunk_sequence.txt 2>/dev/null)"
            echo "fusions by kind:"; grep -oE "kind=k[A-Za-z]+" "$hlo" | sort | uniq -c
            echo "op counts (whole module):"
            grep -oE "= [a-z0-9]+\[[^]]*\][^ ]* [a-z-]+\(" "$hlo" | grep -oE "[a-z-]+\($" | sort | uniq -c | sort -rn | head -25
            echo "ENTRY computation:"; sed -n '/^ENTRY/,/^}/p' "$hlo" | grep -oE "= [^ ]+ [a-z-]+\(" | grep -oE "[a-z-]+\($" | sort | uniq -c
        done
    } | tee "$DUMP/summary.txt"
    exit 0
fi
{
    echo "commit: $(git rev-parse --short HEAD)$(git diff --quiet || echo ' + uncommitted changes')"
    bash tests/run_metadata.sh
    PJRT_NAMES_AND_LIBRARY_PATHS="$PJRT" \
        python3 tests/bench_split_ab.py "$BUILD/mlir-ds-opt" \
        "$BUILD/mlir-ds-opt.veltkamp" "$BUILD/mlir-ds-opt.mask" "${DS_AB_ROUNDS:-8}"
} 2> >(grep -v "^\[ds_pjrt\]" >&2) | tee "$OUT"
