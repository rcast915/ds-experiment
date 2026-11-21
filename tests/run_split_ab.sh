#!/usr/bin/env bash
# run_split_ab.sh — is the mask split (54f461b) slower than Veltkamp on
# Black-Scholes? Builds mlir-ds-opt from both versions and alternates them on
# the same node (tests/bench_split_ab.py). Leaves the current (mask) build in place.
#
#   DS_JOB_SCRIPT=tests/run_split_ab.sh sbatch ... submit_apptainer.sh           # punakha
#   DS_JOB_SCRIPT=tests/run_split_ab.sh setsid nohup bash submit_blackwell.sh \
#       > logs/output/ab_$(hostname -s).out 2>&1 < /dev/null &                   # Stravinsky
# DS_AB_HLO=1 compares the optimized HLO (kernels, fusions) instead of timing;
# DS_AB_NCU=1 profiles both in Nsight Compute (registers, spills, instructions);
# DS_AB_FUSELOG=1 logs why XLA's fusion passes did not merge kernels.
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

# DS_AB_NCU=1: profile one Black-Scholes 16M call with each pass in Nsight
# Compute: per-kernel time, instructions, registers, occupancy and local
# memory (register spill) traffic.
if [[ "${DS_AB_NCU:-0}" == 1 ]]; then
    NCU="$(command -v ncu || ls /usr/local/cuda/bin/ncu /opt/nvidia/nsight-compute/*/ncu 2>/dev/null | head -1)"
    [[ -x "$NCU" ]] || { echo "ncu not found in the container"; exit 1; }
    DIR="results/split_ncu_$LABEL"; rm -rf "$DIR"; mkdir -p "$DIR"
    METRICS=launch__registers_per_thread,launch__occupancy_limit_registers,launch__block_size
    METRICS+=,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__inst_executed.sum
    METRICS+=,l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum,l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum
    METRICS+=,dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum
    for v in veltkamp mask; do
        cp "$BUILD/mlir-ds-opt.$v" "$BUILD/mlir-ds-opt"
        PJRT_NAMES_AND_LIBRARY_PATHS="$PJRT" JAX_ENABLE_X64=1 "$NCU" --profile-from-start off \
            --target-processes all --section SpeedOfLight --section LaunchStats --section Occupancy \
            --metrics "$METRICS" python3 tests/profile_blackscholes.py 16777216 1 \
            > "$DIR/ncu_${v}_16777216.txt" 2>&1
        grep -q ERR_NVGPUCTRPERM "$DIR/ncu_${v}_16777216.txt" \
            && { echo "ncu refused: GPU performance counters are restricted on this node"; exit 1; }
    done
    {
        echo "commit: $(git rev-parse --short HEAD)"
        python3 tests/summarize_ncu.py "$DIR"
        for v in veltkamp mask; do
            echo; echo "=== $v: kernels with more than one block (name, then metrics)"
            awk '/^  [^ ].*\([0-9]+, [0-9]+, [0-9]+\)x\(/ { keep = ($0 !~ /\(1, 1, 1\)x\(1, 1, 1\)/); if (keep) print }
                 keep && /(registers_per_thread|occupancy_limit_registers|block_size|warps_active|inst_executed|mem_local_op|dram__bytes|time_duration)/ { print }' \
                "$DIR/ncu_${v}_16777216.txt"
        done
    } | tee "$DIR/summary.txt"
    exit 0
fi

# DS_AB_FUSELOG=1: compile Black-Scholes (16M) with each pass with XLA's
# fusion passes logging at VLOG ${DS_AB_VLOG:-2} (5 shows the cost model's
# per-candidate decisions; much larger log), and summarize why producer/consumer pairs
# were not fused (the reasons that split the program into several kernels).
if [[ "${DS_AB_FUSELOG:-0}" == 1 ]]; then
    DIR="results/split_fuselog_$LABEL"; rm -rf "$DIR"; mkdir -p "$DIR"
    for v in veltkamp mask; do
        cp "$BUILD/mlir-ds-opt.$v" "$BUILD/mlir-ds-opt"
        mkdir -p "$DIR/$v/dump"
        PJRT_NAMES_AND_LIBRARY_PATHS="$PJRT" XLA_FLAGS="--xla_dump_to=$DIR/$v/dump" \
        TF_CPP_MIN_LOG_LEVEL=0 TF_CPP_MAX_VLOG_LEVEL=0 \
        TF_CPP_VMODULE=priority_fusion=${DS_AB_VLOG:-2},multi_output_fusion=${DS_AB_VLOG:-2},fusion_merger=${DS_AB_VLOG:-2},gpu_fusible=${DS_AB_VLOG:-2},horizontal_loop_fusion=${DS_AB_VLOG:-2},fusion_block_level_rewriter=${DS_AB_VLOG:-2},gpu_performance_model=${DS_AB_VLOG:-2},gpu_performance_model_base=${DS_AB_VLOG:-2} \
        python3 -c "
import sys; sys.path.insert(0, 'tests'); import bench_blackscholes as bs
bs.WARMUP_REPS, bs.BENCH_REPS = 0, 1
import os, subprocess
code = bs._BENCH_CODE
r = subprocess.run([sys.executable, '-c', code, '16777216', '0', '1', 'float64'],
                   env=dict(os.environ, JAX_ENABLE_X64='1'), capture_output=True, text=True)
open('$DIR/$v/vlog.txt', 'w').write(r.stderr)
print('$v:', r.stdout.strip().splitlines()[-1][:120] if r.stdout.strip() else 'no output')"
    done
    {
        echo "commit: $(git rev-parse --short HEAD)"
        for v in veltkamp mask; do
            log="$DIR/$v/vlog.txt"
            echo; echo "=== $v: $(wc -l < "$log") log lines"
            echo "--- fusion log lines mentioning a refusal, names stripped, counted:"
            # Everything except the success messages (and the per-op unroll
            # factors), names and numbers stripped, by message type.
            grep -vE "\] Fusing |created new fusion|Unroll factor|^WARNING" "$log" \
                | grep -E "^[IWE][0-9]{4} " \
                | sed -E 's/^[IWE][0-9]{4} [0-9:.]+ +[0-9]+ //; s/%?[A-Za-z_][A-Za-z0-9_.-]*\.[0-9]+/<op>/g; s/[0-9]+(\.[0-9]+)?/N/g' \
                | cut -c1-200 | sort | uniq -c | sort -rn | head -60
            echo "--- ENTRY of the Black-Scholes module (kernel and get-tuple-element lines):"
            hlo=$(ls -S "$DIR/$v/dump"/*after_optimizations.txt 2>/dev/null | head -1)
            [[ -n "$hlo" ]] && sed -n '/^ENTRY/,/^}/p' "$hlo" | grep -vE " parameter\(| constant\(" | cut -c1-300
        done
    } | tee "$DIR/summary.txt"
    exit 0
fi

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
