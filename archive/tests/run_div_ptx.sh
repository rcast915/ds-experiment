#!/usr/bin/env bash
# run_div_ptx.sh — which f32 divide instruction does XLA emit for the DS
# divide? div.rn.f32 is correctly rounded; div.full.f32 / div.approx.f32 are
# within ~2 ulp, which would explain DS pair errors ~1e-14 instead of the
# NumPy reference's ~1.8e-15 (test_ds_range.py, H100 and Blackwell).
#
#   DS_JOB_SCRIPT=tests/run_div_ptx.sh sbatch ... submit_apptainer.sh   # punakha
#   DS_JOB_SCRIPT=tests/run_div_ptx.sh setsid nohup bash submit_blackwell.sh ...
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
LABEL="${1:-manual}"
PLUGIN_SO="$PWD/pjrt_plugin/build/libds_pjrt_plugin.so"
DUMP="results/ptx_div_$LABEL"
rm -rf "$DUMP"; mkdir -p "$DUMP"

bash ds_setup.sh > /dev/null || { echo "ds_setup failed"; exit 1; }
cmake -GNinja -S stablehlo_pass -B stablehlo_pass/build -DCMAKE_CXX_FLAGS="-fno-rtti" > /dev/null \
    && ninja -C stablehlo_pass/build > /dev/null || { echo "pass build failed"; exit 1; }

PJRT_NAMES_AND_LIBRARY_PATHS="cuda:$PLUGIN_SO" XLA_FLAGS="--xla_dump_to=$DUMP --xla_gpu_dump_llvmir=true" \
python3 - <<'PY'
import jax, jax.numpy as jnp, numpy as np
a = jnp.asarray(np.linspace(1, 2, 1024, dtype=np.float32))
b = jnp.asarray(np.linspace(3, 4, 1024, dtype=np.float32))
print("DS divide result[0]:", float(jax.jit(lambda x, y: x / y)(a, b)[0]))
PY

echo "PTX files: $(ls "$DUMP"/*.ptx 2>/dev/null | wc -l)"
echo "f32 divide / reciprocal instructions across all kernels:"
cat "$DUMP"/*.ptx 2>/dev/null | grep -oE "(div|rcp)\.[a-z.]*f32" | sort | uniq -c
echo "LLVM IR files: $(find "$DUMP" -name '*.ll' | wc -l)"
echo "f32 fdiv in LLVM IR (fast-math flags such as arcp/afn would allow an inexact divide):"
find "$DUMP" -name '*.ll' -exec grep -hoE "fdiv( [a-z]+)* float" {} + | sort | uniq -c
echo "NVVM divide/reciprocal intrinsics in LLVM IR:"
find "$DUMP" -name '*.ll' -exec grep -hoE "@llvm\.nvvm\.(div|rcp)[a-z0-9._]*" {} + | sort | uniq -c
echo
echo "Native f32 divide vs correctly rounded (tests/check_f32_div.py):"
PJRT_NAMES_AND_LIBRARY_PATHS="cuda:$PLUGIN_SO" python3 tests/check_f32_div.py 2> /dev/null
echo
echo "xla_gpu flags mentioning div/fast-math (from the dumped debug options):"
grep -rhoE "xla_gpu_enable_fast_math[^,} ]*|ftz[^,} ]*" "$DUMP" 2>/dev/null | sort -u | head
