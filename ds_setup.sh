#!/usr/bin/env bash
# Run once per container session from /src/ds_experiment.
# Disables JAX CUDA auto-registration, builds the PJRT plugin, and verifies.
# Note: once the Dockerfile is rebuilt, the rename steps become no-ops.
set -e

XPLUG=/usr/local/lib/python3.12/dist-packages/jax_plugins/xla_cuda13
JPKG=/usr/local/lib/python3.12/dist-packages/jax_cuda13_plugin

# Build directories live in the bind-mounted repo, so they outlive the image.
# If the toolchain changed (CUDA, JAX, MLIR), wipe them: otherwise CMake keeps
# its cached paths and ninja may report "no work to do" with binaries built
# against the old image.
STAMP=".ds_build_stamp"
want="cuda=$(nvcc --version 2>/dev/null | sed -n 's/.*release \([0-9.]*\).*/\1/p') \
jax=$(python3 -c 'import jax; print(jax.__version__)' 2>/dev/null) \
mlir=$(ls -l --time-style=+%s /opt/mlir/bin/mlir-opt 2>/dev/null | awk '{print $6}')"
if [ "$(cat "$STAMP" 2>/dev/null)" != "$want" ]; then
    echo "[ds_setup] Toolchain changed ($(cat "$STAMP" 2>/dev/null || echo none) -> $want): clearing build directories"
    rm -rf pjrt_plugin/build stablehlo_pass/build cpp/ds_gemm/build/ffi cpp/emu_gemm/build cpp/build
    echo "$want" > "$STAMP"
fi

echo "[ds_setup] Step 1: disable JAX CUDA auto-registration"
if [ -d "$XPLUG" ]; then
    mv "$XPLUG" "${XPLUG}_disabled"
    echo "  renamed xla_cuda13 → xla_cuda13_disabled"
else
    echo "  xla_cuda13 already disabled"
fi
if [ -d "$JPKG" ]; then
    mv "$JPKG" "${JPKG}_disabled"
    echo "  renamed jax_cuda13_plugin → jax_cuda13_plugin_disabled"
else
    echo "  jax_cuda13_plugin already disabled"
fi

echo "[ds_setup] Step 1b: JAX-side lowering companion (jax_plugins.ds_lowering: fmuladd as mul+add)"
DSLOW=/usr/local/lib/python3.12/dist-packages/jax_plugins/ds_lowering
if [ "$(readlink "$DSLOW" 2>/dev/null)" != "$PWD/pjrt_plugin/jax_plugin_ds" ]; then
    rm -rf "$DSLOW"
    ln -s "$PWD/pjrt_plugin/jax_plugin_ds" "$DSLOW"
    echo "  linked $DSLOW -> pjrt_plugin/jax_plugin_ds"
else
    echo "  already linked"
fi

echo "[ds_setup] Step 2: build PJRT plugin"
cmake -GNinja -S pjrt_plugin -B pjrt_plugin/build > /dev/null
ninja -C pjrt_plugin/build

echo "[ds_setup] Step 2b: build DS matmul kernel library (cpp/ds_gemm)"
if cmake -GNinja -S cpp/ds_gemm -B cpp/ds_gemm/build/ffi > /dev/null && ninja -C cpp/ds_gemm/build/ffi; then
    echo "  OK: cpp/ds_gemm/build/ffi/libds_gemm_ffi.so"
else
    echo "  WARNING: build failed; f64 matmuls will run as native f64"
fi

echo "[ds_setup] Step 2c: build emulated DGEMM library (cpp/emu_gemm, cuBLAS FP64 emulation)"
if cmake -GNinja -S cpp/emu_gemm -B cpp/emu_gemm/build > /dev/null && ninja -C cpp/emu_gemm/build; then
    echo "  OK: cpp/emu_gemm/build/libemu_dgemm_ffi.so"
else
    echo "  WARNING: build failed; DS_MATMUL=emu/cublas/auto will fall back to the DS kernel or native f64"
fi

echo "[ds_setup] Step 3: verify"
out=$(DS_BYPASS=1 \
  PJRT_NAMES_AND_LIBRARY_PATHS="cuda:/src/ds_experiment/pjrt_plugin/build/libds_pjrt_plugin.so" \
  python3 -c "import jax.numpy as jnp; x = jnp.array([1.,2.,3.,4.]); print(x + x)" 2>/dev/null)
if echo "$out" | grep -q "\[2. 4. 6. 8.\]"; then
    echo "  OK: $out"
else
    echo "  FAIL: $out"
    exit 1
fi

echo ""
echo "Ready. Activate DS with:"
echo "  PJRT_NAMES_AND_LIBRARY_PATHS=\"cuda:/src/ds_experiment/pjrt_plugin/build/libds_pjrt_plugin.so\""
