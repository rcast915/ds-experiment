#!/usr/bin/env bash
# run_xla_emu_frozen.sh — tests/probe_xla_emulation.py ("can plain JAX/XLA
# reach cuBLAS FP64 emulation?") in the frozen container image, instead of
# the pip venv of run_xla_emulation_probe_host.sh (whose jax[cuda13] version
# floats). JAX goes straight to the image's real CUDA PJRT plugin: no DS
# plugin, no pass — stock XLA from the frozen JAX 0.12.1 / CUDA 13.0.2 stack.
#
#   Punakha:  DS_JOB_SCRIPT=tests/run_xla_emu_frozen.sh sbatch \
#               --account=punakha_partner_sdriver --partition=dgx \
#               --qos=punakha_dgx2_general --gres=gpu:1 --time=0:30:00 submit_apptainer.sh
#   Blackwell: see tests/run_blackwell_remaining.sh
#
# Output: results/xla_emu_frozen_<gpu>_<label>.txt
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
gpu="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
[[ -z "$gpu" ]] && gpu="$(grep -h -m1 '^Model:' /proc/driver/nvidia/gpus/*/information 2>/dev/null \
                         | head -1 | sed 's/^Model:[[:space:]]*//')"
LABEL="${1:-$(date +%Y%m%d-%H%M%S)}"
mkdir -p results
OUT="results/xla_emu_frozen_$(echo "${gpu:-unknown-gpu}" | tr -c 'A-Za-z0-9\n' '-')_${LABEL}.txt"
# ds_setup.sh moves JAX's CUDA plugin aside (idempotent); this is where it ends up.
REAL=/usr/local/lib/python3.12/dist-packages/jax_plugins/xla_cuda13_disabled/xla_cuda_plugin.so
{
    bash tests/run_metadata.sh
    bash ds_setup.sh > /dev/null 2>&1 || { echo "ds_setup.sh failed"; exit 1; }
    [[ -f "$REAL" ]] || { echo "real CUDA plugin not found at $REAL"; exit 1; }
    echo "PJRT plugin: $REAL (stock XLA, no DS pass)"
    echo "cuBLAS: $(ls /usr/local/cuda/lib64/libcublas.so.* 2>/dev/null | sort | tail -1)"
    echo
    PJRT_NAMES_AND_LIBRARY_PATHS="cuda:$REAL" python3 -u tests/probe_xla_emulation.py ${DS_XLA_EMU_SIZES:-}
} 2>&1 | tee "$OUT"
exit "${PIPESTATUS[0]}"
