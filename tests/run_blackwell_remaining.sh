#!/usr/bin/env bash
# run_blackwell_remaining.sh — the two Blackwell measurements still missing
# for the paper, in one container job (Stravinsky, from the repo root):
#
#   git pull
#   DS_JOB_SCRIPT=tests/run_blackwell_remaining.sh setsid nohup bash submit_blackwell.sh \
#       > logs/output/remaining_stravinsky.out 2>&1 < /dev/null &
#
#   1. tests/run_xla_emu_frozen.sh  — plain XLA vs cuBLAS FP64 emulation,
#      frozen image ("through XLA gains nothing")
#   2. tests/run_probe_emu.sh       — emulated-DGEMM cost vs the data
#      (purification iterates, spreads, sparsity cases)
#
# Check the GPU is free first (nvidia-smi): another user's job skews both.
# Outputs: results/xla_emu_frozen_<gpu>_<label>.txt, results/probe_emu_<gpu>_<label>.txt
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
LABEL="${1:-$(date +%Y%m%d-%H%M%S)}"
rc=0
bash tests/run_xla_emu_frozen.sh "$LABEL" || rc=1
bash tests/run_probe_emu.sh "$LABEL" || rc=1
exit $rc
