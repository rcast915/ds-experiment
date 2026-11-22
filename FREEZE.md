# PASC27 frozen build

Tag `pasc27-freeze` (this commit). Every number in the paper comes from this
tag. A later code change gets a new tag, and the runs it affects are redone.

## Software (all GPUs run the same container image)

| item | version |
|---|---|
| Container image | `docker://rcast915/ds-experiment@sha256:c15f74db18d915b4a1f0506269ecfa6bd1ce7c209d7c0fc20f0e9aad158ac7b1` (tag `cuda13`, pushed 2026-11-19; the submit scripts pull it by this digest) |
| CUDA toolkit (in image) | 13.0.2 |
| cuBLAS (pip wheel used by JAX) | 13.10.1.6 |
| cuDNN | 9.28.1.4 |
| JAX / jaxlib | 0.12.1 / 0.12.1 (StableHLO 1.25.3) |
| Python / NumPy | 3.12.3 / 2.5.5 |
| Pass (mlir-ds-opt) StableHLO | 1.16.3; the proxy reports it to JAX |

## GPUs and drivers

| GPU | host | driver | gate |
|---|---|---|---|
| H100 80GB HBM3 | punakha (UTEP), Slurm | 595.71.05 | passed 2026-11-22, job 65136 (pre-tag, same code) |
| RTX PRO 6000 Blackwell Server Edition | Stravinsky (UO NIC) | 610.43.02 | pending |
| L40S | Bridges-2 (PSC) | tbd | pending |

## Defaults at the freeze

- `DS_MATMUL=auto`. Emulation runs when (MNK)^(1/3) ≥ 1536 and K ≥ 256 and
  M, N ≥ 512, with cuBLAS's eager strategy; otherwise the DS kernel runs.
- Mask split. Multiply and add both end with Fast2Sum (the add is Joldeș
  Algorithm 6).
- erfc support: `lax.fmuladd` is lowered as multiply + add when the DS plugin
  is loaded (`pjrt_plugin/jax_plugin_ds`).

Frozen runs: `tests/run_frozen.sh` runs the same list on every GPU (gate,
purification, accuracy, Black-Scholes, Gaussian, matmul backends, FMA
stand-in); use `FROZEN_SECTIONS` to pick sections.

Each results file records its own versions (`tests/run_metadata.sh`).
Check its `Commit` and `Image` lines against this file.
