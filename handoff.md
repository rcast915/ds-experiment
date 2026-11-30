# DS Arithmetic Compiler Pass — Handoff

Current state for the next agent, as of 2026-11-25. Every measurement and
decision before that date, with run labels and job numbers, is in
`handoff_history.md` (sections 1–20, referred to below as H§n). Read the
source for implementation details; this file holds what the code doesn't say.

---

## 0. Where we left off (2026-11-25)

**The frozen build is tag `pasc27-freeze2`** (record: `FREEZE.md`). The first
tag `pasc27-freeze` (`d3453d3`) is superseded: its H100 control run (job
65146, all sections passed) found (1) the "DS native" purification row used
`DS_GEMM_KERNEL=0`, which under the `auto` default became emulation — now
`DS_MATMUL=native`; (2) `auto`'s eager cuBLAS strategy made the H100 0.61× f64
on purification n = 4096 (default strategy 0.97×) — `auto` now uses the default
strategy with K ≥ 512 (on the Blackwell the default declined Gram K = 256 but
engages at K = 512 and every shape `auto` sends it). Ray chose both fixes and a
new tag. Quick H100 check (job 65167): rule tests pass; DS auto 0.98× at 4096.
Commits after the tag are handoff edits only — run frozen measurements from
`git checkout pasc27-freeze2`.

**All paper numbers come from `tests/run_frozen.sh`** (same list on every GPU,
reviewer's order; `FROZEN_SECTIONS` picks a subset):
`gate purif accuracy bs gauss emu fma`.

**H100 results on `pasc27-freeze` (job 65146)** are kept for reference only
(`results/frozen_NVIDIA-H100-80GB-HBM3_65146.txt`): gate ✅ (strict 6/6,
baseline bitwise 1.003×, FFMA 0 in elementwise kernels), Black-Scholes DS
2.6e-10 / f64 1.2e-11 / f32 9.8e-3 at 16M, FMA stand-in 1.13–1.18× over DS.
Everything except the purification "DS native"/"DS auto" rows and the
`auto`-dependent Gaussian/matmul rows is unaffected by the fixes, but the
paper should use the `pasc27-freeze2` run.

### 0.0 Frozen runs: done and waiting for

**Done (all `pasc27-freeze2`, clean tree, all sections passed):**

| run | results file (`results/`) | notes |
|---|---|---|
| H100 control, all sections | `frozen_NVIDIA-H100-80GB-HBM3_65170.txt` | punakha job 65170. **Not yet written into §5** (frozen H100 tables) |
| Blackwell job 1: gate + purif | `frozen_…Blackwell-Server-Edition_stravinsky-1124-1854.txt` | 24 Nov 18:54 UTC; gate passed |
| Blackwell job 2: accuracy bs gauss emu fma | `frozen_…_stravinsky-1124-1946.txt` | 24 Nov 19:46 UTC; **the run the paper quotes**. Other allocations on the GPU during the matmul sweep (memory column shows −4375 / 1707 / 2291 MB at 512/1024/3072) |
| **L40S, all sections** | `results/aws_l40s/results/frozen_NVIDIA-L40S_ip-172-31-20-132-1126-0417.txt` (+ gate dir, gpulog, `logs/output/frozen_aws_l40s.out`; tarballs `aws_l40s_results*.tar.gz` in repo root) | AWS g6e.2xlarge, driver 595.91.07, 26 Nov 04:17–05:03 UTC, all passed. **No Nsight on this system** (`ERR_NVGPUCTRPERM`, no counter access): the 4 ncu steps fail, the gate still reports OK. Instruction counts come from H100/Blackwell only |
| Blackwell repeat: bs gauss emu fma | `frozen_…_stravinsky-1124-2049.txt` (+ `_gpulog.csv`/`_gpuprocs.csv` on Stravinsky only) | 24 Nov 20:49 UTC; another user's Xyce (8 ranks) on the GPU 21:01–21:03, during the Gaussian section |

The two job-2 runs agree within 1–4% on every timing and exactly on every
accuracy number, so the overlaps did not move the results. Decision (Ray,
25 Nov): **no more Blackwell reruns waiting for an idle GPU** — Stravinsky is
never free; the repeat is the evidence. Blackwell write-up sent in Ray's
voice (25 Nov): BS 16M DS 1.56× f64 (2.6e-10 vs f64 1.2e-11, f32 9.8e-3),
64M 1.70×; Gaussian n = 16384 auto 2.02× (m = 64) / 17.05× (m = 4096); matmul
8192 emu 15.1×, DS 3.9×; FMA stand-in 0.99–1.03× over DS at 16M/64M
(memory-bound; H100 1.13–1.17×).

Known oddity, not a regression: `diag_f64_ops.py` "BS cndf(d1)" shows DS
error 4.6e+283 in every run since 19 Nov, on both GPUs — far-tail values near
0 divided by the 1e-300 floor of the relative error. Footnote it or leave that
row out of tables.

Stravinsky has no outside DNS (cannot `scp` to punakha); results files get
here by `cat` on Stravinsky and paste into a file on punakha.

### 0.1 Session log, 25 Nov (what was sent, what is running) — READ FIRST

**>>> STATE AT 26 Nov (night): AWS G7e Blackwell run DONE, results in
`results/aws_g7e/`. 5% rule tripped on short timings only (cause: Stravinsky
per-call floor). Ray DECIDED: G7e is the Blackwell source everywhere.
Instruction counts stay from the Stravinsky gate (1854, same tag, same GPU
model); paper says "second system that permits GPU performance-counter
access". Reviewer note: `results/aws_g7e/REVIEWER_NOTE_G7e.md` (Ray's voice).
**Ray, 26 Nov (late): everything needed for the paper is DONE.** No further
runs needed for PASC27. Post-paper only: fix stale "reverts to f32" comments
(pass header line 42, plugin 224-228; new tag). <<<**

**>>> STATE AT 29 Nov: compile-time scripts + FREEZE.md (H100 65170 and
Stravinsky rows now "passed") + handoff COMMITTED AND PUSHED to `main`. Next:
Ray runs `DS_JOB_SCRIPT=tests/run_compile_time.sh` on the G7e (steps below,
"G7e compile-time run", from step 1). Short H100 test (range + accuracy,
normal and pair mode) still not submitted. <<<**

**>>> 29 Nov (night), names for the paper: repo RENAMED (done) from
`ds-experiment-artifact` to **`xla-double-single`** → `https://github.com/rcast915/xla-double-single`,
tag `pasc27-artifact` (still private; Lauter/UTEP release + LICENSE first). Container
name KEPT: `rcast915/ds-experiment:cuda13`, digest sha256:c15f74db… (results metadata
names it). Local clone stays at `../ds-experiment-artifact`; remote already set to
`git remote set-url origin https://github.com/rcast915/xla-double-single.git` there.
Artifact still lacks compile-time scripts/results, L40S probe and L40S 12288/16384
sweep; add them and move the tag before going public. <<<**

**>>> 29 Nov (night), pending on AWS (Ray): (1) G7e compile-time with autotuning
off, label `noat` (`SLURM_JOB_ID=noat`, `XLA_FLAGS=--xla_gpu_autotune_level=0`,
COMPILE_REPS=3); (2) L40S matmul sweep at 12288 16384 for Fig 2 (L40S frozen
sweep stopped at the default 8192; G7e ran to 16384): on the g6e
`git checkout pasc27-freeze2` (bench_matmul_backends.py / run_frozen.sh /
submit_blackwell.sh unchanged since the tag), `FROZEN_SECTIONS=emu
DS_EMU_SIZES="12288 16384" DS_JOB_SCRIPT=tests/run_frozen.sh setsid nohup bash
submit_blackwell.sh`. L40S emu/native 4096 2.65x, 8192 4.66x; ds/emu crossover
already measured between 4096 and 8192. L40S sweep mem column reads 12 MB at
every size too (same preallocation issue as the probe). <<<**

**>>> 29 Nov (night), H100 job 67889 DONE (`XLA_FLAGS=--xla_gpu_autotune_level=0`,
COMPILE_REPS=3, `[compile_time] OK`, `results/compile_time_NVIDIA-H100-80GB-HBM3_67889.txt`).
Compile s vs 67576 (autotune on): purif native 1.945 -> **1.061** (-0.88 s);
BS native 0.189 -> 0.187; BS DS 2.652 -> 2.582; purif DS 4.663 -> 4.474; auto
5.155 -> 4.901. So autotuning costs ~0.9 s of native purif on the H100 and
almost nothing elsewhere: consistent with the G7e 36 s being f64 GEMM
autotuning (0.9 s x (78 ms / 2.4 ms per GEMM) ~ 29 s). Direct check = same
flag on the G7e (optional, ~9 min). Results file does not record XLA_FLAGS;
the job's sbatch --export did. <<<**

**>>> 29 Nov (night), L40S probe checks (Fig 3 now has L40S emu + native lines):
(a) probe commit ca5d333 = freeze2+8: `git diff pasc27-freeze2 ca5d333` touches NO
file in stablehlo_pass/ pjrt_plugin/ cpp/ ds_setup.sh Dockerfile; only tests/
(probe_emu_data.py: sparsity cases + MB column), results, docs. Same image digest.
(b) power cap 19:50:43–19:51:00 = the DS timing child at n = 4096 (last backend;
process boundaries from gpulog memory.used: native 19:47:58–19:48:59, emu
19:49:01–49, emu-eager 19:49:52–19:50:40, ds 19:50:42–19:51:00 at ~264 W). Fig 3's
L40S lines (native, emu) are not affected. (c) L40S MB = 12 explained: every
memory child ran with the 75% pool preallocated (34.5 GB in gpulog; H100 67297
mem children ~0.5 GB), so cudaMemGetInfo saw nothing; why the
PREALLOCATE=false env didn't take on the g6e is unknown. Column stays out. <<<**

**>>> STATE AT 29 Nov (later): Ray ran both on AWS; files in `results/aws_g7e/`
(compile_time_..._manual.txt, compile_aws_g7e.out, gpulog) and `results/aws_l40s/`
(probe_emu_..._1129-1943.txt, probe_aws_l40s.out, gpulog). Both clean (OK, no
-dirty). G7e compile s (median of 5): BS native 0.158 / DS 3.044 (+2.89);
purif native **36.24** / DS 3.98 / DS auto 4.19; pass alone 0.034 / 0.086 /
0.089 s, byte-identical. **Native purif 36 s = suspected XLA GEMM autotuning
running the f64 GEMM on a 64:1 FP64 GPU (~78 ms per 4096 GEMM per probe);
GPU was under load during a compile-only job.** Test: H100 job **67889**
(`XLA_FLAGS=--xla_gpu_autotune_level=0`, COMPILE_REPS=3); if native purif
drops well below 1.95 s, the cause is confirmed. L40S probe: timings consistent
(4096: native 119.8 ms, emu 45–48 / 170.5 ms with 3.79x, DS 31–36 ms), but its
MB column is 12 MB for every backend at both n (H100/G7e: native 68, emu-eager
~1316) — not usable as is. <<<**

**>>> STATE AT 28 Nov (evening): reviewer sent a NEW test list (below).
Compile-time benchmark PASSED on the H100 (job 67576, all checks OK). Next:
commit + push `tests/bench_compile_time.py` and `tests/run_compile_time.sh`
to `main` → Ray runs it on the AWS G7e (steps below, "G7e compile-time run")
→ put G7e numbers into the compile-time answer (below) → send. Reviewer note
`results/REVIEWER_NOTE_28Nov.md` drafted, not sent; its compile-time paragraph
is superseded by the answer drafted in chat (below). NOTHING committed yet
(scripts, FREEZE.md, handoff.md). <<<**

**28 Nov, reviewer's new test list (pasted by Ray):**
1. **Required — compile time on the Blackwell (G7e):** native and DS,
   Black-Scholes and purification n = 4096, fresh process each time, cache
   off, the pass's own time separately if possible.
2. Optional — PyTorch/XLA check (Ray's weekend plan): does the frozen plugin
   load, does the program arrive at StableHLO 1.16.3 under strict mode, does
   the error match JAX? Decides whether the abstract names a second frontend.
3. Optional — L40S probe for Figure 3: per-iterate emulation times, same
   script as the other two GPUs.
4. Lookup (no run): did the frozen runs use XLA's default preallocation?

**Status of each:**
- **(1) Scripts written, not yet committed:** `tests/bench_compile_time.py` +
  job wrapper `tests/run_compile_time.sh` (post-tag measurement scripts;
  plugin/pass unchanged). Configs: BS 16M native (`DS_BYPASS=1`) / DS;
  purif 4096 native / DS (`DS_MATMUL=ds`) / DS auto; DS runs under
  `DS_STRICT=1`. Each compile = fresh Python process, `jax_enable_compilation_cache`
  False, `CUDA_CACHE_DISABLE=1`, `lower(ShapeDtypeStruct)` then `.compile()`
  (no data, no execution); times init (import + `jax.devices()`), lower,
  compile, process wall separately; `COMPILE_REPS` (default 5) processes per
  config. **Pass's own time:** the plugin runs `mlir-ds-opt` via posix_spawn
  (`ds_pjrt_plugin.cpp:61-86`, pipeline 232-233), so the script reruns the
  exact argv standalone on the same input (JAX module serialized at 1.16.3
  with `_jax.mlir.serialize_portable_artifact`, as `ds_ir.py` does), with
  `DS_GEMM_KERNEL_AVAILABLE=1 DS_EMU_GEMM_AVAILABLE=1` (the plugin sets these);
  input/output byte sizes are checked against the plugin's
  "transformed A -> B bytes" line (MATCH/MISMATCH), plus one `--mlir-timing`
  run for the per-pass breakdown. `check_pipeline()` aborts if the plugin's
  pipeline string differs from the script's copy. Output:
  `results/compile_time_<gpu>_<label>.txt`; exits non-zero on any problem.
  - H100 trial: **job 67573** (`DS_JOB_SCRIPT=tests/run_compile_time.sh sbatch
    --job-name=ds-compile --account=punakha_partner_sdriver --partition=dgx
    --qos=punakha_dgx2_general --gres=gpu:1 --time=1:00:00 submit_apptainer.sh`,
    8 CPUs = G7e's 8 vCPU). Log `logs/output/ds_67573.out`. Untested before
    submission: the `serialize_portable_artifact` call on `lowered.as_text()`
    and the size match — check these first.
  - G7e: Ray runs `DS_JOB_SCRIPT=tests/run_compile_time.sh` through his runner
    (needs this pushed to `main` first). Compile time is CPU-bound: record the
    CPU (the script prints it); H100 node CPU ≠ G7e Xeon 8559C.
- **(2) PyTorch/XLA: not started.** The image has no torch / torch_xla
  (Dockerfile). Needs a torch_xla build whose PJRT C API is compatible with the
  image's JAX 0.12.1 CUDA plugin — not a quick check. Ray to decide after (1).
- **(3) L40S probe: no new code.** On the g6e: `DS_JOB_SCRIPT=tests/run_probe_emu.sh`
  (same as H100 67297). Needs the instance restarted (Ray).
- **(4) Answered (not yet sent to the reviewer):** frozen timing runs used XLA's
  default preallocation (75% of GPU memory). Nothing in `run_frozen.sh`, the
  image, `ds_setup.sh` or the submit scripts sets `XLA_PYTHON_CLIENT_*`. Only
  two memory measurements turn it off, each in its own process:
  `bench_matmul_backends.py` "mem" column and `probe_emu_data.py` MB column
  (`XLA_PYTHON_CLIENT_PREALLOCATE=false`, `ALLOCATOR=platform`). Consistent
  with the Stravinsky pitfall in §6 ("XLA reserves 75% of the GPU per process").

**67573 result (H100, 9 min, FAILED on the script's own check only):** timings
fine — compile s, median of 5: BS 16M native 0.19 / DS 2.65 (+2.46);
purif 4096 native 1.95 / DS 4.76 (+2.81) / DS auto 5.22 (+3.28); init ~0.57,
lower 0.03/0.07; pass alone 0.02 (BS) / 0.09–0.10 (purif) s, so the DS extra
is almost all XLA compiling the bigger program. Host CPU Xeon Platinum 8480C,
8 cores. **Check failed:** re-serializing `lowered.as_text()` at 1.16.3 does
NOT give the plugin's input (BS 2460 vs plugin 3773 bytes; purif 18443 vs
13016), so the standalone pass ran on different bytes. **Fixed:** the script
now captures the plugin's own `/tmp/ds_in_*` / `/tmp/ds_out_*` during one
extra untimed DS compile (inotify from the parent; the files live until the
compile call returns), checks them against the logged sizes, and requires the
standalone output to be byte-identical to the plugin's. Resubmitted as
**job 67576**. If 67576 passes → push to `main`, Ray runs it on the G7e.

**67576 result (H100, 9 min 22 s, COMPLETED, `[compile_time] OK`):**
`results/compile_time_NVIDIA-H100-80GB-HBM3_67576.txt`. Compile s, median of 5
(min–max): BS 16M native 0.189 / DS 2.652 (+2.46, 14.1x); purif 4096 native
1.945 / DS 4.663 (+2.72, 2.4x) / DS auto 5.155 (+3.21, 2.65x). Init ~0.59,
lower 0.028 (BS) / 0.067 (purif). Pass alone on the plugin's captured input:
BS 0.025 s (3773 -> 38464 bytes), purif DS 0.096 s (13016 -> 165867), auto
0.101 s (13016 -> 170019); sizes match the plugin log and outputs are
byte-identical to the plugin's. `--mlir-timing`: DsTransformPass ~30%, VHLO
re-serialization ~40% of the pass's time. So the pass is ~1–3% of the DS extra;
the rest is XLA compiling a ~10x larger module. Ran with uncommitted
FREEZE.md/handoff.md (header says `-dirty`); commit before the G7e run so its
header is clean. Host CPU Xeon 8480C (not the G7e's 8559C).

**G7e compile-time run (28 Nov, written for Ray; not yet run):**
0. First, on punakha: commit + push `tests/bench_compile_time.py`,
   `tests/run_compile_time.sh` (+ FREEZE.md/handoff.md, so the header isn't
   `-dirty`) to `main`.
1. Start the g7e.2xlarge, ssh in, `cd ds_experiment && git fetch && git checkout main && git pull`
   (`pjrt_plugin/`, `stablehlo_pass/` unchanged from `pasc27-freeze2`).
2. Either Ray's runner, one job, checkout `main`,
   `DS_JOB_SCRIPT=tests/run_compile_time.sh`, no extra env; or directly:
   `mkdir -p logs/output && DS_JOB_SCRIPT=tests/run_compile_time.sh setsid nohup bash submit_apptainer.sh > logs/output/compile_aws_g7e.out 2>&1 < /dev/null &`
   (pinned digest c15f74db…; ~9 min + image pull; label = `manual` without Slurm).
3. Check: log ends `[compile_time] OK`; results file
   `results/compile_time_NVIDIA-RTX-PRO-6000-Blackwell-Server-Edition_<label>.txt`
   shows `CPU: ... Xeon(R) Platinum 8559C, 8 cores`, `Commit:` without
   `-dirty`, three "output byte-identical to the plugin's" lines.
4. Copy results file + log + that run's `*_gpulog*` into `results/aws_g7e/`;
   stop the instance. On failure the script names the check; send the log.

**Compile-time answer to the reviewer, drafted in chat 28 Nov (Ray's voice;
H100 67576 numbers as a preview; replace with G7e numbers when they arrive,
or keep both):**

> **Compile time.** I've run the compile-time benchmark on the H100 as a check
> of the script. It passed all its checks, and the G7e run is next. I'll send
> those numbers as soon as I have them. The H100 numbers are below so you can
> see the format and the overall picture. Compiling runs on the CPU, so the G7e
> numbers may differ in absolute terms: the H100 node has a Xeon Platinum 8480C
> (8 cores used) and the G7e has a Xeon Platinum 8559C (8 vCPU).
>
> Setup: Black-Scholes at 16M options and purification at n = 4096 (25
> iterations, unrolled), the same code as the frozen benchmarks. Native f64 is
> the plugin with the pass bypassed (the baseline in all frozen runs); DS is
> the pass on under strict mode, so a fallback aborts instead of being timed as
> DS. For purification I time both the DS matmul kernel and the default `auto`
> rule. Every compile is a fresh process, JAX's persistent compilation cache
> off, CUDA driver JIT cache disabled; nothing executed, only lower + compile;
> 5 processes per configuration, median reported.
>
> | | native | DS | DS minus native |
> |---|---|---|---|
> | Black-Scholes, 16M | 0.19 s | 2.65 s | +2.46 s |
> | Purification, 4096, DS kernel | 1.95 s | 4.66 s | +2.72 s |
> | Purification, 4096, `auto` | 1.95 s | 5.16 s | +3.21 s |
>
> Backend start-up (~0.6 s) and lowering (0.03–0.07 s) are the same with and
> without DS; min–max over the 5 runs is within a few percent of the median.
>
> **The pass's own time.** The plugin runs the pass as a separate program, so I
> captured the exact input the plugin passed to it during a real compile, ran
> the same command on that input by itself, and checked its output was
> byte-identical to the plugin's. The pass takes 0.025 s for Black-Scholes and
> 0.10 s for purification; MLIR's timing puts ~30% of that in the DS rewrite
> and ~40% in re-serializing the result.
>
> So the pass is only 1–3% of the extra compile time. The rest is XLA compiling
> a bigger program: the DS transform makes the module ~10x larger
> (Black-Scholes 3.8 KB → 38 KB, purification 13 KB → 166–170 KB). That's why
> Black-Scholes is 14x native in relative terms but only 2.5 s absolute: its
> native compile is very short. For purification the extra is 2.4–2.65x native.
> In every case it's a one-time cost of a few seconds per program.

**Not done 28 Nov:** the short H100 test (range test + accuracy tests, normal
and pair mode) Ray mentioned earlier in the session was never submitted; ask
Ray whether it's still wanted.

**Reply to the reviewer drafted 28 Nov (Ray's voice):**
`results/REVIEWER_NOTE_28Nov.md`. It describes the compile-time method (no
numbers yet), says PyTorch/XLA isn't started and the abstract should name JAX
only until it's done, says the L40S probe needs the instance restarted, and
answers the preallocation question. Ray hasn't confirmed sending it yet.

**Loose ends noticed 28 Nov:** `FREEZE.md` G7e row is uncommitted, and its H100
(65170) and Stravinsky rows still say "pending" although those runs passed.
Results from H100 jobs 65170–67297, `results/aws_g7e/`, `aws_l40s/`,
`reviewer_figures/` are untracked (`git status` shows them as `??`, not ignored).

**26 Nov (late), repo cleanup (Ray's request; paper artifact).**
- **Artifact = separate repo `../ds-experiment-artifact`** (1 commit `b842677`, tag
  `pasc27-artifact`, author racast915@gmail.com; pushed 26 Nov to the PRIVATE
  repo github.com/rcast915/ds-experiment-artifact; **renamed 29 Nov to `xla-double-single`, remote updated** → github.com/rcast915/xla-double-single). Code = `git archive
  pasc27-freeze2`, verified byte-identical for `stablehlo_pass/ pjrt_plugin/ cpp/`,
  plus the 8 post-tag measurement scripts. Prototypes, handoffs and dev-only
  scripts left out. Results are curated per system: `results/{h100,
  blackwell_g7e, blackwell_stravinsky, l40s, figures}`; REVIEWER_NOTE/REPLY.md
  left out. Home paths, Slurm account and shell prompts redacted (stated in
  its README). New README (paper claim → script → results file), FREEZE.md
  with the final gate status, and `experiments/no_composite.patch` (67299).
  **Ray: no mention of Claude/Anthropic anywhere in that repo** (checked: none).
- **Open before publishing it:** (1) the `libmds` tables say "© 2026 UTEP,
  contributor Christoph Lauter, All rights reserved": Lauter/UTEP must allow
  the release, and the repo needs a top-level LICENSE (Ray's choice); (2) make it
  public / archive on Zenodo when Ray decides. The paper (`paper/`, now
  gitignored) is never pushed to either repo (Ray: it was only for context).
- **Dev repo tidied:** everything not used by the paper went to `archive/`:
  `git mv` for tracked files (`python/ double_single_ray/ blackscholes/`, old
  `*_results.txt`, `submit_l40s.sh`, 19 dev-only `tests/` scripts incl.
  `run_purification.sh`, `run_emu.sh`, `run_fma_bound.sh`, `run_cmd.sh`,
  `check_normalized.py`), plain `mv` (gitignored) for the 119 pre-freeze
  results, old `logs/`, the AWS tarballs and `double-single-libm-main/`. `NaN`
  (empty) deleted. Commands in §3/§5 that name an archived script now need
  `archive/tests/…`.

**26 Nov (night), reviewer asked for figure data:** Fig 1 = full frozen L40S
matmul sweep 512–8192 (native/ds/emu default/eager); Fig 2 = probe per-iterate
times (P_0,1,3,6,12,24, P2_24 + normal baseline), H100 67297 + G7e, n 2116/4096.
Reply + CSVs in `results/reviewer_figures/` (all 108 values script-checked
against the source files). Flagged: L40S mem column reads 12 MB for every
backend (doesn't capture emu workspace, don't plot it); H100 Fig 2 must use the
eager column (default never emulates there).

**G7e results, checked 26 Nov (night).** Tarball `aws_g7e_results.tar.gz`
(17:12). All 5 jobs exit 0, header `frozen : YES, tag pasc27-freeze2 (5e1a866),
clean tree`, `[frozen] all passed (gate purif accuracy bs gauss emu fma)`.
Gate: everything OK except 4 Nsight steps = `ERR_NVGPUCTRPERM` (expected).
Host: g7e.2xlarge us-east-2c, driver 595.91.07 (Stravinsky 610.43.02),
Xeon 8559C 8 vCPU, FP32:FP64 64:1. gpulogs: no thermal/HW slowdown in any job;
SW power cap on <1% of loaded samples (job 1: 41/4960), SM median 2362 MHz.
Filed in `results/aws_g7e/` (tarball's 9 byte-identical copies of H100/Stravinsky
files left out). FREEZE.md row added.
- **(a) 5% rule vs Stravinsky (1946; purif vs 1854):** every GPU-bound timing
  agrees within 0–4% (purif n=2116/4096 all rows, matmul native/ds 4096 & 8192,
  emu 8192, Gauss m=4096, Gauss m=64 f64). **Rule exceeded** wherever the time
  is short: G7e faster by a near-constant **0.5–1.4 ms per timed call** at every
  size (BS 1K–1M −70…−92%, BS/variants/fma 16M −21…−31%, 67M −8…−12%; matmul
  512–2048 −12…−77%, emu 4096 −13%; Gauss m=64 DS −7%, f32 rows; purif 1024 DS
  −5.8%). Additive, size-independent → the Stravinsky per-call floor (§3
  "Overhead floors", 0.5–0.9 ms), not GPU speed; G7e BS 1K = 0.061 ms, i.e. no
  floor. Not CPU/driver/power on the GPU side (gpulogs clean). **Consequence for
  the paper:** ratios move where the floor was in the denominator: BS f64/DS 16M
  1.57→1.74, 67M 1.70→1.78, 1M 1.41→2.05 (now usable); emu/native 4096
  9.21→10.30; 2048 4.37→6.04; Gauss m=64 DS 2.02→2.09. GPU-bound ratios
  unchanged (purif DS 4096 4.01→3.92, auto 2.92→2.92).
- **New rows:** matmul 12288: native 2094.8 / ds 551.6 / emu 120.5 ms (17.4×);
  16384: 4962.2 / 1305.7 / 287.2 ms (17.3×), emu workspace 6.7 GB.
- **Rectangular crossovers reproduce the pre-freeze rule:** Gram: emu default
  declines every shape (err 0 = native); DS kernel best for d ≤ 128 (forced emu
  ties/wins only at d=256, n ≥ 4096). Final: DS kernel wins m ≤ 256 (n=8192
  6.67 vs 9.28 ms; n=16384 24.8 vs 35.4), emu wins m ≥ 512.
- **XLA probe (Blackwell):** NO-GO, same as H100. XLA 4096 = 78.2 ms (all
  "emu" configs = a different native cuBLAS algorithm, err 9.6e-16, not
  emulated) vs our emu 7.6 ms. Replaces the "80.4 vs 8.4 ms" placeholder.
- **Emu-vs-data probe (default strategy):** emulation taken for dense iterates
  (normal 4096: 7.19 ms, 1316 MB); for P_0, P_1, P_3, sparse ±1, banded and
  spread 10^-16 the emulated call costs 89 ms at 4096 (13.2 ms at 2116) —
  12.4× the normal case and ~14% SLOWER than native (78.2), workspace still
  1316 MB. P_6 onward back to 8.5–9.0 ms. Reviewer's guess half right: not
  declined, but a slow path on the sparse/wide-range early iterates. Plausibly
  why purif DS+emu (1346) is slower than DS (1000) at 4096: 6 slow matmuls ≈
  0.5 s. Not yet verified per iterate.
- **Exact reference:** per-op, binned, BS by stage: bitwise identical to H100
  66611/66616.
- **Purif eager:** same as default (4096 DS auto 1344.8 vs 1346.5 ms).

Ray started an AWS G7e (RTX PRO 6000 Blackwell Server Edition, dedicated
single GPU) with his own runner script (not in the repo; it writes a status
file naming each job's `*_gpulog` file, and pulls `main` right before job 3,
~1.5–2 h in). Jobs, in order, one at a time:

| # | checkout | DS_JOB_SCRIPT | extra env | for the paper |
|---|---|---|---|---|
| 0 | — | (host) | — | `nvidia-smi`, `-q -d CLOCK,POWER,PERFORMANCE,ECC`, FP32:FP64 one-liner (expect 64), `lscpu`, instance/AMI/zone |
| 1 | `pasc27-freeze2` | `tests/run_frozen.sh` | `DS_EMU_SIZES="512 1024 1536 2048 3072 4096 8192 12288 16384"`, `DS_VARIANT_SIZES="1048576,16777216,67108864"` | all frozen sections; 5% comparison; matmul rows 12288/16384; 1M BS if the per-call floor is gone |
| 2 | `pasc27-freeze2` | `tests/run_gauss.sh` | `GAUSS_SECTIONS="gram final" GAUSS_GRAM_N="2048 4096 8192" GAUSS_GRAM_D="16 64 128 256" GAUSS_FINAL_N="8192 16384" GAUSS_FINAL_M="64 128 256 512 1024 2048"` | rectangular crossovers (Gram d ≤ 128, final m ≤ 256) |
| 3 | `main` | `tests/run_blackwell_remaining.sh` | — | XLA probe (80.4 vs 8.4 ms) + emu-vs-data probe, default strategy, per-iterate err (+ MB if pushed) |
| 4 | `main` | `tests/run_exact_ref.sh` | — | per-op + BS vs 50-digit reference on Blackwell |
| 5 | `main` | `tests/run_purif_eager.sh` (optional) | — | whole loop under eager; rename output (no GPU in name) |

Gate's 4 Nsight steps fail on AWS (`ERR_NVGPUCTRPERM`), expected. Job 1 header
must read `frozen : YES, tag pasc27-freeze2`. Results come back as a tarball
(`results/ logs/output/ aws_g7e/`), like `aws_l40s_results*.tar.gz`.

**DONE, pushed: H100 job 67297** (passed; default declines every matrix on H100, MB = native 68; eager 1318 MB at 4096 / 486 at 2116 for every matrix, matches sweep 1316) = `run_probe_emu.sh` testing the new
`MB` column in `tests/probe_emu_data.py` (uncommitted when submitted;
fresh process per matrix, cudaMemGetInfo delta, prealloc off, platform
allocator; native/emu/emu-eager; `DS_PROBE_MEM=0` skips). **Push it to `main`
only if 67297 passes AND before the G7e job 3 pulls**; otherwise leave `main`
alone (job 3 then runs without MB). Output
`results/probe_emu_NVIDIA-H100-80GB-HBM3_67297.txt`.

**When the G7e tarball arrives:** (a) apply the 5% acceptance rule to every
timing vs Stravinsky (1946 for accuracy/bs/gauss/emu/fma, 1854 for purif)
BEFORE choosing a source; >5% → find cause (CPU, driver, power limit, ECC)
first; (b) check each job's gpulog for throttling; (c) add the G7e row to
FREEZE.md (driver; Stravinsky 610.43.02); (d) write up for the reviewer in Ray's
voice — reviewer replaces Blackwell numbers in `main-reframed.tex` and
`main-acm.tex` in one pass (4 tables, ~12 sentences). Instruction counts stay
from the Stravinsky gate (one sentence). "~90% DRAM throughput" → mark as a
development measurement. Still open elsewhere: L40S FP32:FP64 ratio (one-liner
on the g6e), L40S results not yet sent to the reviewer.

**Pipeline verification (for the paper's listing), 26 Nov:** pipeline string
at `pasc27-freeze2` (`5e1a866`) = `ds_pjrt_plugin.cpp:232-233`; `pjrt_plugin/`
and `stablehlo_pass/` identical between the tag and `main`. Evidence that the
composite step works: frozen H100 65170 check_fallback: erf DS err 2.08e-14
(f64 2.2e-16, f32 2.2e-7) under DS_STRICT=1 with no unsupported ops; gate
strict mode 6/6. Without the composite step erf would degrade to f32.

**Reviewer, 26 Nov:** pipeline listing in both main-acm.tex and main-reframed.tex;
2 placeholders left (XLA re-measure, Blackwell probe → G7e). Dropped my
counterfactual "without the composite step erf drops to f32 (2.2e-7)": not
measured at the tag, and it contradicts the fallback semantics (unsupported op
reads the original f64 value; DsTransformPass.cpp:1852-1859). The "reverts to
f32" wording in the pass header (line 42) and plugin comment
(ds_pjrt_plugin.cpp:224-228) is stale; that is where it came from. Reviewer's
test → **H100 job 67299**: worktree `../ds_nocomposite` at the tag with only
`stablehlo-legalize-composite-to-call` removed (uncommitted experiment),
`nocomp_check.sh` = check_fallback.py with DS_WARN_UNSUPPORTED=1 →
`../ds_nocomposite/results/nocomposite_67299.txt`. erf err ~2e-16 → fallback
claim holds; ~2e-7 → tell reviewer to qualify it. **RESULT (67299):** erf DS err 2.17e-16 = f64 err exactly (f32 2.2e-7): the unhandled `stablehlo.composite` falls back to native f64 like any unsupported op; DS_WARN_UNSUPPORTED names it; DS_STRICT=1 aborts (-6). Fallback claim holds, no exception. Saved as `results/nocomposite_NVIDIA-H100-80GB-HBM3_67299.txt`; worktree removed. After the paper: fix the stale 'reverts to f32' comments (pass header line 42, plugin 224-228; new tag).

**One-liner for the FP32:FP64 ratio (host, no container):**
`python3 -c 'import ctypes as C;c=C.CDLL("libcuda.so.1");c.cuInit(0);d=C.c_int();c.cuDeviceGet(C.byref(d),0);v=C.c_int();c.cuDeviceGetAttribute(C.byref(v),87,d);print(v.value)'`

**26 Nov, FP32:FP64 ratio for the draft sentence:** queried on punakha H100
(srun on dgx, CUDA driver API cuDeviceGetAttribute 87 =
SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO, driver 13020): **2:1**. Blackwell
64:1 is from handoff_history.md:507 (no results file). L40S never queried; not
in either aws_l40s tarball. No *gemm-baseline* file exists in results/ for any
GPU; the ratio is not part of run_frozen.sh.

**26 Nov, last three paper items:** (1) pipeline listing = 
`pjrt_plugin/ds_pjrt_plugin.cpp:232-233`, unchanged since `pasc27-freeze`.
(2) "through XLA gains nothing" re-measured in the frozen image: new
`tests/run_xla_emu_frozen.sh` runs `probe_xla_emulation.py` with JAX pointed
at the image's real CUDA plugin (stock XLA, no DS pass, no pip venv). H100
job 67287 → `results/xla_emu_frozen_NVIDIA-H100-80GB-HBM3_67287.txt`: NO-GO,
all 4 emu configs bitwise identical to native at 2048/4096, 0.99–1.04×
(XLA uses `__cublas$lt$matmul` even in the "triton" config here; the
"plugin configuration error" lines are JAX's discovery of the renamed module,
harmless). (3) Blackwell: new `tests/run_blackwell_remaining.sh` = (2) + 
`run_probe_emu.sh` (with the sparsity cases) in one Stravinsky job; Ray runs it.

**26 Nov, reviewer decision: Blackwell timings move to AWS G7e (option 1).**
Acceptance rule fixed before looking: G7e within ~5% of Stravinsky →
replaces it everywhere; more → stop and find the cause (CPU, driver, power
limit). Record driver (Stravinsky 610.43.02). Instruction counts stay from
Stravinsky (one sentence). Additions on the G7e: matmul sweep + 12288, 16384;
re-measure the rectangular crossovers (Gram d ≤ 128 / final m ≤ 256, from
pre-freeze `gauss_rule_stravinsky.out`) = bench_gauss `gram final` sections,
not in run_frozen; XLA figures (80.4 vs 8.4 ms at 4096); probe under the
default strategy with error and workspace per iterate (reviewer's guess:
default declines some sparse iterates → throttled DGEMM). Purification and
Gaussian emu-alone rows are already in run_frozen. "~90% DRAM throughput"
was DS_AB_NCU pre-freeze; the frozen gate measures instruction counts only, so it
can't confirm it → mark as development measurement unless re-run on Stravinsky.
Reviewer edits main-reframed.tex and main-acm.tex in one pass when results land.

**Sent to the reviewer (25 Nov, in Ray's voice), now in the draft:** the
Blackwell four-way purification table (job 1); the frozen backend-sweep rows
512–8192 (times from 1946, memory from 2049); the emulation strategy check
(no per-call flag; "emulated" = error below plain DGEMM + workspace allocated
+ speedup, all three together; emulated at every timed shape the rule
selects; boundary shapes K = 512 / N = 512 checked structurally only; the H100
default strategy declines at every size); Nsight instruction counts (BS FP64
165 → 11 per option, FFMA 0; Gaussian FP64 99 → 0.04 per entry, the 240 FFMA
per entry all inside matmul-library kernels, 0 in XLA elementwise); and the
answers below.

Reviewer's questions and the answers given:
- **Black-Scholes reference:** the 1.2e-11 (f64) and 2.6e-10 (DS) are vs a
  NumPy f64 evaluation of the same kernel, not an exact reference. The draft
  now says so. The 50-digit version is `tests/diag_bs_floor.py` (in the
  frozen tag, never run before), at 1K, 64K and 1M; 16M is out of reach
  with a Python `decimal` reference.
- **exp 1.2e-14:** `check_fallback.py` covers only x in [−3, 3] (4097
  points). The binned rows (x in [−87, 88], [80, 88.7], [−87.3, −60]) come
  from `tests/diag_ds_ops_mp.py` (in the tag, never run before).
- **log 1.5e-12:** relative error on [0.1, 4], inflated near x = 1. Agreed
  with the reviewer: report relative error away from 1 (the random set of
  `diag_ds_ops_mp.py`) and describe near-1 behaviour in a sentence. No
  script change.
- **Per-op add/mul/div with sample size and input ranges:** the frozen run
  has only `diag_f64_ops.py` (n = 4096, x, y ~ U[0.5, 3], seed 7, vs NumPy
  f64: add 5.6e-15, mul 9.1e-15, div 2.6e-14). The 50-digit rows (~1M per op,
  exponents [−30, 30] add / [−60, 60] mul, div, plus edge sets) come from
  `diag_ds_ops_mp.py`. H100 numbers apply to the Blackwell: the per-op tables
  of the two GPUs are identical digit for digit (only `sum` differs,
  reduction order), since neither contracts elementwise f32 ops into FMA.

**Reviewer's new finding (25 Nov): emulation is ~3× slower inside
purification than in the sweep.** Sweep at 4096: 8.7 ms per emulated product
→ 50 products ≈ 0.44 s, but purification with emulation takes 1.35 s. The DS
kernel has no gap (21 ms × 50 ≈ 1.05 s vs 0.99 s). So on purification the DS
kernel beats emulation by 1.27–1.37×, and `auto` picks the slower backend
from n = 2116 up. Reviewer's hypothesis: cuBLAS emulation cost depends on
the data (number of slices from the exponent spread; a density matrix spans
many orders of magnitude, a standard-normal matrix doesn't). cuBLAS's
default FP64 emulation uses dynamic mantissa control, so this is plausible.
The draft carries it as an open observation with a TBD for the cause, plus a
clause that the rule was tuned on random matrices. Native f64 elementwise is
not the cause: "DS native" purification is 0.99–1.00× f64.

**Running on punakha (H100), submitted 25 Nov ~06:30 UTC:**

| job | script (new, untracked; pass code unchanged, HEAD = tag) | output | answers |
|---|---|---|---|
| 66611 | `tests/run_exact_ref.sh` → `diag_ds_ops_mp.py`, `diag_bs_floor.py 1024 65536`, then `1048576` | `results/exactref_NVIDIA-H100-80GB-HBM3_66611.txt`, log `logs/output/ds_66611.out` | per-op rows, exp binned, log away from 1, BS vs 50-digit |
| 66612 | `tests/run_probe_emu.sh` → `tests/probe_emu_data.py` (L = 46, 64) | `results/probe_emu_NVIDIA-H100-80GB-HBM3_66612.txt`, log `logs/output/ds_66612.out` | the reviewer's emulation test |

66612 waits for 66611 (the account is limited to one GPU at a time).
`probe_emu_data.py` times one X @ X per backend (native, emu default, emu
eager, DS kernel) on real purification iterates P_k (k = 0, 1, 3, 6, 12, 24)
and P²_24, against standard-normal, uniform, normal × 10^U(−s, 0) for
s = 4, 8, 16, and P_24 with zeros → ±1e-300. It prints the zero share and the
log10 spread of |entries| per matrix, and an emu/normal time ratio. **On the
H100 the default strategy never emulates, so the eager column is the test
there.** The paper's number has to come from the Blackwell: after the H100
result, Ray copies `tests/probe_emu_data.py` and `tests/run_probe_emu.sh` to
Stravinsky (paste; no scp) and runs
`DS_JOB_SCRIPT=tests/run_probe_emu.sh setsid nohup bash submit_blackwell.sh > logs/output/probe_emu_stravinsky.out 2>&1 < /dev/null &`.

**Results so far (25 Nov, H100):**

- **66612 probe (eager column; the default strategy never emulates on the
  H100):** emulation cost does depend on the data, but less than 3×. Per
  product vs standard normal, eager: n = 2116 iterates 1.16–1.28×; n = 4096
  iterates 1.28–1.76× (P_0, P_1, P_3 = 1.76×, P_6 1.35×, P_12/P_24/P²_24
  1.28×); normal × 10^U(−16, 0) 1.77×, × 10^U(−8, 0) 1.21×. Not just spread:
  P_0 (99.9% zeros, nonzero spread 0.8 decades) is also 1.76×; zeros → 1e-300
  changes nothing. Estimate for 50 products at 4096 ≈ 50 × ~4.1 ms ≈ 0.2 s
  on the H100. If Blackwell scales the same, 8.7 ms × ~1.3–1.8 × 50 ≈
  0.57–0.78 s, against the 1.35 s measured: data explains part of the gap, not
  all of it. DS kernel and native show no data dependence.
- **66615 (submitted):** `tests/run_purif_eager.sh` = `bench_purification.py
  46 64` with `CUBLAS_EMULATION_STRATEGY=eager` on the H100 →
  `results/purif_eager_66615.txt`. Compare the whole-loop "emu alone" time
  with ~50 × the probe's per-product time: a gap there means something in the
  loop itself (not the data) costs extra.
- **66611 exact reference:** per-op (units: DS 2^-49 ≈ 1.78e-15, f64 2^-53):
  add max 3.3 units (5.8e-15), exact under cancellation; mul/div at the large
  end ≤ 2.9 / 13.8 units; sqrt large end ≤ 5.3; exp tiny |x| 2.0, exp x in
  [80, 88.7] max 67 units (1.2e-13), median 16; log at f32 limits 3.0, log
  random p99.9 4.2 units, max 400 at x = 1.005 (near 1); log near 1 max 1408
  units relative (2.5e-12) at x = 1.0021, i.e. ~5e-15 absolute. **But** mul,
  div, sqrt and exp have maxima of 1e5–3e7 units (up to 5.6e-8) wherever the
  exact result is below ~1e-30: the DS low word goes subnormal (known small-end
  limit). The random sets mix these in, so the paper needs rows binned by
  result size → **66616 (submitted):** `tests/diag_ds_ops_binned.py` (new;
  imports `diag_ds_ops_mp.py`, same seed and inputs; bins by |result| decade,
  log by |x − 1| with absolute error) via `tests/run_ops_binned.sh` →
  `results/ops_binned_NVIDIA-H100-80GB-HBM3_66616.txt`.
- **66611 Black-Scholes vs 50-digit reference** (max relative price error,
  prices > 1e-3): 1K DS 3.9e-11 / f64 6.9e-12; 64K DS 1.8e-10 / f64 1.1e-11;
  1M DS 2.4e-10 / f64 1.7e-11. Against NumPy f64 (frozen table) f64 looked like
  2.3e-14 at 1K and 4.6e-13 at 64K: NumPy shares f64's cancellation, so it
  hid it. Against the exact reference both are limited by the formula's
  cancellation (price = S N(d1) − K e^{−rT} N(d2)): median error / (cancellation
  factor × unit) = 1.2 for DS, and DS/f64 ≈ 14–16× at 64K/1M = the unit ratio
  (16). The `nprime_d1` row (relative error 1.0 for both DS and f64) is the far
  tail underflowing to 0, same artifact as `cndf(d1)` above.

- **66615 (done) purification, eager emulation, H100:** emu alone 213.6 ms
  at n = 4096, 46.0 ms at 2116; f64 130.8 / 22.5 ms. 50 products at the
  probe's per-iterate times (5.18 ms for the first iterates, 3.77 ms
  converged) + elementwise ≈ 205–212 ms → **on the H100 the loop adds nothing;
  the per-iterate (data-dependent) product time explains the whole loop.**
  Against 50 × the normal-matrix time (2.95 ms → 147 ms) the in-loop gap is
  1.45× on the H100, against 3.1× on the Blackwell (1350 / 436 ms). Mechanism
  confirmed (data-dependent slicing); the Blackwell size of it still needs the
  probe on Stravinsky (vLLM was holding 81 GB / 100% at 13:20 UTC).
- **66616 (done) binned per-op** (`results/ops_binned_NVIDIA-H100-80GB-HBM3_66616.txt`).
  Where every value stays ≥ 1e-30, max relative error: add 5.8e-15 (3.3
  units; exact under cancellation), mul 5.9e-15 (3.3), div 3.1e-14 (17.2),
  sqrt 1.1e-14 (6.3), exp 1.2e-13 at the range ends (70 units; |result| in
  [1e-10, 1e10] 3.8e-14; tiny |x| 3.5e-15), log 9.3e-15 for |x − 1| ≥ 0.5.
  log near 1: absolute error ≤ 6.6e-15 everywhere (f64 5.6e-17); relative
  worst 2.5e-12 in the |x − 1| in [1e-3, 0.06) bin, ~2e-14 closer to 1. f64
  ≤ 1.0 unit everywhere (exp, log ≤ 1.23). **Below 1e-30** (result, or for
  sqrt the input): mul 1.9e-9, div 7.4e-10, sqrt 1.3e-9, exp 5.6e-8 (x < −69)
  — the low word goes subnormal; the paper needs this as the format's small-end
  range limit (~2e-31), with these numbers.

- **Reviewer's reply (25 Nov, afternoon):** draft now has the per-op table
  from 66611/66616, BS exact-reference rows (1K/64K/1M; 16M stays "vs NumPy
  f64"), usable range ~2e-31 to 3.4e38 in limitations, emulation-in-purification
  as "data dependence real, cause not identified; Blackwell 3.1× open". Divide:
  table keeps 3.1e-14 (17 units); the older 1.9e-14 sweep figure was removed.
  Corrections: BS DS/f64 max-error ratio is 5.7× at 1K (3.9e-11 / 6.9e-12),
  16.4× at 64K, 14.1× at 1M; the "14–16×" holds from 64K up only (my earlier
  message said it unqualified). Spread is not the mechanism (P_0: < 1 decade,
  still 1.76×). Note in 66612: P_0, P_1, P_3 and normal × 10^U(−16, 0) all sit
  at 5.18 ms eager at n = 4096, which looks like a ceiling, not a cost growing
  with spread. Reviewer recommends: report `auto` as is, purification as the
  documented case where it picks the slower backend (the more accurate one), and mention
  the speed/accuracy flags in a sentence (wording only; code stays frozen).
  Offers to fill abstract/conclusion from Blackwell + H100 now, leaving L40S
  as the single placeholder. 19 TBDs left.
- **66619 (submitted 25 Nov):** `probe_emu_data.py` with the reviewer's
  sparsity cases added: ±1 at P_0's density (5 per row) in random positions,
  normal values at the same positions, a ±1 band of width 5, and P_0's own
  pattern with ±1 → `results/probe_emu_NVIDIA-H100-80GB-HBM3_66619.txt`. If the
  sparse/banded ±1 cases reach ~1.76× eager, sparsity (row/column scaling)
  is the trigger, not the values. Blackwell needs the updated
  `probe_emu_data.py`, not the 66612 version.
- **66619 (done, not yet sent to reviewer):** at n = 4096 eager, every
  99.9%-zero case sits at the same ~5.17–5.20 ms = 1.78× normal: sparse ±1
  (random positions), sparse normal, banded ±1, P_0 pattern ±1 — same as P_0,
  P_1, P_3 and normal × 10^U(−16, 0). Matrices with only ±1 and 0 (spread 0)
  are as slow as the widest spread. → **Zeros/sparsity trigger the slow path,
  not the nonzero values**; 5.2 ms is a ceiling (max slice count), and dense
  iterates P_6+ sit between (1.28–1.36×). Default strategy, native and DS
  kernel: no data dependence. Careful wording: sparsity alone is *enough* to
  hit the ceiling (dense normal × 10^U(−16, 0) hits it too), so "zeros are
  sufficient", not "zeros are the only trigger". n = 2116: same picture,
  ceiling 1.26–1.28×. Reply drafted for the reviewer 25 Nov (Ray's voice).

- **L40S frozen run (done 26 Nov 04:17–05:03 UTC, AWS g6e.2xlarge, driver
  595.91.07, all sections passed; results in `results/aws_l40s/`).** Ray
  copied it here 25 Nov evening (local time). **Nsight cannot be used on
  that system:** the 4 ncu steps fail with `ERR_NVGPUCTRPERM` (no access to GPU
  performance counters on the instance); the gate counts them as failures but
  the section still reports OK. Paper: instruction counts are H100/Blackwell
  only; say so for the L40S. Everything else ran. Headline numbers:
  gate strict 6/6, baseline bitwise 1.000×. Black-Scholes (vs NumPy f64)
  16M DS 1.19× f64 (DS 2.6e-10, f64 1.2e-11, f32 9.8e-3), 1M 2.23×. FMA
  stand-in DS/DS+FMA* 1.15 / 1.13 / 0.97× at 1M/16M/64M. Purification f64/run:
  DS kernel 3.46 / 3.54 / 3.34× at n = 1024/2116/4096; `auto` 3.47 / 2.37 /
  2.69× — **same pattern as the Blackwell: from n = 2116 `auto` picks
  emulation and the DS kernel is faster** (1.49× / 1.24× over auto). Matmul
  sweep: DS kernel beats emulation up to n = 4096 (35.8 vs 45.3 ms), emulation
  wins only at 8192 (204.5 vs 315.4 ms); so the cut-off (MNK)^(1/3) ≥ 1536
  tuned on the Blackwell is too low for the L40S (crossover between 4096 and
  8192) — a sentence in the paper, code stays frozen. Gaussian n = 16384:
  m = 64 auto 1.96×; m = 4096 auto (emu final) 6.47×, DS kernel only 4.47×
  (here the rule's choice is right). Not yet sent to the reviewer.

**Next steps, in order:** (0) DONE 25 Nov: reviewer write-up of 66611/66615/66616
sent in Ray's voice (see chat); then (1) Blackwell emulation probe (Ray, when
vLLM leaves); (1b) when 66611 finishes, send the reviewer the
per-op rows, exp bins, log away from 1, and BS vs the 50-digit reference
(1K/64K/1M); (2) when 66612 finishes, report whether iterates are ~3× slower
than normal matrices under eager emulation, and get the Blackwell run; (3)
if confirmed, the finding is "emulation speedups measured on random matrices
overstate a real workload", and the `auto` rule's choice on purification
needs a sentence (or a rule change — Ray's call, it would mean a new tag);
(4) write the H100 control (65170) tables into §5; (5) L40S.

**Waiting for:**

| what | where | status | then |
|---|---|---|---|
| **H100 job 66619** (sparsity probe; 66611/12/15/16 done) | punakha | done, result to send | send result to reviewer; then Blackwell probe with the same script |
| **L40S** | AWS g6e.2xlarge | **done 26 Nov**, results in `results/aws_l40s/`; FREEZE.md updated; no Nsight there | send to reviewer (fills the L40S placeholder); make sure the instance is stopped |
| Reviewer | — | 22 TBDs: the 66611 results, the emulation test, L40S, hardware citations, abstract and conclusion numbers | send results as they land; Ray does citations and length |

**Blackwell commands** (Ray; one job at a time; kept for reruns — these produced the files above):

```bash
git fetch --tags && git checkout pasc27-freeze2 && FROZEN_SECTIONS="gate purif" DS_JOB_SCRIPT=tests/run_frozen.sh \
    setsid nohup bash submit_blackwell.sh > logs/output/frozen1_stravinsky.out 2>&1 < /dev/null &
# after job 1 finished:
FROZEN_SECTIONS="accuracy bs gauss emu fma" DS_JOB_SCRIPT=tests/run_frozen.sh \
    setsid nohup bash submit_blackwell.sh > logs/output/frozen2_stravinsky.out 2>&1 < /dev/null &
grep -E "^frozen|\[frozen\]" logs/output/frozen1_stravinsky.out    # status
```

First line of each results file must read `frozen   : YES, tag pasc27-freeze2`;
check the GPU-process list at the end of the log (only `/usr/bin/python3` is ours).

**Open, not blocking:** GPU-busy guard / "emulated?" column / per-process
memory column (offered, unanswered); whether the Gaussian workload needs erfc
(it doesn't use it; erfc is supported anyway). FMA-based two_prod: JAX now
has `lax.fma` → `stablehlo.fma`, but the pass is pinned to StableHLO 1.16.3,
which lacks it; future work (pass upgrade + bit-exact fusion test), bounded
by the FMA stand-in, not before the deadline.

### 0.1 What was done on 2026-11-22

1. **Blackwell matmul head-to-head finished, 512–20480** (§5.9). Emulation
   reaches ~17× native f64 at 12288–20480; the DS kernel levels off at
   3.7–3.9× from 4096; threshold 1536 confirmed. Two runs were contaminated
   and discarded (another user's Trilinos/nccl-tests jobs; our own overlapping
   jobs overnight). The full table was sent to the reviewer.
2. **Gaussian-kernel coverage probe** (`tests/check_gauss_coverage.py`,
   `tests/run_gauss_probe.sh`, H100 jobs 65057/65059/65063). Only gap:
   `stablehlo.transpose` (JAX lowers `x @ y.T` as transpose + plain dot), so
   strict mode rejected the workload and lenient mode ran everything after the
   Gram product as native f64 (output matched f64 exactly — the reviewer wants
   this as the strict-mode example in the paper). **Fixed:** transpose and
   reshape now apply the same op to hi and lo (commit `6a8c721`). All 4
   formulations pass `DS_STRICT=1`; full regression passes.
3. **`DS_MATMUL=emu-eager`** (commit `eb26c1d`): every plain f64 matmul to
   `emu_dgemm` with `emulate = 2`, i.e. cuBLAS's eager strategy set on that
   call's own handle (`cublasSetEmulationStrategy`), so cuBLAS can't decline a
   size. Verified on the H100, where the default heuristic declines every size:
   eager n = 512 differs from plain DGEMM (5.4e-16 vs 7.2e-16).
   `test_emu_gemm.py` checks it. The reviewer asked for this flag.
4. **Gaussian-kernel benchmark** (`tests/bench_gauss.py`, `tests/run_gauss.sh`,
   H100 job 65071): accuracy on clustered points, sizing, timing, rectangular
   Gram threshold. Results in §5.10.
5. **Corrections given to the reviewer:** the H100 "DS + emu" Gaussian row
   was native cuBLAS DGEMM, not emulation (H100 declines); and on close pairs
   the Gram backend changes the error only ~2× — most DS error comes from
   the elementwise part (norms), not from the Gram product as the reviewer
   had assumed.

6. **Shape-aware `auto` rule** (`428a664`): emu only if (MNK)^(1/3) ≥ 1536,
   K ≥ 256, M, N ≥ 512, eager strategy; re-timed on the Blackwell, best in 9/9
   Gaussian shapes, beats emulation alone by 1.06–2.04× (§5.10).
7. **erfc fixed, `auto` default, gate built** (`f708895`); gate on the H100
   (65127, 65136) passed incl. the bypass-baseline recheck (bitwise, 0.994×)
   and FFMA = 0 in XLA elementwise kernels (§5.11). Reviewer wrote the counts
   into the draft ("contract with the optimizer").
8. **Freeze** (`cad21bd` → tag moved to `d3453d3`), `FREEZE.md`, image pinned
   by digest in all submit scripts, `tests/run_frozen.sh`.

### 0.2 (done) Freeze steps

Tagged; frozen runs are listed in §0.0. Reviewer's order: Blackwell gate
(incl. baseline) → Blackwell accuracy → Blackwell timings (purification
first) → H100 control → L40S.

### 0.3 Pre-freeze to-do (all code items done)

| # | item | status |
|---|---|---|
| 1 | Choose Gaussian shapes | ✅ n = 16384, m = 64 and m = 4096 (reviewer agreed) |
| 2 | Size it: elementwise share of native f64 time | ✅ Blackwell: 28–31% at m = 64 (n ≥ 8192), 9–22% at m = 256, 1–6% at m = n/4 (§5.10) |
| 3 | Rectangular threshold on the Gram product | ✅ measured, rule changed (`428a664`), re-timed: auto best in 9/9 (§5.10) |
| 4 | Force-emulation flag | ✅ `DS_MATMUL=emu-eager` |
| 5 | Fix erfc | ✅ fmuladd lowered as mul+add on the JAX side (§0) |
| 6 | `DS_MATMUL=auto` the default | ✅ (reviewer: yes) |
| 7 | Whether the Gaussian workload needs erfc | ☐ ask Ray |
| 8 | Offered, not answered: GPU-busy guard in `submit_blackwell.sh`/`submit_apptainer.sh` (now clearly useful: Stravinsky is shared); "emulated?" column in `bench_matmul_backends.py`; per-process memory column | ☐ |
| 9 | Gate script | ✅ `tests/run_gate.sh`, passes on the H100 |
| 10 | Tag the freeze | ✅ `pasc27-freeze` → `d3453d3`; frozen runs §0.0 |

Untracked junk in the repo root: cleaned up 26 Nov (see §0.1, moved to `archive/`).

---

## 1. How to work with Ray

- **Ray is the research owner and sole author of the paper.** He writes the
  pass and runs the benchmarks. His advisor is Dr. Shirley Moore. A reviewer
  sends him numbered notes on results and on the draft. Dr. Lauter is
  consulted on algorithm wording and was sent the exp data.
- **Write replies in Ray's voice.** First person ("I measured…", "my plan
  is…"), ready to paste to the reviewer or advisor. Don't address Ray as
  "you" in that text, and don't mention Claude. Put anything only Ray needs
  (commands to run, decisions for him, caveats) in a short separate
  **"Note for you"** after the forwardable part. When the text is written for
  someone else, start the message with one line naming the audience
  ("Written for: your reviewer…").
- **Report numbers as measured, with their basis.** Name the GPU, size,
  number of rounds and spread, and whether a claim is measured or reasoned.
  If an earlier statement turns out wrong, say so plainly in the next reply;
  the reviewer edits the draft from these replies. Two corrections in
  this round: "erf falls back to f32" (it doesn't), and "addition is always
  normalized" (it isn't, under cancellation).
- **Commits:** never add `Co-Authored-By: Claude` or any other attribution
  line. Commit and push only when asked or clearly part of the agreed
  workflow. Ray has generally said to go ahead with commit and push for this
  work.
- **Credentials:** never put a token or password in a command. Tell Ray
  which file to edit, and let him type the secret in an editor.
- **Don't edit a job script while a job is running it.** Bash reads scripts
  as it goes, and one run failed this way. Before telling Ray to run new pass
  code on Stravinsky, make sure it compiles: the punakha job builds it in its
  first ~5 minutes, or the Stravinsky log shows the build step.

## 2. The paper

**PASC27 (ACM PASC) full paper, due 12 December 2026.** Draft:
`main-reframed.tex`, kept by Ray and edited by the reviewer, not in this
repo; the old `paper/` directory was deleted on purpose (2026-10-04).

**Thesis:** automatic double-single (DS) arithmetic for unmodified JAX
programs gives f64-class accuracy with f32 arithmetic, and beats native f64
where f64 is expensive. The paper adds a model of when it wins, framed as
complementary to emulated DGEMM and citing the AMD study (framing approval
pending). On memory-bound GPUs, DS cost is set by the data moved between
kernels, not by arithmetic (§5.3).

**GPUs:** H100 (control: fast FP64, DS loses there), RTX PRO 6000 Blackwell
(primary throttled GPU, FP32:FP64 = 64:1), and L40S (AWS g6e instance, us-east-2, available
25 Nov). If the L40S results aren't in by 12 December, the paper
presents the Blackwell as the primary throttled GPU with complete results,
and labels the existing L40S numbers as earlier measurements from the
previous code version.

**Plan status** (Ray's checklist; ✅ done, ⏳ running, ☐ to do):

| item | status |
|---|---|
| Decide the split | ✅ mask split + renormalized multiply (§5.1) |
| Fast2Sum | ✅ in multiply and add (both default, 2026-11-22); the add is now exactly Joldeș Algorithm 6 (§5.2) |
| Mul/div range | ✅ full range at the top end (mask split). Small end unchanged (lo subnormal below ~1e-30) |
| Fallback list, strict mode, coverage | ✅ list measured (§5.4); `DS_STRICT=1` aborts on fallbacks. erfc: JAX lowers it with `vhlo.fma_v1`, apparently absent from the pass's StableHLO 1.16.3, so the compile fails (☐ confirm the error message) |
| Black-Scholes error vs exact reference, 2 sizes on Blackwell | ✅ 16M and 64M (§5.1) |
| Op counts for the FMA paragraph (were 17/product, 3,094 / 2,057) | ✅ §5.8 |
| Normalization of each op's output on the GPU | ✅ §5.2: all normalized with the defaults, except exp's exact ties |
| Emulated-DGEMM backend in the pass + emulation-alone mode | ✅ written 2026-11-22 (`DS_MATMUL`, `DS_ELEMENTWISE=0`, FFI target `emu_dgemm`; `tests/test_emu_gemm.py`, `tests/bench_matmul_backends.py`, `tests/run_emu.sh`). All tests pass on H100 and Blackwell; head-to-head in §5.9. Clean Blackwell rows 512–20480 in §5.9 |
| Gaussian-kernel workload | ⏳ coverage ✅ (transpose/reshape added), benchmark on H100 ✅ (§5.10); Blackwell run going, shape and Gram threshold to decide (§0.2) |
| Freeze: tag the commit | ☐ after the items above |
| Gate per GPU: strict-mode version log, executed FP64 and FFMA counts (Nsight), coverage | ☐ build `tests/run_gate.sh`. This XLA writes no PTX/LLVM IR with `--xla_dump_to`, so use `ncu` metrics |
| Blackwell: per-op accuracy table (binned, incl. erf; exp near x = 88 is 1.2e-13), range sweep, FMA stand-in, four-way comparison on purification + kernel workload, matmul threshold, emulation memory ≥4096² | ☐ after the freeze, except: matmul threshold ✅ (1536, §5.9) and emulation memory 1024–8192 ✅ (§5.9) |
| H100: gate, quick accuracy, Black-Scholes / purification / kernel workload as control, Nsight, whether emulation engages | partly ✅: emulation engages only in eager mode and gains ≤1.14× (§5.9); four-way purification done (job 64839, §5.9). Rest ☐ |
| L40S: driver ratio query, node overhead, gate, same as Blackwell | ☐ week of 2026-11-23. First recheck §5.1: bytes per option depend on the GPU |
| Facts for the text: fallback list (§5.4), pipeline listing and flag names (§4), hardware citations + Blackwell datasheet URL, exp data sent to Lauter | partly ✅ |

**Text points already settled** (for the reviewer's edits):
- XLA's f32 divide and sqrt are not correctly rounded (§5.5). So the GPU DS
  divide reaches ~2^-46, against ~2^-49 for the algorithm.
- The value of the DS add equals Joldeș–Muller–Popescu 2017 Algorithm 6
  exactly. The pair is identical only with the final Fast2Sum (§5.2); Lauter
  should confirm the wording.
- Contraction: the four partial products of two_prod are exact, so fusing
  one into an add can't change the result. The leading product p = a·b is
  exposed. Reasoned, not measured; exp/log match NumPy bit for bit on both
  GPUs, which is indirect evidence. The gate's FFMA count will settle it.
- Traffic headroom: 180 B per option now, 52 B for one fused kernel (§5.3).
  The 96-operand fusion bound is not the cause.

## 3. Machines and how to run

All runs use the `rcast915/ds-experiment:cuda13` image: CUDA 13.0.2,
JAX 0.12.1, pass pinned to StableHLO 1.16.3. Every job script takes
`DS_JOB_SCRIPT=tests/<script>.sh`, runs it inside the container on the repo
(bind-mounted), and writes `results/…` (untracked) plus `logs/output/…`.

| machine | GPU | access | command |
|---|---|---|---|
| punakha (this host) | H100 80GB | agent can run Slurm directly | `DS_JOB_SCRIPT=tests/X.sh sbatch --job-name=ds-X --account=punakha_partner_sdriver --partition=dgx --qos=punakha_dgx2_general --gres=gpu:1 --time=1:30:00 submit_apptainer.sh` → `logs/output/ds_<job>.out` |
| Stravinsky (UO NIC) | RTX PRO 6000 Blackwell | Ray only, over ssh, no Slurm; separate filesystem | `git pull`, then `DS_JOB_SCRIPT=tests/X.sh setsid nohup bash submit_blackwell.sh > logs/output/X_stravinsky.out 2>&1 < /dev/null &` |
| AWS g6e, us-east-2 (new L40S, 25 Nov) | L40S 48 GB | Ray only, `ssh ubuntu@<ip>` (IP changes on every start), full sudo, no Slurm, **no Nsight Compute (no GPU counter access, `ERR_NVGPUCTRPERM`)**; Deep Learning Base AMI (driver + CUDA preinstalled), 200 GB disk kept across stops. Billed per running hour to Dr. Moore's NSF ACCESS allocation via CloudBank: **stop it when done** | install Apptainer once, clone repo, then same as Stravinsky: `git checkout pasc27-freeze2 && DS_JOB_SCRIPT=tests/run_frozen.sh setsid nohup bash submit_blackwell.sh > logs/output/frozen_aws_l40s.out 2>&1 < /dev/null &` |
| Bridges-2 (PSC) | L40S | old route; source of the §5.6 "earlier" L40S numbers. Not the frozen L40S run | `sbatch --export=ALL,DS_JOB_SCRIPT=tests/X.sh submit_l40s.sh` |

- **Stravinsky:** `setsid` prints "Done" immediately; that's normal. Check
  with `pgrep -af submit_blackwell`, stop with `kill -- -<pgid>`. Ray pastes
  output back, or copies a results file into an empty file the agent creates
  under `results/`. Never run test scripts on the Stravinsky host itself (no
  MLIR or XLA headers there); always go through `submit_blackwell.sh`.
- **Overhead floors:** every call on Stravinsky costs ~0.5–0.9 ms, so only
  ≥16M Black-Scholes and ≥2048² matmul rows count. Bridges-2 nodes have had
  0.3–0.45 ms.
- **Harmless noise in every log:** `Jax plugin configuration error …
  xla_cuda13 … AssertionError` comes from the CUDA plugin that `ds_setup.sh`
  disables on purpose.
- **Host Python on punakha:** `python3.9` has NumPy (not `python3`). Run it
  without `-I`, since NumPy is in user site-packages. No JAX on the host, so
  NumPy-only work (ds_ref experiments, `hlo_kernel_io.py`) runs here, and
  anything with JAX goes through a GPU job.

**Main job scripts (`tests/`):**
- `run_full.sh` — the whole suite plus benchmarks.
- `run_prefreeze.sh` — the current checks.
- `run_variants.sh` and `bench_variants.py` — A/B of pass variants by
  environment, with HLO bytes/option and rotated-order timing.
- `run_range_check.sh`, `run_purification.sh`, `run_nsight.sh`,
  `run_fma_bound.sh`.
- `run_gauss.sh` and `bench_gauss.py` — Gaussian-kernel workload: tests,
  coverage probe, accuracy on clustered points, sizing, timing, Gram
  threshold (`GAUSS_*` env, see the docstring). `run_gauss_probe.sh` runs
  only `check_gauss_coverage.py` (+ regression with `DS_GAUSS_REGRESSION=1`).
- `run_gate.sh` — the per-GPU gate (§0, §5.11); `run_cmd.sh` — build, then
  run `$DS_CMD` (one-off diagnostics).
- `run_split_ab.sh` — two builds A/B; also has `DS_AB_HLO=1`, `DS_AB_NCU=1`
  and `DS_AB_FUSELOG=1` modes.

**Diagnostics:**
- `check_f32_div.py` — native f32 divide and sqrt against the correctly
  rounded result.
- `check_fallback.py` — which math functions are transformed or fall back.
- `check_normalized.py` — normalization of the pairs each op returns.
- `count_ds_ops.py` — op counts per primitive and for Black-Scholes.
- `hlo_kernel_io.py` — kernel inputs/outputs and bytes per element from
  optimized HLO; standard library only.

## 4. The code now

**Pipeline** (`pjrt_plugin/ds_pjrt_plugin.cpp`): JAX compile → the proxy
writes VHLO bytecode → `mlir-ds-opt` with
`vhlo-to-version{target=1.16.3}, vhlo-legalize-to-stablehlo,
func.func(stablehlo-legalize-composite-to-call), inline, func.func(ds-transform),
stablehlo-legalize-to-vhlo` → the real CUDA plugin. f64 arguments are split
with `reduce_precision` (H§11); results are recombined at return.

**Transformed:**
- add, sub, mul, div, sqrt, exp, log, negate, abs, compare, select,
  max, min, convert, constant, broadcast, transpose, reshape,
  single-input reduce (over any axes).
- erf, via `chlo.erf` expanded before the pass.
- f64 `dot_general` A[M,K]@B[K,N] → `custom_call @ds_gemm`, the DS matmul
  kernel in `cpp/ds_gemm`, registered by the plugin (H§14–15). Other dot
  forms run native f64.

**Fallback** (§5.4): an unsupported op reads the original value, whose
producers stay alive, and everything downstream also runs natively in the
program's type. Handlers never call RAUW; ops are erased only when unused.
So a fallback in an f64 program is native f64, not f32, at native-f64 cost.

**DS primitives:**
- **two_prod:** mask split (`emitSplit`, low 12 significand bits cleared),
  13 ops = 11 FP + 2 integer AND, plus 4 free bitcasts. Veltkamp was 17.
- **Multiply:** ends with Fast2Sum (default since `5803211`).
- **Add:** Joldeș Algorithm 6: three two_sums and a final Fast2Sum (default since 2026-11-22; `DS_ADD_RENORM=0` drops the Fast2Sum, A/B only).
- **Divide and sqrt:** from double-single-lib, with the dropped residual
  term restored (H§8).
- **exp and log:** ported from double-single-libm, tables in
  `stablehlo_pass/libmds/`.

**Environment flags:**

| flag | read by | effect |
|---|---|---|
| `PJRT_NAMES_AND_LIBRARY_PATHS=cuda:<plugin.so>` | JAX | load the DS proxy |
| `DS_BYPASS=1` | plugin | no transformation (native baseline) |
| `DS_STRICT=1` | plugin + pass | abort if the pass fails **or** an unsupported op consumes a DS value |
| `DS_WARN_UNSUPPORTED=1` | pass | list such ops on stderr |
| `DS_RETURN_PAIRS=1` | pass | a value returned twice comes back as raw (hi, lo). Same SSA value only; `(a*b, a*b)` is two ops and returns (hi, hi) |
| `DS_SPLIT=mask\|veltkamp\|scaled` | pass | split for A/B (default mask). veltkamp overflows above 8.3e34; scaled only in the top 0.02% below FLT_MAX |
| `DS_MUL_RENORM=0` | pass | drop the multiply's Fast2Sum (A/B only) |
| `DS_ADD_RENORM=0` | pass | drop the add's final Fast2Sum (A/B only) |
| `DS_GEMM_KERNEL=0` | plugin | don't register the DS matmul kernel |
| `DS_MATMUL=ds\|emu\|emu-eager\|cublas\|native\|auto` | pass | f64 plain-matmul backend (**default `auto`**; `emu` when `DS_ELEMENTWISE=0`): DS kernel, cuBLAS FP64 emulation via FFI `emu_dgemm` (`cpp/emu_gemm`; cuBLAS's heuristic may decline a size), emulation forced at every size (`emu-eager`: eager strategy on the call's own handle, `emulate = 2`), the same call without emulation, XLA native, or auto (emu, cuBLAS default strategy, when (MNK)^(1/3) ≥ `DS_EMU_MIN_N` = 1536 **and** K ≥ `DS_EMU_MIN_K` = 512 **and** M, N ≥ `DS_EMU_MIN_MN` = 512; else the DS kernel) |
| `DS_ELEMENTWISE=0` | pass | "emulation alone": only f64 matmuls change (to `DS_MATMUL`, default emu); everything else native f64 |
| `DS_EMU_GEMM=0` | plugin | don't register `emu_dgemm` |
| `DS_F32_MATMUL=1` | pass | old f32-accurate 4-GEMM matmul |
| `DS_FAKE_FMA_TIMING=1` | pass | FMA-cost stand-in for two_prod. **Results wrong, timing only** |
| `DS_PASS_MODE=ffi`, `DS_TEST_PASSTHROUGH=1` | plugin | debug paths |

`tests/ds_ref.py` is the NumPy reference and must match the pass: `ds_mul`
and `ds_add` renormalize by default (`renorm=False` = the A/B switches).

## 5. Results that count (current code unless stated)

### 5.1 Black-Scholes, split and renormalization (H§20)

Five rounds in rotated order per GPU, one build, f64 timed each round.
Times are median ms (ratio to Veltkamp):

| variant | Blackwell B/opt | Blackwell 16M | Blackwell 64M | H100 B/opt | H100 16M | H100 64M | rel err |
|---|---|---|---|---|---|---|---|
| Veltkamp (old code) | 204 | 3.297 | 9.411 | 196 | 2.223 | 8.763 | 3.6e-10 |
| mask, no renorm | 252 | 3.930 (1.19) | 9.315 | 172 | 2.094 (0.94) | 8.089 | 3.6e-10 |
| **mask + mul renorm (default)** | **180** | **3.088 (0.94)** | 9.406 | 212 | 2.246 (1.01) | 8.560 | **2.6e-10** |

- **Speedup over f64 on the Blackwell:** 1.56× at 16M, 1.71× at 64M (f64
  4.830 / 16.075 ms).
- **On the H100, DS loses:** f64 0.375 / 1.282 ms.
- Bytes per option depend on the GPU: they follow XLA's device-specific
  fusion cost model, not op counts. That makes them fragile, so recheck any
  change to emitted code with `bench_variants.py` on both GPUs.

### 5.2 Normalization (GPU, H100, 1M inputs per case, `check_normalized.py`; NumPy agrees)

A pair is normalized when hi == RN(hi + lo).
- **Add as emitted:** 0 failures on random inputs, but **3.0% under
  near-cancellation**, with |lo| up to 0.69 ulp(hi). Its value equals
  Joldeș Algorithm 6 exactly in 800k cases; with `DS_ADD_RENORM=1` the pair
  matches Algorithm 6 too.
- **Multiply:** 24% unnormalized without renormalization, 0 with it.
  Unnormalized products made the hi-first compare (`emitDsCompare`)
  misorder 1.35% of close pairs.
- **Divide, sqrt, log:** 0.
- **exp:** 0.19% exact ties (|lo| = ulp/2 exactly), which are harmless.
- **Add renormalization's cost** (Black-Scholes, 5 rotated rounds): Blackwell
  16M +1.7% (3.144 vs 3.090 ms; 1.50× vs 1.53× over f64), 64M +0.3%, 180
  B/option either way; H100 16M −2.8% (212 → 188 B/option). Adopted.

### 5.3 Why the speed is what it is (Blackwell, H§19)

- **The cost is memory traffic, not registers.** Nsight shows no spills, and
  all three kernels run at ~90% DRAM throughput. DS Black-Scholes is cut into
  3 kernels whose input/output traffic is 180–252 B per option, against
  52 B for one fused kernel.
- **The GPU-time ratio follows bytes moved** (1.22 vs 1.24).
- **The cuts aren't the 96-operand fusion bound** (it refused 0 merges);
  they come from XLA's cost model, which this XLA doesn't log.
- **Not pursued before the deadline.** In the paper it's future work, with
  ~3.5× of headroom in traffic.

### 5.4 Math functions (H100, f64 inputs, exact reference, `check_fallback.py`)

- **Transformed:** erf 2.1e-14, exp 1.2e-14, sqrt 7.2e-15, log (use
  absolute error near x = 1).
- **Fallback to native f64:** log1p, expm1, tanh, sin, cos, pow, rsqrt.
  Their error equals f64's exactly, and strict mode aborts on them.
- **erfc:** transformed since 2026-11-22 (JAX-side fmuladd lowering, §0):
  DS 2.46e-14, f64 6.5e-16, f32 3.3e-7; strict OK.

### 5.5 Native f32 primitives (H100, vs the correctly rounded result = f64 result rounded once)

- **Divide:** 29.7% of results off by 1 ulp, 0.09% by 2.
- **Sqrt:** 16.9% off by 1 ulp, never 2.
- **All exponent ranges** give the same rates.
- **Range test at the top of f32 range** (`test_ds_range.py`): multiply max
  rel err 0, divide 1.5–1.9e-14 on both GPUs. The tolerance is 2^-40.

### 5.6 Earlier headline results (previous code; rerun after the freeze)

- **L40S:**
  - Black-Scholes, f64/DS: 1.80× at 1M, 1.27× at 16M (H§12).
  - Purification: 2.7–3.0× over f64 at ~1e-13 accuracy (H§16).
  - Matmul through JAX: 2.85× at 2048² (H§15).
- **Blackwell:**
  - Purification: 3.95× at n = 4096.
  - Matmul: 2.86× at 2048² (H§17).
- **H100:** DS is slower than f64 everywhere, being the control.

### 5.8 Op counts (StableHLO the pass emits, `count_ds_ops.py`, H100 job 64824)

Black-Scholes: native 117 (135 under JAX 0.10.1); old code (Veltkamp, no
renormalization) DS 3,094 / FMA stand-in 2,057, reproducing the earlier
counts; mask + mul renorm 3,208 / 2,171; + add renorm (now the default)
3,271 / 2,234. Marginal ops per DS op on DS operands (constants included;
FMA stand-in in brackets): add 20 → 23 with renorm; mul 34 [17] incl. 4
free bitcasts (old 31 [14]); div 29; sqrt 41; exp 267; log 355. Per
two_prod: 13 ops = 11 FP + 2 integer AND, plus 4 bitcasts (Veltkamp 17,
FMA-based 2).

### 5.10 Gaussian-kernel workload (H100 job 65071, `results/gauss_65071.txt`; ran uncommitted on `6a8c721`, code = `eb26c1d` without the `GAUSS_TIME_M` option)

Workload: d2 = ‖x‖² + ‖y‖² − 2 x·yᵀ, K = exp(−γ max(d2, 0)), out = K @ w;
x, y n × 16 in clusters of 64 (centers N(0,1), points center + σ N(0,1));
γ = 1/(2dσ²). DS configs ran with `DS_STRICT=1`. Reference: d2 from direct
differences in f64, from each run's actual inputs.

**Accuracy, close (same-cluster) pairs, n = 2048:**

| σ | f32 d2 < 0 | f32 K err med | f64 d2 err med | DS (kernel) d2 err med | DS + forced emu | emu alone, forced |
|---|---|---|---|---|---|---|
| 1e-2 | 19.0% | 0.62 | 9.1e-13 | 2.6e-11 | 1.4e-11 | 6.8e-13 |
| 1e-3 | 50.4% | 1.00 | 9.6e-11 | 2.7e-9 | 1.4e-9 | 7.4e-11 |
| 1e-4 | 40.0% | 1.00 | 9.4e-9 | 2.8e-7 | 1.4e-7 | 6.9e-9 |

- No negative d2 for DS or f64 at any σ. DS max K error at σ = 1e-4: 4.8e-6
  (kernel) / 1.5e-6 (forced emu); f64 9.4e-8. Out error tracks K error.
- DS / f64 ≈ 29× with the DS kernel, ≈ 15× with forced emulation, so the Gram
  backend accounts for ~2×; the rest is elementwise DS (norms and adds).
- "DS auto" = "DS kernel only" here (Gram below threshold; the final product's
  emu call declined on the H100). "Emu alone, auto" = native f64 exactly (declined).

**Sizing and timing (H100 = control; median ms, m = n/4):**

| n | native f64 | Gram / elementwise / final (native f64) | f32 | DS auto | DS kernel only | DS + forced emu | emu alone auto / forced |
|---|---|---|---|---|---|---|---|
| 4096 | 0.842 | 0.108 / 0.154 (18%) / 0.625 | 3.05× | 0.76× | 0.09× | 0.40× | 1.11× / 0.44× |
| 8192 | 5.301 | 0.236 / 0.414 (8%) / 4.402 | 4.82× | 0.85× | 0.07× | 0.59× | 1.07× / 0.65× |

**Gram product x @ yᵀ (H100), median ms:** eager emulation is ~flat in d:
0.31 (n = 2048), 0.72 (4096), 2.3–2.4 (8192) for d = 16–256; native 0.08–0.68;
DS kernel 0.16–9.0 (grows with d). Default-strategy emu = native (declined, bitwise).

**Blackwell** (`gauss_stravinsky.out`, commit `eb26c1d`, 2026-11-22 18:37–19:05 UTC, clean):

- **Accuracy: same as the H100** to 2–3 digits in every row (f32 19.0/50.4/40.0%
  negative; DS kernel 2.6e-11/2.7e-9/2.8e-7; DS + forced emu 1.4e-11/1.4e-9/1.4e-7).
- **Whole workload, speed over native f64** (median; n×16 points, w n×m):

| n | m | native f64 ms | elementwise share | f32 | DS auto | DS kernel only | DS + forced emu | emu alone auto | emu alone forced |
|---|---|---|---|---|---|---|---|---|---|
| 4096 | 64 | 3.379 | (47%)* | 3.81× | 1.23× | 1.20× | 0.71× | 0.99× | 0.70× |
| 4096 | 256 | 7.615 | 22% | 8.21× | 1.93× | **2.08×** | 1.55× | 1.81× | 1.53× |
| 4096 | 1024 | 24.774 | 6% | 20.8× | **5.15×** | 3.43× | 4.28× | 4.75× | 4.21× |
| 8192 | 64 | 10.746 | 31% | 6.07× | 1.15× | **1.82×** | 0.72× | 0.99× | 0.69× |
| 8192 | 256 | 28.094 | 12% | 16.4× | 2.36× | **2.99×** | 1.84× | 2.10× | 1.77× |
| 8192 | 2048 | 186.210 | 2% | 57.1× | **9.92×** | 4.39× | 8.26× | 9.14× | 8.13× |
| 16384 | 64 | 37.588 | 28% | 9.68× | 0.81× | **2.01×** | 0.69× | 0.75× | 0.67× |
| 16384 | 256 | 113.661 | 9% | 25.8× | 2.42× | **3.55×** | 2.07× | 2.27× | 2.01× |
| 16384 | 4096 | 1461.725 | 1% | 101× | **16.2×** | 4.63× | 15.0× | 15.5× | 14.5× |

  *Elementwise share = elementwise piece / whole, native f64, pieces timed
  separately; at whole < ~10 ms the ~0.5–0.9 ms per-call floor (§3) inflates
  the pieces (n = 4096, m = 64: pieces sum to 107% of the whole), so trust
  n ≥ 8192.
- **`auto` mis-picks in 5 of 9 shapes** (bold = best DS option): at m ≤ 256 it
  sends the final product (and at n = 16384 the Gram product) to emu, where
  the DS kernel is 1.1–2.5× faster. Where m is large (n/4) `auto` is right
  and DS + emu beats emu alone by 5–9%.
- **Gram product x @ yᵀ** (ms): DS kernel beats eager emu at d = 16 and 64 for
  every n (e.g. 8192×64: 3.23 vs 4.68), eager emu wins at d = 256 (8192: 5.01
  vs 6.92; 2048: 1.44 vs 1.58). The (MNK)^(1/3) rule picks emu at 8192×64 and
  16384×16 (wrong). **Default-strategy emu declined every Gram shape** (err =
  native's) and then ran slower than XLA native (8192×256: 24.2 vs 20.9 ms).
- **Rule cut-offs** (`gauss_rule_stravinsky.out`, 19:22–19:41 UTC, clean),
  DS kernel vs eager emu, ms:
  - Gram n×d·d×n: DS faster at d ≤ 128 for n = 2048/4096/8192 (8192×128:
    4.38 vs 4.53), emu at d ≥ 256 (8192×256: 6.96 vs 5.05; 4096×256: 2.60 vs
    1.79; 2048×256: 1.62 vs 1.12).
  - Final n×n·n×m: DS faster at m ≤ 256 (8192×256: 7.75 vs 10.48;
    16384×256: 25.8 vs 37.1), emu at m ≥ 512 (8192×512: 12.86 vs 11.28;
    16384×512: 43.2 vs 40.2; 16384×2048: 162.6 vs 54.1).
  - Default-strategy emu equals eager where it engages, but declines Gram
    d ≤ 256 and final m ≤ 128 and then runs plain DGEMM (Gram 4096×256: 6.91
    vs 1.79 eager) — hence eager in `auto`.
  - Not covered by the rule: 2048×256·256×2048 (cube root 1024) stays DS
    though emu is 0.5 ms faster; small M is assumed like small N (unmeasured).
- **Re-timed with the new rule** (`gauss_time2_stravinsky.out`, commit
  `9c9552d`, 2026-11-22 20:07–20:35 UTC, clean), speed over native f64:

| n | m | native f64 ms | DS auto | DS kernel only | DS + forced emu | emu alone auto | emu alone forced | DS auto / best emu alone |
|---|---|---|---|---|---|---|---|---|
| 4096 | 64 | 3.374 | **1.23×** | 1.20× | 0.72× | 0.96× | 0.70× | 1.28× |
| 4096 | 256 | 7.588 | 2.13× | **2.18×** | 1.59× | 0.99× | 1.53× | 1.39× |
| 4096 | 1024 | 24.739 | **5.14×** | 3.44× | 4.24× | 4.78× | 4.20× | 1.08× |
| 8192 | 64 | 10.698 | **1.82×** | 1.80× | 0.71× | 0.99× | 0.68× | 1.84× |
| 8192 | 256 | 28.073 | **3.06×** | 2.98× | 1.85× | 1.00× | 1.77× | 1.73× |
| 8192 | 2048 | 186.177 | **9.92×** | 4.39× | 8.22× | 9.19× | 8.15× | 1.08× |
| 16384 | 64 | 37.518 | **2.04×** | 2.03× | 0.69× | 1.00× | 0.67× | 2.04× |
| 16384 | 256 | 113.620 | **3.56×** | 3.55× | 2.07× | 1.00× | 2.00× | 1.78× |
| 16384 | 4096 | 1461.664 | **17.05×** | 4.63× | 15.06× | 16.02× | 14.46× | 1.06× |

  (Header lines "→ emu under auto" in that log print the old rule; fixed in
  `bench_gauss.py` afterwards.) Native f32: 3.6–102×, with garbage close pairs.
- **Shape choice (proposal, after the rule fix):** two regimes. Elementwise-
  heavy (m = 64–256, n ≥ 8192): DS (kernel) 1.8–3.6× over f64 while emulation
  alone gets 0.75–2.3× — DS wins outright. Matmul-heavy (m = n/4): DS + emu
  5–16×, only 5–9% above emulation alone. Reporting both regimes shows the
  complementarity; n = 16384, m = 64 and m = 4096 are the cleanest pair.

### 5.11 Gate, H100 (job 65127, `results/gate_NVIDIA-H100-80GB-HBM3_65127.txt`, unfrozen: `af0f5cf` + the erfc/auto/gate changes)

- All suites pass; strict mode 6/6 (Black-Scholes 1M, purification 1024,
  Gaussian 4096 m = 64 and m = 1024, matmul 2048 auto→emu, math functions);
  every program at StableHLO_v1.16.3, no fallback.
- **Executed instructions** (ncu, one steady-state call, per element):
  - Black-Scholes 1M, native f64: 165 FP64/option (dadd 34, dmul 45, dfma 86) in 1 kernel.
  - Black-Scholes 1M, DS: **12 FP64/option, all dadd**, only in the
    split/recombine kernels; 2,258 FP32/option, **FFMA 0** — XLA contracted
    none of the DS arithmetic (settles the contraction question on the H100).
  - Gaussian 4096 m = 64, native f64: 35 FP64/entry (28 dfma in the Gram GEMM).
  - Gaussian, DS: 0.04 FP64/entry (input/output conversion); 1,271 FP32/entry,
    FFMA 240/entry (19%) — attributed to the DS matmul kernel (nvcc), not
    XLA; check per kernel in `results/gate_*_65127/ncu_gauss_DS.csv` if the
    paper needs it.

### 5.7 FP64 emulation spikes (Blackwell, 2026-11-13 and -19)

| n | native DGEMM | cuBLAS emulated, standalone | via our FFI call in JAX | XLA f64 matmul | DS kernel + split |
|---|---|---|---|---|---|
| 1024 | 1.560 ms | 0.738 ms (2.1×) | 1.467 ms (1.75× vs FFI native) | 2.249 ms | 0.532 ms |
| 2048 | 11.305 ms | 2.118 ms (5.3×) | 2.561 ms (4.9×) | 11.040 ms | 2.917 ms |
| 4096 | 90.274 ms | 10.735 ms (8.4×) | 8.357 ms (11.0×) | 80.388 ms | 22.139 ms |

Emulation error 6–8e-16 (vs NumPy f64, through JAX), DS kernel 4–8e-14. Emulation is slower than the DS kernel at 1024 (0.72×), faster from 2048 (1.4×) to 4096 (2.1×): complementary, threshold between 1024 and 2048. JAX/XLA cannot reach emulation itself (`probe_xla_emulation.py`: `CUBLAS_EMULATE_DOUBLE_PRECISION` with Triton GEMM off gives ≤1.14×, criterion 1.5×, in every configuration), hence our own FFI call; it confines emulation to its own handle (XLA's matmul beside it bitwise unchanged). Giving cuBLAS 1 GiB of XLA scratch as workspace fails, with and without preallocation; cuBLAS's own workspace works (the backend uses that). Files on Stravinsky: `results/*cublas-emu_stravinsky-1113-1812*`, `*emu-ffi-spike_stravinsky-1119-2246*`, `*xla-emu-probe_stravinsky-1119-22{14,24}*`.

### 5.9 Matmul backends through the pass (`bench_matmul_backends.py`, 2026-11-21/22)

f64 A @ B through JAX, standard-normal inputs, median of 20 calls after 5
warm-up (n > 8192: 3 calls after 1), error = relative Frobenius vs NumPy f64.
**How to tell emulation actually ran:** its error stays at 6–7e-16 for every n,
while native's grows (7e-16 at 512 → 3e-15 at 8192). If `emu` shows exactly
native's error, cuBLAS silently fell back to native DGEMM.

**Blackwell, clean** (`emu_stravinsky.out`, 01:11–01:26 UTC, alone on the GPU):

| n | native | DS kernel | emu | DS/native | emu/native | emu err | emu mem |
|---|---|---|---|---|---|---|---|
| 512 | 0.959 ms | 0.633 | 1.289 | 1.51× | 0.74× | 7.2e-16 | 68 MB |
| 1024 | 2.248 | 1.328 | 1.492 | 1.69× | 1.51× | 6.3e-16 | 164 MB |
| 1536 | 5.342 | 2.451 | 1.994 | 2.18× | **2.68×** | 6.6e-16 | 260 MB |
| 2048 | 11.106 | 3.771 | 2.672 | 2.94× | 4.16× | 6.4e-16 | 388 MB |
| 3072 | 34.488 | 10.104 | 4.972 | 3.41× | 6.94× | 6.7e-16 | 772 MB |
| 4096 | 80.439 | 21.108 | 8.703 | 3.81× | 9.24× | 6.6e-16 | 1316 MB |
| 8192 | 630.903 | 165.177 | 41.127 | 3.82× | 15.34× | 6.7e-16 | 5092 MB |

- DS kernel error 2.7e-14 → 1.1e-13. The cuBLAS FFI without emulation is 0.82–0.91× native.
- **Threshold:** the DS kernel wins up to 1024, emulation from 1536, which
  confirms `DS_EMU_MIN_N=1536`. Agrees with the §5.7 spike at 2048 (native
  11.1 vs 11.3 ms, emu 2.67 vs 2.56 ms).
- The clean run used commit `9bf89c9` (no uncommitted changes).

**Blackwell, large sizes** (`emu_large_stravinsky.out`, commit `1816e54`,
06:28–08:58 UTC, 1 warm-up + 3 calls; no throttling, SM clock 2242–2430 MHz):

| n | native | xla-cublas | DS kernel | emu | emu-eager | cublas | DS/native | emu/native | emu err | emu mem |
|---|---|---|---|---|---|---|---|---|---|---|
| 12288 | 2122.3 ms | 2426.2 | 551.6 | 121.9 | 124.3 | 2424.2 | 3.85× | **17.41×** | 6.9e-16 | 6724 MB |
| 16384 | 4994.0 | 5731.5 | 1303.8 | 288.7 | 291.8 | 5743.9 | 3.83× | **17.30×** | 6.9e-16 | 6820 MB |
| 20480 | 9410.3 | 11192.2 | 2552.0 | 565.4 | 568.1 | 11215.5 | 3.69× | **16.64×** | 7.0e-16 | 5348 MB |

- Native error 3.8e-15 / 4.3e-15 / 4.8e-15; DS kernel 1.3–1.7e-13.
- Native matches the n³ projection from the clean 8192 row (2.1 / 5.0 / 9.9 s);
  at 20480, DS, emu and xla-cublas match n³ scaling from 16384 to within 0.3%.
- 20480 except native comes from a separate rerun (`emu_20480_stravinsky.out`,
  16:54–17:14 UTC, only our python3 processes on the GPU). The first
  attempt's 20480 cells (DS 2994, emu 699 ms, 13.45×) ran alongside another
  user's Trilinos/nccl-tests jobs and are discarded.
- **Summary:** emulation's lead over native grows to ~17× at 12288–20480 and
  levels off there; the DS kernel levels off at ~3.7–3.9× from 4096.
- Superseded `emu_big` numbers (overlapped emu2): 16384 native 4823 / emu 288;
  20480 native 20977 / emu 1243 ms. Native 24576 ran out of memory there.

**H100** (punakha jobs 64829 and 64840, `results/emu_64840.txt`; all tests pass):
- Native, XLA-cuBLAS, `emu` and plain cuBLAS take about the same time up to
  4096² (`emu` 0.87–0.97× native). Default `emu` doesn't emulate there (its
  error equals native's).
- `emu-eager` (`CUBLAS_EMULATION_STRATEGY=eager`) does emulate (error
  ~6.7e-16) but gains only 1.04× at 8192 and 1.14× at 16384, using 5.1–6.8 GB.
- The DS kernel is ~0.08× native. That's expected for the control GPU.

**H100 four-way purification** (job 64839,
`results/NVIDIA-H100-80GB-HBM3_purification_64839.txt`), n = 4096:
f64 133.3 ms; DS 0.08×, 3.7e-13; DS with native matmul 0.97×, 3.8e-14; DS +
emu 0.98×, 3.8e-14; emu alone 1.01×, 2.8e-14; f32 5.77×, 7.1e-4
(‖P−Pexact‖). Same pattern at n = 2116.

## 6. Pitfalls

- **Stravinsky is shared.** On 22 Nov another user ran Trilinos
  (Tpetra/Belos) ctest suites and nccl-tests on the GPU in the middle of our
  job (§0). There is no reservation, so check `nvidia-smi` before each job and
  check the `*_gpuprocs.csv` process list after it.
- **Close-pair accuracy needs a non-cancelling reference.** NumPy f64 with
  the same ‖x‖² + ‖y‖² − 2x·y identity loses digits on close pairs too; use
  direct differences (`bench_gauss.py`).
- **One GPU job at a time on Stravinsky.** There's no scheduler, and a second
  `setsid nohup` job runs alongside the first without warning. XLA reserves
  75% of the GPU per process, so the second job gets slowed down and
  out-of-memory errors, and cuBLAS emulation silently falls back to native
  (emu2, §0). Before starting a job, check that `nvidia-smi` lists no
  processes; to stop one, `kill -TERM -- -<pgid of the setsid bash>`
  (`pstree -ps <pid>` finds it).
- **`DS_EMU_SIZES` is space-separated** (`"12288 16384 20480"`). It's passed
  to the benchmark unquoted as arguments, so commas break `int()`.
- **cuBLAS emulation falls back without an error** when it can't get
  workspace, or when its heuristic declines (H100 default). Check the
  error column (§5.9), not only test PASS lines.

- **New JAX ops vs the pinned StableHLO 1.16.3:** if JAX lowers something to
  an op newer than 1.16.3, JAX's serializer fails *before* the plugin runs
  ("Failed to serialize StableHLO to plugin version 1.16.3"); the plugin's
  fallback can't catch it. Fix on the JAX side (`pjrt_plugin/jax_plugin_ds`),
  as for fmuladd → mul+add. `lax.fma` is the known remaining case; an
  FMA-based two_prod would need the pass upgraded past 1.16.3 (future work).
- **f64 inputs need `JAX_ENABLE_X64=1`;** without it JAX downcasts before
  the pass sees anything.
- **Benchmark matmul accuracy with `precision=HIGHEST`.** The default TF32
  hides DS's improvement.
- **Plugin double registration:** with the plugin loaded, an eager op after
  import can crash on double registration. Structural tests lower with
  `jax.ShapeDtypeStruct` and `tests/ds_ir.py:pass_ready`.
- **Ground truth:** compute it from the actual f32/f64 input values, not
  from literals.
- **Env vars are read once per process,** at pass or cuBLAS init. Variants
  need separate processes; the bench scripts use subprocesses.
- **Rebuild after changing the pass:** the job scripts rebuild
  `mlir-ds-opt`, because the bind mount shadows the image's build.
  `ds_setup.sh` wipes build directories when the toolchain changes.
- **No usable compiled-code dumps:** this XLA writes no PTX or LLVM IR with
  `--xla_dump_to`, even with `--xla_gpu_dump_llvmir`. Use `ncu` metrics or
  numerical checks instead.
- **Known gaps:** multi-input reduce, nested regions (while, scan, map),
  eager ops, and `sqrt(0)` / `x/0` returning NaN (from the reference
  library's sequences).
