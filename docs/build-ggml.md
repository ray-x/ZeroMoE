# Building ZeroMoE against a patched ggml

Status 2026-12-12: the patch series is **ported to upstream llama.cpp `a48159cd9` (ggml 1.2.0)** and applies
with GNU `patch -p1 -F0` (no fuzz). The port and a per-patch review against 1.2.0 are recorded under
"Port to ggml 1.2.0" below. The earlier history (0.27.0, `8baabd53b`) follows it.

## Port to ggml 1.2.0 (2026-12-12)

Rebased with git's 3-way merge (each patch a commit on `8baabd53b`, rebased onto `a48159cd9`), then each patch
was checked for three things: (1) is it upstream now, or does upstream have the same feature; (2) does a later
patch or an upstream change override it; (3) does the engine still use it. The patch files were regenerated
from the rebased commits.

Upstream changes that shaped the port: CUDA fusion moved to `ggml-cuda/fusion.cu`; `ggml_cuda_mul_mat` and
`ggml_cuda_mul_mat_id` return whether the scale was applied in-kernel; MMQ MUL_MAT_ID uses a compact tile list
(`ntj`); every MUL_MAT_ID path (CPU and CUDA) skips id -1 and zeroes its row; few-row MMQ; flash attention
takes `kv_rows` (`src[5]`) and an indexed bias (`src[6..7]`) and rotates the K/V blocks of a stream-k share;
the scheduler copies host weights per split and prefetches computed inputs.

Moved to `patches/obsolete` (upstream has them):

| patch | upstream |
|---|---|
| 0023 expose plain MMQ | its exported entry points had no callers; the stream argument moved into 0027 |
| 0024 exact MMID grid, conditional zero | compact tile list (exact grid); ids helper zeroes only skipped rows |
| 0029 per-head attention mask | `s32` head stride in every FA kernel, `mask->ne[2] == 1` guards |
| 0030 BF16 small mat-vec | identical heuristic in `ggml_cuda_should_use_mmvf` |
| 0035 few-row MMQ | upstream few-row MMQ (#31533 and later), a superset (MUL_MAT_ID, NVFP4, F8) |
| 0038 Inkling fusions | #33060, #33507, #33925, #33726 (`fusion.cu`, `inkling2.cu`) |
| 0039 depth-mix float4 | #33507 |

Reduced or changed in the port:

| patch | change |
|---|---|
| 0002 | the -1 skip is upstream (CPU and CUDA); kept the serial small-batch quantization (its `ZEROMOE_MMID_PARALLEL_QUANT` A/B toggle removed) and the capability symbol |
| 0003 | `zeromoe_ggml_cuda_get_captured_graph` returns nullptr (upstream captures a series of CUDA graphs and destroys each `cudaGraph_t` after instantiation; only a Qwen diagnostic and a bench spike call it); the unused `ZEROMOE_GGML_CUDA_GRAPH_CAPTURE_ON_FIRST_CALL` opt-in removed |
| 0006 | dropped the full `dst` memset (upstream's helper zeroes skipped rows); kept the `ids_src1` initialization, which upstream lacks: with skipped slots the quantizers read uninitialized pool memory as row indices |
| 0010 | early dispatch returns `false` (scale not folded); `native_f32_quant_requested` moved to `fusion.cuh`, checked by `fusion.cu`, and returns false when `dst->src[0]` is null (upstream's per-expert MUL_MAT_ID fallback passes slices with op MUL_MAT and no sources; `test-backend-ops` crashed on them) |
| 0015 | zm-hc fusion guards moved into `fusion.cu` (`ggml_cuda_can_fuse`, `ggml_cuda_try_fuse`) |
| 0019 | the F32-precision cuBLAS early return returns `false` (`ggml_cuda_mul_mat` now returns bool) |
| 0020 | the window kernel now declines ops with sinks, `kv_rows` or an indexed bias; upstream's GQA packing for 2-4 query columns should be measured against it (GPU-only time) |
| 0021 | the IQ1_M tile loader takes upstream's new `x_gate` argument |
| 0027 | pair entry reuses upstream's ids path (`ggml_cuda_mul_mat_q_impl` with a second weight/output); its unused export removed |
| 0032 | only `zeromoe_ggml_set_reference_q8` is left; the q8_1 reference sum, few-row MMQ, cp.async groups, L2 prefetch and q3_K scale unpack are upstream |
| 0040 | descriptor keep-alive moved from `src[5..7]` (now `kv_rows`/bias) to `src[8..9]`; query positions copied into the descriptor; duplicate CPU `FLASH_ATTN_EXT` case merged |
| 0041 | template flag plumbed through upstream's iter/process_tile/kernel; async variant only for DKQ 128, ncols2 1, F16 K/V |
| 0043 | visible-block window intersected with upstream's rotated stream-k segments |
| 0045 | dense ncols 2 fusion guard in `fusion.cu`, deferring to few-row MMQ; MMVF widening dropped (the MMVF kernel aborts on a fused ncols > 1 launch); MUL_MAT_ID limit is upstream |
| host-node/0004 | uses upstream's `ggml_backend_sched_is_host_weight` and per-split copies; launch-ahead helper mirrors upstream's input loop |

Unchanged in intent (rebased): 0001, 0004, 0005, 0009, 0012, 0013, 0014, 0016, 0017, 0018,
0028, 0031, 0033, 0034, 0036, 0037, 0044, 0046, host-node 0001-0003.

Verified 2026-12-12: the 36 patches apply to clean `a48159cd9` with `patch -p1 -F0` (no fuzz or offset);
`scripts/build_ggml.sh` builds them for `86;120a`; upstream `test-backend-ops` (built from the same commit) passes
23,765/23,765 cases on the RTX 5060 Ti (CUDA against CPU); ZeroMoE and `zeromoe_tests` build against it and every
native test passes. Every `ggml_*`/`zeromoe_*` symbol the binary imports is exported, except two weak hooks that no
patch ever provided (`zeromoe_sched_timing_window`, a diagnostic, and `zeromoe_ggml_sched_set_ring_copy_override`,
used only by the resident-plane prefill experiment). Engine change: `ggml_mul_mat_set_prec` was removed upstream;
the GLM-5 next-layer attention now calls `ggml_prec_set_acc`.

Overlaps to settle by measurement, not removed:

- Inkling 0033/0040/0041/0043 implement the relative-position bias that upstream's `ggml_flash_attn_ext_set_bias`
  (indexed bias, built for Inkling 2) now covers; moving Inkling to it would retire four patches.
- Upstream chooses few-row MMQ by heuristic; before 1.2.0 ZeroMoE used it only for reference-q8 matmuls. The
  Qwen MTP/DFlash2 verify widths (2-8 rows) may now take it (speed, not correctness: see below).
- 0020 against upstream's GQA-packed MMA for 2-4 query columns.

### Qwen4 output change on 1.2.0 (explained 2026-12-12)

Qwen4-35B text changes from the first token on 1.2.0 (greedy too). The cause is an upstream accuracy fix, not a port
error: llama.cpp `8fc037672` ("cuda: potential fix for Q8_1 correction sum", #31247, after the 0.27.0 pin) makes
the CUDA MMQ activation quantizer compute each Q8_1 block's correction sum from the quantized values. The K-quants
with block minimums (Q4_K, Q5_K) use that sum; with the old float sum their batched MMQ (two or more rows; MMVQ
is unaffected) was 2.4x less accurate. Standalone `mul_mat` against float64 (K=256, M=8192, 38 rows, RTX 5060 Ti):
Q5_K rel. RMS 1.32e-2 (worst row 2.9e-2) on 0.27.0, 5.5e-3 (worst 6.2e-3) on 1.2.0, CPU 7.2e-3; Q6_K and Q8_0
unchanged. Qwen4's prefill runs its dense projections on the Q5_K-requantized dense arena (`graph_dense_requant`),
so every prefill hyper-connection and projection had the larger error: layer 0's hyper-connection output was
13-15% from a float64 reference on 0.27.0 and 0.6-2.9% on 1.2.0 (decode, identical in both, is at 3.1%).
Reverting only that change in a 1.2.0 tree makes layer 0 bit-identical to 0.27.0. The rest of the difference starts
as 1e-7 rounding in the GDN block and grows through activation quantization; it is noise of the same size as forcing
cuBLAS to F32 compute (mean |dNLL| 0.063 vs 0.082). The MTP/DFlash2 reference text hashes must be re-recorded on 1.2.0.

## Rules

1. **A ZeroMoE binary must not depend on a directory it does not own.** The binary records the ggml
   directory as its RUNPATH. If that directory disappears, the loader silently falls back to the system
   `/usr/lib/libggml*` (sm_86 only, no PTX), and any kernel on the sm_120 GPU (RTX 5060 Ti) fails with
   `CUDA error: no kernel image is available ... ggml_cuda_kernel_can_use_pdl`. A running process keeps
   working (its libraries are already mapped), which hides the problem until the next start.
2. **Where builds live:**
   - a build of `master` (master's ggml patch series) lives inside the main checkout (`build_master`,
     `build_ggmlcuda`);
   - a build that needs branch-only ggml patches lives in that branch's worktree, and may be deleted
     when the worktree is merged back and removed.
3. `scripts/build_with_ggml.sh <build-dir>` refuses a `GGML_PREBUILT` that sits inside *another* worktree.
4. The way a ggml tree is patched must be a script or a document in this repo, never a one-off command.
5. **Test a changed patch against clean upstream** with the build script's own rule (GNU `patch -p1 -F0`, whole
   series in order). A hand-patched tree can carry edits the series lacks: host-node 0004 once relied on a
   condition that existed only in a hand-edited tree and did not apply to upstream.
6. **A hook the engine calls through a weak symbol must be exported.** ggml builds with hidden visibility, so a
   plain `extern "C"` function in `ggml-backend.cpp` is not in the dynamic symbol table; the engine's weak
   reference then resolves to null and the feature silently stays off (this happened to the prefill ring:
   prefill -25%). Mark it `__attribute__((visibility("default")))` or `GGML_API` and check with
   `nm -D --defined-only <lib> | grep <name>`.

## CUDA architecture selection

When no CUDA architecture list is provided, top-level CMake and the build
scripts query `nvidia-smi` before configuring any CUDA targets. They apply the
same detected list to ZeroMoE's CUDA kernels and ggml-cuda. On a 3090 + 5060 Ti
host this resolves to `86;120a`. The detection helper is
`scripts/detect_cuda_arch.sh`; set `CUDA_ARCH` to override it. Verify that the
resulting executable and linked ggml backend contain `sm_120a` with
`cuobjdump --list-elf`.

For a build host without an NVIDIA device, pass an explicit list such as
`-DCMAKE_CUDA_ARCHITECTURES='86;120a'` to CMake, or set
`CUDA_ARCH='86;120a'` when using the build scripts. A prebuilt ggml library is not
recompiled by the top-level setting; it must already contain a native cubin
for the target GPU. An `sm_86`-only build is not a valid 5060 Ti performance
measurement, even if it happens to execute through a fallback path.

## GGML patch series

`patches/ggml` followed by `patches/ggml-host-node` is always applied, in
filename order, for source builds. `scripts/build_ggml.sh` and CMake's
`cmake/ZeroMoEGgmlPatches.cmake` both stop when a required patch cannot apply;
beellama-only scheduler helpers remain best effort. The host-node runtime mode
is a separate opt-in and does not control whether the GGML patch is applied.

A prebuilt GGML directory must come from the patched source. CMake cannot modify
prebuilt libraries; it verifies both host-node hook symbols before linking them.
Use `scripts/build_ggml.sh` to produce a matched patched source/library pair.

Ported to 0.27 (same intent, rebased hunks): 0001 (Q2_0 VNNI; its `arch-fallback.h` hunk is gone because
upstream no longer defines the generic alias on x86), 0002 (negative-id skip; the new
`mul_mat_vec_q_moe` kernel needed the check added by hand), 0003 (CUDA graph capture on first call plus the
stream/graph bridges), 0004 (padding clear bounded by the buffer size; upstream now uses
`cudaMemsetAsync`), 0010 (f32 quant hook in `ggml_cuda_mul_mat`), 0012 (`GGML_API` on
`ggml_graph_view`). 0005, 0006, 0009, 0013 and the host-node series applied as written.
`patches/ggml-host-node/0003` (early-ready private CPU, the
`ggml_backend_sched_early_cpu_supported` symbol) was copied from the Ling worktree.

Moved to `patches/obsolete` (they target the older upstream): 0007 and 0008 (they patch the scheduler's
built-in MUL_MAT_ID expert copy, which upstream replaced with `ggml_backend_sched_set_copy_callback`;
ZeroMoE's `ExpertCopy` uses that callback; 0008's `ZEROMOE_SCHED_EVENTS` has no reader in the pinned GGML and its internal setenv shim was removed; MiMo's
op-offloaded prefill sets it, effect unmeasured), 0011 (bridge-only variant of 0003 for newer context;
0003 now carries the bridge) and the `0007-sched-early-cpu-hook` text patch (superseded by host-node/0003).

Verified: every `ggml_*`, `gguf_*` and `zeromoe_*` symbol the branch's binary imports is present in the
patched sources.

Branch additions after 0018 (consolidated 2026-11-14 so each file is patched once per directory): 0019 (ggml-cuda
engine hooks: F32-precision quantized projections through cuBLAS, quantized-to-F32 copies, per-graph CUDA-graph
toggle), 0020 (GQA split-KV flash attention for 2-4-token verify windows), host-node/0004 (scheduler: prefill
expert-copy ring and the opt-in launch-ahead of the GPU split after an early CPU lane).

## Qwen prefill fusion

Patches 0027 and 0028 share the routed expert map and Q8_1 activation
quantization across gate and up. They use GGML's existing CUDA MMQ kernels
for both projections. The path is always used in prefill (batch above 8 tokens,
operator offload) for layers whose gate and up experts are both IQ2_S or both
IQ3_XXS; there is no switch. On 2026-12-06 (`f8965d34`, RTX 3090, 15,641-token
prompt, IQ3_XXS) it moved prefill from 1,931 to 2,186 tok/s (+13%, two
alternating off/on pairs) with identical 64-token output and 47 pair-kernel
executions per run. IQ2_S has not been measured on a model.

Before ggml 1.2.0 the GGML prefill baseline included patch 0024 (now in `patches/obsolete`: upstream's
compact tile list sizes the MMQ grid exactly and its ids helper zeroes only the skipped rows). It sized the MMQ
grid from per-expert route bounds and skipped destination zero-fill when every valid row would be written. On the 15,639-token IQ3 workload, patch 0024 moved prefill
from 1,799–1,801 to 1,916–1,933 tok/s (+6.4–7%) with a bit-identical 64-token
stream, SHA-256 edc0d4de969ebc014b6d575735312a4df99fb502417f1964fb86f9e34192fc55.
The gate/up A/B below is a later source state and is a separate comparison.

The 15,641-token IQ3_XXS benchmark on an RTX 3090 went from 2,174.48 to
2,316.13 tok/s (+6.51%) on the experiment branch with its two-split copy
scheduler. All six runs passed the full-graph checks and matched the 64-token
reference output.

Fusing SwiGLU into the down projection's Q8_1 quantization requires an
upstream GGML revision containing
[llama.cpp PR #30489](https://github.com/ggml-org/llama.cpp/pull/30489)
and a scheduler layout that puts SwiGLU and the down projection in the same
CUDA subgraph. Our Qwen trace placed them in separate splits, so the fusion
did not activate. The build continues to pin its supported GGML revision.

## Choosing a ggml source tree

Build from a clean upstream llama.cpp checkout at the pinned commit. Do not reuse
an unrelated or previously patched ggml tree unless its revision and patch state
have been verified.

### Getting the sources: `scripts/init_ggml.sh`

The pinned commit is the gitlink for `third_party/llama.cpp`. Fetch it with

```sh
scripts/init_ggml.sh
```

and not with `git submodule update --init`. The build reads only the `ggml/` directory (23 MB), but a plain submodule
checkout downloads the whole llama.cpp tree at that commit: about 390 MB of git objects and a 180 MB working tree, which
every fresh clone and every CI job would pay. The script makes a shallow, blob-less, sparse checkout instead: about 5 MB
in `.git`, 26 MB checked out, a few seconds. Its `ggml/` has the same git tree hash as the full checkout
(`090b01e56f56`), so the build is the same. CMake does the same slim fetch into the build tree if the submodule is
absent.

The build copies `ggml/` into the build directory and patches the copy, so `third_party/llama.cpp` stays unmodified.
If `git -C third_party/llama.cpp status` shows changes, someone patched the checkout in place; builds from that
checkout are not the pinned ggml.

## Verified (2026-10-23, binary `build_mimo` linked to `build_ggml`)

- Ling short decode (`[REQUEST-DECODE-OUTPUT]`): 10.31 tok/s, tokens identical to the earlier runs
  (baseline 10.07).
- MiMo dual-GPU, four prompts: decode 13.65 / 15.00 / 15.38 / 14.87 tok/s, prefill 24.9 / 41.4 / 74.7 /
  77.8 tok/s, tokens identical. Patch 0008 `ZEROMOE_SCHED_EVENTS` has no reader in this GGML revision and did not change MiMo behavior; its shim was removed 2026-10-29
  prefill on this upstream.
- **Historical JIT-only result**: builds without a native `sm_120a` cubin made the 5060 Ti JIT-compile
  kernels from older PTX. The 2026-10-23 Ling/MiMo first-run numbers (4.49 tok/s and 44.7 s prefill)
  are not comparable to a native `sm_120a` build. Check the cubin architecture before taking a baseline.

## Master build (2026-10-23)

`GGML_REPO=/path/to/llama.cpp scripts/build_ggml.sh build_master_ggml` then
`GGML_ROOT=build_master_ggml/ggml-src/ggml GGML_PREBUILT=build_master_ggml/ggml-build scripts/build_with_ggml.sh build_master`
in the main checkout, from the merged series: `build_master/zeromoe` (RUNPATH inside the main checkout).
Ling short decode on that historical JIT-only build: 10.39 tok/s warm (4.49 on the first run), tokens identical.

Worktree builds (`build_mimo`, `build_ggml` in the feature worktree) are disposable once the branch is merged:
the merged series has no ggml changes beyond master's, so the master build above is the one to keep.

## Open

- `cmake/ZeroMoEGgmlPatches.cmake` is used only when CMake builds ggml itself; the scripts are the
  tested path.
- Patch 0008's `ZEROMOE_SCHED_EVENTS` has no reader on this upstream; the dead MiMo/GLM `setenv` shims were removed 2026-10-29.

## A prebuilt ggml must carry the current patch series

`scripts/build_with_ggml.sh` links ZeroMoE against a prebuilt patched ggml (`GGML_PREBUILT`). `scripts/build_ggml.sh` now records a hash of the
required patch series (`patches/ggml/*.patch` then `patches/ggml-host-node/*.patch`) in `<out-dir>/patch-manifest.sha256`, and `build_with_ggml.sh`
refuses a prebuilt whose manifest differs; one without a manifest gets a warning (rebuild it with `build_ggml.sh` to verify it).

Why: on 2026-11-27 host A linked the 2026-11-14 prebuilt (`build_master_ggml`), which lacks patch 0021 (MMQ rework and IQ1_M), while host B's
prebuilt had it. The two hosts then ran different quantized-matmul code, and the two-host DeepSeek-V4.1 DSpark run produced a different greedy
token stream from the 2026-11-26 recording (first difference at generated token 7, 11 of 513 tokens equal). Relinking host A against a ggml built
with the full series gave 513 of 513 equal tokens, the same 390 / 121 hits and 39.86 tok/s against the recorded 39.79. A ggml built by the
script today is `build_ggml_0021` in the main checkout (manifest recorded by hand); `build_master_ggml` (11-14) is stale for any run that mixes hosts.

