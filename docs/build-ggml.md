# Building ZeroMoE against a patched ggml

Status 2026-10-23: the patch series is **ported to upstream llama.cpp `8baabd53b` (ggml 0.27.0)** and applies
with plain `git apply` (no fuzz). The ggml that the earlier Ling and MiMo gates ran against was a prebuilt
directory that was deleted by accident, and how it was patched had not been written down; this file and
`scripts/build_ggml.sh` are now the record.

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
IQ3_XXS; there is no switch. On 2026-12-06 (`5bdaa395`, RTX 3090, 15,641-token
prompt, IQ3_XXS) it moved prefill from 1,931 to 2,186 tok/s (+13%, two
alternating off/on pairs) with identical 64-token output and 47 pair-kernel
executions per run. IQ2_S has not been measured on a model.

The GGML prefill baseline includes patch 0024. It sizes the MMQ grid from
per-expert route bounds and skips destination zero-fill when every valid row
will be written. On the 15,639-token IQ3 workload, patch 0024 moved prefill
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

