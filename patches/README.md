# ggml patch series

ZeroMoE builds against **upstream ggml-org/llama.cpp** plus the patches here;
it does not carry a modified copy of ggml.

- Upstream base: `8baabd53b77d1c48c6ef8d3b620436292f3f6231`.
- Patch paths are relative to the `ggml/` directory (`a/src/ggml-cuda/...`).
- Applied automatically at configure time by `cmake/ZeroMoEGgmlPatches.cmake`
  (idempotent: a patch that already applies in reverse is skipped).
- Manual: from `<llama.cpp>/ggml`, apply both `patches/ggml/*.patch` and `patches/ggml-host-node/*.patch` in filename order; `scripts/build_ggml.sh` is preferred.

## Layout

| Directory | Applied by CMake | Purpose |
|---|---|---|
| `ggml/` | always (required) | Core series |
| `ggml-host-node/` | Always applied; required | CUDA-graph host-node bridge for ZeroMoE CPU/GPU expert offload paths |
| `ggml-host-node-beellama/` | Always attempted; best effort | Needs beellama-only scheduler profiling helpers (`ggml_backend_sched_profile_is_cpu`, ...); **does not apply to plain upstream** — see "Pending port" |
| `debug/` | never applied | Retired profiling and benchmark patches kept for historical provenance; no build option exposes them |
| `experimental/` | never | Spikes and A/B experiments |
| `obsolete/` | never | Superseded or stale; kept for reference |

## Core series (`ggml/`)

| Patch | Merged from | Files |
|---|---|---|
| `0001-ggml-cpu-q2_0-vnni` | q2-vnni, q2-vnni-multirow, q2-vnni-mul-mat-id-batch | `arch-fallback.h`, `arch/x86/quants.c`, `ggml-cpu.c` |
| `0002-ggml-mul-mat-id-negative-skip` | (unchanged) | `ggml-cpu.c`, `ggml-cuda/mmvq.cu` |
| `0003-ggml-cuda-graph-capture` | cuda-stream-bridge, cuda-conditional-graph-harvest, cuda-graph-first-call-capture | `ggml-cuda/ggml-cuda.cu` |
| `0004-ggml-cuda-external-pointer-padding` | (unchanged) | `ggml-cuda.cu`, `mmq.cu`, `mmvq.cu` |
| `0005-ggml-backend-static-weight-copy` | backend-static-weight-copy-count | `ggml-backend.cpp` |
| `0009-ggml-cpu-iq2-xxs-avx512bwvl` | `36f489d6b` AVX-512BW/VL IQ2_XXS dot kernel | `arch/x86/quants.c` |
| `0013-ggml-cpu-iq1-s-avx512vnni` | AVX-512 VNNI IQ1_S × Q8_K dot kernel | `arch/x86/quants.c` |
| `0015-ggml-cuda-zeromoe-hc-fused` | fused Qwen4Exp hyper-connection CUDA kernels | `ggml-cuda/` |
| `0016-ggml-cpu-q2_0-vnni-cheap-unpack` | cheaper Q2_0 weight unpack in the VNNI dot | `arch/x86/quants.c` |
| `0017-ggml-cpu-iq3-xxs-avx512vl-dot` | AVX-512BW/VL IQ3_XXS × Q8_K dot (promoted from `experimental/0011`) | `arch/x86/quants.c` |
| `0029-ggml-cuda-per-head-attention-mask` | adapted from llama.cpp `5c008e00085f4d3e394f9a1be649284999de1326` for the pinned GGML base; per-head FlashAttention masks | `ggml-cuda/fattn*` |
| `0030-ggml-cuda-bf16-small-matvec` | adapted from llama.cpp `459ab1cdd3c566168c814b6f50cb1a7e6eb79914` for the pinned GGML base | `ggml-cuda/mmvf.cu` |
| `0031-ggml-cuda-explicit-q8-source-precision` | honor an explicit Q8 activation policy independently of F32 accumulation | `ggml-cuda/ggml-cuda.cu` |
| `0032-ggml-cuda-reference-q8-matmul` | opt-in adaptation of llama.cpp `0fb8f1577` few-column MMQ dispatch and `8fc037672` Q8_1 correction sums; default policy unchanged | `ggml.c`, `ggml-cuda/` |
| `0033-ggml-cuda-inkling-rel-mask` | fused Inkling relative-bias mask builder (table gather - sink + mask -> F16) as one CUDA op; CPU backend rejects it | `ggml.h`, `ggml.c`, `ggml-cpu/`, `ggml-cuda/` |
| `0034-ggml-cuda-cpu-reference-q8k-experts` | opt-in CPU-reference Q8_K quantization and dot order for resident Inkling expert projections | `ggml-cuda/reference-q8k.cuh` |
| `0035-ggml-cuda-mmq-few-small-batches` | missing few-column MMQ implementation from llama.cpp `0fb8f1577`, vendored for patch `0032` | `ggml-cuda/mmq-few.cu`, `ggml-cuda/mmq-few.cuh` |
| `0036-ggml-cuda-batched-reference-q8k-experts` | extend the opt-in reference projection over routed rows while retaining per-token Q8_K arithmetic | `ggml-cuda/reference-q8k.cuh` |
| `0038-ggml-cuda-inkling-fusions` | fused Inkling 2 CUDA chains (short conv, depth mix, loop controller, L2 clip, situ) backported from llama.cpp `0e4e925e8` (#33060) | `ggml-cuda/ggml-cuda.cu`, `ggml-cuda/inkling2.cu`, `ggml-cuda/inkling2.cuh`, `ggml-cuda/norm.cu`, `ggml-cuda/norm.cuh` |
| `0039-ggml-cuda-inkling-depth-mix-vec4` | `float4` Inkling 2 depth_mix, backported from llama.cpp `994cc45e3` | `ggml-cuda/inkling2.cu` |
| `0047-ggml-cuda-mmq-pool-share-hint` | optional per-layer slot-share hint in `op_params[5]` of a pooled `MUL_MAT_ID` weight view for MMQ `J_best` | `ggml.h`, `ggml.c`, `ggml-cuda/mmq.cu` |
| `ggml-host-node/0005-ggml-sched-gpu-cross-device-async-splits` | skip previous-split synchronization only for no-input splits across distinct GPU backends; their allocators and tensor dependencies are independent | `ggml-backend.cpp` |
| `0014-ggml-build-commit-provenance` | preserve the pinned GGML base revision in copied build trees without `.git` | `CMakeLists.txt` |
| `0011-ggml-cuda-mestream-bridge-compat` | bridge-only compatibility hunk for newer upstream context | `ggml-cuda/ggml-cuda.cu` |
| `0012-ggml-impl-export-graph-view` | export graph view from shared ggml | `ggml-impl.h` |

`ggml-host-node/0001-ggml-cuda-host-node` = cuda-host-node-bridge + cuda-host-node-parallel.
`ggml-host-node/0002-ggml-cuda-host-node-parallel-gate` = the prefill-safe gate, re-derived from the integration fork's
`ggml-cuda.cu` (the original patch targeted beellama's text and did not apply to upstream).

Originals of every merged patch are in `obsolete/superseded-by-merge/`.

### Historical patch merge verification (2026-10-05; base `3cf03257f`)

Applying the original 11 patches in sequence and applying the merged series to a
clean checkout of the base give **byte-identical trees** (git tree
`fb8762929ed58d27e41751cc4669b501821b47ae`). A configure against a pristine
upstream checkout applies all seven, and a second configure applies none.
With the gate patch added, the resulting tree is `9b04e2d634ff2645caf8ef08dfd4ffa60c6530fc`; a full
`zeromoe` build against it succeeds (0 errors).

### GGML build revision metadata (2026-10-27)

The GGML CMake project normally discovers `GGML_COMMIT` by walking up from its
source directory. A copied build tree without `.git` could therefore inherit
ZeroMoE's commit and mislabel a performance baseline. Patch `0014` preserves
the revision supplied by ZeroMoE CMake. A configure against a temporary copy
of the pinned `8baabd53b77d1c48c6ef8d3b620436292f3f6231` source, with `.git`
removed, generated `ggml-version.h` containing that GGML revision.

## Patches that did not make the main series

The `debug/` directory is inactive. Its former CMake option was removed; these
patches are not applied and are excluded from build provenance manifests.

- **Pending port** (`ggml-host-node-beellama/`): `backend-host-node-gate`,
  `backend-host-node-coordination`, `backend-host-node-coordination-enable`. They patch beellama's scheduler
  profiling code, which upstream lacks. To use them on upstream, re-express the
  `ggml_backend_sched_profile_is_cpu(...)` checks as `ggml_backend_is_cpu(...)`
  and rebase. Until then, a plain-upstream build runs without host-node
  scheduler coordination.
- `experimental/ggml-bf16-mmvf-cublas-experiment` — env-gated BF16 matvec via cuBLAS.
- `experimental/ggml-scheduler-early-ready-layer13` — Layer-13 predictive staging spike.
- `experimental/ggml-cpu-act32-*.diff` — CPU activation-rounding experiment (32-value `Q8_0` blocks for IQ-quant expert dot products). Rejected on performance (+7-8% on the CPU expert op); see `docs/experiments/ggml-cpu-activation-rounding.md`. Not applied by any build.
- `obsolete/ggml-cuda-cccl-iterators` — upstream now includes `<cuda/iterator>`
  inside its own CCCL guard; the CUDA-11 guard it added is irrelevant on CUDA 13.
