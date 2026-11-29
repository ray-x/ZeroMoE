# Multi-GPU support for every full-graph model (first: Qwen 3.8 Flash)

Status: scoping (2026-11-07), off master `bc8a0b4`; the in-process two-GPU decode path landed 2026-11-29 (whole-layer trailing block, section at the end), together with the IQ3_XXS MTP config.

Requirement (owner, 2026-11-07): **all models support multiple GPUs.** Qwen is the only full-graph family without it
(audit below) and the one the cluster work compares against. The rest of this note is written for Qwen and generalises in the audit below.

## Goal

Run the Qwen 3.8 Flash (qwen4exp) full graph with experts on both GPUs of one host (RTX 3090 24 GB + RTX 5060 Ti 16 GB),
as GLM, Ling, MiMo and DeepSeek V4.1 already do. Today the Qwen graph uses one CUDA device (`g.device`) plus the CPU.

## Audit: second-GPU support per full-graph family (master `bc8a0b4`, grep for `gpu1` / `secondary_device`)

| Family | Graph | Second GPU in one process | How |
|---|---|---|---|
| GLM-5.3 / 5.3 Flash | `models/glm/ggml_glm5next_graph_*` | yes | `g.gpu1`, `hot1` set, `expert1_buffer`, settings `use_gpu1`, `gpu1_hot_gib`, `gpu1_layers` |
| MiMo V2.6 Flash | `models/mimo/ggml_mimo2_graph.cpp` | yes | `m.gpu1`, `AliasedPlacementOptions::secondary_device`, scheduler `{cuda, gpu1, cpu}` |
| DeepSeek V4.1 Flash | `models/deepseek/ggml_deepseek_v41_graph*.cpp` | yes (cache-MoE graph) | `g.gpu1`, scheduler `{cuda, gpu1, cpu}`, pool over vault GPUs |
| Ling 3.1 Flash | shared GLM5Next graph (`ggml_bailingmoe3_graph.cpp` is retired, `ling` flag in `ggml_glm5next_graph_arena.cpp`) | yes (inherits GLM's `gpu1`; not separately measured) | same as GLM |
| Qwen 3.8 Flash | `models/qwen/` | **no** (0 hits) | - |

Shared piece already in the tree: `models/graph/aliased_expert_placement.hpp` ("family-independent", primary + secondary hot
sets, `secondary_device`). GLM and MiMo use it; Qwen has its own graph-owned per-expert split arena instead, so Qwen needs
either the aliased path or a second arena on GPU 1.

## Cross-model rules

* One setting surface for all families (`use_gpu1`, `gpu1_hot_gib`, `gpu1_layers`), not per-family copies.
* A family declares multi-GPU support in its `FullGraphModel` adapter; `docs/design/full-graph-model-onboarding.md` gets a
  gate "runs with 1 and with 2 GPUs": same GGUF, teacher-forced logits vs the 1-GPU control placement (cosine, top-1), and
  a benchmark that names both GPUs (feedback: never write "dual GPU").
* A graph that cannot place on GPU 1 must say so at startup and fail closed, never silently use one GPU.

## What exists

* **GLM** (`models/glm/ggml_glm5next_graph_*.cpp`): `g.gpu1` is a second CUDA backend in the scheduler; per layer the routed
  experts are split into `hot` (GPU 0), `hot1` (GPU 1) and cold (CPU) sets; each set is its own expert matmul on its own
  backend and the partial results are added. Pieces: `second_gpu_device()`, `alias_opt.secondary_device`,
  `g.expert1_buffer`, `assign_gpu1_hot(g, gib)`, `move_expert_to_gpu1()`, settings `use_gpu1`, `gpu1_hot_gib`,
  `gpu1_layers`, `gpu1_min_layer`, `lane_with_gpu1`, `prefill_gpu1` (`models/graph/graph_settings.hpp`).
* **DeepSeek V4.1** (`models/deepseek/ggml_deepseek_v41_graph*.cpp`): scheduler built with `{cuda, gpu1, cpu}` when the
  cache-MoE graph has a second vault GPU.
* **Qwen today** (`models/qwen/`): scheduler `{cuda, cpu}` (`ggml_qwen4exp_graph.cpp:645`,
  `ggml_qwen4exp_graph_decode_prepare.cpp:485`); per-expert hot/cold split builds a GPU branch and a CPU branch per layer
  (`ggml_qwen4exp_graph_build_moe.cpp` ~788-); expert arena, dense arena and state arena are allocated on `g.device`.

## Plan

1. Backend: second CUDA backend in the Qwen scheduler when a second device is configured; `second_gpu_device()` reuse.
2. Arena: a per-expert split arena on GPU 1 (`expert1_buffer`), sized from its own free VRAM; dense weights, KV/GDN/PLE
   state and the head stay on GPU 0.
3. Placement: rank experts globally, fill GPU 0 hot set, then GPU 1 hot set (by byte budget), rest cold on CPU;
   or whole layers on GPU 1 (`gpu1_layers`) as a simpler first step.
4. Graph: third branch (or whole-layer placement) with `ggml_backend_sched_set_tensor_backend` for the GPU 1 tensors;
   check CUDA-graph capture with two devices in one scheduler, the early-ready CPU lane and expert promotion.
5. Gates (CLAUDE.md): `check_full_graph_moe_run.py --full-fit`, teacher-forced logits vs a control placement
   (cosine, top-1; placement changes the numerics, so not bit-exact across placements), then repeated benchmarks.

## Numbers to compare with (UD-Q2_0, `/home/ray/vllm-workspace/qwen3.8-flash-next/UD-Q2_0`)

| Setup | tok/s | Source |
|---|---|---|
| ZeroMoE, one RTX 3090 | ~37.5 (26.7 ms/token, 16 arbitrary prompt tokens) | `docs/design/cluster-pipeline.md` 11b |
| ZeroMoE, two processes, layer split 32 over a 1 GbE link shim | ~37.0 | same |
| llama.cpp (BeeLlama), one process, both GPUs, `-ncmoe 22 -ts 24/16`, tg128 | 26.65 | same |

Target: a single process with both GPUs at least matching the pipeline split without its second process or the 40 KiB hop.

## Change list for Qwen (from reading the code, not yet built)

| File | Change |
|---|---|
| `ggml_qwen4exp_graph.cpp:645`, `ggml_qwen4exp_graph_decode_prepare.cpp:485` | scheduler gets `{cuda, gpu1, cpu}` when a second device is configured (`ggml_shared_backend(second_gpu_device(g.device))`) |
| `ggml_qwen4exp_graph_internal.hpp` (`FullGraph`) | `gpu1`, `expert1_buffer`, `split_gpu1_expert_ids`, bytes counters |
| `ggml_qwen4exp_graph_arena.cpp` `init_device_expert_arena` (386), allocations at 641/670 | second per-expert split arena allocated with the GPU 1 buffer type, sized from `cudaMemGetInfo` on that device (with its own margin); `cudaSetDevice` around it |
| `ggml_qwen4exp_graph_placement.cpp` `plan_expert_vram_split` | rank experts globally: GPU 0 hot set up to its budget, GPU 1 hot set up to `gpu1_hot_gib`, rest cold; or whole layers via `gpu1_layers` |
| `ggml_qwen4exp_graph_build_moe.cpp` (~788-) | per-layer third branch: remap/mask tables for GPU 1, `mul_mat_id` on GPU 1 weights, `ggml_backend_sched_set_tensor_backend(..., gpu1)`, add partial sums |
| `ggml_qwen4exp_graph_decode_prepare.cpp` | VRAM admission check per device (today one `cudaMemGetInfo`); retry/shrink logic must know both |
| settings | reuse `use_gpu1`, `gpu1_hot_gib`, `gpu1_layers` from `models/graph/graph_settings.hpp` |

Open questions to answer by experiment: CUDA-graph capture with two devices in one scheduler; the early-ready CPU lane and
expert promotion with a second hot set; whether prefill should use GPU 1 (`prefill_gpu1`); the cross-device copy cost of the
activations per layer over PCIe Gen3 x8 (the 5060 Ti slot).

## Design decision after reading `init_device_expert_arena` (2026-11-07)

`init_device_expert_arena` (`ggml_qwen4exp_graph_arena.cpp:386-700`) is entangled with the soft-pin tiers, the whole-layer
clamp/retry loop (`--g.device_expert_layers`), the Option-B hot-mask sync, the one-GiB free-VRAM floor and the borrowed-arena
path (`expert_source_graph`). A second per-expert arena inside it would have to repeat all of that for a second device.

So the first Qwen two-GPU placement is **whole layers on GPU 1**, with its own small allocator, not another per-expert hot set:

1. `gpu1_layers` (existing setting) names a contiguous layer block whose three routed-expert tensors per layer are uploaded
   once into one `ggml_backend_buft_alloc_buffer(gpu1 default buffer type, bytes)` (`g.expert1`), after `cudaSetDevice(gpu1_device)`.
   Sized from `cudaMemGetInfo` of GPU 1 with its own floor; if it does not fit, fail closed (no silent single-GPU run).
2. Those layers' `MUL_MAT_ID` nodes read GPU 1 tensors and are pinned to `g.gpu1` with `ggml_backend_sched_set_tensor_backend`; the
   scheduler inserts the activation copy GPU 0 -> GPU 1 and the partial result copy back (2 x 10 KiB per layer over PCIe).
3. Layers on GPU 0 keep today's paths untouched (device block, Option-B split, DDR/CPU), so single-GPU behaviour cannot change
   when `gpu1_layers` is empty.
4. A per-expert hot set on GPU 1 (the GLM `hot1` model) comes later, once whole-layer placement passes the gates.

Whole layers fit the 5060 Ti's budget naturally (about 0.66-0.72 GiB per 512-expert layer on UD-Q2_0, so ~14 layers in 11 GiB) and
are what the cluster split already measured as fast (node B: 16 resident layers, 2 scheduler splits).

## Refined first placement and the sites it touches (2026-11-07)

Placement v1 = **a leading block of layers on GPU 0 (`device_expert_layers`, existing) plus a trailing block on GPU 1**
(`gpu1_expert_layers`, new), the rest on the CPU. Same shape as the two-process cluster split, inside one process. The GPU 1
block is a second bump arena (`expert1`) bound exactly like `g.expert`: `ggml_backend_tensor_alloc(expert1.buffer, t, addr)`
makes the scheduler run that layer's `MUL_MAT_ID` on the GPU 1 backend, and `cudaMemcpy` into a device pointer of another
device works under UVA.

Every place `expert.*` is used must handle `expert1` (grep `expert\.\(buffer\|base\|capacity\|used\)`):

| Site | What to do |
|---|---|
| `ggml_qwen4exp_graph_internal.hpp` ~673, 907-921 | `expert1` field (same struct as `expert`); free it in the destructor unless borrowed |
| `ggml_qwen4exp_graph_arena.cpp` 386-404 (borrowed arena), 670-735 (alloc), 745 (log) | allocate `expert1` on GPU 1 (`cudaSetDevice`, its own floor), borrow it with the source graph |
| `ggml_qwen4exp_graph_arena.cpp` 365-380 | `graph_expert_projection_resident()` also true for the GPU 1 block (`gpu1_block_covers`) |
| `ggml_qwen4exp_graph_expert_bind.cpp` 19-22, 69-72, 101-136, 192, 231, 277 | `expert_buffer_for_addr` and `bind_or_allocate_expert` pick the arena by `g.expert_alloc_layer`; the early `!g.expert.buffer` guards must accept a GPU-1-only layer |
| `ggml_qwen4exp_graph.cpp` 206-230, 246, 508-530, 741-774 | prefill-to-decode arena transfer: move/copy `expert1` too, reset it with `expert` |
| `ggml_qwen4exp_graph_decode_prepare.cpp` 686-721, 808 | decode arena reuse check compares `expert1` capacity as well |
| `ggml_qwen4exp_graph_build.cpp` 223-225, 1215, 1337 | residency predicate and log lines |
| `ggml_qwen4exp_graph_build_moe.cpp` 1133-1135 | CPU-layer predicate must treat GPU 1 layers as resident |
| `ggml_qwen4exp_graph_placement.cpp` ~602 | VRAM planning must subtract the GPU 1 block from GPU 1's budget, not GPU 0's |

Not written yet because none of it can be compiled until the host is free; the scheduler hook (`6027177`) is the only code so far.

## First measurement (2026-11-07, branch `qwen-two-gpu`, commit `acee90f` + `e6c4a6d`)

Model `UD-Q2_0` (3 shards, `/home/ray/vllm-workspace/qwen3.8-flash-next/UD-Q2_0`), one process, `zeromoe bench`, prompts
`bench/prompts/short.txt` (28 tokens) and `mid.txt` (743 tokens), 128 new tokens, 3 repetitions + 1 warm-up, alternating runs,
host otherwise idle. Config: `configs/bench/qwen38_ud_q2_0_two_gpu_3090_5060ti.toml` (RTX 3090: leading 20 layers' experts,
14.75 GiB; RTX 5060 Ti: trailing 17 layers' experts, 11.95 GiB, `graph_gpu1_layers = "17"`; 11 layers on the CPU).
Control: RTX 3090 alone, 12,000-expert global hot set (`hot_ud/base.toml`, 24 layers' worth of experts on the GPU).

| Prompt | Metric | 3090 alone (2 runs) | 3090 + 5060 Ti, one process (2 runs) |
|---|---|---|---|
| short (28) | decode tok/s | 40.85 / 40.70 | 37.38 / 37.14 |
| short (28) | prefill tok/s | 28.5 / 28.3 | 76.4 / 79.5 |
| mid (743) | decode tok/s | 39.16 / 38.82 | 37.77 / 37.80 |
| mid (743) | prefill tok/s | 202.5 / 202.0 | 499.1 / 496.1 |

* Decode is 92-95% of the single card with 37 of 48 layers GPU-resident instead of ~24: the scheduler splits fell from 98 to 58
  but every layer's activation now crosses PCIe (3090 <-> 5060 Ti x8) twice per step, and the 11 CPU layers remain.
* Prefill is 2.5x faster (mid: 202 -> 499 tok/s) because more experts are on GPUs.
* Output check (greedy, short prompt, 80 tokens): both configs give a coherent, equivalent answer that diverges after ~25
  tokens ("simplified version of" vs "simplified model of"). This is a smoke check, not the parity gate: teacher-forced logits vs
  the single-card control (cosine, top-1) are still to be done, and the `check_full_graph_moe_run.py` gate.
* Not tuned: the 20 + 17 split, the CPU layers' position, and whether the 17 GPU 1 layers should sit next to the GPU 0 block to
  cut the number of PCIe crossings. A first-cut result only.

## Placement sweep (2026-11-07, same build, same prompts, alternating runs on an idle host)

Decode tok/s, mean of 3 repetitions per run (range in parentheses); `UD-Q2_0`, one process. RTX 3090 = leading block,
RTX 5060 Ti = trailing block, remaining layers on the CPU. Control = RTX 3090 alone, 12,000-expert hot set (3 runs).

| Layout (3090 + 5060 Ti layers) | CPU layers | short decode | mid decode | short prefill | mid prefill |
|---|---|---|---|---|---|
| control: 3090 alone | - | 40.85 / 40.70 / 41.21 | 39.16 / 38.82 / 39.49 | 28.4 | 202 |
| 20 + 17 | 11 | 37.38 / 37.14 | 37.77 / 37.80 | 76-80 | 496-499 |
| 22 + 18 | 8 | 40.16 / 40.16 | 38.84 / 39.37 | 96 | 341 |
| 23 + 19 | 6 | 40.90 / 41.50 | 39.72 / 41.51 | 109 | 275 |

* 23 + 19 is level with the single card on short prompts (+0.7%, inside the run-to-run spread) and +0.6% to +5% on the mid
  prompt (2 runs). Each extra GPU-resident layer is worth ~0.5 ms/token of decode (37 -> 42 layers: 26.8 -> 24.4 ms).
* Prefill is faster than the single card in every layout (1.4-4x) but falls as the 3090 arena grows (mid: 499 -> 341 -> 275
  tok/s); the cause (less 3090 memory for prefill workspace) is not confirmed.
* Whole-layer blocks leave the remaining layers fully on the CPU and keep cold experts on the GPUs. A per-expert hot set across
  both cards (GLM `hot1` style) could keep ~99% of routed activations on GPU; not built.

## Revised direction (owner feedback, 2026-11-07): per-expert hot sets on both GPUs, in-layer

The block placement above (GPU 0 leading layers, GPU 1 trailing layers) runs the two cards one after the other on a token: it is
a pipeline inside one process and cannot use both cards' compute on the same layer. GLM, MiMo and DeepSeek do it differently:
per layer, hot experts on GPU 0, hot experts on GPU 1, cold on the CPU, all three branches built in the same layer and added
(`ggml_glm5next_graph_build.cpp`: `partial_map_hot1`, `moe_partial::make_branch_inputs`, `run_branch(..., g.gpu1)`, `ggml_add`).
The block placement stays as `gpu1_layers` (best for prefill: 2.5x), but the main two-GPU mode becomes per-expert.

Qwen anchors for the port (all in `models/qwen/`):

| Piece | Where | Change |
|---|---|---|
| Route remap/mask tables | `ggml_qwen4exp_graph_build_moe.cpp` `build_expert_split_tables` (541-598); `ExpertSplitTables` (`..._internal.hpp:1058`) | take a second id list; three index maps (gpu0, gpu1, cpu), add `remap_gpu1`, `mask_gpu1` |
| Branch build | `..._build_moe.cpp` ~925-1030 (`hot_ffn = expert_ffn(ctx, hot_w, input3, ids_gpu)`, `hot_weighted = ggml_mul(..., weights_gpu)`, `experts = ggml_add(hot_weighted, cold_weighted)`) | a `hot1_ffn` with GPU 1 weights/ids, its three nodes pinned with `ggml_backend_sched_set_tensor_backend(g.sched, n, g.gpu1)`, `hot_weighted = ggml_add(hot_weighted, hot1_weighted)` |
| Per-layer GPU 1 expert ids | `FullGraph::split_gpu_expert_ids` (`plan_expert_vram_split`, `..._placement.cpp`) | new `split_gpu1_expert_ids`; the planner ranks experts globally, fills GPU 0's budget, then GPU 1's, rest cold |
| GPU 1 split tensors | `expert_weight_split` / `build_split_gpu_tensor` (`..._expert_bind.cpp`) | `SplitExpertWeight` gets `.gpu1`; its compact tensor is bound into `expert1` (already exists) |
| Early-ready CPU lane, promotion, soft tier | `..._build_moe.cpp` early-ready block; `arena.cpp` soft segments | v1: disable them on layers with a GPU 1 set (fail closed), then revisit |

Order of work: (1) planner + `expert1` sizing for per-expert sets, (2) tables + branch, (3) teacher-forced parity against the
single-card control, (4) benchmark vs the block mode and the 3090 alone.

## Per-expert two-GPU path: results (2026-11-07, commits up to `d837940`)

Model `UD-Q2_0`, one process, RTX 3090 + RTX 5060 Ti. GPU 0 = 12,000-expert global pool (16.96 GiB: 10.92 GiB hard arena + 6.04 GiB
soft tier); GPU 1 = `graph_gpu1_hot_gib = 11.5` of the next-hottest experts (`expert1`). Survey coverage of routed activations:
12,000 experts 87.9%, 20,123 experts 99.1%.

**Bugs found on the way (all fixed):** (1) GPU 1 tensors were redirected into a GPU 0 soft-tier segment (380 MB), so most of GPU 1's
set fell to the CPU: 2 tok/s. (2) The early-ready CPU lane was switched off on layers with a GPU 1 set, so cold experts used the
synchronous scheduler path: 34.7 / 34.3 tok/s (short / mid); with the lane on: 41.6 / 40.5. (3) `ExpertSplitTables` GPU 1 fields had to
go last because the early lane brace-initialises the first four.

**Decode tok/s (bench: short 28-token and mid 743-token prompts, 128 tokens, 3 reps + warm-up, alternating runs):**

| Config | short | mid |
|---|---|---|
| 3090 alone (control, same session) | 41.55 | 39.67 |
| GPU 1 experts from layer 0 (8,107 experts, 48 layers) | 41.93 | 40.29 |
| GPU 1 experts from layer 24 (6,337 experts, 24 layers) | 42.23 | 40.46 |
| GPU 1 experts from layer 31 (4,501 experts, 17 layers) | 42.62 | 39.02 |

All variants are within about +-3% of the single card (single runs of 3 repetitions; the spread between repeated control runs was
40.7-41.6 short, 38.8-39.7 mid). **More VRAM did not make decode faster.**

**Why (nsys, last ~20 decode steps of the 8,123-expert run, early lane off):** the host thread spent ~25 of 29 ms per token inside CUDA
calls: 104 `cudaGraphLaunch` (9.5 ms), 387 `cudaStreamSynchronize` (8.1 ms), 245 `cudaEventSynchronize` (3.5 ms), 207
`cudaMemcpyPeerAsync` (2.2 ms). The 3090's kernels were busy 9.9 ms/token, the 5060 Ti's 0.98 ms; P2P copies themselves took only
0.45 ms/token. `nvidia-smi topo -p2p r` reports "NS" (no peer-to-peer) between the cards, so each cross-card copy is host-staged.
The single-card control was not profiled the same way, so how much of the host time it shares is unmeasured.

**Parity (teacher-forced, 48 steps, short prompt, tokens from the 3090-alone run; `bench/compare_decode_logits.py`):**
control repeat vs control: bit-identical (all deltas 0, top-1 100%). Two-GPU (layer-24 config) vs control: top-1 agreement 95.8%
(46/48); the two disagreements are near-ties (steps 3 and 37, control margins 0.012 and 0.035 logits, control top-1 is the
candidate's rank 2); mean KL 0.00072, max KL 0.0067, mean RMS logit delta 0.056 (max 0.15), mean teacher-NLL delta -0.0015. This is the
size of change a CPU<->GPU placement move produces (docs/experiments/ggml-cpu-activation-rounding.md). It is NOT the llama.cpp parity
gate required by CLAUDE.md for onboarding; that comparison has not been run.

**Conclusion:** the second GPU works and is numerically sound for a placement change, but on this box decode is bound by per-token host
synchronisation, not by expert residency, so the extra VRAM yields no speed-up. Prefill (block placement) does benefit (up to 2.5x).
Next lever: fewer launches and syncs per token (applies to the single-card path too), then a profile of the control for comparison.

## Control profile and what it rules out (2026-11-08)

nsys of the 3090-alone control (same method as the two-GPU run, last ~20 decode steps, `UD-Q2_0`, 12,000-expert pool, early-ready
lane on, 98 splits):

| Host CUDA API per token | Control (3090 alone) | Two-GPU run with the early lane OFF (146-194 splits) |
|---|---|---|
| `cudaGraphLaunch` | 33 calls, 8.5 ms | 104 calls, 9.5 ms |
| `cudaEventSynchronize` | 36 calls, 6.5 ms | 245 calls, 3.5 ms |
| `cudaStreamSynchronize` | 6 calls, 1.1 ms | 387 calls, 8.1 ms |
| GPU 0 kernels busy | 9.1 ms | 9.9 ms |

Per token the 3090 computes ~9 ms of a ~24.5 ms token in both cases; the rest is graph-launch cost (~260 us per launch, one launch per
scheduler split segment) and waiting on the CPU lane. The per-expert two-GPU path with the early lane on (the shipped configuration)
shows the same speed as the control, so the second card neither adds nor removes that structural cost.

**Ruled out:** dropping the CPU branch on layers with no cold experts. With the 3090's 12,000 and with 20,123 experts (both cards) no
layer has all 512 experts hot (0 of 48; only the top 23,000 would give 13 layers of >=500), because each layer keeps a tail of rarely
used experts. All experts do not fit in 40 GB (34.8 GiB needed, 28.5 GiB available after dense weights).

**What is left (not attempted):** fewer, larger graph launches (a ggml-cuda scheduler change: one CUDA graph per run of GPU splits
between CPU-lane syncs), or removing the CPU lane's sync points. Both are changes in the shared ggml scheduler/early-ready code that
affect every Qwen run, so they need their own branch and the full gate (llama.cpp parity, matched benchmark).

## Correction: the host cost scales with kernel count, not launch count (2026-11-08)

Earlier note said "fewer, larger graph launches". Reading the pinned ggml (`ggml-cuda.cu` ~4855-4925) and the control trace shows that is
the wrong lever: each split's CUDA graph is captured once and replayed with a plain `cudaGraphLaunch` (no per-token node update when
properties are unchanged). Host time per launch is roughly proportional to the kernel nodes in the graph:

* Control (3090 alone) per decode token: ~2,806 kernels, 33 launches, 8.54 ms in `cudaGraphLaunch` = ~3.0 us per kernel node.
* The kernel mix: 623 `k_bin_bcast<add>`, 368 `quantize_q8_1`, 368 `mul_mat_vec_q` (13 us avg, the real work), 262 `scale_f32`,
  235 `k_bin_bcast<mul>`, 141 `rms_norm_f32`, 123 `sigmoid`, 115 `mul_mat_vec_f<bf16>`. Over 1,800 kernels run 1-2 us each.
* So ~9 ms of 24.5 ms is GPU work, ~8.5 ms is the host issuing 2,800 tiny nodes, and the rest is waiting on the CPU lane.

The effective fix is kernel fusion in the Qwen graph / ggml-cuda (residual add + scale, add + rms_norm, quantize fused into the
matmul input, sigmoid*mul gates, router softmax/topk), each of which needs a same-input boundary A/B per CLAUDE.md. That is a
ggml-cuda patch series with its own gate, not something to land in this branch. Rough ceiling: halving the kernel count would save
~4 ms/token (~15% decode) on every Qwen run, single card, two-GPU and cluster alike.

## Negative result: separate top-k reductions per branch (commit `13cad47`, reverted)

Idea: in the split MoE path reduce the hot, GPU 1 and cold branches over top-k separately (so ggml-cuda's MUL -> views -> ADD chain
fusion fires per branch) and add the [D,S] sums, instead of adding the branches first and then reducing. Clean reruns (2 per config,
no overlap, `UD-Q2_0`, short / mid decode tok/s):

| Config | Before | With the change |
|---|---|---|
| 3090 alone | 40.7-41.6 / 38.8-39.7 | 40.40, 40.47 / 38.59, 38.55 (about -1%) |
| Two-GPU, GPU 1 experts from layer 24 | 42.23 / 40.46 | 37.46, 37.56 / 35.86, 36.04 (about -11%) |

It also changed the logits (teacher-forced vs the previous build: top-1 95.8%, mean KL 0.0008, max KL 0.013 on the single card), so
it was neither faster nor bit-exact. Reverted. The kernel-count analysis stands (2,806 kernels/token, ~3 us host per kernel node), but
the add chains are not the lever; fusing them did not reduce token time. The first benchmark of this change was invalid because
another session's job overlapped; the numbers above are the clean reruns.

## Where the GPU idle time actually goes (control trace, 2026-11-08) -- supersedes the kernel-count explanation

Control (3090 alone, 12,000-expert pool, early lane on), last ~20 decode steps of the nsys trace, GPU 0 only:

* Summed GPU idle between kernels: **15.9 ms of a ~24.5 ms token**.
* Gaps under 20 us (2,438 per token): only **0.37 ms**. So kernel *count* / per-kernel launch is NOT the problem (the fused-reduction
  experiment confirmed this: no gain).
* **33 long gaps per token (0.1-2 ms each) = 14.8 ms.** One per CPU-lane hand-off; the kernel that starts after the gap is the
  `k_bin_bcast` add that joins the hot and cold branches.
* Inside those gaps the host is in `cudaGraphLaunch` of the NEXT segment (~211 us each): **6.9 ms/token of the 14.8 ms is graph-launch
  time on the critical path**. The rest (~7.9 ms) is the CPU lane's compute, copies and event waits.

Mechanism: ggml's scheduler runs the segments in order on the host: wait for the GPU segment, run the CPU lane, copy its result back,
and only then launch the next segment's CUDA graph. The launch (~0.2 ms for a ~70-node graph) is serial with the lane.

**Lever:** enqueue the next segment's graph BEFORE the CPU result exists, with its first node waiting on a device-visible flag
(`cuStreamWaitValue32` on pinned memory the lane writes, or a host-function-signalled event), so the launch overlaps the lane.
Upper bound if the whole 6.9 ms is hidden: ~17.6 ms/token (~57 tok/s, +28%) on every Qwen run (single card, two-GPU, each cluster
node). It changes the scheduler's early-CPU path (the hooks behind `ggml_backend_sched_early_cpu_supported`, in the host-node patch
set, not in `patches/ggml`) and needs the full gate. Not attempted here.

### Design sketch for hiding the graph launch behind the CPU lane (not implemented)

Where it lives: `ggml_backend_sched_compute_splits` (`ggml-backend.cpp` ~1925-2030 in the pinned ggml) plus the early-ready lane
(`models/graph/early_ready_lane.hpp`, `patches/ggml-host-node/0003-ggml-scheduler-early-ready-private-cpu.patch`). Today, per layer:

1. GPU split k: `cudaMemcpyAsync` inputs, `cudaGraphLaunch` (~0.2 ms host), record event.
2. CPU-lane split (`zeromoe_ggml_sched_early_cpu`): host BLOCKS on the CUDA input event, then computes the cold experts inline.
3. Host copies the cold result back (H2D), then launches GPU split k+1 (another ~0.2 ms in `cudaGraphLaunch`) while the GPU idles.

Proposed order for a CPU-lane split followed by a GPU split:

1. Enqueue GPU split k+1's graph first. Its first node is a stream-side wait on a 32-bit flag in pinned host memory
   (`cuStreamWaitValue32`, supported on the 3090 and the 5060 Ti; the runtime-API equivalent is a tiny spin kernel on the flag).
2. Run the lane inline as today, but write the cold result straight into a pinned, device-mapped buffer and then set the flag.
3. The join `add` reads the cold result from that mapped buffer (about [D, topk] floats, tens of KB over PCIe) instead of from an async H2D copy.

Costs and risks to gate: (a) a spin or wait node holds an SM while the lane runs, (b) CUDA-graph capture must treat the wait node as a
fixed-address input (the flag address never changes, so it should capture), (c) correctness: the flag write must be ordered after the
result writes (release fence), and a stale flag between tokens must be impossible (use a monotonically increasing token counter as the
awaited value), (d) the two-GPU graph has the same pattern per GPU 1 split. Acceptance: bit-identical logits to the current scheduler
(this changes ordering, not arithmetic), then the matched benchmark against the 3090 alone and the nsys gap histogram (target: the
~33 long gaps per token shrink from ~0.45 ms to ~0.25 ms).

## Re-measure on the full current ggml series (2026-11-08)

The earlier numbers used a stale shared ggml (no patches 0015/0016, sm_86 only, 5060 Ti on JIT PTX). Rebuilt with the
full patch series, native sm_86 + sm_120a (146 images each), UD-Q2_0, RTX 3090 (+ RTX 5060 Ti), 2 runs each, decode tok/s:

| config | short | mid |
|---|---|---|
| 3090 alone, 12,000-expert pool | 45.61 / 45.67 | 42.96 / 43.75 |
| 3090 + 5060 Ti per-expert (layer-24 config) | 45.32 / 45.40 | 43.49 / 43.51 |

The current ggml is about 10% faster for both; the two-GPU path is still level with the single 3090 (within noise), so the
conclusion (extra VRAM does not speed decode; host-bound) stands. Raw logs: `_perf_runs/20261104/q2g/native/`.

### Cluster re-measure on native ggml (2026-11-08, real-text prompt, 32 live steps, UD-Q2_0)

Same binary/ggml for both: whole model on the RTX 3090 = 21.54 ms/token (46.4 tok/s). Two-process TCP split 30:18,
A (3090, layers 0-29) 12.52 ms + B (5060 Ti, layers 30-47) 15.14 ms + link 0.16 ms = 27.81 ms/token = 36.0 tok/s (78% of whole).
B costs 0.84 ms/layer vs A 0.42 ms/layer; a single-stream pipeline is serial, so the sum, not the max, sets the speed, and the
network (0.16 ms) is not the loss: the slower 5060 Ti stage is. Logs: `_perf_runs/20261104/{whole_native,net_native}`.

Split-point test (same setup): split 38:10 gives A 18.08 + B 12.03 + link 0.16 = 30.28 ms/token (33.0 tok/s), worse than 30:18
(36.0). B's last layers cost ~1.2 ms/layer (smaller hot pool, more experts on the CPU lane), so moving layers does not
close the gap; the layer split stays below one 3090 whatever the cut. Configs: `_perf_runs/20261104/hot_ud/{a,b}38.toml`.

## Whole-layer placement on GPU 1, decode (landed 2026-11-29)

Status: implemented on `perf/qwen-decode-two-gpu`, merged with the MTP config.
This is the in-process two-GPU path for IQ3_XXS; the earlier per-expert split
(`graph_gpu1_hot_gib` + `graph_gpu1_min_layer`) remains the fallback.

### Why

The per-expert split gives each layer's GPU-1 experts their own matmul and adds
one GPU0->GPU1->GPU0 handoff **per layer**. Node-level trace of steady decode
(21.8 steps, GPU-1 kernels grouped by layer burst):

| per GPU-1 layer | |
|---|---:|
| GPU-1 kernels (the experts it took over) | 31.3 us |
| gap GPU0 -> GPU1 (input handoff) | 82.3 us |
| gap GPU1 -> GPU0 (return handoff) | 49.9 us |
| total | ~163 us |

132 of the 163 us is cross-device serialization, not compute. The scheduler
trace shows the handoff already uses `cpy_tensor_async` (peer copy + event on
the source stream, no host synchronize), so there is no scheduler-side fix;
the cost is the price of splitting a sequential layer. Removing the split is
the only lever.

### What changed

* `DeviceArena dense1`, `state1` in `models/graph/graph_core.hpp`; `dense1_addrs`,
  `state1_addrs`, `state_slots` in `FullGraph`.
* `gpu1_layer_block_covers()` (config-driven, decode-only) names the trailing
  `graph_gpu1_layers` layers.
* `init_device_dense_arena()`/`init_device_state_arena()` split their byte
  accounting by block and allocate `dense1`/`state1` on the second device;
  `resident_tensor()` and `new_device_state_tensor(layer)` route block tensors
  there.
* `plan_expert_vram_split()` excludes block layers from the GPU-0 hot set, so
  `graph_expert_projection_resident()` binds every block expert into `expert1`
  (12.29 GiB for 12 layers x 512 experts) instead of the GPU-0 arena.
* Prefill->decode arena borrowing is deliberately disabled for this config
  (the prefill graph has no device-1 arenas); the decode graph is built fresh.

With all of a layer's tensors on device 1, the scheduler assigns its whole
chain to backend 1, so a token crosses once on entry and once on exit. Example
decode graph: 6126 nodes, `cuda=4715 cpu=37 other=1374`, 76 splits (the ml36
split control had 122 splits and 219 transitions).

### Memory

| item | GiB |
|---|---:|
| `dense1` (274 tensors) | 0.83 |
| `state1` (KV/GDN, 2048 ctx) | 0.04 |
| `expert1` (12 layers, all experts) | 12.29 |
| GPU-0 dense / state / hot experts | 3.69 / 0.49 / 15.58 (8,179 experts over 36 layers) |

### Measured

Config `configs/bench/qwen38-flash-iq3xxs-two-gpu-wholelayer.toml`
(`graph_gpu1_layers = "12"`, `graph_gpu1_hot_gib = 0`), mid.txt 743-token
prompt, 128 generated tokens, 2 reps, MTP `draft_n_max=1`, interleaved:

| arm | steady graph decode | bench decode_tok_s | TTFT |
|---|---:|---:|---:|
| 1x 3090, same config | 24.74 / 27.43 | 39.24 / 42.66 | 6.87 s |
| 2x GPU, ml36 split | 26.65 / 26.73 / 26.24 | 39.61 / 42.44 / 41.83 | 8.4 s |
| 2x GPU, whole-layer | **28.56-29.38** | **45.12-45.70** | 9.58 s |

`--full-fit` PASS on every arm; step-0 logits bit-identical to one 3090
(max abs diff 0), top-1 8/8, min cosine 0.99920; MTP output text identical at
32 tokens. `n_max=1` beats `2` under whole-layer (46.05/45.78 vs 42.22/43.29;
acceptance 85.3% -> 65.1%).

### Open: end-to-end cost

`decode_wall_tok_s` at 128 tokens is 17.52/17.33 vs 23.41/24.62 on one 3090,
because decode setup is 3.96 s vs 1.70 s (+2.26 s: the per-prompt `expert1` +
`dense1` upload). Excluding setup the steps are faster (38.2/37.4 vs 33.9/36.6
tok/s); break-even is roughly 700-3,900 generated tokens. Fixing it needs
GPU1-only arena retention (keep `dense1`/`expert1` across prefill, rebuild the
GPU-0 arenas); an earlier attempt never took the borrow branch and its slow
readings were a neighbouring CUDA build.

### Alternative: speculate on GPU 1 instead of hosting layers

Spatial splitting can only redistribute one token's work; the second card
never overlaps the first. DeepSeek's DSpark pipeline is temporal: the worker
verifies position p while the other node passes a guess at p+1, with rewind on
a miss (`models/spec/pipeline.hpp`), and measures 39.3-41.2 tok/s vs 26.4-27.7
for the same two hosts without it. The Qwen analogue is to run the MTP draft
on GPU 1 while GPU 0 verifies. Budget: 5.5 ms/cycle of draft against a
~48.5 ms/cycle wall (~11%), with a 2.1 GB one-time upload. This is an
alternative to whole-layer placement, not additive.
