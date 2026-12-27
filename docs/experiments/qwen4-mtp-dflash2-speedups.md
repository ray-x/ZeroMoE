# Speculative decode speedups on Qwen4-35B-A3B (MTP, DFlash2), and how to port them

Date: 2026-12-12. Branch `feat/qwen4-single-graph-window`.

Setup: Qwen4-35B-A3B UD-IQ4_NL on one RTX 5060 Ti (PCIe 3.0 x8). Experts are split between VRAM (10.9 GiB hot set)
and DDR (cold experts, run on 6 CPU threads). Benchmark: the sampled conversation prompt
`bench/qwen4/conv-user.txt` (configs `sampled-mtp1-subset.toml` and `adapt-k7-g0.38.toml`, kept outside git
in `build_mtp_results/2026-12-11-rowcost/`), 600 tokens, `--bench-stop-eos`, seeds
777-780, 2 reps + 1 warmup. Every change below kept the generated text identical on every seed (bit-for-bit
output).

All numbers here also depend on ggml patch 0046 (two warps for 2-4 column MMVQ). It was in the local ggml build the
whole time but was only committed as a patch on 2026-12-12; without it MTP drops to ~148 and DFlash2 to ~146. Build
ggml from `patches/ggml` (`scripts/build_ggml.sh`) and never from a hand-edited tree, or these numbers will not
reproduce.

| Commit | MTP depth 1 (4-seed mean) | DFlash2 K=7 (4-seed mean) |
|---|---:|---:|
| 43966806 (start) | 142.6 | ~149 (same-day equivalent of the 153.6 measured on 2026-12-10) |
| 8e77b610 cold op split | 145.7 | 152.1 |
| 6a66a29d changed-rows upload | 146.8 | 153.6 |
| ad893a25 fork export kernel | 149.3 | 155.9 |
| af9214df no sync-lane doorbell | 149.9 | 155.4 |
| c1f72e0f draft support forwarded | **152.6** | **155.2** |

Per-seed numbers are in `configs/bench/perf-baselines.md`.

## Where the time was

A verify window at S=2 took ~12.5 ms, and the GPU was busy ~10 ms of it. Every gain below shortens one of
three things:

1. **The per-layer host chain.** The decode window is split per layer into a GPU split and a CPU split; the
   CPU split runs the cold experts. For each of the 40 layers, the host:
   - waits for the GPU's router output (fork event);
   - computes the cold experts;
   - uploads the result;
   - launches the next GPU split.

   Anything on that chain is paid 40 times per window. When it outlasts the GPU's hot-expert work after the
   fork, the GPU idles.
2. **The CPU cold-expert compute itself**, which is on the chain for layers that have a cold route.
3. **Host work between windows**: sampling, readbacks, the draft step.

A cost of a few µs per layer is ~1% of the window. Count per-layer operations, not per-window ones.

## How to find these (measurement playbook)

`ZEROMOE_QWEN4EXP_DECODE_MARKERS` and `ZEROMOE_QWEN4EXP_COLD_FUSED_TIMING` were removed on 2026-12-27; the last commit that has them
is `8e648dae`. The `nsys` steps still work.

- **Lane breakdown:** `ZEROMOE_QWEN4EXP_DECODE_MARKERS=1` prints `[QWEN4EXP-WINDOW-LANES] wait/cpu/gap` and
  `[QWEN4EXP-WINDOW-TAIL]`. `gap` is host time from one lane exit to the next lane start. It contains the merge
  upload, the scheduler and the next graph launch.
- **Host API per layer:** `nsys profile --trace=cuda`, export to sqlite, then list `CUPTI_ACTIVITY_KIND_RUNTIME`
  for a 1 ms slice of steady decode. Each layer showed up as memcpy → event → `cudaGraphLaunch` (~40 µs) →
  `cudaEventSynchronize`.
- **Copies by size and kind:** join `CUPTI_ACTIVITY_KIND_MEMCPY` with RUNTIME on `correlationId`. Group by
  `copyKind, srcKind, dstKind, bytes`, and compare API time with DMA time. Pageable copies (`srcKind/dstKind = 0`)
  are synchronous.
- **GPU busy per window:** run with `--cuda-graph-trace=node`, then sum `CUPTI_ACTIVITY_KIND_KERNEL` durations over
  the last second. Without node tracing, a whole graph shows up as one activity and the idle numbers are wrong.
- **Host phases:** `nsys --trace=cuda,nvtx`, then total the `NVTX_EVENTS` ranges by name: `mtp.verify_window`,
  `mtp.draft_step`, `mtp.sampling`, `lane.run`, `win.readback`.
- **Sampler:** `ZEROMOE_SAMPLING_PROFILE=1` gives the mean time per call. A mean of 84 µs hid a split of
  0.003 ms and 0.24 ms. Split by path (support list present or absent) before you conclude anything.
- **CPU expert op:** `ZEROMOE_QWEN4EXP_COLD_FUSED_TIMING=1` gives per-layer wall time and the cold expert count.
  Compare bytes read per call against the measured DDR bandwidth (43 GB/s at 6 threads on this host).
- **PCIe:** `nvidia-smi --query-gpu=pcie.link.gen.max,pcie.link.width.current`. This card is gen 3 x8, about
  6.3 GB/s measured, so 128 KB costs 21 µs.

## The five changes, and how to port each

### 1. CPU expert kernel: don't chunk work by the activation quant block (8e77b610)

- **Symptom:** the cold op took 128 µs for ~1.2 experts (1.7 MB), about 14 GB/s, while the host does 43 GB/s.
- **Cause:** phase 1 (gate/up → SwiGLU) was split into units of `rows1` rows. `rows1` is the down projection's
  activation quant block, and Q8_K is 256 values wide. With FF=512, an expert had **2 work units for 6
  threads**.
- **Fix:**
  - Run phase 1 in 16-row units that write float activations into a per-slot buffer.
  - After a barrier, quantize in the same 256-value blocks.
  - The values and blocks are unchanged, so the output is bit-identical (`cold_ffn_fused_test`: 18 type sets
    pass).
- **Port:** look at any CPU expert kernel that sizes its parallel units from a quant block or a large row tile:
  - GLM-5 Next offload ops (`models/glm/ggml_glm5next_graph_offload.cpp`, `..._stage.cpp`);
  - DeepSeek V4.1 decode (`models/deepseek/ggml_deepseek_v41_graph_decode.cpp`);
  - Qwen `remote_expert_lane.cpp`.

  The rule: units per expert must be at least the thread count, for the smallest expert count you see in decode
  (usually 1).

### 2. Upload only the cold-output rows that changed (6a66a29d)

- **Symptom:** a 131,072-byte host-to-device copy after every CPU split, 21 µs of DMA each (about 29 per window).
- **Cause:** the lane uploaded its whole `[D, topk, S]` float output, although only ~1.2 of the 16 slots
  are nonzero. Layers with no cold route also cleared all 128 KB and scanned all 32K values.
- **Fix:**
  - Track which rows are nonzero on the host and in the device copy.
  - Upload one span covering the rows that differ.
  - On all-hot layers, clear only the rows the last cold call wrote, and skip the scan.

  The merge is `hot + cold`, so zero rows add the same bits.
- **Port:** this lives in the shared `EarlyReadyLane` (`models/graph/early_ready_lane.hpp`). GLM-5 Next and MiMo
  use the same lane and get it automatically wherever `async_output_copy` is on (the default). For another
  family's private CPU-to-GPU merge, apply the same rule: send only the rows the CPU actually produced.

### 3. One export kernel instead of copies at the fork (ad893a25)

- **Symptom:** each layer's GPU split ended with a D2D snapshot plus four D2H `cudaMemcpyAsync` readbacks (input,
  routes, weights, position), then the event the host waits on.
- **Cause:** copy-engine nodes run one after another, each with its own latency, and the CPU lane can't start
  until the last one lands. They also made each `cudaGraphLaunch` dearer: 40 µs before, 29 µs after.
- **Fix:** `zeromoe_zm_lane_export` (`kernels/math/zm_lane_flag.cu`) is one kernel. It writes the device snapshot
  and the mapped pinned host buffers directly (addresses from `cudaHostGetDevicePointer`), then calls
  `__threadfence_system`. The event fires when that kernel ends.
- **Port:** shared lane code again, so GLM-5 Next and MiMo pick it up. Elsewhere, any per-layer GPU-to-host
  handoff of several small tensors inside a captured graph should be one kernel writing mapped memory, not N
  memcpy nodes.

### 4. Don't launch kernels nobody reads (af9214df)

- **Change:** the sync lane launched `zm_lane_notify` every layer to set a doorbell that only the async lane polls.
  Gated on `async_enabled`: +0.3%.
- **Port:** audit per-layer graph nodes for leftovers from optional modes.

### 5. Sampling must use the device top-k support everywhere (c1f72e0f)

- **Symptom:** 1 of the 3 sampling calls per MTP window took 0.24 ms; the other two took 0.003 ms.
- **Cause:** the profiling wrapper `TimedDraft` (`core/qwen4exp_graph_mtp.cpp`) did not forward `last_support()`.
  The draft's q draw and the batched catch-up row therefore partial-sorted all 248K logits, although the draft
  graph had computed its top-20 on the device. Outside that support the host logits are −inf, so the candidate
  set and order are unchanged.
- **Fix:** forward `last_support()` in the wrapper.
- **Port:** for every speculative path (GLM NextN, DSpark in `models/deepseek/dspark_draft.cpp` and
  `models/base/inkling2_dspark.cpp`, DFlash2):
  1. The draft graph does a device top-k (`graph_decode_topk`) and reads back only k ids and values.
  2. Every wrapper or decorator around the draft and target forwards the support.
  3. No sampling call falls back to a full-vocabulary scan.

  Check with a per-path timing split: any call above ~10 µs at top-k 20 is scanning the vocabulary.

## Tried and rejected, do not repeat

| Idea | Result | Why it lost |
|---|---|---|
| **Single-graph window with a device cold-expert handoff** (one CUDA graph per window; a GPU spin-wait kernel per layer waits for a host thread that computes the cold experts) | 144.9 vs 152.2 tok/s (seed 777, same text); 141.4 vs 145.7 in the 4-seed A/B before the later changes | See below |
| Opt-in async cold-expert lane (`ZEROMOE_ASYNC_LANE`, worker threads + device handshake) | 14.2-22 ms vs 12.9 ms per window | OpenMP team wake-up from a non-main thread costs 380-700 µs vs 127 µs; parking workers adds wake latency |
| Pre-launching the next split behind a stream-wait gate (`graph_early_ready_prelaunch`) | 12.92 ms vs 12.92 (no change); 13.03 with a host-side release | `cuStreamWriteValue32` releases become visible only after ~350 µs |
| Upload on the producer stream instead of the lane's output stream | 148.75 vs 149.21 | The cross-stream event was not the cost |
| MTP depth 2 | 135.9 vs 152.3 (seed 777) | Acceptance does not pay for the wider window |
| Expert VRAM budget 12.0 / 12.5 GiB | 124 / 120 tok/s | The decode arena shrinks (10.4 GiB) instead of growing |
| 5 or 8-11 CPU threads | 6 stays best | Hyperthreads don't help the AVX2 dot products |
| `MADV_COLLAPSE` on the CPU expert planes | no change | TLB misses are not the cost |
| `OMP_WAIT_POLICY=active` | within noise | The lane already runs on the warm main-thread team |

**Why the single-graph handoff loses.** It removes 80 graph launches and host waits per window. But:

- **The cold work is now on the GPU's critical path.** The GPU spins in a lane-wait kernel until the host has
  computed the cold experts: ~11 cold layers × ~160 µs = ~1.8 ms of GPU stall per window. In the split design the
  CPU computes while the GPU runs that layer's hot and shared experts; the handoff serializes them instead.
- **The host can't start any earlier.** It still waits for each layer's doorbell (~260 µs from the start of its
  loop), so the window launch latency moves to the front.
- **One big launch is not cheap.** A ~2,500-node graph costs 0.3-0.5 ms to launch.

It would pay only if the cold compute could start well before the GPU reaches the wait. Examples: routes known
a layer ahead (a predictor), or far fewer cold layers per window. The design and code are kept outside git in
`~/Projects/ZeroMoE-handoff/qwen4exp-single-graph-handoff-wip.patch`.

## Toggles removed before the merge (2026-12-12)

These were deleted once their A/B was settled. The kept behaviour is the default the numbers above were measured with.

- **Restore-old-path toggles for changes that won:**
  - `ZEROMOE_NO_QKV_FUSED`: fused QKV projection.
  - `ZEROMOE_DENSE_SAMPLING`, `ZEROMOE_FULL_PROB_SCAN`, `ZEROMOE_FULL_LOGIT_SCAN`: support-only sampling scans.
  - `ZEROMOE_NO_DRAFT_TOPK`: draft device top-k.
  - `ZEROMOE_COMMIT_SYNC`: no stream sync at commit.
  - `ZEROMOE_NO_BATCH_PREFETCH`: batched draft catch-up.
  - `ZEROMOE_DFLASH2_NO_SELECTOR`, `ZEROMOE_DFLASH2_NO_RING`, `ZEROMOE_DFLASH2_RING_TEST`, `ZEROMOE_DFLASH2_MASK`: the DFlash2
    selector lattice and K/V ring are always on, with mask id 248077.
- **Experiments that were never adopted** (off by default, no win recorded):
  - `ZEROMOE_ROWSPLIT_HEAD` and `ZEROMOE_ROWSPLIT_QKV`: dual-card row split of the LM head and QKV.
    `tools/microbench_dual_card_split.cu` stays as the measurement tool.
  - `ZEROMOE_SHARED_AFTER_MOE`.
  - `ZEROMOE_MTP_DRAFT_LOGIT_SCALE` and `ZEROMOE_MTP_DRAFT_GREEDY`.
- **The async cold-expert lane:**
  - Removed: `ZEROMOE_ASYNC_LANE`, `ZEROMOE_LANE_STAGE`, `ZEROMOE_LANE_PROBE`, `ZEROMOE_LANE_WAIT`, the
    device wait node, the epoch and doorbell kernels, and the CUDA driver-library link.
  - Kept: its fork export kernel, now in `kernels/math/zm_lane_export.cu`.

The Qwen probe dumps (`ZEROMOE_QWEN4EXP_PROBE_*`) stay. Removed on 2026-12-27: the decode markers, the CPU expert timing, the
output head check (`ZEROMOE_TARGET_HEAD_SUBSET_VERIFY`, `_SUPPORT_DUMP`) and the DFlash2 onboarding harness (`ZEROMOE_DFLASH2_*`).

## Remaining headroom (not done)

- **Per-layer graph launch:** about 29 µs, plus about 7 µs of ggml-cuda graph checks per launch (a ggml patch).
- **Window boundary:** the 64 KB HC stream state goes device → host → device twice per window. Device-to-device
  copies would save ~60 µs.
- **Dense projections:** 4.8 ms per window, already close to bandwidth at q5_k. A lower dense quant would change
  output quality.
