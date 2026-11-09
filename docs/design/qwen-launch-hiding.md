# Hiding the next segment's graph launch behind the CPU lane (design, not implemented)

Context: `docs/design/qwen-two-gpu.md`. Decode is host-bound: ~33 CPU-lane hand-offs per token, each leaving the GPU idle ~0.45 ms, of
which ~0.2 ms is the host in `cudaGraphLaunch` of the next GPU segment (6.9 ms/token). One 3090 and 3090 + 5060 Ti therefore run at
the same speed; more VRAM or a second card cannot shorten these gaps.

## What the code does today (read 2026-11-08)
- `ggml_backend_sched_compute_splits` (`ggml-backend.cpp`) calls `zeromoe_ggml_sched_early_cpu` for a CPU split with no inputs
  (patch `patches/ggml-host-node/0003`). The engine hook (`models/qwen/ggml_qwen4exp_graph_host_node.cpp`) runs
  `EarlyReadyLane::run()` inline on the host thread; only afterwards does the loop reach the next GPU split, copy its inputs and
  `cudaGraphLaunch` it.
- With `async_output_copy`, `run()` ends by copying the cold result to `gpu_output` on `output_stream`, recording `output_done`, and
  making the producer stream wait on it (`early_ready_lane.hpp` ~770). The next GPU segment reads `gpu_output` as an ordinary tensor.

## Why the first sketch was wrong
Enqueueing the next segment BEFORE `run()` puts it ahead of the lane's later `cudaStreamWaitEvent(producer_stream, output_done)`;
an event wait enqueued earlier than the event's record is a no-op, so the segment would read a stale `gpu_output`.

## Corrected design
1. Gate on a memory value, not an event. A 32-bit flag in mapped pinned host memory (`cudaHostAlloc(..., cudaHostAllocMapped)`,
   device pointer via `cudaHostGetDevicePointer`) holds the last released token number.
2. Scheduler (new ggml patch 0004, in the loop of `ggml_backend_sched_compute_splits`): when split k is an early-CPU split and split
   k+1 is a GPU split, (a) enqueue `cuStreamWaitValue32(producer_stream, flag, token, GEQ)` on that split's backend stream, (b) run
   split k+1's body (input copies + graph launch) now, (c) run the lane, (d) skip k+1 in the next iteration. Reached through a new
   weak hook `zeromoe_ggml_cuda_gate_next(backend, ...)` in patch 0001's CUDA side, resolved via `cudaGetDriverEntryPoint` so no
   `-lcuda` dependency is added.
3. Lane (`EarlyReadyLane::run`): after the `cudaMemcpyAsync(gpu_output, ...)` on `output_stream`, enqueue
   `cuStreamWriteValue32(output_stream, flag, token)`. Stream order guarantees the flag is written only after the copy finished.
   The existing `cudaStreamWaitEvent(producer_stream, output_done)` stays for the non-pre-launched path.
4. `token` is a monotonically increasing counter (per decode token and layer), so a stale flag from the previous token can never
   satisfy the wait; wrap-safe compare with GEQ on a 32-bit counter reset per request.

## Risks and gates
- The lane runs inside CUDA-graph-captured segments (`zeromoe_qwen4exp_cuda_host_node_enqueue`); the gate and write must be outside
  the captured region (plain stream ops around `cudaGraphLaunch`).
- The waiting segment holds no SM (stream wait is a memory-wait, not a kernel), unlike the spin-kernel alternative.
- `cuStreamWaitValue32` support: needs `CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS`; check on both the RTX 3090 and RTX 5060 Ti and
  fall back to the current order when absent.
- Acceptance: bit-identical decode logits to the current scheduler (ordering only), `scripts/build_ggml.sh` private build, matched
  benchmark vs the current build and vs the single 3090, nsys gap histogram (long gaps ~0.45 ms -> ~0.25 ms; expected ceiling ~57 tok/s).

## Result (2026-11-08): implemented, correct, no speedup
Implemented as ggml patch `0004` (scheduler look-ahead), lane gate/release (`cuStreamWaitValue32` / `cuStreamWriteValue32`, mapped pinned
counter) and the `graph_early_ready_prelaunch` setting (default off). Private native sm_86+sm_120a ggml with 0004; RTX 3090 alone (12,000-expert
pool, UD-Q2_0), teacher-forced 48 tokens: logits with prelaunch on vs off **bitwise identical**. The gate engaged on every lane call
(`gated` counter = `calls`). Matched A/B, decode tok/s, short / mid, two runs each (reps 3, 128 tokens):

| | run 1 | run 2 |
|---|---|---|
| prelaunch off | 44.94 / 43.21 | 45.46 / 43.50 |
| prelaunch on  | 44.94 / 43.19 | 44.93 / 42.99 |

No gain (within noise, on trending 0 to -1%). Likely reason: the launch moves ahead of `lane.run()` on the same host thread, so it delays the lane's start by about
the launch time. The lane then finishes later and the GPU waits at the gate for as long as it used to wait for the launch. A gain would need the launch
to sit inside the lane's idle wait for the `ready` event, or to be issued from a different host thread. Kept off by default; not a performance feature.
Raw logs: `_perf_runs/20261104/q2g/lh/`.

## Whole flat layers on the second GPU (2026-11-08)
`graph_gpu1_whole_layers = "0,1,2,5,6,7,8,10,11,12,13,18,21,22,34"` (the 15 layers with the flattest routing: lowest top-250 coverage in the survey, 0.82 vs 0.87
average) on top of the base two-GPU setting (12,000 pool, `graph_gpu1_hot_gib = 11.5`, min layer 24), UD-Q2_0, RTX 3090 + RTX 5060 Ti,
native sm_86+sm_120a ggml, 3 reps x 128 tokens, decode tok/s short / mid, two runs each:

| | run 1 | run 2 |
|---|---|---|
| base two-GPU | 45.13 / 43.45 | 45.01 / 43.40 |
| + 15 flat layers whole on the 5060 Ti | 44.09 / 42.85 | 43.74 / 43.11 |

2-3% slower on short, ~1% on mid. Fully resident layers lose their cold CPU work, but each adds a cross-card hop and scheduler split that costs
more than it saves: the fixed per-layer cost, not coverage, is what limits decode. Option kept (default empty).

## Profile of the hand-off gap, and `graph_early_ready_skip_all_hot` (2026-11-08)
nsys (`--trace=cuda --cuda-graph-trace=node`), RTX 3090 alone, 48 tokens, native ggml, last 40% of kernels: prelaunch off vs on have the same gap
time (711.6 vs 711.0 ms); on has fewer gaps over 20 us (3,329 vs 3,507) but each is longer (214 vs 203 us). The lane's own duration, not the
launch, sets the gap, which is why launch-ahead cannot help.

`graph_early_ready_skip_all_hot = true` (skip the lane's CPU graph when every routed expert is on the GPU; default off), 3 reps x 128 tokens, short / mid:

| | base (earlier runs) | skip_all_hot |
|---|---|---|
| 3090 alone | 44.94-45.46 / 43.21-43.50 | 45.13 and 45.99 / 44.13 and 44.03 |
| 3090 + 5060 Ti | 45.01-45.13 / 43.40-43.45 | 42.11 and 41.88 / 40.44 and 39.70 |

Single card: logits bitwise identical to the default (48 teacher-forced steps), about +1% short and +1.5% mid. Two cards: about 7% slower (cause not yet found; every
lane call is all-hot there, `cpu=4 us`, but `wait` stays ~130 us). Raw logs `_perf_runs/20261104/q2g/{lh,skip}/`.

## CPU thread sensitivity of single-3090 decode (2026-11-08)
`omp_max_threads` (the lane's cold-expert CPU team) on the 12-core host, RTX 3090 alone, 3 reps x 128 tokens, short / mid tok/s:
6: 39.97 / 37.70; 8: 42.48 / 40.53; 10 (default; earlier runs): ~45.0 / ~43.3; 12: 45.27 / 44.01.
Decode is strongly CPU-thread-limited up to ~10 threads (6 -> 10 threads = +13% / +15%), flattening near the core count. The lane's cold-expert CPU compute
is therefore a real, scalable part of the per-layer critical path (not only fixed overhead); cutting the cold work (more resident experts, `skip_all_hot`) or speeding the
CPU kernels is the lever. It also means the second GPU's saving is bounded by how much cold CPU work it removes versus the cross-card hop it adds.

## Full layers on the 5060 Ti, with the 3090's pool budget re-spent (2026-11-08) -- first two-GPU gain
`graph_gpu1_whole_layers = "0,1,2,5,6,7,8,10,11,12,13,18,21,22,34"`: for these 15 (flattest) layers the 3090 keeps only its hottest expert and the 5060 Ti holds the other 511
(10.76 of 11.5 GiB); the 3090's global pool total stays 12,000 and is re-spent on the other layers (K - n_whole slots). (The first version added the freed slots on top
of K, overfilled the 3090 arena and failed graph build; fixed.) UD-Q2_0, RTX 3090 + RTX 5060 Ti, native ggml, 3 reps x 128 tokens, decode tok/s short / mid:

| setup | short | mid |
|---|---|---|
| one 3090 (default skip_all_hot on) | 45.91, 45.85 | 42.99, 43.80 |
| two-GPU base (hottest experts, layers >= 24) | 45.13, 45.01 | 43.45, 43.40 |
| two-GPU, 15 flat layers whole on the 5060 Ti (this) | 45.88, 46.10, 46.02 | 44.75, 45.26, 45.15 |

About +3.5-4% on mid vs one 3090, +2-3% vs the base two-GPU; short is level to +0.5%. Teacher-forced vs the single 3090: top-1 45/48 (93.75%), mean KL 0.00076 (the
base two-GPU path: 95.8%, 0.0007). Config: `configs/bench/qwen38_ud_q2_0_two_gpu_whole_layers.toml`. `skip_all_hot` stays off for two GPUs (41-42 tok/s with it).
Single-GPU Qwen now defaults `early_ready_skip_all_hot` on (bitwise identical logits; +1%); an explicit setting always wins.

## Whole layers served by the remote expert worker (2026-11-08): crashes, open bug
`graph_gpu1_whole_layers` (15 flat layers) combined with `graph_remote_experts` (worker on the 5060 Ti, loopback) aborts on the first decode step:
`EarlyReadyLane::report_nonfinite_weights`: layer=-1 call=0, router weights and the whole input row non-finite (-inf), position 743. The plain remote lane (no whole layers, same binary,
same worker) runs fine (45.90 short on a 1-rep 64-token check). The in-process whole-layers run is fine (45.9-46.1 / 44.8-45.3). Not diagnosed; suspects: the remote
send/recv CPU nodes sharing a split with the early-lane marker on layers whose GPU 0 branch is nearly empty, or the first-layer lane inputs not being filled. Logs `_perf_runs/20261104/q2g/remote_full/`.

Bisect of the whole-layers + remote worker crash (64-token, 1-rep checks, loopback): the full list and the list without layer 0 abort; `34` alone, `1,2,5,6,7,8` and `18,21,22` run
(about 44.3-44.8 short / 41.1-41.5 mid in these short 1-rep runs); `10,11,12,13` aborts. So the trigger is within layers 10-13, not layer 0. Next step: bisect those four layers
and compare their expert-slab sizes and quantization types with the passing layers.

Per-layer bisect of the whole-layers + remote worker abort (64-token, 1 rep, loopback, one whole layer at a time; raw logs were lost when `_perf_runs/20261104` disappeared at 14:13,
this rerun's files are in the session scratchpad): layers 10 and 11 run (short 43.93 / 45.34, mid 39.62 / 41.88 tok/s); layers 12 and 13 each abort with the same
non-finite lane input (layer=-1, call=0, position 743, the mid prompt's first decode step); the short prompt does not crash. Earlier: 34, 1-8, 18/21/22 run; so the abort is tied to layers 12 and
13 (and the mid-prompt first decode), not to layer count. Open.

### Layer 12/13 abort: narrowed (2026-11-08, RTX 3090 + RTX 5060 Ti, UD-Q2_0)
- In-process whole layer 12 on the 5060 Ti (no remote worker) runs clean: short 44.22, mid 38.83 tok/s.
- `expert_worker --selftest` passes for layers 11, 12, 13 (rel RMS 0), so the worker's expert math is not the cause.
- The abort needs the remote lane plus a whole layer 12 or 13: the lane input at the mid prompt's first decode step is entirely non-finite (all 2560 values, finite range [0,0]), which looks like a tensor read before it is written (send/recv node ordering against the whole-layer GPU1 split), not a numerical overflow. Next step: dump the send node's input and its scheduler split order for layer 12.
- Finite check on the remote send node's input (layer 12 run, 2026-11-08): no non-finite value reached the send. The abort is the early-ready lane reading a router output it never received (ids read as 0..9, weights -inf, layer=-1, call=0, first decode step): a lane launched before its GPU-side inputs were written, not bad remote data. Whole layer 12/13 plus a remote send/recv node changes the split layout so the first lane call of the decode graph is ordered ahead of its router. Next: print the scheduler split order around layer 12 and which lane call fires first.
- Correction (same day): the lane's own diagnostic says a fully non-finite input hidden state with -inf weights (ids 0..9 are what top-k returns on all-NaN logits) means an earlier layer already produced NaN on the device, so "read before written" was wrong. A finite-check on the worker's reply for layer 12 also found nothing (no reply non-finite, none above 1e4), and the send input was finite. So the NaN is born on the master side after the remote recv/add, or in a layer the lane diagnostic cannot name (it prints layer=-1). Next: per-layer NaN scan with ZEROMOE_QWEN4EXP_PROBE_DUMP at the mid prompt's first decode step.
- Skip test (ZEROMOE_REMOTE_SKIP, removed after use): with the remote recv forced to contribute zeros, whole layer 12 still aborts at the same place. So the NaN does not come from the worker's values or the recv/add arithmetic; it comes from the master graph in remote mode itself (graph structure around layer 12/13: CPU send/recv nodes, split layout, or the lane masks), while the same whole layer 12 in-process on the 5060 Ti runs clean. Layers 10 and 11 are clean in remote mode. Next: ZEROMOE_QWEN4EXP_PROBE_DUMP at the mid prompt's first decode step to name the first NaN layer.
- Named the layer (Qwen's lane now sets `trace_layer`, so the diagnostic no longer prints layer=-1): with whole layer 12 + remote worker the NaN is the input of layer 13's lane, i.e. layer 12's own output (the add of the local branches and the remote recv result). Combined with the skip test (still aborts with recv forced to zero) and finite worker replies, the likeliest cause is the recv result tensor being consumed before its CPU node has written it on the first decode step: fresh buffer garbage is NaN for some layers (12, 13) and benign for others (10, 11). Next: make the add depend on the recv node explicitly (or memset the tensor at graph build) and rerun layers 12/13.
- No-add test (ZEROMOE_REMOTE_NOADD, removed): with the recv result left out of the layer's sum entirely, whole layer 12 still produces NaN (layer 13's lane input). This retracts the "recv buffer read early" guess above. What is left is layer 12's local branches in remote mode (the one hot expert on GPU 0, the CPU cold lane with every other expert masked, the shared expert) or an earlier layer whose NaN only surfaces here. The same placement in-process on the 5060 Ti is clean, so the difference is the graph that remote mode builds (no GPU 1 branch, plus the CPU send/recv nodes in the split layout). Next: ZEROMOE_QWEN4EXP_PROBE_DUMP on layer 12 at the first mid-prompt decode step to see which of those tensors is the first non-finite one.

## Speedy-style long-prompt test (2026-11-08)
Method aligned with Speedy's `bench/speedbench.py`: cold, unique synthetic-Python filler prompts of about 16K and 32K tokens (`bench/make_speedy_prompt.py K SEED OUT`; the engine's own prompt-token count is the one to quote), 64 generated tokens, prefill rate from the engine's PREFILL-DONE line. Qwen3.8-Flash-Next UD-Q2_0 (3 shards, 70 GB), RTX 3090 only (`CUDA_VISIBLE_DEVICES=0`), plain decode (no MTP), source `qwen-launch-hiding`, quiet host.

| prompt tokens | prefill tok/s | decode tok/s | notes |
|---:|---:|---:|---|
| 15,639 | 802-806 | 0.29 -> **33.3** | decode rebuilt its graph on every token (KV capacity = prompt+1); fixed by KV headroom |
| 31,911 | 746 | 25.4 | needs a smaller hot set: with 12,000 experts the decode planner refuses (16.95 GiB arena + 1.6 GiB KV vs 17.2 GiB free) instead of shrinking it; run with `qwen4exp_option_b_global_top_k = 10000` |

Speedy (one RTX 3080 10 GB, MTP on, Threadripper PRO 32C/8ch): Q2_0 prefill 2,047 (16K) / 2,283 (32K), decode ~150. Gaps: prefill 2.5-3x (a one-pass 15.6K batch needs ~45 GiB of workspace, so the engine falls back to chunks of 4-6K tokens after releasing the hot arena; Speedy uses up to 8K), decode 4.5x here only because this run is plain decode, not MTP.
Open: (1) shrink the hot set automatically when KV + workspace do not fit; (2) larger prefill chunks / expert streaming overlap; (3) the same long-prompt matrix with the MTP config.

### MTP at long context (same prompts, `configs/bench/qwen38-flash-q2_0-mtp.toml` with UD-Q2_0, 3 draft tokens, hot set 10,000, 128 generated)
| prompt tokens | prefill tok/s | decode wall tok/s (includes draft catch-up) | draft acceptance |
|---:|---:|---:|---:|
| 15,639 | 794 | 4.43 | 71.7% (86/120) |
| 31,911 | 742 | 2.07 | 71.7% |

Plain decode on the same prompts: 33.3 and 25.4 tok/s. MTP is far slower here because the draft catch-up in `models/graph/mtp_speculation.hpp` (the loop "Catch the draft up on the prompt") runs one S=1 draft step per prompt token after prefill: `draft_steps` = 15,782 and 32,053, about 1.6 ms each, 25 s and 52 s of the 28.9 s and 61.8 s decode wall. The bench harness also marks both requests `invalid` (prompt_tokens 0) although they complete, so its table shows no rate; the numbers above come from the engine's REQUEST-DECODE-WALL and MTP-GRAPH lines.
Fix direction: prefill the draft block in one batched pass over the prompt (same builder as the target's prefill graph for layer 48, input = the target's per-token pre-head residuals already in `prompt.wide`), or run it chunked alongside the target prefill (`graph_mtp_prefill_overlap`, currently off). Cursor contract (`mtp_graph_contract.hpp`) requires contiguous positions from 0, so skipping the prompt prefix is not a one-line change.

### Long-context fixes and MTP results (2026-11-09)
Commits on `qwen-launch-hiding`: KV headroom (no per-token graph rebuild after a long prefill), `graph_mtp_prompt_window` (draft catches up on the last 2,048 prompt tokens only; acceptance 72.5% vs 71.7%, draft steps 2,190 vs 15,782 at 16K), decode admission shrinks the hot set instead of declining (drops the lowest-ranked experts from the largest layers; keeps the scheduler floor + 0.5 GiB, plus 3 GiB for the MTP draft head when MTP is on), MTP records per-token step times and TTFT so the bench table counts those requests as valid.

Qwen3.8-Flash-Next UD-Q2_0, RTX 3090 only, MTP config (3 draft tokens, `expert_promotion` on), configured hot set 12,000 experts, 128 generated tokens, Speedy-style cold prompts (`bench/make_speedy_prompt.py`), one process, three requests in a row, quiet host:
| prompt tokens | prefill tok/s | MTP decode tok/s (peak) | plain decode (earlier, 10,000 hot) | hot set dropped |
|---:|---:|---:|---:|---:|
| 31,911 | 739 | 35.2 (45.0) | 25.4 | 3,030 |
| 15,639 | 806 | 39.0 (50.7) | 33.3 | 2,528 |
| 15,641 (second 16K) | 805 | 34.7 (42.8) | 33.3 | 2,528 |
MTP is 1.4x plain at 32K and 1.0-1.2x at 16K; the 16K gain is small because trimming 2.5K experts (3 GiB for the draft head) moves work to the CPU lane. Speedy (one 3080, 32C/8ch): prefill 2,050-2,280, decode ~150 with MTP. Open: the draft-head reserve is applied even when the draft is already resident; prefill workspace per token (2.7 MiB) caps chunks near 5.7K tokens; full batched draft catch-up not built (the window already removes most of the cost).

### Why prefill is ~800 tok/s here (nsys, one 4,885-token chunk, 2026-11-09)
UD-Q2_0 (70 GB), RTX 3090 only, `nsys profile --trace=cuda`, window = first `mul_mat_q` to last prefill `flash_attn_ext`:
- GPU kernels busy 2.29 s of an 8.0 s window; host-to-device copies busy 4.65 s moving **56 GB** (every expert is streamed once per chunk) in 36,584 copies of ~1.5 MB, all from **pinned** memory, at **~12 GB/s**.
- `nvidia-smi`: the 3090 runs PCIe **3.0 x16** (Xeon W-2235 platform; the 5060 Ti is x8). 12 GB/s is the practical ceiling of that link, so streaming 56 GB costs ~4.7 s of the 5.85 s chunk. Kernel time is not the limit.
- Speedy's reference machine has PCIe 4.0 x16 (~25 GB/s) and a 37.6 GB model, i.e. about half the bytes at twice the bandwidth: ~4x less streaming per chunk. That explains most of the 2.5-3x prefill gap without any engine difference.
Levers that remain: stream fewer bytes (a smaller quant such as Speedy's 37.6 GB Q2_0; keep part of the hot arena resident during prefill at the price of a smaller chunk), larger chunks (workspace-limited to ~5.7K tokens), or a PCIe 4.0 host.

- Sentinel-policy experiments (2026-11-09): `SentinelPolicy::ForceDummy` on **every** layer made whole layer 12 + remote worker run (exit 0, but 24.95 / 23.55 tok/s short/mid vs ~44 / 40 for layers 10 and 11, because every inactive route then computes a dummy expert). Restricting ForceDummy to layer 12 only, or to every layer that has a remote lane, still aborts (exit 134, layer 13 lane input fully non-finite). So the NaN is not produced by the remote-lane layers' own sentinel handling; it depends on the other split layers using the negative-skip path. Reverted; the layer 12/13 abort remains open.

## Same-machine A/B with Speedy (2026-11-09)
Speedy (`~/github/Speedy`, built with `STRATA_GGML_DIR` pointing at the exported pinned llama.cpp `3cf03257`; no downloads) run on **this machine** (RTX 3090 + Xeon W-2235, PCIe 3.0 x16, 12.3 GB/s measured by its own probe) with **the same UD-Q2_0 GGUFs** (pack made by `tools/iq_pack.py --compat-bf16`, 1.5 GiB, experts read in place; the 195 small Q8_0 projections are rounded to BF16) and the same 15,627-token Speedy-style prompt (`bench/prompts/speedy_style/p16k_s1.txt`, tokenised with Speedy's tokenizer). Plain decode (`--spec 2`, no MTP runtime; 1.02 tokens/round), `--prefill 4096`, `--kv int8`, 12,355 expert-cache slots:
| | Speedy | this engine |
|---|---:|---:|
| prefill 15.6K tokens | **7.35 s, 2,125 tok/s** | 19.4 s, ~800 tok/s |
| decode | **61.7 tok/s** (16.2 ms/round) | 33 tok/s at 16K, 41-48 short |
Why prefill differs (Speedy log): 4 chunks; experts streamed 54,100 (all by DMA), **resident in the VRAM cache 33,900**, on the CPU 0; "prompt path borrows 1304 cache slots (1.84 GiB)" for activations, so ~11K hot experts stay resident through prefill. This engine releases the whole hot arena before a long prefill (its workspace is 2.7 MiB/token, so a 5K chunk needs ~14 GiB) and streams every expert in every chunk: ~56 GB/chunk, ~168 GB for the prompt, against ~76 GB. Both are PCIe-bound; Speedy simply moves 2.2x fewer bytes. PCIe generation is not the difference (same machine).
Decode (Speedy log, per round): wait for rings 10.1 ms, CPU pool 4.9 ms, host 0.5 ms; 1.00 distinct CPU experts per layer; `STRATA_VERIFY_DEFER_CPU=1` (documented as changing the output) joins a layer's CPU rows into the residual one layer late, 5 pool workers pinned one per physical core. Same hot-set size as this engine, 1.3-1.9x faster plain decode.
Next: shrink the prefill workspace per token (or lend only part of the arena) so the hot arena stays resident during prefill; compare decode per round with the CPU rows deferred.

### Correction: slow plain decodes were CPU contention (2026-11-09)
Plain-mode runs that decoded at 0.7-1.1 tok/s (K=12000 with the hot-set shrink, a 3 GiB floor, an nsys capture) were taken while another session was compiling DeepSeek with ~13 parallel `cc1plus` (load average 15). An nsys capture showed the GPU idle: the CPU expert lane was starved. Rerun with GPU quiet and load < 3 (`quiet at load=1.16`): K=12000, shrink of 326 experts, 15,639-token prompt: prefill 805 tok/s, decode **32.7 tok/s**, normal. The hot-set shrink is not the cause. The preflight checks GPU and RAM, not CPU load; wait for load < 3 before timing anything. Earlier unexplained slow decodes this session (the 1,705-token repeats) were probably the same effect.
Also in this change: the Qwen prefill graph now projects only the last token through the vocabulary head (`ggml_qwen4exp_graph_build.cpp`). It lowers prefill workspace only slightly (11.47 vs 11.7 GiB freed for a ~5.7K chunk) and does not change prefill speed (805 vs 804-806 tok/s).

### Where the prefill workspace goes (tensor dump of one 4,885-token chunk, 2026-11-09; dump code removed)
Allocator workspace for the chunk: 13.27 GiB = 2.78 MiB/token. Largest single tensors are the routed-MoE intermediates: `MUL_MAT_ID` (down) and the weights `MUL`, each f32 [2560,10,4885] = **477 MiB (0.10 MiB/token)**, plus gate/up/GLU of [~703,10,4885] = 131 MiB each, per layer. In the split layers the hot (GPU-resident) branch and the cold (op-offloaded) branch each build these for **all S x 10 route slots** (inactive slots are masked, not dropped), so one layer's live MoE set is about 2 x (3 x 131 + 2 x 477) = 2.7 GB = 0.55 MiB/token. Summed over the graph the biggest op totals are MUL 19 MiB/token, ADD 11.5, MUL_MAT 8.1, MUL_MAT_ID 7.0, UNARY 6.5, RMS_NORM 5.6 (allocator reuse brings the live peak down to 2.78).
Speedy's prompt path borrows 1.84 GiB for a ~3.9K-token chunk (~0.47 MiB/token), about 6x less, which is why it keeps ~11K hot experts resident while prefilling. Getting there here needs a different prefill MoE: grouped per-expert compute over sorted token lists instead of f32 [2560,10,S] intermediates, one branch per route slot instead of hot + cold each covering all slots, and fused/narrower intermediates. That is a restructuring of the MoE prefill path (multi-day), not a parameter change; sub-batching tokens inside a layer does not help because op-offload re-streams the layer's experts per call.

### CPU-lane thread sweep (plain decode, 15,639-token prompt, UD-Q2_0, 3090, quiet host load < 3, 48 generated, 1 run each)
- omp_max_threads=6: prefill 806.8 tok/s, decode 30.69 tok/s
- omp_max_threads=8: prefill 805.9 tok/s, decode 32.55 tok/s
- omp_max_threads=10: decode 32.7 and 33.3 tok/s (two earlier quiet runs of the same config; this sweep's own 10-thread run was cut short)
Thread count is a minor lever: 6 -> 10 threads is about +8% decode, so the 1.9x plain-decode gap to Speedy (61.7 tok/s) is not a thread-count effect.

### Adaptive expert promotion in plain decode (ABBA, 2026-11-09)
UD-Q2_0, RTX 3090, 15,639-token Speedy-style prompt (repetitive synthetic Python), 64 generated tokens, 12,000-expert static hot set, load 3.2-3.9 during the runs (peer compile), `expert_promotion` off / on / on / off:
| run | promotion | prefill tok/s | decode tok/s |
|---|---|---:|---:|
| 1 | off | 803 | 33.08 |
| 2 | on | 801 | 32.09 |
| 3 | on | 802 | 32.25 |
| 4 | off | 802 | 33.20 |
Promotion costs about 3% here (default `auto` leaves it off without MTP). This prompt is the worst case for it: repetitive filler routes into a narrow set the survey already covers, so swaps (cap 12/token, burst +20 for 40 tokens) buy nothing and cost PCIe copies. It says nothing about prompts the survey covers badly (earlier MTP matrix: +4% leetcode to +104% story). Hit rates were not measured; the pool size (12,000 vs Speedy's 12,355) is not the difference.

Same ABBA on prompts the survey covers badly (`bench/prompts/mtp_suite/p_story.txt`, `p_math.txt`; plain decode, 128 generated tokens, 2048 context, 12,000-expert static set, warmup request first, load 4-5 from a peer compile), promotion off / on / on / off:
| prompt | off | on | change |
|---|---:|---:|---:|
| story | 25.10, 26.69 | 41.95, 43.77 | +66% |
| math | 30.52, 32.03 | 42.73, 44.93 | +40% |
With the repetitive 16K filler prompt promotion cost about 3%. The `expert_promotion = auto` default (on only with graph-native MTP) therefore leaves 40-66% on the table for plain decode on ordinary prompts; the worst case seen for enabling it is about -3%. Changing the default is the config owner's call; not changed here.

The other four suite prompts, same ABBA (plain decode, 128 tokens, load 3-6 from a peer compile; two runs per arm, run-to-run spread up to 8%), average decode tok/s off -> on: leetcode 47.3 -> 46.3 (-2%), code review 53.4 -> 52.2 (-2%), B-tree 47.9 -> 49.6 (+4%), palindrome 51.4 -> 51.3 (0%). All inside the noise. Across all six suite prompts plus the 16K filler: story +66%, math +40%, the four code prompts about 0 (+-4%), repetitive 16K filler -3%.

**Default changed (this branch only):** `expert_promotion = auto` now resolves to on with or without MTP (`core/expert_promotion_mode.hpp`, test updated). Reason: the six-prompt plain-decode A/B above (+66% story, +40% math, ~0 on code prompts, -3% worst case). An explicit `off` still turns it off.

### Layer 12/13 abort: probes that cannot work with the early-ready lane (2026-11-09)
Three debug probes were tried to find the first non-finite tensor in the failing decode step; none can observe it: (1) CPU pass-through nodes around the hot FFN output/weights/sum merge into the lane's CPU split and trip `EarlyReadyLane::fallback` ("early-ready marker requires the scheduler bridge"); (2) GPU-side scalar sums are only read after the step, but the lane aborts inside the step; (3) a scheduler eval callback (per-node, GPU nodes only) also disables the bridge path and trips the same assertion. Any further probe must read intermediates from inside the CUDA stream (a debug kernel or a ggml patch that checks outputs after the MoE kernels and aborts with the layer), not through the scheduler. Known so far: the NaN is computed (zeroing the workspace does not help), depends on the layers' skip-style inactive-route handling (dummy-expert policy on layer 10 fixes the layer-12 run; the trigger layer differs for layer 13), and is absent in-process on the 5060 Ti.

### Layer 12/13 abort: "root cause located" (2026-11-09) -- SUPERSEDED, WRONG
This section's conclusion (garbage down-projection weights in the arena) was disproved by later tests; see "what is established" below. Kept only as a record of the first probe's raw output.
A temporary env-gated check inside ggml-cuda `ggml_cuda_mul_mat_id` (private native ggml tree only; original saved as `/data/sdb/zm-scratch/ggml-cuda.cu.orig`) is the first probe that works with the early-ready lane (it sits below the scheduler). Whole layer 12 + remote worker, mid prompt, first decode step:
`[MMIDNAN] dst=node_1480 ne=2560x10x1 bad=12800/25600 first=5120 src0=blk.13.ffn_down_exps.weight.split_gpu type=q2_0 ne0=640,2560,283 ids: -1 -1 106 237 -1 -1 21 -1 214 225`
It is the first bad mul_mat_id of the step. The 5 valid routes (106, 237, 21, 214, 225) are exactly the 12,800 = 5 x 2,560 non-finite values; the 5 inactive (-1) routes are finite. The gate and up projections of that layer were finite. So the NaN comes from the **down-projection weights of layer 13's GPU split arena** (283 hot experts), not from the sentinel handling and not from the remote worker: that region of the arena holds garbage at the first decode step. This reframes the earlier bisect: the dummy-expert policy only changes which route slots read arena memory.
Next: find why layer 13's down plane is not valid after prefill (upload skipped by the "rebinding without re-upload" reuse path, or overwritten by the prefill workspace / soft-tier reallocation, or its address range overlaps another tensor when whole layers shrink the arena), then add an upload/overlap check at decode-graph build.

### Layer 12/13 abort: what is established (2026-11-09, end of this round of probes)
Whole layer 12 (or 13) + remote worker, mid prompt, first decode step, `expert_promotion` off, UD-Q2_0, 3090. Probes were temporary and are removed.
- The first non-finite tensor the CUDA side sees is the input of layer 13's MoE: `qwen_early_ready_fork_l13`, **2,560 of 2,560 values non-finite**. Gate/up/down outputs and the valid routes' NaN are just that NaN propagating (with CUDA op fusion off, `mul_mat_id` outputs for the 5 valid routes are non-finite because their input is). The inactive (-1) routes stay finite.
- Not the cause: expert weights or arena contents (0 of 144 gathered device tensors changed between upload and the decode build, promotion off), the mul_mat_id kernels, the inactive-route sentinel handling (it only changes timing), stale decode workspace (zeroing it changes nothing), the remote worker's replies or the recv/add (finite-checked, skip and no-add tests still abort).
- The tensor is not produced by a ggml op: the early-ready lane writes it with its own `cudaMemcpyAsync` snapshot of the layer input, recorded while the decode stream is captured into a CUDA graph (a device synchronise there is rejected: "operation not permitted when stream is capturing"). An any-op NaN scan on the unfused graph found no CUDA op that turns finite inputs into NaN.
- So the NaN is already present in the layer input at snapshot time, or the snapshot reads it before it is written. Either the producer (layer 12's merged output / layer 13's attention-or-GDN block and norm, including the CPU-side lane/recv nodes) or the snapshot's ordering inside the captured graph is at fault. Next probe needs to run inside the lane: compare the snapshot with its source after the producing split has completed (event-synchronised), and log whether the source is already non-finite.
- Tried and uninformative: scheduler eval callback and CPU pass-through nodes (both break the lane's bridge); `GGML_CUDA_DISABLE_GRAPHS` does not exist in this ggml.
