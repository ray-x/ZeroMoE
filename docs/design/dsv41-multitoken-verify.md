# DeepSeek V4.1: a multi-token verify pass for speculation (design, 2026-11-08)

> Integration status (2026-11-16): historical design and study record. The
> measured T(2), T(4), and T(6) passes all lost to plain decode even with a
> free draft. The experimental batch executor, its runtime switches, and
> batch-only kernels are excluded from master. Offline study tools remain
> available for analysis; the estimates below are historical, not accepted
> performance results. Single-token scheduler and device-context improvements
> are retained without a new runtime flag.


Goal: measure and then use `T(k+1)/T(1)` for a target pass over the anchor plus k drafted tokens, with decode-like expert placement. Context and estimates: `docs/design/dspark-support.md` (central simulated gain +17% to +28%; range -11% to +62%; unmeasured inputs: this pass cost, the engine draft round time, where the draft's weights live).

## What exists

- Model-independent speculation driver on master: `models/graph/mtp_speculation.hpp` (`speculate`, accept/reject, checkpoints), `SpecTarget` (`step`, `save`/`restore`/`release`, optional `step_batch`), reporting in `core/mtp_graph_report.hpp`, tests `tests/test_mtp_speculation.cpp`; contract in `docs/design/mtp-graph-generic.md`. Block drafting (`speculate_block`) is on branch `codex/glm-draft-support` (`models/graph/block_speculation.hpp`), not on master.
- Offline DSpark draft (torch) and acceptance/scheduling studies: `tools/dspark_study/`. GGUF loader/validator and target feature taps in the engine: `models/deepseek/dspark_config.hpp`, `ggml_deepseek_v41_graph_decode.cpp` (DsparkTap).

## What the decode graph assumes (S = 1 everywhere)

`models/deepseek/ggml_deepseek_v41_graph_decode.cpp`:
- inputs `{D, HC, 1}` and `{HC, 1}` (carry); `engram_node`, `hc_pre_node`, `hc_post_node` call the family ops with a literal `1` and `g.pos`. The family ops themselves take `S` and a base position (the layered prefill path uses them with S > 1), so these nodes need the batch size passed through, not new maths.
- `swa_node`, `compressed_node`, `compressed_context_node`, `grouped_outproj_node`, `logits_node` read single vectors and call single-vector GPU helpers (`grouped_output_proj_ab_host`, `dense_matmul_host` with S = 1). These are the real work.
- The CPU lane in decode mode (`[DSV41-CACHE-MOE-CPU] mode=decode`) runs a grouped quantised dot for one token; the prefill-batched CPU lane dequantises whole experts to float first (measured v113: 2.6-3.0 s for 8 tokens, useless as a verifier).
- Cross-token HC carry is not a blocker: at layer 0 all four streams are equal, so the carried gate only scales the attention input and the RMS norm right after it removes the scale.

## Two routes

**Route A: S>1 decode graph.** Generalise the decode graph to a batch size: every node above takes S, per-token KV/compression state updates run in order inside the host nodes, the head returns S logits, the MoE site builds S rows and the decode CPU lane loops the grouped dot over tokens (cost proportional to (token, expert) pairs, not distinct experts). Touches the hottest path; needs a separate graph instance per S (S = 1 stays untouched), the teacher-forced same-token A/B (S tokens through the new graph versus S single steps must give identical logits within rounding), and the full-graph gate. Estimated size: 600-1,000 changed lines.

**Route B: prefill graph as a small chunk.** `build_v41_gpu_trunk` already handles S tokens with GPU attention, engram and HC rows. Needs: (1) position base and prior state (SWA ring, compressed KV, indexer keys, engram history) instead of the hard-coded 0, (2) per-token logits instead of last-token only, (3) a small-S expert policy: no staging, CPU lane with the per-token quantised dot (the lane's new mode, shared with route A). Fewer new graph nodes, but the prefill trunk's GPU attention and the decode path's host/GPU attention must produce the same state, which is the same exactness question as route A.

Both routes share the CPU-lane change and the exactness test; route A isolates risk to a new graph instance, route B reuses more code but couples to prefill assumptions.

## Milestones (each independently testable)

1. CPU lane: decode-mode quantised dot over S tokens (unit test: S single calls versus one S-token call, bitwise equal; microbenchmark per (token, expert) cost).
2. Graph pass for S in {2..6}: logits for every token equal (within rounding, cosine and routed IDs) to S sequential decode steps from the same state, teacher-forced.
3. Measure `T(S)` for S = 1..6 on the real placement; fit `b` and `c` of the simulation; decide go/no-go with the real table (the sglang `SpsAdditiveCostTable` idea: a profiled step-time table drives the verify length).
4. Only then: DSpark draft in the engine (encoder ring, 3 stages, Markov and confidence heads), `SpecTarget`/block driver, state snapshots, scheduling by confidence.

## Risks

State rollback for the compressed-KV accumulators and engram history; the draft's 4.9 GB competing with ~400 target pins; the memory guard on this host (run under `systemd-run --user --scope -p MemorySwapMax=0`); any change to the decode graph needs the v104 baseline re-measured.

## Result: measured pass cost of a small multi-token chunk (v113, 2026-11-08)

Patch used (reverted, kept for reuse): `docs/experiments/dsv41-small-s-quant-lane.patch`. It adds two temporary toggles to the prefill MoE site: `ZEROMOE_DSV41_PREFILL_NO_STAGE=1` (never stage a missing expert, so every non-resident expert goes to the CPU lane) and `ZEROMOE_DSV41_SMALL_S_QUANT_LANE=1` (for chunks of at most 16 tokens, run each token through the decode lane's `expert_ffn_cpu_grouped_ddr` quantised grouped dot on that token's own missed experts, so cost scales with (token, expert) pairs), plus a local relaxation of the bench's `N >= 8` prompt-length check. Run under `systemd-run --user --scope -p MemorySwapMax=0` (the host's `vm.swappiness` is 150 and the guard otherwise stopped model preload).

`zeromoe bench --bench-random-pp 1/2/3/4/5/6/8 --bench-random-tg 64`, 3 reps (rep 1 = graph build, excluded), v104 config, RTX 3090 + RTX 5060 Ti, source 7037f03 + patch, prefill graph, random tokens:

| tokens in the pass | 1 | 2 | 3 | 4 | 5 | 6 | 8 |
|---|---|---|---|---|---|---|---|
| `prefill_ms` (median of reps 2-3) | 273 | 327 | 468 | 569 | 765 | 860 | 1,158 |

Linear fit: 222 ms fixed + **130 ms per extra token**, R^2 0.989. Random tokens route to cold experts (about 184 missed (token, expert) pairs per token with 3,566 of 15,360 experts resident) far more than natural text (10.9 pairs per token): the 64-token decode in the same run gave 5.3-5.4 tok/s (187 ms per token) against 13 tok/s (77 ms) on natural text. The cost per missed pair comes out the same two independent ways: 0.71 ms (prefill-graph slope divided by pairs) and 0.63 ms (decode gap of 110 ms over 173 extra pairs).

Natural-text marginal cost of an extra verified token: CPU part 10.9 pairs x 0.63-0.71 ms = 7-8 ms, plus 0-14 ms of non-CPU work (the fit leaves a = 130 - 184c): **8-21 ms per extra token** (25 ms if the draft's pins displace target experts). So `T(5)/T(1)` is about 1.4-2.1 against 2.73-2.97 committed tokens per cycle, and T(1+k) = 77 ms + k x marginal.

`tools/dspark_study/schedule_sim_marginal.py` (Lucebox draft, 200 steps, confidence-scheduled verify, rate in tok/s; plain 13.0; best threshold 0.5):

| marginal per extra token | draft 25 ms | draft 40 ms | draft 60 ms |
|---|---|---|---|
| 8 ms | 22.1 | 19.6 | 17.1 |
| 14 ms | 19.8 | 17.8 | 15.7 |
| 21 ms | 17.6 | 16.0 | 14.3 |
| 25 ms (draft pins lost) | 16.6 | 15.1 | 13.6 |

Every cell is above plain decode: +5% to +70%, central about +37% (14 ms, 40 ms draft), consistent with the +20-40% reported for other DSpark deployments. Caveats: the S = 1 pass through the prefill graph costs 273 ms against 77 ms on the decode graph (the prefill graph's fixed cost), so the real S > 1 decode pass is assumed to add the same per-token marginal on top of the decode graph's 77 ms; random-to-natural scaling assumes the same per-pair cost; the draft round time and the draft's VRAM placement are still unmeasured.

## Decision

The measured marginal cost makes speculation a likely win, so milestones 2-4 are worth building: (2) an S = k+1 pass on the real decode graph with logits for every token, checked against sequential steps; (3) the same `T(S)` table measured on the decode graph; (4) the engine draft and the scheduling driver. Milestone 1 (decode-style lane over S tokens) is the patch above, still to be productised without env toggles.

## Milestone 2 plan: the batched decode pass, node by node (route A)

A separate `DecodeGraph` instance per batch size n (S = 1 stays byte-for-byte untouched), with `g.pos` -> `pos0` and `g.token` -> `ids[n]`. Layer-by-layer batch order is the same causal order prefill uses (layer l for tokens 0..n-1 before layer l+1), so stateful nodes loop over tokens inside the node, in order.

| Piece (`ggml_deepseek_v41_graph_decode.cpp`) | Change |
|---|---|
| `g.input` `{D,HC,1}`, `hc_carry_in` `{HC,1}` | `{D,HC,n}`, `{HC,n}`; token 0 takes the pending pre-mix, tokens 1..n-1 the e0 seed (the layer-0 attention input is RMS-normalised, which removes the scale the carry would apply, so this matches sequential decode up to rounding) |
| GPU HC ops (`hc()`, `ggml_dsv4_hc_pre/comb`) | already take a token dimension; reshape from `1` to `n` |
| `engram_node` | `layer_input_fn(e, layer, n, pos0, ids)`; the family op already takes S |
| `qkv_source_node` | output `{qkv_n, n}`; loop tokens, per-token device chain call |
| `swa_node` | `attention_fn(e, layer, in, n, pos0, out)`; the family op already takes S |
| `compressed_context_node`, `compressed_node`, `grouped_outproj_node` | output `{.., n}`; loop tokens with `pos0 + t`, state updates in token order |
| MoE site (`v41_build_cache_moe`) | verify mode: no staging, CPU lane = per-token quantised grouped dot (patch `docs/experiments/dsv41-small-s-quant-lane.patch`, productised as a site flag, no env toggles) |
| `logits_node`, final collapse, DSpark taps | n rows; the head runs once for all rows |
| Engine entry | `deepseek41_decode_batch(engine, ids[n], pos0, logits[n])` plus save/restore of the stateful pieces (SWA ring write position is positional; compressed-KV accumulators, indexer keys, engram history and the HC pending pre-mix need a checkpoint) |

Acceptance for milestone 2 (all teacher-forced, same tokens, same GGUF): logits of the n-token pass against n sequential decode steps (cosine, max abs error, routed expert IDs and weights equal, as `scripts/validate_vs_llama.sh` style per-frame checks); `check_full_graph_moe_run.py --full-fit`; and the S = 1 decode baseline re-measured at v104 levels after the change.

## Step 2 result (v115, 2026-11-08): the n-token pass runs; the in-place replay test is not conclusive

Implemented in `ggml_deepseek_v41_graph_batch.cpp` (opt-in via `ZEROMOE_DSV41_BATCH_DECODE=1`, graphs indexed by n up to 8): input/carry tensors with n columns, token loops inside the engram, SWA, qkv, compressed-context and grouped output-projection nodes, n-row logits head, and the layer scratch resized to n rows before an n > 1 pass; and in `ggml_deepseek_v41_graph.cpp` a `verify_mode` flag on the cache-MoE site (decode graph with S > 1: no staging, CPU lane = per-token quantised grouped dot). n = 1 is unchanged (v114 byte-identical).

Self-test (`ZEROMOE_DSV41_BATCH_SELFTEST=4`, temporary): after every plain step it keeps the last 4 steps' logits; when 4 consecutive positions exist it replays those tokens from the first position through the 4-token graph and compares per-token logits with the sequential ones. 11 windows (44 comparisons) before the request failed on an unrelated corner (below):

| token in window | mean cosine | argmax match |
|---|---|---|
| 0 | 0.973 | 6/11 |
| 1 | 0.952 | 5/11 |
| 2 | 0.985 | 8/11 |
| 3 (latest) | 0.997 | 11/11 |

The asymmetry says the in-place replay is the problem, not (only) the pass: the latest token sees the same state as in the sequential run, earlier tokens see state already advanced by later tokens. So some attention state is not purely positional (candidates: compressed-KV rows and indexer entries visible by global count instead of by position, running compression accumulators, engram history). This is the same state a speculative loop must checkpoint and roll back, so it has to be inventoried anyway.

Open items:
1. A clean exactness test: process A decodes teacher-forced tokens one at a time and dumps per-step logits; process B uses the batch unit in lookahead mode (the n-token graph on the next n tokens from the teacher-forced file, serving the cached logits for the following n-1 steps) and dumps the same; compare offline. No restore needed because both runs advance state in order.
2. State inventory and checkpoint/restore for the non-positional pieces (needed for rollback regardless).
3. Corner case: `DeepSeek cache graph cannot stage a same-layer dummy on GPU 0 at layer 25: no stageable pinned DDR dummy expert` (verify mode needs a real same-layer placeholder expert for masked routes when S > 1, since the negative-id skip only covers S = 1; with no staging and no spilled expert on that layer there is none to use).
4. Performance of the n-token pass has not been measured yet (the self-test run is not a timing run).

## Step 3 result (v116, 2026-11-08): teacher-forced 4-token lookahead vs sequential decode

Setup: run A = sequential decode with `ZEROMOE_GENERATED_TOKEN_FILE` and logits dump; run B = 4-token lookahead (`ZEROMOE_TEACHER_FORCE_TOKEN_FILE`, `ZEROMOE_DSV41_BATCH_LOOKAHEAD=4`), same prompt, two requests, 126 compared steps. Fixes since v115: per-token SWA and engram calls, and one indexer top-k selection per token (the engine's shared `dsv41_candidate_positions` slot was overwritten between tokens; commit `d36478f`).

| run | argmax match | cosine mean | cosine min |
|---|---|---|---|
| B (before the indexer fix) | 112/126 | 0.991 | - |
| B7 (after) | 126/126 | 0.9972 | 0.885 |

Per block slot: slots 2 and 3 average 0.9993-0.9995; slots 0 and 1 average 0.994-0.996. Only positions 976 (cos 0.885 / 0.916) and 988 (0.960 / 0.966) are far off, in both requests; the next worst step is 0.992. Top-1 margins at those steps are 3.4 and 10.6 logits, so the token is unchanged. Working hypothesis (unproven): a near-tied routed expert flips at those positions because the verify-mode CPU lane rounds differently from the GPU path. Next: route-ID logging at positions 976 and 988.

Cost: the 4-token pass takes 235-314 ms (running mean 256 ms over 32 passes) against 77 ms for a single decode step, i.e. T(4)/T(1) ~ 3.3 in this lookahead configuration, which is too high for a speculation gain; the earlier simulation assumed far cheaper extra tokens (8-21 ms on natural text). The pass time has to come down (fewer CPU-lane misses, shared expert staging across tokens) before speculation pays. No engine speedup has been measured.

## Step 4 result (v117, 2026-11-08): pass cost against token count

Same prompt, config and binary (`e5d50a9`), teacher-forced lookahead with L = 2 (64 passes, running mean) and L = 4 (32 passes, v116):

| tokens per pass | pass time (mean) | per extra token vs. 1-token pass |
|---|---|---|
| 1 (production decode step) | 77 ms | - |
| 2 | 149 ms (min 133, max 281) | 72 ms |
| 4 | 256 ms (min 235, max 359) | 54 ms (slope 2 -> 4) |

A linear fit gives about 42 ms fixed plus 54 ms per token. Every extra verified token costs roughly 70% of a whole single step: the pass is not amortising weight traffic, so the cost is per-token work (CPU cold lane per token, per-token SWA/engram/compressed loops), not fixed overhead. Speculation needs T(k+1)/T(1) well below k+1 for a gain; here T(2)/T(1) = 1.9 and T(4)/T(1) = 3.3, which is at or above the cost of running those steps plainly. With any acceptance below 100% batched decode is slower than the 13.1-13.2 tok/s baseline. The earlier simulation assumed 8-21 ms per extra token, a factor of 3-7 below the measured slope. Run decode rate in this lookahead run: 12.34 tok/s (the lookahead serves cached logits for n-1 of n steps, so it is not a speculation measurement).

Next: break the per-token 54 ms down (CPU-lane share vs. per-token attention loops) before investing in the draft and rollback state.

## Decision (2026-11-08): park the engine-side DSpark verifier

Measured CPU-lane share of one decode step is ~11 ms (schedule_sim default), i.e. at most ~4x11 = 44 ms for four tokens, but the measured slope is 54 ms per token. The cold lane therefore cannot be the main per-token cost; the likely owner is the per-token attention-side custom nodes (SWA, compressed context, grouped out-projection, engram), which run once per token per layer with no cross-token sharing. Fixing that means rewriting those nodes as true multi-token kernels, a large change, and even a perfect result needs T(4)/T(1) below ~2 to give a gain, before paying for the draft (encoder, 3 stages, Markov/confidence heads) and rollback state. Expected value is low against the effort, so the verifier work is parked at commit `6d10abd`; the loader/draft-study tooling stays. Revisit only if a profile shows the per-token nodes are cheap to batch. Remaining lever list for the 100 tok/s prefill target is in `docs/handoff/deepseek-v41-flash-current.md` (smaller cold-expert quantization, faster IQ1_M kernel <=3%, more VRAM).

## Step 5 result (v118, 2026-11-08): where the n-token pass time goes (L = 4)

Host time inside each custom node of one 4-token pass (`[BATCH-NODES]`, binary from the commit that added the timers; passes at pos 987 and 1019 shown, pass totals 238-318 ms, running mean 258 ms over 32 passes):

| node group | ms per 4-token pass | ms per token | note |
|---|---|---|---|
| compressed context (`comp_ctx`) | 50 | 12.5 | per-token attention over compressed KV with that token's indexer selection |
| qkv source | 25.7 | 6.4 | per-token call of the single-token engine function: weights re-read for every token |
| grouped out-projection | 23.5 | 5.9 | same |
| SWA | 24-44 | 6-11 | per token |
| engram | 2.6-5 | ~1 | |
| logits | 4.3 | - | |
| sum of these nodes | ~130 | ~32 | |
| rest of the pass (GPU graph, MoE site, syncs) | ~108-190 | | `moe_node` and the HC nodes measure 0.0 here, they are not on these custom-node paths |

So about 32 ms of the 54 ms per-token slope is the attention-side nodes running once per token. qkv and out-projection are weight-bandwidth bound: at S = 1 they cost about 6.4 and 5.9 ms, and at 4 tokens they cost almost exactly 4x that, so the weights are read again for each token. A multi-token (batched-GEMM) version of these two should cost close to one token's time, saving about 36 ms per pass. `comp_ctx` (50 ms) is per-token by nature (each token has its own selection) but its tokens are independent and could run in parallel.

Best case with those two fixes: pass ~200 ms (T(4)/T(1) ~2.6); with `comp_ctx` parallelised and SWA tightened ~170 ms (~2.2). A speculative step that accepts 3 tokens per pass (bonus included) would then give roughly 3 / 2.2 = 1.36x before the draft cost, so a real gain exists only if both batching fixes and a high acceptance hold. Not yet implemented.

## Step 6 result (v119, 2026-11-08): batching qkv through the existing S-row kernels does not help

Tried `dsv41_qkv_chain_host_n` (same rmsnorm / dense-matmul / rmsnorm kernels as the single-token chain, S = 4 rows in one device pass; commit `9798f14`, reverted in `b5af383`). Teacher-forced L = 4 run, same prompt: qkv node 25.7 -> 23.4 ms per 4-token pass (-9%), pass mean 258 -> 261 ms (32 passes), logits identical to the digit to v116 (cosine mean 0.99719, min 0.8854, argmax 126/126). The per-type `launch_*_matmul` kernels with S > 1 do not share dequantisation work across rows (the earlier v77 finding: these kernels are limited by per-element dequant, not by weight load latency), so a larger S costs almost S times as much. A real gain needs new multi-vector kernels that dequantise a weight block once and apply it to all S activations, for each of Q5_K / IQ / Q4_K types used here. The same applies to the grouped output projection (written but not built or kept).

Upper bound for that kernel work: qkv + out-projection are about 49 ms of the 258 ms pass; saving most of it gives about 215 ms, T(4)/T(1) ~2.8. Together with `comp_ctx` (50 ms, per-token by nature) and SWA (25-44 ms), even optimistic totals stay near 2.2-2.8x, which with realistic acceptance gives at most a marginal gain before the draft cost. Conclusion unchanged: the engine-side DSpark verifier is not worth building on this graph.

## Step 7 result (v120, 2026-11-08): Q5_K multi-token kernel and batched out-projection

New `q5_K_kquant_matmul_kernel_lane8_mt` (each weight block dequantised once, applied to S rows, per-token arithmetic identical to the S = 1 lane8 kernel) used by `launch_q5_K_matmul` for 2 <= S <= 8, plus the multi-token qkv chain and a multi-token grouped out-projection in the batch unit. Same teacher-forced L = 4 run: logits **identical** to v116/v119 (cosine mean 0.99719, min 0.8854, argmax 126/126), confirming bit-identical numerics. Node times per 4-token pass: qkv 23.4 -> 20.3 ms, out-projection 23.7 -> 18.3 ms, pass mean 258 -> 243.5 ms (32 passes). Only ~15 ms of the 54 ms/token slope moved, so weight dequantisation was not the dominant cost of these nodes: they are still ~3x their S = 1 time (qkv 0.5 ms per layer per pass vs 0.16 ms), pointing at per-call overhead (host packing, synchronous H2D/D2H copies, stream syncs) rather than math.

Timed custom nodes now sum to ~113 ms of the 243 ms pass (comp_ctx 50, SWA 25-27, qkv 20, out-proj 18, engram 3, logits 4). The remaining ~130 ms is outside those nodes; at S = 1 the same remainder is ~49 ms (77 ms step minus ~28 ms of nodes), so the MoE site (GPU experts over S rows, verify-mode CPU lane per token, syncs) grows by ~80 ms for 4 tokens: ~27 ms per extra token, more than the 11 ms/step CPU-lane share assumed earlier. `moe_node` reports 0.0 because the cache-MoE site runs through a different callback; it has no timer yet.

## Step 8 (v120 log analysis, 2026-11-08): where the MoE site's time goes in a 4-token pass

From the per-layer `[DSV41-CACHE-MOE]` and `[DSV41-CACHE-MOE-CPU]` lines of the v120 run (32 passes, 1,280 layer-calls, parsed per pass):

| per 4-token pass (40 layers) | ms |
|---|---|
| route node (host) | 7 |
| expert upload / staging | 4 |
| CPU cold lane worker time | 57.7 (cold experts 47.9 per pass over 22.8 layers) |
| CPU lane wait exposed on the critical path (`merge_wait_ms`) | 24.0 |

So host-side routing and staging are negligible (11 ms) and the CPU lane exposes 24 ms of a 243 ms pass. The remaining ~95 ms of the pass outside the timed custom nodes and these sites is GPU graph work and stream synchronisation (the GPU is busy only ~27% of the S = 1 decode window per the v83 nsys trace), which has no per-node timer here. Accounting for a pass of ~243 ms: attention-side custom nodes ~113 ms, exposed CPU lane 24 ms, route + staging 11 ms, GPU graph + syncs ~95 ms.

Remaining reducible pieces and their ceilings: exposed CPU lane (24 ms, partly by grouping tokens per expert), `comp_ctx` (50 ms, parallel over tokens), SWA (25 ms). Even if all three went to zero the pass would be ~145 ms (T(4)/T(1) ~1.9); a realistic half of that gives ~195 ms (2.5x). The GPU-graph/sync remainder is the largest block and is the same host/GPU serialisation that caps S = 1 decode at 13 tok/s.

## Step 9 (v121, 2026-11-08): nsys profile of the 4-token lookahead pass

`build_mtp_results/2026-11-08-lookahead-v116/lookahead.nsys-rep` (binary at `2a85439`, L = 4, 4.0 s window of request 1's decode = about 16 passes, one RTX 3090 as device 0 and the RTX 5060 Ti as device 1):

- **The GPU is mostly idle.** Device 0 kernel busy time is 315 ms of the 4,000 ms window (8%), device 1 is 19 ms. 29 gaps longer than 5 ms and 3,324 ms of gaps longer than 1 ms between consecutive kernels on device 0. The pass is a chain of host callbacks, not GPU work.
- **Kernel time is small and the new kernel is cheap:** `q5_K_kquant_matmul_kernel_lane8_mt` 98 ms/window (55 us per call, ~6 ms/pass), `dsv41_head_attn_kernel` 66 ms (94 us per call), `dsv41_indexer_score_kernel` 44 ms (294 us), the S = 1 `q5_K ... lane8` kernel 31 ms (the q_b/out-proj calls that still take it), `q8_0_matmul_kernel_reuse` 18 ms, `dequantize_block_iq1_m` 20 ms.
- **Host synchronisation is the cost:** `cudaStreamSynchronize` 8,395 calls and 584 ms per window (~525 calls and ~36 ms per pass, about 13 per layer), `cudaMemcpyAsync` 5,715 calls 141 ms, `cudaMemcpy2D` 2,111 calls 96 ms (the scatter copies of the batched qkv/out-projection, ~130 per pass), synchronous `cudaMemcpy` 2,489 calls 85 ms. One stream (id 23, 152 syncs of 669 us avg) is the CPU-lane/merge wait.
- H2D traffic is 2.1 GB in the window (~130 MB per pass, ~11 ms of DMA) and D2H 0.5 GB.

Reading: the 243 ms pass is ~113 ms of host custom-node code (which includes the sync waits inside head attention and indexer calls), ~36 ms of stream syncs, ~24 ms exposed CPU lane, ~11 ms route/staging, and copies. The kernels themselves are ~50 ms. The same per-layer host round trips cap S = 1 decode at 77 ms with the GPU about 27% busy, so removing round trips helps plain decode too, not just verification.

What would actually cut the pass: batch the per-token attention work on the device instead of one host round trip per token per layer. For a window of 4 consecutive positions the indexer scoring and head attention of token t+1 depend on token t only through compressed-KV rows that are completed at a block boundary (every ratio-th token), so a multi-token indexer-score + head-attention kernel pair (per-token selection and window offsets as arguments, device-resident mirrors already exist per layer) is possible whenever no boundary falls inside the window, with the sequential path as fallback. That removes most of the ~5 syncs per token per layer in `comp_ctx` and SWA. It is a kernel-level project of the size of the original single-token ones.

## Step 10 (v122, 2026-11-08): ratio-0 attention as one n-token call: no gain, reverted

`attention_fn` with S = 4 instead of four S = 1 calls on the ratio-0 layers (prefill-style path). Teacher-forced L = 4: swa node 25 -> 22 ms, pass mean 243.5 -> 248.2 ms (32 passes, within noise), but logits drifted (cosine mean 0.99702 vs 0.99719, min 0.8757, argmax 125/126: one token flipped), because the prefill-style path rounds differently from the decode path. Reverted. Only layers 0-1 are ratio 0, so there was little to gain; the cost sits in the compressed-layer nodes, which keep the per-token structure.

## Step 11 (v123, 2026-11-08): compressed-layer attention as one S = 4 call: slower and inexact, reverted

`deepseek41_attention_projected_context_n` (the existing attention implementation over S rows, behind `ZEROMOE_DSV41_BATCH_ATTN_N=1`), used by the compressed-context node. Teacher-forced L = 4: comp_ctx 50 -> 170 ms per pass, pass mean 243.5 -> 385 ms, logits far off (cosine mean 0.9648, min 0.597, argmax 88/126). The S > 1 branch of the implementation uses the CPU indexer-scoring and head-attention loops (the GPU kernels are gated on S == 1) and its numerics differ from the decode path. Reverted. Conclusion: the multi-token attention has to be new device kernels that keep the S = 1 kernels' arithmetic; reusing the prefill-style path is both slower and inexact.

## Step 12 (v125, 2026-11-08): the missing T(6) point and the final go/no-go table

Same prompt, config and harness as v116-v120 (teacher-forced lookahead, 64 generated tokens, two requests), binary `5c85c6e` plus a temporary per-pass log line (the only source delta; the run's manifest is labelled dirty and the diff is saved with the artifacts). `T(1) = 77 ms` is the v124 production decode step (13.18-13.38 tok/s = 74.7-75.9 ms/token; 77 ms is the established pass reference).

| tokens per pass (L) | passes | steady median | steady mean (drop first 2) | min | marginal per extra token |
|---|---|---|---|---|---|
| 4 (v120/v125) | 32 | 242.5 ms | 245.3 ms | 223.6 | (242.5 - 77) / 3 = 55.2 ms |
| 6 (v125) | 20 | 336.6 ms | 339.8 ms | 313.6 | (336.6 - 77) / 5 = 51.9 ms |

The v125 L = 4 point reproduces v120's 243.5 ms, so the two measurements agree. The marginal cost is flat at ~52-55 ms per verified token, i.e. **each extra verified token costs 68-72% of a whole decode step**; the pass does not amortise weight traffic.

Break-even against the v124 plain decode (13.0-13.4 tok/s) with the offline Lucebox acceptance (block 3 = 2.25 tokens/step, block 5 = 2.73 tokens/step), and the pass budget left for the draft round:

| verify block | tokens per step | pass time today | break-even pass time at 13.0 tok/s | headroom for the draft | measured gap |
|---|---|---|---|---|---|
| 1 (L = 2, v117) | 1.75 | 149 ms | 134.6 ms | -14 ms | pass is 11% too slow |
| 3 (L = 4) | 2.25 | 242.5 ms | 173.1 ms | -70 ms | pass is 40% too slow |
| 5 (L = 6) | 2.73 | 336.6 ms | 210.0 ms | -127 ms | pass is 60% too slow |

Even with a zero-cost draft, every block is slower than plain decode: 11.7, 9.3 and 8.1 tok/s. The pass must get **1.3-1.7x faster** before the draft cost is even considered. A realistic optimised floor is 145-205 ms for L = 4 (v120 step 8 bounds: even zeroing the attention nodes, the exposed CPU lane and route/staging leaves ~145 ms; the handoff's more conservative kernel-only estimate is ~205 ms), so the optimistic end is break-even only if the draft is free; with a 10-40 ms draft it is 0.8-1.0x.

Artifacts: `build_mtp_results/2026-11-08-lookahead-t6-v125/` (L4/ and L6/ server logs, logit and layer dumps, request results, binary manifest, temporary-instrumentation diff, drive.sh).

## Decision update (v125): the DSpark verifier stays parked

The missing T(6) point confirms the v120 conclusion. Speculation on this graph is a net loss at every block size with the current per-token pass, and the kernel work needed to reach break-even (device-resident multi-token indexer score + head attention, true multi-vector QKV/out-projection, per-expert token grouping in the verify CPU lane) is large and only reaches break-even before the draft. Do not build WP3-WP7 on this cost model. Revisit only if a device-resident attention rewrite lands for its own sake (it would also cut the S = 1 host round trips that cap plain decode).
