# DeepSeek V4.1: a multi-token verify pass for speculation (design, 2026-11-08)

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
