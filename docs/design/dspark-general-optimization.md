# DSpark optimization plan

## Implementation status (2026-12-01)

Implemented and verified on Cachy in `feature/dspark-general-optimization`, based on `96fff16b`:

- DeepSeek DSpark draft token IDs and confidence values are concatenated in proposal order and read in two contiguous transfers. The sequential Markov dependency still uses each previous argmax.
- DeepSeek range decode reuses the caller's host tap buffer when engine publication also needs the same row, avoiding duplicate device-to-host reads.
- The replay writer prints confidence with nine significant digits for float32 round-trip comparisons.

Three paired draft replays used the same 319-record feature dump, Q2K/Q4K DFlash checkpoint, target head shard, and RTX 3090. All 185 proposal records per run matched across baseline and candidate, including IDs, confidences, truth tokens, acceptance, and per-position matches. Baseline draft means were 3.436, 3.406, and 3.421 ms. Candidate means were 3.402, 3.388, and 3.387 ms. Median draft time moved from 3.421 ms to 3.388 ms, a 0.033 ms or 0.96% reduction. Injection stayed near 0.124 ms per position. This replay gain is isolated to the drafter pass.

The 319-record dump and original target head were GSQ-RCO. These measurements are diagnostic for that target and do not characterize the UD variant the user plans to run. A probe using a UD head with GSQ-RCO feature rows was discarded from the evidence set because it mixes target variants.

A temporary packed-tap graph was also A/B tested through DeepSeek prefill, decode, and verification. With a 9-token prompt, 8 generated tokens, one warmup, and three measured repetitions on the RTX 3090 and RTX 2080 Ti, baseline and candidate tap dumps matched byte-for-byte. Their complete generated-token files also matched. Baseline median decode was 7.09 tok/s with 167.949 ms p50 and 168.430 ms p95. The packed-tap candidate measured 7.07 tok/s with 168.550 ms p50 and 169.030 ms p95. Prefill medians were 12.09 and 12.03 tok/s. I removed graph tap concatenation from the final source because it did not improve end-to-end decode. The range-level duplicate-read reuse remains and awaits a split-cluster timing run.

This full-target tap A/B also used the GSQ-RCO target. The UD Engram sidecar at `/home/ray/models/DeepSeek-V4.1-Flash-1017-UD/DeepSeek-V4.1-Flash-1017-engram-IQ4_NL.gguf` lacks the architecture metadata required by the current loader, so no UD tap A/B is recorded.

The final worktree built `zeromoe`, `dspark_replay`, and `zeromoe_tests`. `tools/build_provenance.py check --binary build-dspark/zeromoe --repo .` passed at source `96fff16b76e5a0f6840f5e1e36bfdf1ea566c3e2`, GGML base `8baabd53b77d1c48c6ef8d3b620436292f3f6231`, patch manifest SHA-256 `b766a196874a924f61e9c179c9f6f481843306d86452d1221f90c59726449753`, and CUDA targets `sm_86;sm_75`. The DSpark configuration unit test skipped its hard-coded BF16 fixture because that path is absent. Runtime checks used the available Q8_0 DFlash checkpoint.

Raw logs, stats, replay outputs, tap dumps, generated-token files, configs, commands, source diffs, and build manifests are in `build_mtp_results/2026-12-01-dspark-general-ab/`. A two-host end-to-end DSpark A/B remains pending because Host A lacks the target shards and Engram sidecar. Staging all inputs would require about 249 GB, while its `/home` has 217 GB free and `/mnt/usb-ssd` has 130 GB free. No model files were copied. Multi-row injection remains conditional because replay measured 0.123 ms per injected position and the plan requires evidence that this cost is material.

Base commit: `96fff16b`. Work in `feature/dspark-general-optimization` on Cachy. Use DeepSeek V4.1 as the first runtime check and Inkling Small as a second consumer where the same mechanics apply.

## Findings

- DeepSeek already builds persistent draft and injection graphs. Its base vocabulary projection is already batched, and its Markov correction already uses a vocabulary-by-rank matrix. Inkling's Markov folding removes a projection specific to that draft head. Preserve each checkpoint's math.
- DeepSeek reads one token ID and one confidence per slot. A five-slot block issues ten scalar readbacks. Inkling already exports two vectors. Packing the DeepSeek outputs is the smallest isolated experiment. Extra GPU packing launches can offset the savings.
- DeepSeek reads target taps individually. The range decode path can read the same taps into caller output and engine storage. Inkling already packs taps by position. Remove duplicate reads before adding graph packing, and measure the cost of packing across device placements.
- DeepSeek injects each committed feature row via a separate encoder replay. Prefill seeding is the clearest batching opportunity. Steady-state benefit depends on how many rows actually arrive together.

## Implementation order

1. The replay baseline and three paired draft runs are complete. They recorded proposal IDs, float32-round-trip confidences, acceptance, and injection timing. The two-host pipeline timing remains outstanding.
2. Implemented contiguous I32 proposal IDs and F32 confidence outputs. The Markov chain remains sequential. Three paired replays matched every output record and showed a 0.96% reduction in median draft time, from 3.421 to 3.388 ms per block.
3. Implemented reuse of the range caller's tap buffer for engine publication. A separate packed tap graph was tested for prefill, decode, and verify. It preserved tap bytes and generated token IDs, but target decode measured 7.09 tok/s baseline and 7.07 tok/s with packing, so the graph concatenation was removed. Measure the remaining range-level read reuse in the two-host pipeline.
4. Multi-row feature injection remains conditional. Replay measured 0.123 ms per injected position, so the current evidence does not show enough cost to justify an interface and graph-shape change. Revisit if the cluster trace shows material accumulated injection time or multiple rows per call.
5. Extract common code only where two implementations demonstrably share behavior. Reuse the existing tap and drafter interfaces. Keep target state commit, draft checkpoint semantics, and confidence definitions in their adapters.

## Acceptance and measurement

Record source and build provenance, pinned GGML and patches, GPU and toolchain, checkpoints, placement, prompt and token counts, context, threads, config, commands, and raw timing under a persistent `build_mtp_results/` directory. Compare baseline and candidate on the same hardware and replay, then repeat the same greedy cluster workload. Report cold setup and prefill separately from steady decode. Use at least three paired warm runs and report median and spread for draft time, injection time, and emitted tokens per second. For transport-only changes require identical taps, proposal IDs, confidence bits, emitted tokens, and acceptance decisions. Check that added buffers leave the target's graph and expert placement intact. Report improvements smaller than run-to-run variation as inconclusive.

Prior DeepSeek single-host batched verification lost to plain decode even with a free draft. The existing two-host pipeline is the first speed target for this work. Revisit wider verification only if measured target pass, draft, and commit time per emitted token can beat plain decode, and teacher-forced boundary and commit-state checks pass. See [DeepSeek verifier results](dsv41-multitoken-verify.md), [DSpark design](dspark-support.md), and [DeepSeek cluster recipe](../models/deepseek41-flash.md).
