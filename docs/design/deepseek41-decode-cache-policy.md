# DeepSeek V4.1 decode cache policy

This implementation plan targets UD-IQ2_XXS plain decode on the split-20
deployment. It is based on `perf/dsv41-two-host` at `efdb52b6`. The capture
below used `6e52f422` with a capture-only source diff. Re-establish the
baseline on the implementation source before timing a candidate.

## Evidence and decision

The captured workload used a 1,338-token prompt and 1,536 forced decode
tokens. The decode-start snapshot was taken after the existing pin release.
A had 3,642 slots and 945 remaining pins. B had 2,454 slots and 854 remaining
pins. Runtime misses are measured. The oracle rows replay the same routes
with future knowledge.

| VRAM misses per token | Host A | Host B |
| --- | ---: | ---: |
| Measured policy | 6.57 | 9.25 |
| Fixed-pin Belady | 2.72 | 5.09 |
| Reclaimable-pin Belady | 2.22 | 3.99 |

Fixed-pin Belady accounts for 88% of A's and 79% of B's modeled reduction
to reclaimable-pin Belady. Start with victim ranking at the current pin
budget. Evaluate additional reclaimability as a separate variable once the
ranking comparison is available.

The oracle pools GPU capacity within each size class and minimizes misses.
Each GPU's placement, copy cost, and CPU miss service affect the runtime
result. In the capture B sent 11,371 of 14,214 misses to its CPU lane. The
instrumented pair delivered 25.1 steady decode tok/s and 97.7 prefill tok/s.
These measurements establish headroom on this workload. The UD target is
30 steady decode tok/s on the agreed workload.

[Capture and results](../../build_mtp_results/2026-12-16-ud-cache-gap/summary.md)

## 1. Isolate victim ranking

- Start with a configuration-only sweep using `expert_evict_freq_bonus`.
  Compare the recorded value of 4096 with 64 and 0. Inspect the score and
  victim selection to confirm what zero does for each candidate set. Keep
  re-pin, reserve, miss strategy, and startup ranking at the baseline values.
  The frequency score also ranks victims in `repin_step()`, so this sweep
  measures the effect of the existing setting across both paths.
- For a clean code A/B, add an opt-in policy scoped to DeepSeek size-class
  decode. Use it only for the score comparison in the eligible victim
  selection of `GpuTopology::evict_lru()`. Preserve its free-slot,
  speculative-fill and prefill priorities. Use the existing cache clock and
  hit count. The first alternative should be recency with a small bounded
  frequency bonus, for example
  `last_used_clock + min(hit_count, 8) * bonus_ticks`. Use wide arithmetic
  for the score and preserve deterministic tie-breaking. Treat the cap and
  bonus as initial experiment values. Keep the existing re-pin score so the
  code A/B changes one decision.
- Follow each decode demand allocation into eviction, including the async
  upload and synchronous recovery paths. Carry the decode policy through
  those paths explicitly if needed. Review speculative uploads and prefetch
  callers separately to avoid applying the demand policy to them by
  accident. Use the existing cache lock and index updates. The score change
  requires no additional per-layer scan or per-slot history.
- Record resolved policy and parameters once per run. Use existing
  aggregate counters for misses, CPU jobs, upload bytes, and re-pin. Add
  per-pool counters only where they are needed to explain a result.

[Score, hit tracking, decay, and victim selection](../../core/gpu_topology.hpp)
· [Existing runtime settings](../../core/engine_config.hpp)

## 2. Experiment with reclaimable startup pins

- First reuse `full_moe_vram_decode_dynamic_slots` and
  `set_decode_pin_release()` to compare the measured partial release with an
  intermediate release and full release. Cross each release level with the
  selected ranking and the current ranking. Keep physical slots and byte
  budgets fixed and report the realized per-GPU, per-class pin counts.
- If that experiment shows that release order matters, change which pins
  become eligible at the phase boundary. Keep the weights in their current
  slots until eviction pressure reaches them. Maintain a per-GPU,
  per-size-class budget with a stable tie-break. Start from the existing
  startup order and observed usage. Newly encountered experts adapt through
  the online hit tracking during decode.
- Integrate with the existing unpinned index and its inverse position map.
  Use the same lock as eviction and re-pin. Protect current batch holds,
  pending upload events, broken slots, slot geometry, and GPU eligibility.
  Respect prefill staging reserves on transition back. Restore pin protection
  only for experts still resident, with the existing preload and miss paths
  handling absent experts. Ensure an evictable startup expert has the required
  DDR backing, including on configurations with re-pin disabled.
- Keep phase eligibility independent of re-pin thresholds. A separate
  boolean for startup provenance is only needed if a measured policy
  requires it and existing startup order cannot express the transition.

[Pin release, re-pin, and slot compatibility](../../core/gpu_topology.hpp)
· [Phase transition in the routed callback](../../models/deepseek/ggml_deepseek_v41_graph.cpp)
· [DDR retention and preload](../../core/engine_runner_preload.cpp)

## 3. Validate on unseen workloads

1. Preserve the original forced-token UD run as a regression workload. Use a
   separate tuning set and held-out prompts with different route locality,
   including a long document and multi-turn or domain-shifted continuations.
   Compare policies on identical prompt and forced-token IDs per run. Add a
   free-running check for operational behavior. Choose the policy once on the
   tuning set before scoring the held-out workloads.
2. Record the physical GPU/class capacities and exact initial residency for
   each capture. Replay current, fixed-pin, and reclaimable policies with
   those capacities. Use placement-constrained replay where the trace has the
   required eligibility data. Retain the pooled Belady result as a labeled
   optimistic bound. Account for CPU bypasses and prefetch fills when
   interpreting measured demand misses.
3. Verify slot eligibility, no eviction of held or uploading experts, index
   consistency, identical default policy, and prefill → decode → prefill
   transitions with released experts evicted between phases. Cover both
   same-GPU and cross-GPU re-pin. Run the expert-cache, DeepSeek layer-range,
   and cluster tests. Compare teacher-forced pre-layer hidden states and
   routed IDs and weights against the reference, including after release and
   reload. Use the pinned llama.cpp operation sequence and record its commit.
4. Run repeated A/B pairs on the same GGUFs, GPUs, context, thread counts,
   workload, and byte budgets. Report per-host/pool misses, CPU expert
   service, async upload count and bytes, decode p50/p95, and separate
   prefill, graph build/upload, steady decode, and end-to-end rates. Keep the
   original policy as default until held-out throughput improves and the
   prefill baseline is preserved within repeat-run variance.
5. Validate binary manifests before each performance run and save the exact
   TOMLs, prompts, commands, logs, source snapshot, and timing boundaries in
   `build_mtp_results/`. Pass `check_full_graph_moe_run.py --full-fit` on
   both hosts. Apply the matched-reference performance contract, including
   the default 90% llama.cpp floor and `--minimum-tps 30` for the agreed UD
   target. Treat results without matching workload and toolchain evidence as
   provisional. Update the shared handoff after benchmarking.

[Expert-cache tests](../../tests/native/tests_expert_cache.cpp)
· [Full-graph acceptance contract](full-graph-model-onboarding.md)

## DSpark follow-up

Reuse the winning plain-decode policy as the DSpark A/B candidate. Capture
every executed verify candidate, including rejected candidates, with the
actual batch order and hold lifetimes. Include draft accesses if they share
the expert pool. Report misses, uploads, and CPU lane work per accepted
output token alongside acceptance and throughput. Treat overlapping holds
and device placement as constraints when interpreting the oracle.

[DeepSeek multi-token verification](dsv41-multitoken-verify.md)
