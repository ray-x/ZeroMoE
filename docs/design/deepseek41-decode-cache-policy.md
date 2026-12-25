# DeepSeek V4.1 decode cache policy

This implementation plan targets UD-IQ2_XXS plain decode on the split-20
deployment. It is based on `perf/dsv41-two-host` at `6455b529`. The capture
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
to reclaimable-pin Belady. The online policies tested below recovered little
of that gap. The upload and CPU submission trials below found limited room
to improve scheduling. Patch 0049 shortened IQ2_S gate/up execution on B
while the merge took longer. Stage 3 investigates CPU readiness and GPU
arrival at the merge before further fusion work.

Belady is an offline oracle. The runtime ranks experts using observed demand.
The oracle pools GPU capacity within each size class and minimizes misses.
Each GPU's placement, copy cost, and CPU miss service affect the runtime
result. In the capture B sent 11,371 of 14,214 misses to its CPU lane. The
instrumented pair delivered 25.1 steady decode tok/s and 97.7 prefill tok/s.
The UD target is 30 steady decode tok/s on the agreed workload. Use the untraced baseline
for the throughput comparison and the raw step timings for attribution.

Capture and results (`../../build_mtp_results/2026-12-16-ud-cache-gap/summary.md`)

## 1. Completed ranking and admission experiments

The benchmark operator reported the following results on the same UD split-20
workload with 1,338 prompt tokens and 1,536 forced decode tokens. Ranking was
implemented in `ca5f4e81` and tested with the `aea81394` baseline binary.
These results come from the operator's report. The earlier trace capture
linked above remains the source for the Belady comparison.

| Demand eviction policy | Prefill tok/s | Decode tok/s | A misses/token | B misses/token |
| --- | ---: | ---: | ---: | ---: |
| Current | 100.9 | 26.0 | 6.57 | 9.25 |
| Bounded, cap 8 and bonus 64 | 100.8 | 26.2 | 6.62 | 9.25 |
| LRU | 100.6 | 26.3 | 6.60 | 9.24 |

The ranking change had no material effect on misses or throughput. The
64-token reuse counters recorded 11,378 CPU misses on B, including 3,054
repeat misses (26.8%). A recorded zero CPU-lane misses.

The opt-in admission policy in `852c1770` required two misses within 64
tokens, allowed one copy per token, and accepted only a free slot or a
compatible victim whose hit count was at most the observed reuse count.
Of 2,857 candidates, 1,165 were admitted, 1,692 hit the copy budget, and
zero fell back because of victim eligibility.

| Metric | Baseline | Admission on B |
| --- | ---: | ---: |
| B CPU experts/token | 7.40 | 6.63 |
| B CPU worker time | 7.81 s | 7.03 s |
| B total misses | 14,214 | 14,228 |
| B route/upload node ms/token | 0.544 | 0.590 |
| B compute ms/token | 20.55 | 20.88 |
| Pair decode tok/s | 26.0 | 25.7 |

Reported merge wait rounded to 0.00 ms/token in both runs. Forcing all
B misses onto the CPU lane also gave 26.0 tok/s and 20.46 ms/token on B,
with 9.45 misses/token, 6.27 ms/token of CPU worker time and the same
reported merge wait. The timing A/B supports treating CPU service as
largely overlapped in the aggregate on this workload. The device-side
measurement below still finds a smaller wait at individual layer boundaries.

Keep admission opt-in. Retest it only with an explicit mechanism for reducing
subsequent demand misses or GPU time on the critical path. Free-slot or
zero-hit-only admission is a narrower experiment if a placement-constrained
replay indicates enough room. Measure displaced-expert re-misses, upload
bytes and wait time, and total misses. A lower CPU job count alone does not
qualify as a throughput gain.

[Decode policy settings](../../core/engine_config.hpp)
· [CPU miss dispatch and counters](../../models/deepseek/ggml_deepseek_v41_graph.cpp)

## 2. Reduce Host B upload exposure and merge waits

The Nsight Systems trace used `852c1770` and binary `beededde…` with current
ranking, admission off, and the same forced UD workload. The analysis
covers 1,272 steady tokens at positions 1594–2865, aligned to worker step
completions within 0.4 ms. The traced pair ran at 24.1 tok/s with B at
23.20 ms/token. The untraced pair ran at 26.0 tok/s with B at 20.55 ms/token.
Use the trace to attribute delays and untraced A/Bs to judge speed.

| Host B trace metric | Mean per token |
| --- | ---: |
| GPU kernel activity across the two GPUs, union | 14.71 ms |
| Routed expert matvecs, summed | 6.29 ms |
| Dense matvecs, summed | 5.08 ms |
| Expert-slab DMA with no overlapping kernel | 3.32 ms of 3.51 ms total |
| Expert-slab traffic | 3.06 copies and 35.1 MB |
| Merge kernel | 1.21 ms |
| Estimated merge wait for CPU data | 1.03 ms |
| Small cross-GPU copies with no overlapping kernel | 0.07 ms |

Upload exposure reached 9.24 ms at p95. Token 1657 incurred 30 slab copies
and 28.0 ms of exposure in a 45.1 ms step. The profile found the greatest
per-layer exposure at the end of B's local range. Merge wait was estimated
from kernel duration minus the fast-merge baseline. The 0.00 ms host
`merge_wait_ms` measures a different wait.

The round-robin placement A/B (`deepseek_miss_upload_device = -1`) ran at
25.5 tok/s with B at 21.22 ms/token. B's misses rose from 9.25 to 9.47/token
at the same byte budget. Keep the existing placement for the scheduling
experiments. Cross-GPU small-copy time offers little headroom in this trace.

### Completed upload attribution

Tagged Host B runs at `73a89d26` (`e4524b78…`) confirm that all tagged
decode slab copies were demand fills. The 256- and 512-token captures
recorded 880 and 1,125 demand-copy tags, respectively, with zero decode
prefetch, speculative or cross-GPU re-pin copies. Negative-position copies
belonged to prefill.

Routes became available an average of 70.5 µs before copy enqueue
(108.8 µs at p95). Hit lookup took 16.6 µs, the DDR batch step took
13.7 µs, and the upload API took about 30 µs. Each 10.6–12.07 MB DMA then
took 0.86–0.99 ms. At token 1657 the tagged run recorded 28 demand copies
and 321.8 MB, all on GPU0, with 28.0 ms exposed. The preceding untagged
profile counted 30 slab copies at that position.
The copies serialize on the destination engine and the first consumer
waits for the upload. The trace shows no independent GPU work in that gap.
Retain the current enqueue order and placement.

### Completed CPU merge-readiness A/B

Both repeated A/B pairs used the same binary, placement, bytes, and token
IDs. The generated-token hash matched across all four runs.

| Trial | Pair decode tok/s | B ms/token | Prefill tok/s | CPU worker seconds |
| --- | ---: | ---: | ---: | ---: |
| Baseline 1 | 26.3 | 20.19 | 100.9 | 6.80 |
| Early submit 1 | 26.0 | 20.58 | 100.9 | 7.89 |
| Baseline 2 | 26.3 | 20.12 | 100.7 | 6.61 |
| Early submit 2 | 26.0 | 20.55 | 100.8 | 7.68 |

Early submit cut route-ready to submit from 61.2 to 39.6 µs. Submit to
ready-flag publication measured about 645 µs at baseline and 651 µs
with early submit. Aggregate worker time rose about 0.6 ms/token.
Keep `deepseek_decode_cpu_early_submit = false`. Any merge follow-up
needs to make the result ready sooner under the actual concurrent GPU
workload. Use the ready timestamp and device wait alongside end-to-end
decode to judge it.

### Resident expert overlap estimate and decision

Defer the second expert-FFN launch path. Only 3,325 of 25,440 steady
layer-token pairs (13.1%) had pending DMA. Across those layers the estimated
resident work averaged 0.66 ms per decode token (0.26 on GPU0 and 0.40 on
GPU1). That is roughly 17% of this analysis's 3.88 ms/token of summed
per-layer upload exposure. The earlier 3.32 ms figure uses timeline overlap
across both devices. Use each figure with its own measurement method.

This estimate scales layer matvec time by the inferred resident fraction
using mean CPU counts from a separate tagged run. It represents an optimistic
opportunity before extra launches, workspace and synchronization. The last
five layers had 0.16–0.24 ms resident work per pending layer against
1.28–1.36 ms of upload exposure. At token 1657 the corresponding totals
were 3.70 ms and 27.98 ms. These amounts offer little margin for a second
FFN path that changes batch shapes and requires reduction parity checks.

Resident overlap measurement (`../../../../build_mtp_results/2026-11-23-dsv41-rdma-overlap/dec16-ud-sched-ab/overlap-opportunity.md`)

### Prediction-only trial completed — keep top-1 prefetch disabled

At `940b7674`, Host B's GPU hyper-connection graph predicted one expert
for each target layer 35–39 from the previous layer's output. The trial
read the IDs after decode and issued zero speculative uploads. Both
1,536-token runs passed the full-fit gate and matched generated-token hashes.

| Outcome | Predictions | Share |
| --- | ---: | ---: |
| Already resident | 6,403 | 83.4% |
| CPU-served miss | 385 | 5.0% |
| Demand upload | 134 | 1.7% |
| Outside the route | 758 | 9.9% |

The predictor captured 134 of 1,111 actual demand uploads (12.1%),
116 on GPU0 and 18 on GPU1. Applying the matched trace's mean lead time
of 0.55 ms to all 134 gives an optimistic estimate of **0.048 ms/token**
before prediction latency, stream contention and cache displacement.
Actual lead time varies by copy. The trial measured 25.8 versus 26.0 tok/s
and B compute of 20.75 versus 20.59 ms/token with prediction on versus
off. The 0.16 ms/token difference includes instrumentation. The 51.9 µs
timer in `read_prefetch_predictions()` covers five tensor reads **and**
their log calls. It is included in the A/B and cannot isolate D2H cost.

Keep `deepseek_decode_prefetch_predict = false` and stop this predictor
before live transfers. At the same measured overhead and mean lead time,
break-even would require at least 447 timely captures (40.2% of demand
uploads) even with zero extra copy cost. A new prediction-only trial
should score the likelihood of a demand upload given current residency
and CPU assignment. Allow abstention. Measure production inference and
handoff cost separately from logging. Join predictions to individual
copy windows and cap recoverable time by each exposed wait. Proceed to
bounded transfers only if the net opportunity exceeds run variance on
held-out prompts. Track wasted bytes, displaced-expert re-misses and
per-GPU queue delay if that condition is met.

Stage 1 report (`../../../../build_mtp_results/2026-11-23-dsv41-rdma-overlap/dec16-ud-sched-ab/prefetch-predict-stage1.md`)
· [Prediction subgraph and timer](../../models/deepseek/ggml_deepseek_v41_graph_decode.cpp)

Keep CPU readiness as an independent experiment. Measure worker queue
delay, DDR access and compute through flag publication under concurrent
GPU load. Check device-side merge wait and token latency together.

Critical-path profile (`../../../../build_mtp_results/2026-11-23-dsv41-rdma-overlap/dec16-ud-nsys-b-full/critical-path-summary.md`)
· Upload attribution and early-submit A/B (`../../../../build_mtp_results/2026-11-23-dsv41-rdma-overlap/dec16-ud-sched-ab/AB-summary.md`)
· [Routed callback](../../models/deepseek/ggml_deepseek_v41_graph.cpp)
· [Mapped merge kernel](../../kernels/models/dsv41_payload_copy.cu)

## 3. Routed matvec optimization

The Stage 1 profiles use different windows and builds. A ran 256 forced
tokens at `940b7674` and B ran 1,536 at `852c1770`. Use these figures for
prioritization. Measure each change with a matched pair on one source
revision. Kernel durations below are sums across devices and can overlap.

| Kernel time, ms/token | A | B |
| --- | ---: | ---: |
| Routed expert matvecs | 3.286 | 6.251 |
| Dense matvecs | 5.336 | 5.066 |
| Other kernels | 3.170 | 5.074 |
| Total | 11.792 | 16.391 |

### Stage 2A completed — four rows on the 2080 Ti

Patch 0048 selects the existing four-row MMVQ specialization on sm_75
for routed top-6 one-token IQ2_S and IQ2_XXS gate/up (K=5120, M=2304)
and IQ3_XXS down (K=2304, M=5120). IQ2_S down already used four rows.
The new grid launches one quarter as many blocks for masked and active
columns. The dot functions and thread-to-K mapping stay the same.

| Untraced UD run | A ms/token | B ms/token | Pair tok/s | Prefill tok/s |
| --- | ---: | ---: | ---: | ---: |
| Prediction off, 940b7674 | 17.48 | 20.59 | 26.0 | 100.4 |
| Four rows A, 19bdff50 | 17.42 | 19.51 | 26.8 | 99.2 |
| Four rows B, 19bdff50 | 17.42 | 19.53 | 26.7 | 101.0 |

The mean new step time is 37.39 ms. Reaching 30 tok/s requires another
4.06 ms/token across the pair. Both repeats passed the full-fit checks
and matched the baseline forced token stream byte for byte. Teacher-forced
hidden states and route IDs and weights still need independent verification.

A matched-prefix check of the first 15,360 routed MMVQ launches per device
(256 tokens × 60 launches) in `dec16-ud-nsys-b-full` and
`dec16-ud-turing4r-trace` gives the following summed kernel time.

| Host B component | Before ms/token | Four rows ms/token |
| --- | ---: | ---: |
| 2080 Ti IQ2_S gate/up | 2.154 | 1.662 |
| 2080 Ti IQ3_XXS down | 1.109 | 0.731 |
| 2080 Ti IQ2_XXS gate/up | 0.506 | 0.355 |
| 2080 Ti IQ2_S down | 0.311 | 0.313 |
| 3090 all routed matvecs | 1.962 | 1.966 |

[Patch 0048](../../patches/ggml/0048-ggml-cuda-mmvq-turing-four-rows.patch)
· Validation report (`../../../../build_mtp_results/2026-11-23-dsv41-rdma-overlap/dec16-ud-turing4r-summary/REPORT.md`)

### Stage 2B — lossless packed IQ2_S lookup

The four-row 2080 Ti probe measured 94.22 µs for six random active
routes and 49.68 µs with uniform codebook indices. Across 30 production
gate/up tensors, sampled indices touched 24.16 distinct 128-byte lines
per warp load versus 25.33 for random indices. The table has little
concentration to exploit with a hot subset.

The standalone packed probe uses the three byte values in the canonical
codebook (8, 25 and 43) to encode all eight magnitudes with 16 bits.
Two byte permutations restore the exact packed words before sign handling.
This reduces the table from 8 KiB to 2 KiB. All 1,024 entries round-trip.
Two synthetic repeats on Host B reduced two-active-route time from about
36.0 to 24.4 µs and six-active-route time from 95.5 to 59.5–61.4 µs.
Registers fell from 96 to 90, with five possible resident blocks per SM.
All 28 output comparisons per pass matched bit for bit.

Patch 0049 at `cce0296a` implements the packed lookup for the 0048 sm_75
IQ2_S gate/up shape. The production trace confirms 90 registers, 1,536
shared bytes, and a 576 × 6 grid. The first six real layer-25 gate and up
experts matched bitwise across six masks. The two untraced repeats matched
the 0048 forced-token hash. Full teacher-forced layer and route comparisons
are separate acceptance checks.

Both patches delivered 26.8 and 26.7 tok/s across their respective repeats.
B compute averaged 19.52 ms/token with 0048 and 19.53 with 0049. Pair p95
rose from 48.84 to 49.26 ms across the two-run means. Keep 0049 as the
kernel baseline and track the tail in further paired runs.

[Patch 0049](../../patches/ggml/0049-ggml-cuda-mmvq-packed-iq2s-codebook.patch)
· Production validation (`../../../../build_mtp_results/2026-11-23-dsv41-rdma-overlap/dec16-ud-packed-summary/REPORT.md`)

Four-row lookup sweep (`../../build_mtp_results/2026-12-16-19bdff50-ud-iq2s-lookup-4row/REPORT.md`)
· Production index distribution (`../../build_mtp_results/2026-12-16-19bdff50-ud-iq2s-real-lookup/REPORT.md`)
· Packed lookup probe (`../../build_mtp_results/2026-12-16-19bdff50-ud-iq2s-packed/REPORT.md`)

### Stage 3 — distinguish earlier GPU arrival from later CPU readiness

The 0048 trace covers 256 tokens and the 0049 trace covers 128. Comparing
the first 128 on each gives the following summed durations. Select the
first 3,840 dev1 IQ2_S gate/up launches (grid 576 × 6) and the first 2,560
dev0 lane merges in start order. Group the latter by position within each
20-layer pass.

| Host B time in ms/token | 0048 | 0049 | Change |
| --- | ---: | ---: | ---: |
| IQ2_S gate/up | 1.658 | 1.108 | −0.550 |
| Merge, all layers | 1.418 | 1.978 | +0.560 |
| Merge, first five layers | 0.348 | 0.450 | +0.101 |
| Merge, last fifteen layers | 1.070 | 1.528 | +0.458 |

The earlier unpaired worker-time difference was sensitive to Host B
state. In the subsequently interleaved tests, both builds used about 7.85 s
for 11,371 CPU experts in 10,773 jobs. B improved from 19.97/19.98 to
19.57/19.58 ms/token with 0049. The pair improved from 26.4 to 26.7 tok/s.
Use this controlled comparison for the patch's throughput effect.

In the separate 128-token CPU timeline, 754 of 1,288 CPU jobs reached
GPU merge before the CPU ready marker. Summed positive wait was 1.625
ms/token. Layers 25–34 accounted for 0.847 ms/token. The CPU marker
precedes logging and actual flag publication. A 20% shorter CPU job at
fixed GPU arrival models 0.821 ms/token less wait on this prefix. The
full request routes fewer experts to the CPU per token.

### Stage 3 — limit idle OpenMP spinning on Host B

The inventory at `6455b529` identified a group of nine unpinned threads
already consuming CPU during preload. Each used 5.53–5.55 CPU seconds
across the 128-token decode alongside the pinned lane team. During lane
jobs the process averaged 18.06 CPU seconds per wall second. OpenMP
team size alone misses the other runnable threads.

Use `B_GOMP_SPINCOUNT=1000000` with the split-20 pair launcher to give
Host B's libgomp workers a finite spin budget before sleeping. Leave
`BOMP` unset for the clustered engine's active wait policy. Host A uses
its usual configuration. The option applies to the entire B process,
including prefill. Evaluate both phases on each machine.

On 6455b529 the bounded/default/bounded sequence gave 27.0/26.6/27.1
steady tok/s, with B at 19.07/19.61/18.95 ms/token. Worker time fell
from 7.919 s to 6.367 and 6.011 s with identical miss, job and expert
counts. All three runs matched the generated-token hash and passed the
full-fit gates. Use the bounded setting as an opt-in UD profile for this
host. Follow-up ABBA runs measured 0.58 ms/token less on B with a 959-token
prompt and 0.09 ms/token less with a 2,406-token prompt. The longer prompt
had mixed results. A CUDA-only prefix trace found 1.054 ms/token of
remaining positive merge wait, including 0.529 ms/token in layers 25–34.

Merge wait and CPU dot profile (`../../build_mtp_results/2026-12-17-6455b529-ud-stage3/merge-wait/REPORT.md`)
· Held-out ABBA (`../../build_mtp_results/2026-12-17-6455b529-ud-stage3/heldout-ab/REPORT.md`)

Stage 3 report and timing method (`../../build_mtp_results/2026-12-17-6455b529-ud-stage3/REPORT.md`)
· [Pair launcher](../../bench/deepseek41/cluster/run-pair.sh)

[CPU worker and dispatch](../../models/deepseek/ggml_deepseek_v41_graph.cpp)
· [GPU polling and merge](../../kernels/models/dsv41_payload_copy.cu)

### Deferred independent A/B — clamped gate/up fusion

The current routed builder emits separate clamp, SiLU and multiply nodes.
The copied GGML source accepts `GGML_GLU_OP_SWIGLU_CLAMP` in
`ggml-cuda/fusion.cu`. Its device helper in `unary.cuh` caps gate above
at the limit, clamps up symmetrically, and applies SiLU to gate before
multiplication. The MMVQ path requires equal gate/up types and strides.
Check actual weights, route IDs, view layout and fusion eligibility per
pool. Preserve the separate shared-expert and routed limits, the alternate
post-activation clamp path, and the existing graph for ineligible cases.

- Test an opt-in clamped GLU representation on eligible routed pairs
  first. Compare the activation before down projection, expert outputs,
  and masked columns on the same inputs, including values around both
  clamp boundaries. Then test shared experts independently.
- Verify fusion in a kernel trace. Count eliminated gate/up launches and
  Q8_1 conversions and measure the fused duration including register
  pressure. Refit the gate/up base on the
  four-row trace before estimating savings. Quantization reuse overlaps
  that experiment. Count each eliminated conversion once.
- Test 0048 alone, then lookup tuning, fusion and their combination.
  Recheck the active-route slope after fusion. Defer dense tuning and
  standalone quantization reuse until the residual profile warrants them.

Stage 1 profile (`../../../../build_mtp_results/2026-11-23-dsv41-rdma-overlap/dec16-ud-matvec-profile/REPORT.md`)
· [Routed FFN builder](../../models/graph/moe_routed_ggml.hpp)
· [DeepSeek graph](../../models/deepseek/ggml_deepseek_v41_graph.cpp)

## 4. Experiment with reclaimable startup pins

- Revisit release if the placement trace or held-out workloads expose a
  GPU/class capacity bottleneck. Reuse `full_moe_vram_decode_dynamic_slots`
  and `set_decode_pin_release()` to compare the baseline with a targeted
  release change. Keep physical slot and byte budgets fixed. Report realized
  per-GPU, per-class pin counts and the effect on the next prefill.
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

## 5. Validate on unseen workloads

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

Untraced ABBA on 6455b529 UD-IQ2_XXS, 959-token prompt, 512 free-running
tokens, pipelined DSpark threshold 0.55 with Host B bounded spinning:
default 35.41/36.22 vs bounded 36.62/36.96 tok/s (means 35.82 -> 36.79);
warm time 27.93 -> 27.19 ms/token, draft+spec 21.61 -> 20.91 ms/token.
Acceptance (417 hits / 94 misses, 81.6%), miss/expert/job counts and
generated hash matched all four runs; both deviations passed provenance
and full-fit. Host B rebooted externally between the first two runs, so
treat the gain as provisional until repeated on one boot. Keep the
bounded-spin setting opt-in; DSpark remains ~9-10 tok/s above plain decode.
Pipelined DSpark A/B (`../../build_mtp_results/2026-12-17-6455b529-ud-stage3/dspark-ab/REPORT.md`)

Reuse the winning plain-decode policy as the DSpark A/B candidate. Capture
every executed verify candidate, including rejected candidates, with the
actual batch order and hold lifetimes. Include draft accesses if they share
the expert pool. Report misses, uploads, and CPU lane work per accepted
output token alongside acceptance and throughput. Treat overlapping holds
and device placement as constraints when interpreting the oracle.

[DeepSeek multi-token verification](dsv41-multitoken-verify.md)
