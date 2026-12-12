# Inkling 2 Small DSpark implementation and test plan

> Historical record. Since 2026-12-05 the `ZEROMOE_INKLING_*` variables, `ZEROMOE_GENERATED_TOKEN_DIR` and the
> batched verifier described below no longer exist; current usage is in `docs/models/inkling2-small.md`.


Work in `/home/ray/ZeroMoE/worktrees/inkling_mtp` on `feature/inkling2-small-mtp`, based on `b315e4b60c3b3eb7ffd10cd9e3da2e20c25228b7`. This is the handoff for Luna. Preserve the existing uncommitted draft and target verification work. Work through the stages in order and save a checkpoint after each stage that passes. Read `AGENTS.md` and [the full graph contract](full-graph-model-onboarding.md) first.

## Baseline and setup

- Record branch status, HEAD, worktree list, and a snapshot hash covering both tracked changes and the six untracked draft headers. Use the existing MTP worktree and leave master alone.
- Use `/llm/models/Inkling-2-Small-GGUF/Inkling-2-Small-UD-IQ2_XXS-00001-of-00005.gguf` as the target. The directory now contains a separate draft GGUF. The directory-based run loaded six files, detected `dflash`, and returned NaN logits. Discard those results. Confirm five target shards, architecture `inkling2`, and the registered Small full graph.
- Keep the official BF16 draft `/llm/models/inklink-small-mtp.safesensors` on the 3090. Start with the existing 7 GiB reservation map, dual GPU placement, 16 threads, context 1280, ubatch 1024, greedy sampling, and 33 requested tokens. Use the same map in the plain and speculative A/B. Record peak VRAM on each device.
- Rebuild against the worktree's pinned, patched GGML for SM75 and SM86. The existing exploratory binaries use an earlier GGML build. Inspect their manifest for configure settings, then verify the newly built binary with `python3 tools/build_provenance.py check --binary <binary> --repo .`. Record the two repo revisions, GGML base and patch manifest, toolkit, driver, compiler, and GPU code targets. Confirm the embedded GGML commit is the expected revision.
- Use `build_mtp_results/2026-11-30-inkling-small-mtp-bf16/commit-7gib/run.sh` as the command template, substituting the verified binary and explicit target shard. Run plain by unsetting both `ZEROMOE_INKLING_DRAFT_CHECKPOINT` and `ZEROMOE_INKLING_DRAFT_COMMIT`. Run speculation with both set as in the template. An existing run is in `build_mtp_results/2026-12-01-zeromoe-bf16-prompt-suite-explicit-target/`. Read its artifacts before launching anything. Avoid concurrent GPU benchmarks.
- Historical tides measurements are exploratory: plain 6.60 tok/s, speculative 0.94 tok/s, 17/102 proposals accepted over 16 rounds, 8.81 s drafting and 24.89 s verifying. That is roughly 2.1 output tokens and 2.1 s of draft plus verify per round. At that yield, break-even against 6.60 tok/s is about 310 ms/round including commit. Recompute the budget with the rebuilt baseline and each prompt's own yield and plain speed.
- Corrected exact-shard BF16 runs with the earlier MTP binary accepted 26/42 (61.9%) on code and 26/43 (60.5%) on JSON. The corresponding llama.cpp Q5 run accepted 24/46 (52.2%) and 25/43 (58.1%). These rates do not show a general Inkling acceptance deficit on those prompts. The math and explanation attempts stopped at provenance validation after source edits, so they have no result. The corrected exact-shard code run passed `check_full_graph_moe_run.py --full-fit` and preserved the plain greedy output at its anchor. Artifacts are in `build_mtp_results/2026-12-01-zeromoe-bf16-prompt-suite-explicit-target/`. The acceptance evidence is usable for prompt comparison, while the old binary and GGML revision make its performance figure exploratory.

## 1. Batch resident expert projections

1. In `models/base/inkling2_graph.cpp`, time verifier graph creation/allocation separately from execution. On a diagnostic run, split execution into dense/attention, route/remap, resident gate/up, SiTU, resident down, cold experts, and inter-device transfers/synchronization. Use GPU events or a profiler and CPU wall times where appropriate. Report actual routed rows, unique experts, residency hits and bytes per device and per verifier width. Avoid per-op device synchronization in the timed production path.
2. Extend the marked CPU-reference Q8_K expert operation from `patches/ggml/0034-ggml-cuda-cpu-reference-q8k-experts.patch` in a follow-up patch. Keep the existing S=1 dispatch and arithmetic. For S>1, take activations `[K, input_routes, S]`, mapped IDs `[topk, S]`, and output `[N, topk, S]`. Honor byte strides, including token strides and route broadcasts. Quantize each activation row and Q8_K block once, then dispatch a projection grid covering token and route. Retain the exact quantization, reduction, scales, and inactive-route behavior from 0034 for each supported expert type. Verify what the current CPU path uses for unmapped routes before implementing that case.
3. First remove the per-row project/concat loop for the marked resident operations and keep CPU SiTU and the cold expert path. Reuse `moe_routed::expert_ffn_situ` and the existing placement and graph scheduler. Measure launch and transfer reductions. If the flat batched grid still rereads expert weights for every token, group work by resident expert within each layer and reuse weight blocks across matching token rows, then scatter to original route slots. Preserve route reduction order.
4. Move SiTU to CUDA only as a separate A/B if profiling shows the CPU handoff is material. Compare activation and Q8_K quantization boundaries before switching production verification to CUDA. Preserve the GGUF equations, scale placement, and rounding behavior. A change that alters greedy tokens or routing stays experimental.
5. In focused kernel tests compare the new batch against the old per-row CUDA path and the x86 reference for S=1, 2, 4, 8. Cover same expert repeated, distinct experts, masked or unmapped routes, gate/up and down input layouts, BF16 or F32 conversions where present, and both GPUs. Compare quantized blocks and per-route projections before reduction. Assert S=1 unchanged. For the target graph, compare every verified row to sequential teacher-forced decode from the same starting state. Compare hidden states, routed expert IDs/weights, logits and top-1, and next-step output after prefix commit. Keep the documented llama.cpp boundary traces as the external parity baseline.

## 2. Sweep verification widths

- Add an Inkling-specific experiment setting for verifier rows 2, 4, or 8, with 8 retaining baseline behavior. Width includes the anchor, so this verifies up to 1, 3, or 7 proposals. Validate the setting. First keep the trained eight-position draft attention block and use only the requested proposal prefix. Check whether we can skip the unused recurrent head iterations while preserving the first requested proposal IDs. Any change to draft attention width is a separate quality experiment.
- Keep the target verifier causal. Commit only the anchor and accepted prefix; the replacement token comes from the verified target logits and feeds the next round. Test first rejection, partial acceptance, all accepted, last short round, context/window transitions, and normal decode after commit. Verify KV, convolution history and target tap history after each case against sequential decode. Check generated token IDs against plain on every timed run.
- Run plain and each fixed width on the four prompts below, sequentially on the same hardware and placement. Do a first pass for correctness, then at least three valid timed repetitions per arm. Record context and actual prompt/output lengths. Report prefill, first graph build/upload, steady decode, and first-output-to-last-output tok/s separately. Include target and draft time per round, state commit time, and total output tokens per round. Compare median and spread; do not treat verification tokens as emitted tokens.
- Calculate break-even per prompt as emitted tokens per round divided by plain tok/s. Choose width by end-to-end speed with matching output IDs. If the best width differs by prompt, test adaptive width as a distinct follow-up with hysteresis and a plain fallback based on recent per-round yield and cost. Keep a fixed-width mode for diagnostics. Keep MTP experimental if it does not reliably beat plain.

## 3. Quantify and explain acceptance

Use the exact inputs in `build_mtp_results/2026-12-01-llama-q5-prompt-suite/requests.json`. Historical llama.cpp Q5 counts, all 33 generated tokens:

| Prompt | Prompt tokens | llama.cpp accepted / proposed |
| --- | ---: | ---: |
| Python coding | 36 | 24 / 46 |
| JSON | 43 | 25 / 43 |
| Math | 44 | 13 / 118 |
| Database explanation | 35 | 10 / 137 |

- Log one record per speculative round with starting token position, proposal count, accepted prefix length, verifier width, emitted token count, and draft/verify/commit durations. Make it work when prefix commit is enabled. For each position log opportunity count, accepted count, and conditional acceptance given that all earlier positions matched. Use optional diagnostics for proposal/target token IDs and top logits. Sum acceptance using counts, rather than averaging percentages across uneven proposal totals.
- For each prompt report first-proposal match rate, per-position acceptance, accepted tokens per round, emitted tokens per round, and total accepted/proposed. Compare baseline and kernel change at width 8 before comparing widths. The proportion accepted can rise mechanically when fewer tokens are proposed.
- The llama.cpp reference is `d01a4ebffc1862a3fa71cd87beb82abebef05a50` plus the saved dtype patch and tokenizer/mask metadata graft, under `build_mtp_results/2026-11-30-llama-q5-acceptance/`. Report Q5 versus BF16 as a draft precision difference. When investigating a mismatch, replay the same token prefix and anchor and compare all eight target taps, draft context projections, first prediction row, and Markov-adjusted logits. Start with the first rejected position; a mismatch in an earlier boundary takes priority over tuning later ones. A matched BF16 llama.cpp draft, if available, makes this comparison stronger. Keep Q5, target quantization changes, and imatrix experiments out of the baseline A/B.

## Evidence and exit criteria

- For each arm save exact TOML, prompt and request, command/environment, output token IDs, stdout/stderr, engine log, binary manifest, raw boundaries and timing counters under a new persistent `build_mtp_results/<date>-<source>-<workload>/`. Use the same prompts and token IDs wherever comparisons require them. Reject wrong-architecture, NaN, fallback, missing-counter, or provenance-mismatched runs.
- Run `python3 tools/check_full_graph_moe_run.py <run.log> --full-fit` on each eligible run and check that it represents real graph replays and zero one-token layered forwards or legacy expert dispatches. Check generated output equality with the corresponding plain run. Use the repository's `check_full_graph_moe_perf.py` contract for matched llama-bench performance claims. The CPU expert placement in the existing llama.cpp acceptance suite makes it an acceptance reference only.
- Deliver the kernel and graph patches, width sweep A/B, per-position acceptance summary, and an explanation of remaining bottlenecks with profiler or timing evidence. If a change fails parity or speed, save the counterexample and retain the last validated path. Update the shared handoff after benchmarks with results, artifacts, owner, and next action.

## Current batch-verifier investigation (2026-12-01)

- The private GGML build uses base `8baabd53b77d1c48c6ef8d3b620436292f3f6231` with patch 0036. The rebuilt binary passed provenance. Artifacts are in `build_mtp_results/2026-12-01-inkling-verify-batch-q8/`.
- On the code prompt, exact-shard plain output was 33 tokens, decode wall 69.445 s (0.48 tok/s), and steady target-step median 2.19 s. Plain and width 8 generated identical 33-token IDs. Width 8 accepted 26/42 (61.9%), conditional position acceptance was 5/6, 5/5, 4/5, 4/4, 3/4, 3/3, 2/3. It spent 85.726 s in target verification, 8.133 s drafting (7.721 s first draft setup; subsequent rounds about 82 ms), and 0.107 s committing. Decode wall was 93.974 s (0.35 tok/s): slower than plain despite correct output. Both plain and width 8 passed the full-fit graph gate.
- Width 4 is not correct. It accepted 22/31 (71.0%) but produced a different greedy token at output position 22. In the trace replay at verifier position 54, anchor `164999`, proposals `[149880,150583,149876]`, and target argmaxes `[149880,150583,150190,182868]`; plain output expects `149876` at that third target row. This is the first observed divergence and makes width 4 performance numbers invalid. Its output diff and logs are in `smoke/spec-width4/` and `smoke/spec-width4-trace/`.
- At that width-4 row, batch logits choose `150190` over `149876` by 0.02357, while sequential decode chooses `149876` over `150190` by 0.20275. This is shape-sensitive target behavior, large enough to flip greedy output, so width 4 is not eligible for performance conclusions. The exact trace is in `smoke/spec-width4-logits/`.
- Width 2 passed token-ID equality for all 33 outputs and the full-fit graph gate. It accepted 15/17 proposals (88.2%), but still took 78.234 s in verification and 87.575 s decode wall (0.38 tok/s), versus plain 69.445 s (0.48 tok/s). These were single exploratory timing runs with logit tracing enabled, so the difference is diagnostic rather than a final matched performance claim. Artifacts are in `smoke/spec-width2-logits/`.
- `GGML_SCHED_DEBUG=2` with ZeroMoE verbosity 5 confirmed the cross-device activation path in the `S=4` graph: a resident GPU expert's gate/up `MUL_MAT_ID` produces a 567 KiB tensor on CUDA1, the graph copies both views to CPU for `CONT/SCALE/TANH/SIGMOID/MUL`, then copies the 288 KiB SiTU result back for the CUDA1 down `MUL_MAT_ID`. The graph assignment had 96 CPU splits, 97 CUDA0 splits, and 32 CUDA1 splits. This makes the existing CPU SiTU handoff a concrete optimization target. Full scheduler output is in `smoke/spec-width4-sched-debug-level-ngen8/stderr.log`.
- Local diagnostics `ZEROMOE_INKLING_TRACE_TOKENS=1` and `ZEROMOE_INKLING_TRACE_LOGITS=1` are now implemented in the worktree. The next correctness task is teacher-forced per-layer hidden/routing comparison at the width-4 row, then a fix for its shape-sensitive target result. The next performance task is to profile why each batch row costs about as much as one plain decode step before widening the width sweep. A failed parity must not be hidden by the full-graph run gate.
- An opt-in `ZEROMOE_INKLING_CUDA_SITU=1` A/B path is now present in the worktree. It runs resident GPU branches' SiTU activation on the same GPU as gate/up and down projections; the default stays on CPU. `expert_gate_up_<owner>` and `expert_situ_<owner>` full-graph boundary taps were added for selected-layer comparison. Rebuild and provenance-check before using this path. Compare SiTU tensors and resulting Q8_K activation blocks for CPU versus CUDA, then check exact output IDs and repeatable decode timing before considering any default change.

## SiTU placement follow-up (2026-12-01)

- Rebuilt the experiment binary from the current MTP worktree with pinned GGML `8baabd53b77d1c48c6ef8d3b620436292f3f6231`, patches through 0036, SM75/SM86, CUDA 13.4, GCC 16.2.1. The binary passed `build_provenance.py check`. A small opt-in `ZEROMOE_GENERATED_TOKEN_DIR` diagnostic now saves one token-ID file per request; the existing single-file setting is unchanged. The rebuilt binary must be used for the next matched suite.
- On the code prompt, width-4 CPU-SiTU and CUDA-SiTU probes both passed the full-fit graph gate and matched the plain token IDs for the first 8 outputs. CPU and CUDA gate/up captures were byte-identical. Captured SiTU tensors differed in 16,026 of 202,752 values, with max absolute error `6.74e-6` and RMSE `6.66e-8`.
- Requantizing those captured tensors with the pinned GGML `quantize_row_q8_K_ref` produced identical Q8_K integer codes in all 792 blocks. The FP32 block scale differed in 78 blocks, spanning 14 of 88 activation rows; therefore full Q8_K blocks are not byte-identical. This is a numerical delta that needs routing and multi-prompt output checks before the CUDA path can become the default.
- A single untraced width-8 CUDA-SiTU run generated the same 33 token IDs as the earlier plain code run and passed the full-fit graph gate. It accepted 26/42 proposals (61.9%), took 61.159 s in target verification, 1.261 s in drafting, 0.097 s in commit, and 62.524 s decode wall (`0.53 tok/s`). The earlier CPU-SiTU width-8 run took 85.726 s verification and 93.974 s decode wall (`0.35 tok/s`); the earlier plain run took 69.445 s decode wall (`0.48 tok/s`). These are single runs from different dirty-source snapshots and are provisional, not matched acceptance of a speed improvement.
- A first broad plain run completed code, JSON, and math requests before its control session was lost. Their per-request stats were written, but the old token dumper retained only the last request's token IDs and no final `probe.json`. A standalone explanation baseline completed and passed the full-fit graph gate: prompt 35 tokens, prefill 174.833 s, decode wall 94.037 s (`0.35 tok/s`); both GPUs peaked at 14,332 MiB (3090) and 10,498 MiB (2080 Ti). This reveals strong prompt-dependent CPU work and makes the four-prompt comparison necessary.
- Next: finish a matched four-prompt plain baseline and CUDA-SiTU width-8 run on the same rebuilt binary, compare all per-request token IDs and graph gates, then repeat promising arms. Keep CPU-SiTU as default until target routing parity and repeatable performance are established.

## Final matched four-prompt A/B and handoff (2026-12-01)

- Worktree/owner: `/home/ray/ZeroMoE/worktrees/inkling_mtp`, branch `feature/inkling2-small-mtp`, base `b315e4b60c3b3eb7ffd10cd9e3da2e20c25228b7`; changes remain uncommitted and owned by this worktree. Main checkout and other worktrees were not modified.
- The final one-pass comparison used the same rebuilt ZeroMoE binary and placement for plain and BF16 MTP width 8 with CUDA SiTU enabled. Target: `/llm/models/Inkling-2-Small-GGUF/Inkling-2-Small-UD-IQ2_XXS-00001-of-00005.gguf`; draft: `/llm/models/inklink-small-mtp.safesensors`. Prompts are the four saved in `build_mtp_results/2026-12-01-llama-q5-prompt-suite/requests.json`; prompt lengths 36/43/44/35, 33 greedy output tokens each, context 1280, OMP 16, ubatch 1024, dual-GPU placement `smoke/3090-reserve-7gib.tsv`.

| Prompt | Plain decode / prefill tok/s | MTP decode / prefill tok/s | MTP accepted | Output IDs |
| --- | ---: | ---: | ---: | --- |
| Code | 0.43 / 0.24 | 0.35 / 0.54 | 26/42 (61.9%) | Exact match |
| JSON | 0.55 / 0.49 | 0.72 / 0.51 | 26/44 (59.1%) | Exact match |
| Math | 0.77 / 0.60 | 0.57 / 0.67 | 23/59 (39.0%) | **Mismatch at output index 25**: plain token 36, MTP token 3256 |
| Explanation | 0.55 / 0.46 | 0.30 / 0.61 | 10/140 (7.1%) | Exact match |

- Across the four requests, plain took 240.3 s for 132 tokens (0.549 tok/s) and MTP took 309.3 s (0.427 tok/s), about 22% slower. For the three exact-output prompts, MTP was about 21% slower (251.1 s / 99 tokens versus 197.7 s / 99 tokens). Do not present the math timing as a valid speed comparison because its token IDs diverged. MTP acceptance totals 85/285 (29.8%); historical llama.cpp Q5 acceptance on these prompts was 72/344 (20.9%). Better acceptance did not translate to better end-to-end speed because target verification dominates.
- MTP time breakdown by prompt (draft / target verification / commit / decode wall, seconds): code 8.319 / 86.355 / 0.119 / 94.800; JSON 0.583 / 45.212 / 0.098 / 45.900; math 0.838 / 57.242 / 0.152 / 58.238; explanation 1.796 / 108.257 / 0.294 / 110.355. Code's draft time includes one-time BF16 draft load.
- Both suites passed `tools/check_full_graph_moe_run.py <engine.log> --full-fit`; current binary provenance passed. This is graph-gate evidence, not MTP correctness acceptance. No matched llama-bench JSON was available, so `check_full_graph_moe_perf.py` and the 90%-of-llama.cpp performance bar remain unevaluated. Only one timing sample per prompt and arm was collected; rates are provisional.
- Peak sampled VRAM: plain 14,338 MiB on RTX 3090 + 10,498 MiB on RTX 2080 Ti (24,836 MiB combined); MTP 21,160 MiB + 10,500 MiB (31,660 MiB combined, about 90% of combined capacity).
- Persistent artifacts: `build_mtp_results/2026-12-01-inkling-verify-batch-q8/suite-plain-four-r2/` and `build_mtp_results/2026-12-01-inkling-verify-batch-q8/suite-cuda-width8-four-r2/`. They contain exact configs, prompts, commands/environment, token IDs, logs, stats, provenance, and VRAM samples.
- Binary SHA256: `59e9606920a13464ddc7507dc698ec19443e29e96706da15c8dc23c3429196af`. GGML base `8baabd53b77d1c48c6ef8d3b620436292f3f6231`, version 0.27.0, ZeroMoE GGML patch manifest `b766a196874a924f61e9c179c9f6f481843306d86452d1221f90c59726449753` (through patch 0036), GCC 16.2.1, CUDA 13.4.92, driver 620.70.06, targets SM75/SM86.
- Next action for the next session: investigate the first math mismatch with a teacher-forced boundary trace (target verifier rows/logits, draft proposals, and committed state), then re-establish parity before collecting repeated timing samples. Keep CUDA SiTU opt-in and MTP experimental. No benchmark or test process remains active; this handoff closes the current experiment.

## 2026-12-02 diagnosis, divergence root cause, and the workload map

Worktree `/home/ray/ZeroMoE/worktrees/inkling_mtp`, branch
`feature/inkling2-small-mtp`, source `b315e4b6` plus uncommitted changes.
Final binary `580655feb8ed34c17dce8d42ebad904735699e9dc3b4ef19afd103c4a6360a85`
(provenance PASS, GGML base `8baabd53b77d`, patch manifest `b766a196`, CUDA
13.4.92). Every run below passed `check_full_graph_moe_run.py --full-fit`.
Full detail: `build_mtp_results/2026-12-02-inkling-mtp-repro/SUMMARY.md`.

- **Cold expert routes dominate decode.** Route tracing over the four prompts
  shows the reference 7 GiB placement map covers only 19.2% of decode expert
  selections (1,926 residents). The remainder streams from host memory and runs
  on the CPU expert path. Per token 384 experts are selected, ~310 cold.
- **Host page cache dominates the reported rates.** Same binary/map/prompt:
  math 31.26 s (0.83 tok/s) cold vs 4.73 s (6.98 tok/s) warm; warm code is
  8.97 tok/s. The earlier 0.43–0.77 tok/s suite was a cold-cache run, and the
  single-sample 22% MTP loss was measured in that state.
- **Workload placement map.** `placement-workload.tsv` is built by `make_map.py`
  from the four prompts' decode routes, keeping whole layers per GPU and
  matching the per-GPU byte budgets (817 + 1,062 experts, 57.0% coverage).
  Controlled warm A/B with byte-identical token files: code 7.05 → 8.97 tok/s
  (1.27×), math 6.98 → 9.32 tok/s (1.34×). One four-prompt pass with the new
  map (code/json/math/explanation) decodes 0.75/0.72/1.13/0.54 tok/s, ~1.37×
  the reference map's cold suite; the combined ~100 GB expert working set does
  not fit the 131 GB host page cache, so the suite stays near 0.8 tok/s even
  when one prompt alone is warm at 7–9 tok/s. Union coverage ceiling is 56.8%
  at top-39/layer, 71.0% at top-64; prefill routes do not predict decode
  routes.
- **Verification is linear in rows, so MTP cannot win.** Warm width 8 with the
  map: code 13.85 s (2.38 tok/s) vs plain 3.68 s (8.97); math 8.62 s (3.83) vs
  3.54 s (9.32), acceptance 26/47 (55.3%) on both. An 8-row verify costs about
  eight one-token decodes; both the resident reference-Q8_K and the cold CPU
  expert paths work per token/route, and a round pays `width` rows for
  `accepted+1` tokens. Widths 2/4 on math accept 73.7/73.3% but are slower
  (1.28/1.63 tok/s) from per-round overhead.
- **Divergence is shape-dependent routing, not a commit bug.** From a bitwise
  identical prefill state, the first verify row at position 44 has hidden sum
  31.9295 vs 32.9924, 11/48 layers with different routed expert IDs, and a
  top-2 logit of 24.1456 vs 24.2843. Route divergence grows to 39/48 layers. An
  exact S=1 boundary token after committing the batch prefix still diverged
  (old map, index 7) because the batch-written K/V + convolution state had
  already drifted. There is no batched-verification shape that preserves greedy
  parity without per-row arithmetic equal to the one-token graph. This matches
  the DeepSeek V4.1 design: speculation only overlaps host work; every emitted
  token is still a one-token target argmax.
- **Acceptance.** With the map, width 8 accepts 26/47 (55.3%) on code and math.
  The draft's top1−top2 margin separates accepted (median 8.35) from rejected
  (0.56) proposals: a ≥0.5 gate raises accepted/proposed from 48.0% to 69.0%
  (and ≥1.0 to 100% on 9 proposals), but a changing row count rebuilds the
  verify graph every round and is slower. The gate and exact-boundary mode are
  opt-in (`ZEROMOE_INKLING_DRAFT_MIN_MARGIN`, `ZEROMOE_INKLING_EXACT_BOUNDARY`).
- **New defaults.** Plain decode is the output authority. Setting only
  `ZEROMOE_INKLING_DRAFT_CHECKPOINT` + `_DRAFT_COMMIT` logs a warning and
  decodes plainly (verified: 0 draft rounds, token file equals plain, 6.37
  tok/s warm math). `ZEROMOE_INKLING_BATCH_VERIFY=1` re-enables the fast
  experimental verifier (not parity-safe); `ZEROMOE_INKLING_PROBE=1` runs the
  plain-output acceptance probe. `ZEROMOE_INKLING_CUDA_SITU` remains opt-in: on
  the new map it made width-8 verification 3× slower (39 s vs 11.9 s).
- **Next.** In order: (1) use the ~10 GB free on the 3090 in plain mode for a
  larger static expert set (union top-48/layer ≈ 63%); (2) group the resident
  reference-Q8_K projection (and the cold CPU path) by expert so a verify batch
  reads each expert once — only then can a row be cheaper than a plain step and
  batching pay; (3) dynamic upload/repin if a workload-specific ceiling is
  acceptable. Warm plain is 7–9 tok/s against the ~13 tok/s compute-bound
  reference and the user's ~20 tok/s target; the remaining gap is the 43% cold
  expert work, not the draft or the sampler.

### 2026-12-02 follow-up: grouping measured, larger map, exact sequential MTP

- Grouping by expert has **1.00x** headroom on this workload: an 8-row verify
  batch selects 64 route experts per layer with **64 unique** experts (12.3
  resident, 51.7 cold at position 44). The router spreads the eight tokens over
  distinct experts, so the directed "group resident + cold projections by
  expert" step cannot reduce a verify row below a plain step.
- Larger static maps: `placement-workload-large.tsv` (2,144 experts, 21.59 GB,
  60.8% union coverage, math 67.0%) and `placement-plain-large.tsv` (2,461
  experts, 24.80 GB, 64.6% union, math 70.8%). Fully warm math plain 9.79 vs
  9.32 tok/s (1.05x) for the plain-only map; the first run is 8.49 s vs 3.37 s
  while the extra experts warm. 24.5 GB of residents leaves no room for the
  draft, so the large map is plain-only.
- Exact sequential draft-follow is the default MTP when only
  `ZEROMOE_INKLING_DRAFT_CHECKPOINT` + `_DRAFT_COMMIT` are set. It emits the
  one-token target argmax for every token (code+math two-request process: all
  66 IDs identical to plain), accepts 11/28 (39.3%) on code and 14/28 (50.0%)
  on math, and costs 82 ms/block marginal (warm math 3.77 s vs 3.54 s, 6.5%
  slower). The one-time BF16 draft load dominates short single-request runs.
  This replaces the divergent 2.4-3.8x batch path with a parity-exact path.
- The fast batch verifier remains experimental (`ZEROMOE_INKLING_BATCH_VERIFY=1`).
  Reaching ~20 tok/s still requires >90% expert coverage or a non-bit-exact
  expert kernel; the 43% cold routes are the remaining limit.

### 2026-12-02 draft-head fold and MLX comparison

- Read `/home/ray/github/mlx-dspark`: its verify speed comes from
  `small_m_qmm`/`skinny_qmm` (weights shared across 3–16 rows, 8-row verify
  ≈1.4× one row on an M4 Pro), `multirow_attn`, and the Inkling Markov fold.
  The kernel numerics are not bit-identical (1–2 bf16 ulps); the target still
  verifies every token.
- Implemented the fold in this worktree: `(lm_head · hidden_out)^T`
  `[256, 201024]` plus `lm_head · hidden_out.bias`, built once from the Q6_K
  target head; each draft step reads `[vocab, 256]` instead of `[vocab, 4608]`.
  Combined with the M=7 batched base, the draft falls from **80 ms to ~20 ms**
  per block.
- Preload the draft/fold during model creation (first-request decode load
  2.1 s → 0.1 s) and read the 8 target taps in one concat D2H.
- Warm same-prompt A/B (second request, exact token IDs): math 9.88 vs 9.58
  tok/s (3.0%), code 9.48 vs 9.17 (3.3%); the draft is ~2.0% of the step.
  Cadence default 12 tokens.
- Official MTP: the Inkling GGUF has no NextN/MTP tensors, so the repo's
  graph-native MTP builder cannot run; the DSpark draft is the official
  mechanism. `docs/design/mtp-graph-generic.md` confirms stepwise MTP cannot
  beat plain and that the Qwen host-CPU draft head is 18.7 vs 36.8 tok/s.
- Remaining gap: a CUDA small-M verify kernel (the `skinny_qmm` equivalent) to
  bring `T(8)/T(1)` below the acceptance break-even; our reference-Q8_K path
  re-reads per row and cold CPU experts scale with rows. COLLIMATE is macOS-only.
