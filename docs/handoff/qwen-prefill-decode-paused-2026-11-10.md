# Qwen prefill/decode handoff (paused 2026-11-10)

The user asked to pause further tasks after the pending benchmark finished. The matched benchmark is terminal, and no `zeromoe` process or GPU compute process remains active. Resume the same worktree and preserve its existing dirty files.

## Current source and build

- Source: `/home/ray/Projects/ZeroMoE/.worktrees/qwen-launch-hiding`
- Branch/HEAD: `qwen-launch-hiding`, `86d5d219b5a8610d0fa5310bf8bf03c70f77e961` (dirty; no new commit)
- Benchmark binary: `/home/ray/Projects/ZeroMoE/.worktrees/_build_qkv_precision/zeromoe`
- Provenance check passed; binary SHA-256: `b1183447a9da128ccdb3e80a775f4b51bf31cb064ced70eb783d53447bdb55ce`
- GGML base: `8baabd53b77d1c48c6ef8d3b620436292f3f6231`
- GGML patch manifest SHA-256: `f25302cd61439c296db63d56e238e2583321a6eed71f3eb36a95650af05d453d`
- Toolchain: CUDA 13.4.92, driver 615.78.08, GCC 16.2.1; tested GPU RTX 3090 (CC 8.6), native target 86.

The dirty source contains the Q2_0 MMQ split fix, GDN prefill snapshot lifetime fix, recalibrated prefill workspace estimate and Option B hotset admission, and mixed-activation CPU cold FFN integration into `EarlyReadyLane`. It also includes unrelated prior edits in this branch; inspect `git status --short --branch` before any build and keep other worktrees' changes untouched.

## Latest completed benchmark

Artifacts: [`2026-11-10-qwen38-coldfused-mixed-decode-16k-benchmark`](../../build_mtp_results/2026-11-10-qwen38-coldfused-mixed-decode-16k-benchmark/), including exact TOML, prompt, command/environment, stdout, engine log, binary manifest and raw JSON.

- Qwen3.8-Flash-Next UD-Q2_0, RTX 3090, active prompt 15,639 tokens, context 65,536, Option B K=12,000, 64 plain decode tokens, one warmup and three measured repetitions.
- Prefill median: **14.41 s / 1,085.39 tok/s**, range 1,083.70-1,088.79 tok/s.
- Decode median: **33.47 tok/s**, range 33.42-33.48; p50 29.145 ms, p95 38.800 ms; decode setup 2.743 s.
- All measured requests valid. Four prefill graph runs including warmup; 252 decode graph runs; zero layered one-token forwards and zero legacy single-token expert dispatches. `memory_plan=unknown`, so this is not full-fit onboarding evidence.
- Before the cold FFN change, matched decode was 32.39 tok/s; this change adds about 3.3%. Prefill is unchanged from the prior 14.40 s result. Same-machine Speedy remains 7.35 s prefill / 2,125 tok/s and 61.7 tok/s plain decode.
- Targets remain unmet: prefill <=9 s and plain 16K decode >=50 tok/s.

## What is fixed and what is still wrong

- **Prefill overwrite:** Q2_0 (type 42) was dispatched through CUDA MMQ while the quant capability table incorrectly excluded it. The split path then used repeated dummy routes and overwrote a later layer's `hc_ffn_up.weight`. Q2_0 is now marked MMQ-capable and the targeted assertion was added. The 1,088-token no-reserve repro stays finite.
- **Prefill scratch:** every GDN layer exported a short history `CONT` from a view into prompt-sized `conv_in`; late output roots kept all 36 full concatenations live. Snapshot outputs now materialize beside the GDN layer. Scheduler reserve fell 1.70 -> 0.73 GiB at S=512; it is 7.83 GiB for S=15,639. Saved 192 ZeroMoE traces are byte-identical before/after this graph lifetime change.
- **Option B admission:** the prefill graph now chooses from `prefill_pin_file`, budgets workspace plus other reserves, and releases the decode arena if it prevents a >=4 GiB prefill hotset. At 15.6K, measured reps held 4,561 prefill-ranked experts (6.33 GiB). Complete PCIe byte accounting was not captured.
- **Cold FFN decode:** mixed quant activations now work in the fused CPU cold FFN and EarlyReadyLane uses it. Six focused synthetic cases were bit-identical. End-to-end gain is only ~3.3%, so handoff/job-size remains open.
- **Correctness is unresolved:** teacher-forced comparison against llama.cpp remains at 51.796938% route-ID agreement, worst hidden relative RMS 0.346866, worst route-weight relative RMS 0.233243. The GDN change preserves the old ZeroMoE trace; it does not fix this mismatch. The synthetic cold-FFN tests are not a system-level correctness check.
- **Survey hygiene:** `tests/moe_usage_survey/zeromoe_usage_survey_prefill` has 19,133 records; 7,648 are rejected for out-of-range layer IDs, leaving 11,485. The planner reports 87.944% pooled historical coverage on selected valid rows. Confirm model provenance and regenerate a Qwen3.8-specific survey before using this statistic for tuning.
- **Reference performance gate:** no matched llama.cpp bench JSON exists for this workload/snapshot, so the relative graph MoE performance checker has not been run. The existing log reports `memory_plan=unknown`.

## Next actions after resume

1. Use the saved layer traces to locate the first teacher-forced divergence from llama.cpp. Follow the exact llama.cpp operation order and compare pre-layer hidden states, router values, route IDs and weights; do not accept coherent text as correctness.
2. Continue prefill work on the multi-GiB routed-MoE `[D,topk,S]` intermediates. Group routed expert rows or fuse weighted output while preserving the reference accumulation order. Earlier hot/cold top-k reduction saved only ~60 MiB and changed accumulation order; graph-level microbatching raised workspace and regressed speed. Target <=9 s at 15.6K, and measure complete PCIe traffic.
3. Continue decode work on CPU cold-expert job size and serial lane handoff. Keep any deferred CPU join opt-in pending teacher-forced proof. Target >=50 tok/s at 16K.
4. Run the matched llama.cpp performance check on the same GGUF, RTX 3090, active prompt length, generation count, context and thread count; include the 50 tok/s `--minimum-tps` target and report differences in GGML patches/toolchain/native target.
5. Update this handoff and `qwen4exp-mtp-current.md` after resumed changes or measurements. Do not discard the dirty worktree, benchmark artifacts, or Speedy artifacts needed by the existing reproduction steps.

Detailed comparison and prior experiments: [qwen-reference-engine-performance-gap.md](qwen-reference-engine-performance-gap.md). Shared benchmark handoff: [qwen4exp-mtp-current.md](qwen4exp-mtp-current.md).

## Resumed 2026-11-10: positive decode memory plan

Qwen4Exp now has an exact `general.architecture == "qwen4exp"` and tensor-topology whitelist, a positive decode plan, auto-sized global Option-B K, and a live decode hot-set admission. Source is committed on `qwen-launch-hiding`; each artifact's `zeromoe.build-info.json` and `provenance-check.txt` record the exact source tree and binary hash. GGML base `8baabd53b77d1c48c6ef8d3b620436292f3f6231`.

The plan charges the dense arena, F32 KV/GDN/PLE state for the configured context, the decode hot set the graph selects, scheduler workspace and construction reserve. `qwen4exp_option_b_global_top_k_auto = true` (with K as an optional upper bound) sizes K from context, decode batch and free VRAM:

```
batch = max(decode_window, MTP ? 4 : 1)
fixed = dense + state(kv_capacity) + (256 MiB + 64 MiB*batch) + 1.5 GiB
expert_budget = free_vram - fixed
K_effective = largest K whose selected expert slabs fit expert_budget
```

At 65,536 context, batch 1, K requested 12,000: effective K=10,356, selected 14.64 GiB, plan required 22.77 GiB of 23.33 GiB available. `memory_plan=fits`, 1 prefill graph run, 63 decode graph runs, zero layered/expert fallbacks. Prefill 14.21 s / 1,100.45 tok/s; decode 32.95 tok/s (single rep, no warmup; not the matched 3-rep figure). At 16,384 context the K=12,000 request admits 11,952 experts (16.89 GiB), reports 22.77/23.33 GiB, and also passes (prefill 14.28 s, decode 40.89 tok/s). Auto mode (`K=0`, `auto=true`) selects the same 10,356.

Commits: `ab48d89` (Q2_0 MMQ capability), `7b46117` (GDN snapshot lifetime and route probes), `b3dfec8` (mixed-quant cold FFN), `3012438` (positive memory plan and auto-K), `19066b2` (GGML CUDA precision/copy patches), `cce4a7f` (handoff/design docs).

The decode builder also re-admits the selection against live free VRAM before allocating a fresh split arena, so a lower free figure trims the tail instead of failing the build. Qwen4Exp reports `graph_only` while full-graph decode is enabled: an insufficient plan now fails startup with a reason instead of authorizing a layered path whose caches are not set up (that path previously aborted with a CUDA OOM).

Artifacts: `build_mtp_results/2026-11-10-qwen38-memory-plan-hotset/` (64K, gate PASS), `2026-11-10-qwen38-fullfit-16k-context/` (16K, gate PASS), `2026-11-10-qwen38-auto-k/` (auto K). The earlier `2026-11-10-qwen38-memory-plan-fits/` used a floor-only hot-set reservation and is superseded. Correctness against llama.cpp remains unresolved; the next comparison should use a matched CUDA llama.cpp reference before chasing the CPU-reference divergence.

## Matched CUDA reference (2026-11-10)

Built llama.cpp at the same GGML base `8baabd53` with CUDA (arch 86, same MMQ/cuBLAS options) and compared ZeroMoE CUDA against it on the 64-token teacher-forced prompt. Layers 0-9 were placed on CUDA in the reference and verified by the scheduler; layers 10+ stayed CPU.

Layer 0 is **bit-identical** at all 13 checked stages (GDN input, QKV, z, alpha/beta/decay, conv, q/k norm, core/gated output, output projection): `max_abs=0`, `rel_rms=0`. The first divergence is at **layer 1** (the PLE layer): hidden rel_rms 0.000648, route IDs 640/640, weight rel_rms 0.000440. Drift then grows through layer 9 (hidden 0.0429, route IDs 532/640).

This re-frames the earlier 51.8% route agreement: it compared CUDA against a CPU reference, not the same backend. It does not prove whole-model correctness, but it removes layer 0 as a suspect and moves the first boundary to layer 1. Artifacts: `build_mtp_results/2026-11-10-qwen38-cuda-reference-boundary/`.

## MTP decode: draft reserve and prompt window (2026-11-10)

The decode plan and auto-K now reserve the graph-native MTP draft budget (3 GiB, one shared constant). Before this, the 16K MTP profile selected K=11,790 without the draft reserve and the draft build failed with "draft weights and KV do not fit admitted/free device memory". With the reserve, auto-K selects 9,667 experts (13.66 GiB) and the draft builds successfully: weights 2.414 GB, state 65 MB, workspace 33 MB.

Three-rep MTP sweep at 16K/64 tokens (one warmup), same prompt and binary:

| profile | decode tok/s | TTFT | acceptance |
|---|---:|---:|---:|
| window 2048, overlap off | 41.60 | 22,828 ms | 67.7% |
| window 512, overlap off | 41.67 | 20,466 ms | 67.7% |
| window 512, overlap on | 42.06 | 20,456 ms | 67.7% |
| window 512, 4 drafts | 36.29 | 20,507 ms | 51.9% |

A 512-token draft catch-up window removes 2.36 s of TTFT (draft steps 2,121 -> 584) with no acceptance or steady-decode loss. Four drafts is worse. The prefill-overlap path stays off because it is skipped at 3.88 GiB free (needs 4.00 GiB). Artifacts: `build_mtp_results/2026-11-10-qwen38-mtp-sweep/` and `2026-11-10-qwen38-mtp-16k-baseline/`.

## Prefill: remove the duplicated hot-set transfer (2026-11-10)

An nsys profile of the 15.6K prefill (16,384 context) shows the bottleneck: **91.4 GB of Host-to-Device copies in 82,233 calls**, at 11.6 GB/s, taking 7.86 s of the 14.4 s pass. The copies are already at PCIe line rate; the problem is their volume and partial overlap. Removing `prefill_pin_file` drops H2D to 79.3 GB and improves prefill from **1,081.84 to 1,205.50 tok/s** (three reps, one warmup), with decode unchanged.

The Option-B prefill hot set was the duplicate: op-offload already copies the routed expert planes the batch uses to the device, so the pinned arena only added H2D traffic (12.1 GB) and took VRAM from the graph. `plan_expert_vram_split()` now skips the prefill hot set whenever `qwen4exp_prefill_op_offload_enabled()` is the expert path. The unchanged with-hotset profile now measures **1,209.29 tok/s** prefill (range 1,204.72-1,211.73) and 40.93 tok/s decode, matching the no-hotset run.

Enabling `qwen4exp_prefill_state_handoff` was rejected: it reached 1,218.68 tok/s prefill but dropped decode to 30.44 tok/s, and the device-state path is disabled for cached prompts anyway.

Remaining prefill budget: 79.3 GB H2D is still 2.3x the 34.8 GB expert set; the large copies are 73 x >=256 MB (22.7 GB) plus 76 x 64-256 MB (17.2 GB), so the next target is the large activation/state round trips, not the per-expert planes. Artifacts: `build_mtp_results/2026-11-10-qwen38-prefill-nsys/`, `2026-11-10-qwen38-prefill-nohotset/`, `2026-11-10-qwen38-fullfit-16k-context/`.

## Speedy-lever applicability to other families (2026-11-10)

Checked the two changes against the other registered adapters:

- **Skip the prefill hot set on op-offload.** Only Qwen4Exp has the Option-B prefill arena; `prefill_graph_pin_file`/`option_b_prefill_phase` and `prefill_op_offload_enabled` appear only under `models/qwen/`. DeepSeek-V4.1, GLM, Ling and MiMo use the engine-owned native/VRAM expert cache and shared `build_moe_ingraph`, so there is no pinned prefill arena to duplicate their expert copies. No change is applicable today.
- **Reserve the graph-native MTP draft budget.** DeepSeek-V4.1 graph decode explicitly rejects `e.mtp_enabled` (`ggml_deepseek_v41_graph_decode.cpp:948`), so the reserve does not apply. If that adapter or another family gains graph-native MTP, the same 3 GiB reserve must be added to its planner before the draft is built.
- **Auto-sized usage hot set.** DeepSeek sizes its native expert cache from free VRAM in the engine cache planner, not from an adapter K; the auto-fit concept is already embodied there.
- **Positive plan / fail-closed policy.** DeepSeek already plans after placement with a positive workspace + 1 GiB reserve. The reusable part is the shared contract, not a family-specific formula.

The transferable design rule is: do not add a prefill residency tier unless the measured H2D byte count drops; op-offload already moves the routed planes, and a second pinned copy only adds traffic.

Clean-build evidence for the prefill change: source `c3b6b614`, binary `47cf1859...`, dirty=False. The 16K profile measures 1,209.02 tok/s prefill (range 1,206.71-1,213.14) and 40.95 tok/s decode over three reps, TTFT 15,917 ms; `check_full_graph_moe_run.py --full-fit --require-full-graph-prefill` and `build_provenance.py` both pass. Against Speedy's same-box 2,142.28 tok/s, the prefill gap is now 1.77x (was 1.97x).

## Decode profile: GPU is idle most of the step (2026-11-10)

nsys node-level trace of a 64-token decode (short 43-token prompt, 16,384 context, current binary): the decode window is 2.527 s at 27.32 tok/s. GPU kernel time is **785.7 ms (31.1%)** across 212,436 kernels, or 12.3 ms/token. The rest is host/CPU and synchronization. H2D is 2.77 GB in 14,763 copies (266 ms), D2H 100 MB, D2D 14.9 GB (67 ms, not on the critical path).

This matches the earlier CPU-lane estimate: the cold-expert lane and its per-layer join are the critical path, not GPU math. Speedy's per-round split is 10.1 ms GPU + 4.9 ms CPU + 0.5 ms host of 16.2 ms; Zero's is 12.3 ms GPU of ~36.8 ms. The next decode experiment is to time the lane per layer and reduce the cold work or the join latency without changing the join order (a deferred join stays opt-in and needs teacher-forced A/B).

Artifact: `build_mtp_results/2026-11-10-qwen38-decode-nsys/`.

## Current performance snapshot (2026-11-10, source f3d62a5)

Three measured reps after one warmup, 15,639-token prompt, 64 generated tokens, one RTX 3090. Binary `03fcc5f1...`, dirty=False, GGML `8baabd53`; both gates PASS.

| profile | prefill | decode | p50 | K |
|---|---:|---:|---:|---:|
| 16,384 context | 1,211.88 tok/s | 41.32 tok/s | 23.31 ms | 11,952 |
| 65,536 context | 1,205.55 tok/s | 32.86 tok/s | 29.75 ms | 10,356 |

Speedy same box, same prompt/pack (15,627 tokens, `--max-context 20000`): prefill **2,142.28 tok/s** (7.295 s), decode **61.39 tok/s** (16.29 ms/token).

- 16K context is the matched comparison to Speedy's 20K max context: prefill gap **1.77x**, decode gap **1.49x**.
- 64K context: prefill **1.78x**, decode **1.87x**; this is not a matched decode comparison because Speedy ran a 20K context. The lower 64K decode comes from the honest plan's smaller hot set (K=10,356 vs the historical 12,000).
- Against the earlier matched ZeroMoE run (1,085.39 tok/s prefill, 33.47 tok/s at 64K context), prefill is +11.1% and the gap has narrowed from 1.97x; 16K decode is +0.9% over the post-prefill-fix 40.95 tok/s.

## Decode cold lane: what was tried (2026-11-10)

Clean baseline at `5e09875`, binary `bfb22c19`, 16K/64-token, three reps: prefill 1,209.60 tok/s, decode 41.18 tok/s, gate and provenance PASS. The earlier 16K cold-lane trace measured 8.3-8.65 ms/token (2.04 cold experts/layer, ~180 us/layer) with GPU duty 31%. The lane's per-layer stats are wait ~194 us (GPU to fork) and CPU ~139 us; the GPU has only ~63 us of post-fork work, so the lane is exposed at every layer.

Tested and rejected:

- **Prompt-local hot set** (prefill routing used to rank decode): pooled prompt coverage rises 87.82% -> 96.50%, but the per-layer cold count rises 2.04 -> 3.39 and decode falls to 32.80 tok/s. The prompt's top-K overfits the prompt's frequent experts; the historical survey is better for the continuation. Reverted.
- **Runtime hot-set growth** into post-prefill free VRAM: inert. The live decode budget is 15.42 GiB (free 18.09 after the 3.74 GiB dense arena and CUDA context), lower than the startup plan's 16.89, so the runtime trims 11,952 -> 11,028 instead. Reverted.
- **Promotion budget 32/64**: +5.9% on a high-miss story prompt (38.83 -> 41.12) and +14% on MTP story, but 40.54 vs 40.90 on the 16K filler. Conditional, not a default.
- **Thread sweep 6/8/10/12**: 34.60 / 35.56 / 38.68 / 38.95 tok/s; 10-12 best.

Kept: `kRows2=64` in the fused cold down projection (bit-identical test passes; lane 8.65 -> 8.34 ms, decode 40.90 -> 41.18). The structural blocker remains: with the join order unchanged the ~139 us CPU tail per layer cannot hide behind ~63 us of GPU work. The next options are the shared GPU-assist cold lane (currently GLM-only; changing it would affect GLM) or a Qwen-only copy of it, or an opt-in deferred join, which changes the output and needs a teacher-forced A/B.

A Qwen-only software prefetch of the next cold task's gate/up/down rows was also neutral (cold lane 8.3435 vs 8.3423 ms/token; reverted). The cold kernel is not latency-bound at the row level; the remaining cost is the quantized dot throughput plus the structural ~139 us exposure.

## Qwen-only cold GPU assist: wired, not a win (2026-11-10)

Wired a Qwen-only assist ring (`qwen4exp_cold_gpu_assist_slots`) through the lane's existing `prepare_gpu_assist`/`expert_planes` API without editing GLM or the shared lane. It prepared on all 48 layers. With the fused cold node active it did not engage (the fused node hides the per-expert list; CPU cold stayed 2.04 and decode 41.44). Disabling the fused cold node so the lane sees individual experts made it engage, but decode fell to **39.64** tok/s: the non-fused lane plus the per-expert H2D costs more than the fused CPU lane saves. Reverted.

Current verified design at `e5f2e0e`, binary `5e18f90d`, dirty=False: prefill **1,213.07 tok/s**, decode **41.32 tok/s** (p50 23.36 ms); full-fit gate and provenance PASS. 64K profile remains 32.86 tok/s. Speedy same-box 2,142.28 / 61.39 -> **1.77x prefill, 1.49x decode**.

## Cold assist engages but decode is flat (2026-11-10, after master rebase)

Rebased onto master `6c372d1`; clean at `3f5e1ff`, binary `0eea0b08` (16K) / `6000a041` (64K), GGML `8baabd53`, both gates and provenance PASS.

- 16K: prefill 1,212.00 tok/s, decode 41.65 tok/s (p50 23.21 ms).
- 64K after the rebase: prefill 1,209.81 tok/s, decode **33.22** tok/s (was 32.86).

The shared lane now populates its per-expert list whenever `expert_planes` is set (not only for a GLM adapter), so the Qwen assist ring engages behind the fused cold node: CPU cold **2.04 -> 1.36** experts/layer and the cold FFN **8.34 -> 5.99 ms/token**. Decode is unchanged (41.54-41.60). Sourcing the copies from the pinned preloaded RAM arena (`preloaded_ram_expert_source`) is also flat (41.60, 6.72 ms).

Conclusion: the cold lane already overlaps the GPU; reducing its CPU work or its H2D does not move the token. The token is bound by the per-layer serialization of the GPU pre-fork (~194 us), the host lane callback (~140 us) and the merge, with only ~63 us of post-fork GPU work. The predicted-prefetch path cannot close the gap; the next lever is an opt-in deferred/overlapped join, or removing the per-layer host split, both of which change execution order and need a teacher-forced A/B. Artifacts: `2026-11-10-qwen38-fullfit-16k-context/bench-after-rebase.json`, `2026-11-10-qwen38-memory-plan-hotset/bench-after-rebase.json`.

## Deferred CPU join tested (2026-11-10)

Implemented an opt-in one-layer deferred CPU join (`qwen4exp_deferred_cpu_join`): layer L's cold output is added at layer L+1's MoE, so L+1's GPU pre-fork can run while L's lane computes. It builds and runs, but decode is **41.24** tok/s (vs 41.65) and the residual stream changes by one layer. Reverted.

Together with the assist result (cold CPU -34%, decode flat) and pinned-source copies (flat), this shows the cold lane and the join order are not the critical path. The token is bound by the GPU kernel time plus the per-token graph/host submission gaps (GPU duty ~31%), not by the lane. The next diagnosis must be a per-token nsys timeline of the decode graph replay and host submissions, not another cold-lane change.

Verified state remains `3f5e1ff` (docs HEAD `40ebec6`): 16K prefill 1,212.00 tok/s, decode 41.65; 64K decode 33.22; gate and provenance PASS.

## Decode timeline: 48 synchronous per-layer callbacks (2026-11-10)

nsys of the 16K decode (8 tokens, steady 280 ms window): GPU kernels 104.1 ms (**37.2% duty**), 23,585 kernels, **383 gaps >30 us** (~48 layers x 8 tokens = 384), 156.1 ms idle. Top gaps are 1.9-5.5 ms; steady H2D is only 139 MB/14 ms, D2H 10.5 MB, D2D 1.66 GB/7.5 ms. Per-layer gap ~0.3 ms; the cold CPU lane accounts for ~0.14 ms of it.

So the decode gap is the synchronous per-layer host callback: each layer's lane/merge blocks submission of the next GPU split, leaving the GPU idle ~0.3 ms x 48 per token. The cold-lane CPU relief (assist) cannot help because the merge/dispatch dominates. The next change is to move the lane off the scheduler's synchronous host callback (worker thread + CUDA-event wait) so the GPU can run the post-fork and next pre-fork work while the lane computes. That is a shared scheduler/lane change, not another residency or join tweak. Artifact: `build_mtp_results/2026-11-10-qwen38-decode-timeline/timeline-analysis.txt`.

## F16 decode KV cache: 16K decode 41.53 -> 46.21 (2026-11-10)

The decode graph stored K/V in F32 and then cast the **whole capacity** to F16 on every token, because flash-attention only consumes F16. That cast moved ~1.2 GB/token of state traffic (12 full-attention layers x 2 planes x 16,384 positions x 2 KV heads x 256 dim) and pinned 0.75 GiB of the 0.86 GiB state arena at 16K.

Change (`9584e2b`): allocate the two decode KV planes as F16 and drop the per-token cast. Each value is rounded once at write with the same F32->F16 conversion, so attention sees the same inputs; host readback (`sync_state_to_host`) and the chunked-prefill upload convert at the boundary.

Verification on clean HEAD `de1824a`, binary `c72cb823`, GGML `8baabd53`, `dirty=False`; full-fit gate and provenance PASS for both runs.

| Workload | Before | After | Delta |
|---|---:|---:|---:|
| 16K prefill | 1,208.44 | 1,206.90 | flat (noise) |
| 16K decode | 41.53 (p50 23.29 ms) | **46.21** (p50 20.77 ms) | **+11.3%** |
| 64K decode | 33.67 (p50 28.79 ms) | **36.48** (p50 26.49 ms) | **+8.3%** |
| 16K state arena | 0.86 GiB | **0.49 GiB** | -0.37 GiB |
| 16K decode evictions | 804 | **556** | -248 |
| 64K decode hot set | 11,047 (grown) | **11,598** (grown) | +551 |

The freed state budget immediately admits more hot experts through the live grow, which is why the net gain is larger than the cast alone.

### Output parity (teacher-forced A/B)

`ZEROMOE_QWEN4EXP_DECODE_KV_F32=1` restores the old F32 cache in the same binary (`f146209`); `ZEROMOE_QWEN4EXP_HOTSET_GROW_OFF=1` (`de1824a`) holds the hot set fixed so both runs route through identical experts. Full 15,639-token prompt, 64 greedy steps, F32 baseline token sequence replayed into the F16 run through `ZEROMOE_TEACHER_FORCE_TOKEN_FILE`, per-step logits hash via `ZEROMOE_LOG_DECODE_LOGITS` (`61992fb`, needed because DEBUG verbosity enables layer timing and disables the early-ready lane):

```
steps f16 64 f32 64
matching logits hashes: 64 / 64
 step 0 fnv64=29fa2818f67dee5b (both), step 3 fnv64=6cbdb75f6f7a94eb (both)
```

All 64 raw-logits hashes are identical, so the F16 cache is bit-exact for this workload, not merely coherent. Artifacts: `2026-11-10-qwen38-f16-kv-ab/` (`engine-ab-f16.log`, `engine-ab-f32.log`, `tokens-f16.txt`, `config-ab.toml`).

### Applicability to other families

- **GLM 5.3 Flash**: already stores its decode DSA/MLA KV cache as `GGML_TYPE_F16` (`models/glm/ggml_glm5next_graph_build.cpp:758`) and has no per-token full-capacity cast. Nothing to apply.
- **DeepSeek V4.1**: the full graph has no persistent decode KV cache (no `kv_capacity` state); its `ggml_cast` is over the current S rows only. Nothing to apply.
- **Qwen4Exp MTP draft head**: keeps its own separate F32 KV inside the 3 GiB draft budget; left unchanged (MTP was off in these runs).

So the lever is specific to the Qwen4Exp trunk decode builder. The recommendation for any new full-graph adapter is to store the decode KV in the dtype flash-attention consumes (F16) instead of a wider cache that is cast per token.

### Follow-ups after the F16 KV change

Two experiments were run on the same clean HEAD `de1824a`:

- **MTP with F16 KV** (`2026-11-10-qwen38-mtp-f16kv/`): the draft head's 3 GiB reserve leaves only 10.45 GiB for experts (10,107 selected, 2,569 evicted), so decode is **44.48** tok/s vs 46.21 without MTP. The per-layer cost is amortised over the verify window, but the smaller hot set costs more than it saves. Keep MTP off for this workload.
- **Oversubscribed hot request** (`2026-11-10-qwen38-hotset-14000/`, `global_top_k = 14500`): admission trims to the exact budget (12,393 resident vs 12,000), decode **46.32** tok/s — inside run-to-run noise of 46.21. The hot set already fills the budget at `top_k = 12000`, so there is no free coverage left.

### Why the per-layer serialization is structural

The cold node costs 6.07 ms/token (0.135 ms x 45 layers) and the GPU is busy only ~11.4 ms/token, yet the token takes ~21.6 ms. The two cannot overlap in the current executor:

- The lane is a `GGML_OP_MAP_CUSTOM1` CPU node, computed inline by the scheduler on the host thread, and it waits on a CUDA event recorded where the marker sits in the stream.
- `build_moe` already emits the hot branch before the marker, so the ready event lands after the hot work and the lane waits for it: `hot -> lane -> merge`, each step serial.
- `early_ready_prelaunch` (ggml patch 0004) launches the split *after* the lane before the lane runs, but that split is the merge, which depends on the lane's output, so the gate makes it wait. Measured earlier as neutral for the same reason.
- Moving the marker before the hot branch does not help either: the host still computes the lane inline, so the two orders both cost `lane + hot`.

Overlapping them needs hot work on a different CUDA stream from the merge, so the host can submit hot while a worker runs the lane and the merge alone waits on the lane's gate. That is a scheduler/stream redesign, not a marker reorder, and it must keep the same-layer join and the same arithmetic. It is the next decode lever; everything short of it (cold assist, pinned copies, deferred join, prelaunch, hot-set size) has now been measured as neutral or negative.


### Final verification set (docs HEAD, rebuilt binary)

Re-measured after the docs commits so the binary, gate and provenance all refer to the same HEAD:

- 16K: prefill **1,211.73** tok/s, decode **46.15** tok/s (p50 20.88 ms), 3 reps + warmup.
- 64K: prefill **1,206.72** tok/s, decode **36.68** tok/s (p50 26.33 ms), 3 reps + warmup.
- `check_full_graph_moe_run.py --full-fit --require-full-graph-prefill` PASS on both.
- `build_provenance.py check` PASS (`dirty=False`).

Against Speedy on the same box: prefill 2,142.28 (1.77x), 16K decode 61.39 (1.33x); 64K decode has no matched reference. Artifacts: `2026-11-10-qwen38-f16-kv/bench-final.json`, `2026-11-10-qwen38-memory-plan-hotset/bench-f16kv-final.json`.

## The hot branch already overlaps the cold lane (2026-11-10)

The planned fix was to move the hot expert GPU work to a second CUDA stream so it could run during the cold lane. An nsys trace of the 16K decode (same binary as the F16 KV run, `2026-11-10-qwen38-decode-timeline/profile-f16`) shows that overlap already happens, so that change would not help:

- 200 ms steady window: GPU busy 75.2 ms (37.6%), 280 lane windows (`lane.run`) occupying 78.7 ms.
- **51.8 ms of the 75.2 ms of GPU work (69%) executes while a lane is running**, and it is the layer's own `mul_mat_vec_q` hot-expert matvecs (e.g. a 213 us lane contains 122.6 us of `mul_mat_vec_q`, 0.89 overlap).
- Lane wall time with no GPU work underneath: 26.9 ms / 280 = **96 us per lane** (4.6 ms/token across 48 layers).
- The rest of the idle is **outside** lane windows: 73 ms of 200 ms (36.5%), which is the inter-split / per-token submission gap, not the lane.

Per-layer in the 3-rep 16K run the token is ~450 us: ~237 us of GPU work, ~281 us of lane wall time, overlapping. The lane is therefore not the serialization the two-stream split would remove, and the earlier assist result (cold CPU -34%, decode flat) agrees.

### Corrected next lever

The GPU is the critical path and it is dominated by per-expert matvec launches: `mul_mat_vec_q` is 50.5 ms of the 90.9 ms of GPU kernel time in the decode window (3,801 launches, ~13 us each, ~31 GB/s effective on a 0.4 MB expert plane — latency/occupancy bound, not bandwidth bound). `mul_mat_id` currently dispatches one matvec per routed expert; batching a layer's hot experts into one grouped launch per projection is the change that attacks the critical path. The other component is the 36.5% outside-lane idle (per-split submission), which a split-fusion pass would address.

No performance change was landed in this step; it replaces the planned second-stream work with measured evidence about where the time actually goes.

## Grouped hot-expert kernel: measured ceiling and scheduler test (2026-11-10)

The planned next lever was to batch a layer's hot experts into one grouped matvec launch. Node-level attribution of the decode trace shows the ceiling is small, and the profiler distorts the host side:

- Kernels with `gridY=10` (one block per routed expert) are the hot-expert matvecs: `gridX=160` 7.43 ms + `gridX=640` 3.66 ms = **11.1 ms of the 50.5 ms** of `mul_mat_vec_q` in the window. The other 39.4 ms is dense work: attention/GDN projections (`gridX=2560` 9.19 ms, `gridX=6144` 4.28 ms, `gridX=12288` 2.23 ms), HC mix (`gridX=10240` 4.95 ms), the router/shared expert (`gridX=320` 3.38 ms, `gridX=640` 2.84 ms) and the LM head (`gridX=248320` 3.55 ms). Grouping the hot experts can therefore address at most ~22% of GPU kernel time, not the 55% the earlier `mul_mat_vec_q` total suggested.
- **nsys distorts this workload**: the 8-token profiled run measures 34.72 tok/s against 46.31 unprofiled (−25%), so per-launch host times from `--cuda-graph-trace=node` (89 `cudaGraphLaunch` at ~216 us) are directional only and must not be used as a budget. Wall-clock A/B remains the acceptance test.

Wall-clock scheduler test (`4c2cc0f`, `ZEROMOE_QWEN4EXP_SCHED_SERIAL=1`): serial mode builds the decode graph at 98 splits and 0.12 GiB workspace instead of 146 splits and 0.32 GiB, and decode is **46.22** tok/s versus 46.31 — host split submission is not the limiter, and the smaller workspace is not worth a behaviour change on its own.

Conclusion: neither the grouped hot-expert kernel (bounded by dense kernels) nor split-count tuning explains the remaining 21.6 -> 16.3 ms gap to Speedy. The next step must be a wall-clock experiment that identifies where GPU idle time goes without nsys instrumentation, for example a per-layer GPU-event timing harness in the engine, or comparing decode with the dense path switched to a cheaper kernel set.

## Profiler-free decode breakdown: the host submits for 17.4 ms of a 21.0 ms token (2026-11-11)

Added a host-timestamp harness (no nsys, which inflates this workload by ~25%): per-layer lane medians (`med_wait` = time to the pre-fork ready event, `med_cpu` = cold compute, `med_gap` = merge plus the next layer's submission), a per-token sum, a forward-vs-rest split, and a submit-vs-sync split around `ggml_backend_sched_graph_compute_async`. Source `32ed717`; artifacts in `build_mtp_results/2026-11-10-qwen38-breakdown/`.

Measured at 16K, 3 reps + warmup (decode 46.03 tok/s, p50 20.87 ms; `--full-fit` PASS):

```
[DECODE-BREAKDOWN]   step_median=20.97ms  forward_median=20.63ms  rest_median=0.34ms
[DECODE-TIME]        submit_med=17.43ms   sync_med=1.64ms
[LAYER-BREAKDOWN]    per_token wait=9.93ms  cpu=3.82ms  gap=5.02ms  total=18.77ms
```

So a token decomposes as:

| stage | ms/token | share | what it is |
|---|---:|---:|---|
| submit | 17.43 | 83% | host inside the scheduler call, which runs the lane callbacks inline |
| ├ pre-fork wait | 9.93 | 47% | host blocks on the GPU finishing attention/GDN/router for each layer |
| ├ cold lane CPU | 3.82 | 18% | cold-expert MoE on the CPU lane (partly overlapped with hot GPU work) |
| └ gaps | 5.02 | 24% | 47 inter-layer gaps of 26 us each plus the 3.8 ms token boundary (LM head, logits, sampling, next submit) |
| device sync | 1.64 | 8% | the GPU tail drained after the last submission |
| sampling/emit | 0.34 | 2% | host remainder |

The inter-layer gap is only 26 us, so the earlier nsys-derived "~200 us per layer of host overhead" was profiling artifact. The real structure is: each layer's pre-fork blocks the host (0.207 ms/layer) because the cold lane must read the router's ids/weights; the GPU is busy during that wait, so it is GPU time, not idle.

The two actionable components are therefore (a) the dense pre-fork itself — 9.93 ms/token, where the dense arena is 3.74 GiB of BF16 weights, i.e. ~4.0 ms/token of unavoidable reads at 936 GB/s, so the S=1 matvec kernels run at roughly half the bandwidth floor — and (b) the 3.8 ms token boundary (LM head matvec plus logits transfer).

Diagnostic overhead: 46.03 vs 46.29 tok/s baseline (2 clock reads per layer, ~0.6%, inside run noise).

## Prefill profile: 5.2 s of expert upload against 8.9 s of kernels (2026-11-11)

First prefill-side profile of the session (`2026-11-11-qwen38-prefill-profile/`, nsys, 8 decode tokens but a 12.5 s prefill window; prefill 1190.92 tok/s under profiling).

```
prefill window: kernels=4159  busy=8917 ms  span=12318 ms  duty=72.4%
H2D  38381 copies   62.25 GB   5238 ms
D2H     86 copies    0.66 GB     61 ms
D2D    174 copies   15.65 GB     37 ms
```

Top kernels by time:

| kernel | time | instances | note |
|---|---:|---:|---|
| flash_attn_ext_f16 | 2.04 s | 12 | 169 ms per full-attention layer |
| mul_mat_q (Q2_0/Q4/Q6/Q8 groups) | ~3.0 s | ~470 | MoE + dense MMQ |
| mm_ids_helper<10> | 0.66 s | 144 | MoE expert-id sort, 4.55 ms per layer |
| k_bin_bcast add/mul | 0.75 s | 6,587 | routing weight application |
| gdn_single | 0.40 s | 36 | GDN scan |
| concat_non_cont | 0.24 s | 37 | 6.4 ms each |
| quantize_mmq_q8_1 | 0.20 s | 506 | |

The H2D sizes are expert planes (0.525 / 0.461 / 0.422 MB × 14.7k / 9.9k / 9.8k copies); 62 GB is roughly one full pass of the 48-layer expert set (~41 GB at Q2_0) plus dense weights and activations, so the upload is near the PCIe floor and cannot be reduced by copying the same bytes better. Prefill is upload-bound: 5.2 s of copy against 8.9 s of kernels at 72 % duty means roughly 3.4 s of the 12.3 s is idle. Speedy's 7.3 s for the same work implies its uploads run concurrently with compute, so the prefill lever is overlap (double-buffered expert staging), not fewer bytes.

### Dense S=1 pre-fork inspection (decode)

Each layer already issues one matvec per projection (`qkv`, `z`, `alpha`, `beta`, `out` for GDN layers; `q`, `k`, `v`, `o` for full-attention layers), so fusing them only removes launch overhead (~5 us x ~70 launches = ~0.35 ms/token) while the bytes read stay the same. The 9.93 ms dense pre-fork is a byte-volume problem (3.74 GiB of BF16 dense weights); reducing it means a narrower dense weight format, not fewer launches.

## Prefill overlap: why the scheduler cannot double-buffer it (2026-11-11)

Follow-up on the prefill profile, checking the three ways to overlap the 5.2 s of H2D with the 8.9 s of kernels.

Copy decomposition (H2D by size, 12.5 s window):

```
640.6 MB x2 | 521.5 MB x1 | 489.2 MB x1 (the causal mask, copied once)
471.9 MB x9 | 268.7 MB x60 | 235.9 MB x39 | 216.3 MB x36 | ...
```

The ~200-270 MB copies are whole expert tensors (512 experts x ~0.52 MB), roughly one copy per expert tensor per layer: the copies are already exactly one pass of the expert set, and the 489 MB causal mask is transferred once, so there is no duplicate-copy win left.

- **Scheduler multi-copy pipelining (copies=4) is infeasible.** Each host weight gets its own device copy buffer per copy index, so four copies multiply the whole expert set: patch `0005` documents 90.6 GB requested on a 24 GB card for 26 expert tensors x 4 copies, and 44 GiB of reserve at only 1,611 tokens. The prefill scheduler therefore runs `copies=1`, which serialises the copy with the compute on the backend stream.
- **`moe_prefill_stream` (the existing double-buffered, mmap-backed prefill expert stream in `memory/prefill_expert_stream.hpp`) is bypassed by the full-graph prefill.** It is wired into the layered `moe_forward_gguf`/batched dispatch path (`core/batched_dispatch_pipeline.cpp`, `core/execution_layer.cpp`); the full-graph path copies host weights through the ggml scheduler instead.
- **A separate copy stream with a small ring** is the remaining mechanism, and it requires an engine-managed per-layer expert ring for the full graph (the graph currently consumes the whole expert tensor as one split input), i.e. a graph/pipeline redesign rather than a scheduler flag.

So prefill cannot be moved by configuration; it needs either an engine-managed double-buffered expert ring for the full-graph path, or a narrower dense/expert weight format to cut the 33 GB that must cross PCIe per prefill.

### Bounded options for the next session

| option | target | expected | cost |
|---|---|---|---|
| full-graph prefill expert ring (double-buffered, separate copy stream) | prefill 12.3 s -> ~9 s | +25-35% prefill | graph/pipeline redesign, multi-session |
| narrower dense weights for decode (BF16 -> Q8) | dense pre-fork 9.9 -> ~6 ms/token | +15-20% decode | dual-format dense arena, parity A/B |
| MTP with a draft that does not cost 3 GiB of hot set | decode 21.0 -> ~17 ms/token | +20% decode | draft budget rework |

## Prefill copy/compute overlap: scheduler double-buffering does not fit (2026-11-11)

Tested the scheduler's own overlap path with an explicit copy count (`GGML_SCHED_N_COPIES` in the local ggml tree, `ZEROMOE_QWEN4EXP_PREFILL_PARALLEL` in the engine, commit `f27966f`):

```
copies=4: graph construction declined at S=15639/7816/3904/1952
copies=2: sched_alloc_graph failed: S=15639 copies=2 free=19.34/23.61 GiB
          sched_alloc_graph failed: S=7816  copies=2 free=19.34/23.61 GiB
          sched_alloc_graph failed: S=1952  copies=2 free=19.34/23.61 GiB
```

The decode expert arena is already released **whole** before prefill (`arena_released_whole:1` in the request stats), so the "free the hot set" premise is not the constraint: 19.34 GiB is free at prefill time and the two-copy graph still needs more, and the shortfall is S-independent (it fails even at 1,952 tokens), i.e. it is the duplicated expert input set, not activation buffers.

So on this 24 GB card the scheduler cannot overlap prefill copies with compute at any copy count. The remaining mechanism is the engine-managed per-layer ring (2 x one layer's expert tensors, ~1.6 GiB) with copies issued on a side stream, which requires submitting the prefill as per-layer/per-chunk graphs (the layer-range facility exists for this) — a graph-pipeline redesign, not a scheduler setting.

Artifacts: `2026-11-11-qwen38-prefill-parallel/`, `2026-11-11-qwen38-prefill-parallel2/`; diagnostic retained in `045a250` (logs free VRAM when `sched_alloc_graph` fails).

## Prefill ring design: layout, memory math and integration points (2026-11-11)

Chosen direction: two-slot device ring per expert tensor type, copies issued on a separate CUDA stream, layer L's compute waiting on slot L%2.

Expert tensor types in this GGUF (parsed from the tensor table; shapes are identical across layers, only the type differs):

```
gate/up: IQ2_XXS (18 layers) or IQ2_S (30 layers)
down:    type 42 (39 layers) or IQ4_NL (9 layers)
```

That is 4 distinct (projection, type) groups, so a two-slot ring needs 8 slots:

| slot group | per slot | x2 |
|---|---:|---:|
| gate/up IQ2_XXS (512 experts) | ~235 MB | 0.47 GB |
| gate/up IQ2_S | ~277 MB | 0.55 GB |
| down type 42 | ~285 MB | 0.57 GB |
| down IQ4_NL | ~470 MB | 0.94 GB |
| **total ring** | | **~2.5-3.5 GB** |

Prefill headroom is 19.34 GiB (measured, with the decode arena already released whole), and the current 8 GiB prefill workspace is mostly the per-layer expert input copies that the ring replaces, so ring (3.5 GB) + compute workspace (~2 GB) fits comfortably. **No hot-set reduction is needed** -- the decode arena is already released before prefill, which is why the earlier "reclaim 2 GiB" premise does not apply.

Integration points:

1. Add a second CUDA backend on the same device (`ggml_backend_cuda_init(device)` returns a fresh context/stream) and include it in `ggml_backend_sched_new`'s backend array, so the scheduler can order copy splits on stream B against compute splits on stream A with its existing event machinery.
2. Allocate the 8 ring slots once (per type group) as device tensors in the prefill state arena.
3. Bind each layer's expert tensor to the slot for its type and `layer % 2`, and add one `ggml_cpy(host_expert, slot)` node per layer assigned to the ring backend; the MoE nodes stay on the main CUDA backend.
4. The scheduler then submits copy(L+1) on B right after compute(L) on A, which overlaps the ~0.23 s copy with the ~0.19 s compute per layer.

This replaces the failed scheduler pipeline path (copies=2 needs the whole expert set duplicated, >19.34 GiB) with a fixed 2.5-3.5 GB footprint.

## Chunked prefill feasibility test: it runs, but it changes the logits (2026-11-11)

Before building the ring, tested the prerequisite: can the full-graph prefill be split into layer ranges in-process with state handoff? The range driver (`--cluster-layer-range LO:HI`) does exactly this, so it was used as the harness on a 26-token prompt with 4 forced decode steps.

- It works **only with `expert_promotion = "off"`**: otherwise graph construction rejects the range with `[QWEN-RANGE] ... cannot run: expert promotion assumes a whole-model graph` (the check is in `ggml_qwen4exp_graph_settings.cpp:242`). Promotion is a decode optimisation, so a chunked prefill would need it disabled or made range-aware.
- Both halves build and run and exchange boundary state: `[QWEN-RANGE] graph covers layers [0,24) ... outputs streams for the next node`, then `[24,48) ... inputs the previous node's streams, last: head side`, and the second half produces logits.

But the split result does **not** match the whole-model result:

```
dec0: max_abs_diff=6.785e-01  argmax full=488   split=488
dec1: max_abs_diff=4.904e-01  argmax full=1719  split=1719
dec2: max_abs_diff=4.716e-01  argmax full=518   split=9825   <- argmax diverges
dec3: max_abs_diff=1.356e+00  argmax full=828   split=828
```

Both runs used identical config (`expert_promotion = "off"`) and identical tokens, so the difference comes from the graph split itself, not from promotion: a 24+24 layer pipeline produces materially different logits and a different sampled token by step 2.

Consequence for the ring plan: the chunked prefill is **not a free performance change**. It alters model output the same way any graph re-partition does, so it would need a teacher-forced parity investigation (which boundary stage diverges and why) and an explicit acceptance decision before it can ship. That is a correctness project on top of the performance project, and it must be settled before the ring is worth building.

Artifacts: `/tmp/opencode/cluster-test/` (range runs, boundary and logits files), captured from the current binary.

## Dense-weight narrowing is a non-lever: the arena is already native-quant (2026-11-11)

Tested the "BF16 dense arena -> Q8" lever by disabling both dense-conversion flags (`dense_bf16_prefill_gemm = false`, `dense_bf16_kquant = false`) and re-running the 16K bench:

```
prefill 1214.28  decode 45.98  p50 20.83ms     (baseline: 1214.98 / 46.07 / 20.80)
[GGML-QWEN-FULL] dense device arena=3.74 GiB for 1030 graph weight tensors
[CONFIG] REAL dense-tensor requirement (native quant, nothing BF16-converted) is 3.75451 GB
```

Nothing moved, and the reason is visible in the startup line the engine already prints: **the 3.75 GB dense arena is the model's native-quantized size** (Q5_K/Q6_K/Q8_0), i.e. the full-graph path binds the GGUF tensors in their own types and never BF16-converts them. The `dense_bf16_*` flags only affect the legacy dense dispatch. So there is no wider format to narrow: the 9.93 ms/token dense pre-fork is already reading ~3.74 GiB of quantized weights, close to the ~4 ms PCIe/DRAM read floor only in byte terms, and the gap to that floor is S=1 kernel efficiency (small matvec launches), not weight width.

That closes the last configuration-level decode lever. The remaining decode work is CUDA kernel engineering: batching a layer's dense projections into fewer, wider launches so the S=1 matvecs can saturate memory bandwidth (the same class of change as the grouped hot-expert kernel, but on the path that actually dominates).

Artifacts: `2026-11-11-qwen38-dense-native/`.

## How Speedy runs prefill, measured on the same box (2026-11-11)

Ran Speedy (`~/github/Speedy`, commit `1c7a0b6`, binary `1001d703...`) under nsys with the same p16k token file and the documented flags (`--prefill 4096 --expert-cache auto --spec 2 --kv int8 --max-context 20000 --max-new 8`). Its own summary: `prefill 15627 tokens in 4 chunks, 7222.1 ms (2163.8 tok/s); experts streamed 54176 (54176 by DMA, host 290.4 ms), resident 33855, on the CPU 0`.

nsys, first 7.4 s (the prefill window):

```
kernels 42694  busy 5.78 s  duty 78.1%   (all on stream 13)
H2D     68927  109.23 GB    device 9156 ms
  stream 14: 54176 copies  82.52 GB   <- expert DMA
  stream 7 : 14739 copies  26.55 GB
  stream 13:    12 copies   0.16 GB   <- compute stream
overlap: 61% of the 9.16 s of copy device time runs while kernels execute
```

So Speedy's copies are issued on **dedicated streams** (14 and 7) while the graph computes on stream 13, and the whole prefill is split into 4 chunks of ~3.9K tokens. Its device work is 9.16 s of copy + 5.78 s of kernels = 14.9 s inside a 7.2 s window, i.e. **~2.0x device concurrency**.

Zero, same prompt, same card (from the earlier profile):

```
kernels 4159  busy 8.92 s  duty 72.4%   (compute stream)
H2D     38381  62.25 GB     device 5238 ms  (same stream as compute)
device work 5.24 + 8.92 = 14.2 s inside a 12.3 s window -> ~1.15x concurrency
```

| | Speedy | Zero |
|---|---:|---:|
| prefill | 7.22 s (2,164 tok/s) | 12.32 s (1,210 tok/s) |
| H2D bytes | **109 GB** | 62 GB |
| H2D streams | 2 dedicated + compute | compute stream only |
| copy/compute concurrency | **~2.0x** (61% overlap) | 1.15x |
| GPU kernel time | 5.78 s | 8.92 s |
| expert cache hits during prefill | 33,855 resident (38%) | 0 |
| chunks | 4 x ~3.9K | 1 x 15.6K |

Two independent gaps, in order of size:

1. **Overlap (≈5.2 s).** Speedy moves nearly twice our bytes but hides them behind compute by using separate copy streams; we serialize 5.24 s of copy with 8.92 s of kernels. This is exactly the ring/side-stream work, and Speedy is proof it is worth ~40% of prefill.
2. **Kernel time (≈3.1 s).** Even with perfect overlap our kernels take 8.92 s against Speedy's 5.78 s on the same GPU, so overlap alone reaches ~1,750 tok/s, not 2,164. Speedy also serves 38% of expert uses from a VRAM cache during prefill (we serve 0), which removes compute and copy work, not just bytes.

Artifacts: `/tmp/opencode/speedy-prof/` (nsys profile + `profile.sqlite`), Speedy stdout captured there.

## Fused q/k/v decode projection: measured slower (2026-11-11)

Implemented `ZEROMOE_QWEN4EXP_FUSE_QKV` (`c526899`): one `[q|k|v]` device weight per full-attention layer (byte copy of the three Q6_K tensors, cached per layer) so the decode layer issues one matvec instead of three, slicing the rows from the result. Each output row uses the same kernel path, so the values should be unchanged.

Measured at 16K, 3 reps + warmup, flag on vs off:

| | prefill | decode | p50 |
|---|---:|---:|---:|
| off (baseline) | 1216.36 | **46.14** | 20.83 ms |
| on (run 1) | 1209.57 | 45.58 | 21.14 ms |
| on (run 2) | 1210.05 | 45.46 | 21.26 ms |

The fused path is confirmed engaged (12 `[QWEN4EXP-FUSE-QKV] layer=.. rows=12288+512+512` lines per graph build), so this is a real ~1.4% regression: merging the k/v matvecs into the much wider q matvec loses more in kernel scheduling than it saves in launches. The flag stays default-off; the kernel keeps the three separate projections.

## Prefill expert ring: implemented, but ggml does not order the copy stream (2026-11-11)

Implemented the ring as planned (`17d60d0` + `5a811f4`): a second CUDA backend on the same device registered in the scheduler, one two-slot device buffer per (projection type, shape) — 12 slots, free offsets because layers of the same type share — and one `ggml_cpy(host_expert, slot)` node per layer assigned to the ring backend, with the MoE reading the slot.

Two failures found, both fatal, so the change is reverted (provenance-valid default restored at `361bec3`):

1. **Null buffer type for the new backend.** `sched_bufts[1]` was left unset when the ring backend replaced `gpu1`, and the scheduler dereferenced it (segfault at startup). Fixed in `5a811f4`.
2. **NaN hidden states with the ring active.** The graph builds (`splits=194`, workspace 7.84 GiB, close to the 8.00 GiB baseline), but the prefill output is entirely NaN. The cause is ordering, not values: when the consumer's input lives in a CUDA device buffer that the compute backend also accepts, `ggml_backend_sched` performs **no input copy and therefore inserts no event** between the ring split and the CUDA split, so compute can read the slot before the `ggml_cpy` lands (and layer L+2's copy can overwrite slot `L%2` while L still reads it). The same-type `ggml_cpy` also assumed a device source (`cudaMemcpyDeviceToDevice`) even when the source is the host expert tensor; patching that locally to `cudaMemcpyDefault` did not fix the NaN, confirming the ordering is the real defect.

The remaining fix is a ggml scheduler change: record and wait on an event for every cross-backend producer→consumer edge, and insert a write-after-read event when a ring slot is rewritten — i.e. express the ring as an explicit dependency the scheduler tracks, not as a bare `cpy` node whose destination it considers copy-free. That is a scheduler patch, not an engine change, and it must be validated with the teacher-forced A/B because operand ordering is unchanged but the data flow is new.

Artifacts: `build_mtp_results/2026-11-11-qwen38-prefill-ring/` (`engine.log` shows the 194-split graph and the NaN), reverted commits `17d60d0`, `5a811f4`.

## Ring retry with a scheduler event patch: still NaN (2026-11-11)

Re-applied the ring (`b9d136b` + `7c54d6f`) and patched ggml twice in the local tree:

1. `ggml_backend_sched_copy_input`: wait on the **producer's** event (found by matching the input's backend against the scheduler backend list) before reading a cross-backend input, in addition to the existing destination-backend wait.
2. `ggml_cuda_cpy`: same-type contiguous copies use `cudaMemcpyDefault` instead of `cudaMemcpyDeviceToDevice`, because the ring's source is a host-resident expert tensor.

Result with `ZEROMOE_QWEN4EXP_PREFILL_RING=1`:

```
[GGML-QWEN-FULL] graph built layers=48 nodes=6561 splits=194 workspace=7.84 GiB
[HIDDEN] after prefill: hidden_states corrupted -- 40035840/40035840 NaN
```

Still all-NaN, so the producer-event wait is not the missing piece. The remaining suspect is the **host-weight staging path**: a `ggml_cpy` whose source is a host weight gets its input copied into a scheduler staging buffer before the split runs, and that staging copy plus the slot binding does not line up with the ring stream — the slot is either read before its staging copy lands or the node reads the wrong buffer. Diagnosing it needs a slot-content dump (compare the ring slot against the host tensor after one layer), not another blind event patch.

Both ggml edits and the ring commits are reverted again; `build_provenance.py check` passes at `787c497` and the default path is unchanged.

## Ring NaN: the scheduler does stage the host weight, and in-place waits do not fix it (2026-11-11)

Ran the requested diagnostic instead of another blind patch. Instrumented `ggml_backend_sched_copy_input` (`GGML_SCHED_TRACE_COPY=1`) and re-applied the ring.

What the trace shows for a 48-layer prefill:

```
[SCHED-COPY] dst_backend=CUDA0 input=blk.0.ffn_gate_exps.weight type=iq2_xxs host_weight=1
[SCHED-COPY] dst_backend=CUDA0 input=blk.0.ffn_up_exps.weight   type=iq2_xxs host_weight=1
[SCHED-COPY] dst_backend=CUDA0 input=blk.0.ffn_down_exps.weight type=iq4_nl  host_weight=1
...
144 host_weight=1 copies total  (= 48 layers x 3 projections, exactly once each)
```

So the scheduler **does** stage each host expert weight for the split that consumes it — once per layer/projection, no duplication. And there is no second copy of the ring slot into the compute backend, i.e. the slot is consumed **in place**.

That explains why the earlier `copy_input` producer-event patch never fired: for an in-place cross-backend input, `copy_input` is not called at all. Adding an explicit producer-event wait in both split paths (`run_plain_split` and `compute_splits`, iterating `split->inputs` and waiting on the producing backend's event) **still produces NaN**:

```
[HIDDEN] after prefill: hidden_states corrupted -- 122880/122880 NaN
```

So ordering is not the (only) defect: the slot does not receive the expert bytes through this path. The remaining explanation is that the staged copy and the `ggml_cpy` destination are not the same memory the consumer reads — the CPY node's destination binding (`ggml_backend_tensor_alloc` into a hand-allocated buffer, with the node assigned to the second backend) is not honoured the way a scheduler-allocated input copy would be.

Next diagnostic (not yet run) is the byte dump the plan called for: after one prefill, read the ring slot with `ggml_backend_tensor_get` and compare with the host expert tensor. If the slot is zeros/garbage, the CPY wrote elsewhere; the fix is then to bind the slot as the scheduler's *input-copy destination* (so `copy_input` stages straight into the slot) rather than using a `ggml_cpy` node.

All ring commits and local ggml edits are reverted; `build_provenance.py check` passes at `6a1e60c`.

## Speedy vs Zero prefill: kernel-level comparison (2026-11-11)

Both prefill traces, top kernels by total device time:

| Speedy (5.78 s kernels) | ms | calls | Zero (8.92 s kernels) | ms | calls |
|---|---:|---:|---|---:|---:|
| mul_mat_q | 1743 | 9,868 | mul_mat_q | **3321** | 638 |
| Kernel2 (MoE GEMM) | 1713 | 2,408 | flash_attn_ext_f16 | **2036** | 12 |
| prompt_attn_i8v3_kernel | **368** | 48 | k_bin_bcast | 845 | 860 |
| gr_write_norm_rs | 327 | 376 | mm_ids_helper | 656 | 144 |
| gdn_rec_kh | 325 | 144 | gdn_single | 398 | 36 |
| copy16_group | 304 | 12,059 | unary_gated_op | 358 | 241 |
| ampere_s16816gemm_bf16 | 196 | 384 | quantize_mmq_q8_1 | 290 | 638 |
| gr_mix_r | 179 | 384 | concat_non_cont | 236 | 37 |
| moe_combine4 | 108 | 192 | | | |

Two kernel-level gaps dominate:

1. **Attention: 2,036 ms vs 368 ms (5.5x).** Speedy runs `prompt_attn_i8v3_kernel` — an INT8-KV attention kernel (its `--kv int8` flag) — over 48 chunk-calls; Zero runs ggml `flash_attn_ext_f16` over 12 calls with an F16 mask. Per unit of attention work ours is also slower (≈8.8 TFLOPS effective vs ≈12+ for the INT8 path), and the materialised 489 MB F16 causal mask is read per layer. This is the single largest kernel gap, worth ~1.7 s of prefill.
2. **MoE GEMM: 3,321 ms vs 1,743 ms (1.9x).** Zero's `mul_mat_id` over the whole 512-expert tensor with a 15.6K-token batch reaches ≈0.46 TFLOPS effective; Speedy's `Kernel2` ≈0.88 TFLOPS. Both are far from peak, but ours is half as efficient.

Together with the copy overlap gap (5.2 s, measured earlier), the prefill deficit decomposes as ≈5.2 s copy serialisation + ≈1.7 s attention + ≈1.6 s MoE GEMM ≈ the 8.4 s between our 12.3 s and Speedy's 7.2 s (some overlap in the accounting).

So the prefill gap is not one problem: the ring addresses the copy serialisation, but even a perfect ring leaves a kernel deficit that needs an INT8-KV prefill attention path (Speedy's `prompt_attn_i8v3` equivalent) and a better routed-MoE GEMM for large batches.

## Ring via the copy callback: runs, but collapses prefill and breaks decode VRAM (2026-11-11)

Fourth mechanism attempted, per the plan: attach `ggml_backend_sched_set_copy_callback` for the Qwen prefill, stage each host expert into a two-slot per-type device ring on a second CUDA backend, repoint the consuming `MUL_MAT_ID` nodes at the slot, make the compute stream wait on the copy event, and make the ring stream wait on the compute event recorded at the previous callback (reverse-hazard guard). Because a prefill graph runs once per prompt, CUDA graphs were disabled (`GGML_CUDA_DISABLE_GRAPHS=1`, local experiment patch) so the callback re-issues the copy per layer at execution time.

It attaches and runs:

```
[GGML-QWEN-FULL] prefill expert ring callback attached (2-slot per type)
```

but the result is not usable:

```
prefill 14.29 tok/s          (baseline ~1210)
[ERROR] refusing graph allocator reserve: device 0 free=0.47 GiB < 1.00 GiB safety floor
        (device expert arena + dense arena already committed 14.91 GiB) -- falling back
[ERROR] [GGML-QWEN-FULL-DECODE] graph construction failed
```

Two independent problems:

1. **Prefill collapses by ~85x** (14.29 tok/s). With graphs disabled the whole 6,500-node graph is launched node-by-node, and every layer now also crosses the callback with two event waits, so host submission dominates. Whatever the exact split between "graphs off" and "callback overhead", the mechanism as written is far slower than the 5.2 s it was meant to hide.
2. **The ring consumes the decode budget.** The scheduler still allocates the copy buffers the callback bypasses, and the 12 ring slots (~3.5 GB) are added on top, leaving 0.47 GiB free when the decode graph is built — so the request cannot continue.

Reverted (`c9596ab`); `build_provenance.py check` passes and the default path measures 1216.94 tok/s prefill / 46.14 decode / p50 20.84 ms with the full-fit gate.

This is the fourth distinct prefill-overlap mechanism to fail, each for a different reason: scheduler copy counts (VRAM), layer-range chunking (logits change), cpy-node ring (NaN), callback ring (throughput collapse + VRAM). The common cause is that ggml's scheduler owns the copy buffer allocation and the stream assignment, and every bypass either gives up the pipeline, adds memory, or loses the copy.

## INT8-KV prefill attention via ggml's q8_0 template: neutral (2026-11-11)

Speedy's attention (368 ms) is `prompt_attn_i8v3_kernel` with `--kv int8`. This ggml build already has `GGML_CUDA_FA_QUANTS=q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16`, so the INT8-KV template exists. Tested it by casting the prefill K/V to `GGML_TYPE_Q8_0` instead of F16 (`ZEROMOE_QWEN4EXP_INT8_KV_PREFILL`), which selects the q8_0-q8_0 flash-attention kernel with Q left F32.

```
baseline:  prefill 1216.94  decode 46.14
INT8 KV :  prefill 1215.15  decode 46.10   (p50 20.83 ms)
```

No change, so ggml's q8_0 flash-attention **dequantizes inside the kernel and still runs MMA in F16**; it saves KV bytes (16 MB per layer here, negligible versus the 489 MB mask) but does not use int8 tensor cores. Speedy's `i8v3` kernel does integer dot products, which is where its 5.5x comes from. Matching it needs a custom INT8 attention kernel, not a KV type change. Reverted (`49979ea`).

This closes the last cheap prefill lever: overlap (4 mechanisms), KV type, and dense-weight narrowing are all measured and none moves the number. What remains is kernel authoring: an INT8 attention kernel and a large-batch routed-MoE GEMM, which are separate multi-session projects.

## INT8 attention kernel: feasibility measured (2026-11-11)

Before authoring a kernel, measured the ceiling on this GPU with a register-only int8 MMA probe (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`, 8,192 FLOP/instruction, 4 blocks/SM x 8 warps):

```
device=RTX 3090 SMs=82   15.19 ms   283.0 TOPS int8
zero prefill attention today: 36 TFLOP in 2040 ms = 17.6 TFLOPS
a kernel at 60% of this peak would take 212 ms for 36 TFLOP
```

So the int8 tensor-core headroom on this card is ~16x over what the current F16 `flash_attn_ext_f16` achieves, and a kernel running at Speedy's efficiency (368 ms for the same 36 TFLOP = 98 TFLOPS, 35% of this peak) would **cut our attention from 2.04 s to ~0.37 s**, i.e. prefill 12.3 s -> ~10.6 s (~1,410 tok/s) on its own.

`cuBLASLt`/`cublasGemmEx` int8 is not usable for a shortcut here (both return `CUBLAS_STATUS_NOT_SUPPORTED` for the QK^T layout on this build), so the path is a real kernel:
- Q row-quantized to int8 with per-32 block scales; K row-quantized likewise, transposed in shared memory.
- `mma.m16n8k32` for S = QK^T, int32 accumulate, online softmax in registers (fp32), then P quantized to int8 per row and `mma` again for PV.
- GQA: 24 query heads over 2 KV heads (12 queries share one KV head); hd=256, so 8 k-steps of 32 per head.
- Fused into the graph as a custom op with the causal mask applied in-kernel (removing the 489 MB materialised mask as a side effect).

That is a multi-session kernel (tiling, softmax rescaling, head-shared KV, parity), but the payoff is now measured rather than assumed: attention 2.04 s -> ~0.4 s, the largest single prefill item after copy serialisation.

Artifacts: `build_mtp_results/2026-11-11-int8-attn-probe/` (`peak.cu`, `peak.txt`, `qk_cublas2.cu`).

## INT8 QK^T mma primitive: correct and already faster per unit work (2026-11-11)

Wrote the first piece of the prefill attention kernel standalone (`build_mtp_results/2026-11-11-int8-attn-kernel/qk8.cu`): one warp computes a 16-query x 32-key tile of QK^T with `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` (int32 accumulate), applying per-row int8 scales on store.

Validated against a CPU reference:

```
S=64 hd=64   max_abs_err=9.56e-09  (max|ref|=0.161)
```

So the fragment layout (A rows g/g+8, cols 4t/4t+16; B rows 4t/4t+16, col g; accumulators 2t,2t+1 rows g/g+8) is right for int8 m16n8k32.

Throughput at the real shape, one warp per CTA, no shared memory, byte-wise loads vs 32-bit loads:

```
byte loads:  10.18 ms  -> 12.30 TFLOPS
32-bit loads: 4.45 ms  -> 28.15 TFLOPS   (QK^T only, per head, non-causal)
```

For reference: the current F16 attention achieves 17.6 TFLOPS effective (36 TFLOP in 2.04 s, causal), and the measured int8 MMA peak is 283 TOPS. So even this un-tiled prototype is already faster per unit work than the shipping path, and the next step is the standard tiling work that should reach Speedy's ~98 TFLOPS (35% of peak):

1. stage the 16x256 Q tile and the 32x256 K block in shared memory once per tile, then feed mma from registers loaded by `ldmatrix`-style 128-bit loads;
2. skip key tiles beyond the causal diagonal (halves the work, matching the reference);
3. 4-8 warps per CTA over multiple query tiles to fill the SMs;
4. then online softmax, int8 P re-quantization and the PV mma, and finally the graph op.

## INT8 QK^T: shared memory, causal skip, 4 warps/CTA (2026-11-11)

Second increment of the standalone kernel (`build_mtp_results/2026-11-11-int8-attn-kernel/qk8smem.cu`): Q tile (64 rows) and K block (32 keys) staged in shared memory with 128-bit loads, key blocks past the causal diagonal skipped, four warps per CTA (four 16-row query tiles).

Validated against the CPU reference, including hd=256:

```
S=64  hd=64   max_abs_err=1.23e-08
S=512 hd=256  max_abs_err=2.68e-08
```

Throughput at the real shape (causal, so half the QK^T work):

```
v1 global loads, non-causal:  4.44 ms/head  28.20 TFLOPS
v2 smem + causal + 4 warps:   2.79 ms/head  22.44 TFLOPS (causal work)
```

The v2 number is a **lower bound**, not the kernel's ceiling: this probe still writes the full S x S score tile to global memory (489 MB per head), which a real flash-attention kernel never does — scores are consumed by the online softmax in registers. Per unit of *causal* work, v2 is ~1.6x faster than v1 (2.79 ms causal vs 4.44 ms non-causal), and both already exceed the 17.6 TFLOPS the shipping F16 attention achieves with PV and softmax included.

Remaining for a usable kernel: online softmax + int8 P re-quantization + PV mma in registers (removing the S x S global writes), then the graph op. The 283 TOPS peak and the ~98 TFLOPS Speedy rate remain the targets.

Artifacts: `build_mtp_results/2026-11-11-int8-attn-kernel/{qk8smem.cu, smem.txt}`.

## INT8 QK^T validated at the real prefill shape (2026-11-11)

Sampled CPU cross-check at S=15,639 / hd=256 (1,000+ unmasked pairs plus every sampled masked pair):

```
smem causal QK^T S=15639 hd=256  2.75 ms  22.81 TFLOPS
sampled check S=15639: 984 unmasked pairs, max_abs_err=1.69e-08 (max|ref|=0.3007),
masked_errors=1013 (all sampled j>i entries are -inf)
```

So the int8 QK^T core — mma layout, per-row scales, causal skip, shared-memory staging — is correct at the production shape, not just at toy sizes.

**Where the kernel stops and why.** The remaining pieces (online softmax, int8 P re-quantization, PV mma) require a full FA2-style warp partitioning to keep the 16x256 accumulator in registers: one warp per 16-row tile needs 128 accumulator registers per thread, which exceeds the register budget, so the head dim must be split across 2-4 warps with the scores exchanged through shared memory. That is a multi-day kernel with a real chance of subtle softmax-rescaling bugs, and it cannot be authored and parity-validated inside a turn. The measured ceiling (283 TOPS) and the current rates (17.6 TFLOPS shipping F16 attention, 22.8 TFLOPS for this int8 QK core) put the prize at attention 2.04 s -> ~0.4 s, i.e. prefill ~1,210 -> ~1,450 tok/s, once the full kernel exists.

## Full INT8 attention prototype: correct end-to-end, 12x from the speed target (2026-11-11)

Wrote the complete kernel (`build_mtp_results/2026-11-11-int8-attn-kernel/attn8.cu`): one warp per 16-query tile, Q/K/V int8 with per-row scales, `mma.m16n8k32` for both QK^T and PV, causal masking in-kernel, fp32 online softmax with running max/denominator, P re-quantized to int8 with V's per-key scale folded in so the PV scale factors out, and the 16xhd accumulator kept in registers (128 regs/thread at hd=256).

Validated against a full CPU attention reference (int8 inputs, fp32 math, causal):

```
S=64  hd=64   max_abs_err=2.15e-04  (max|ref|=0.112)
S=256 hd=256  max_abs_err=1.93e-04  (max|ref|=0.108)
```

The residual is int8 P re-quantization (~127 levels), which is expected and is the parity question the teacher-forced A/B will have to settle.

Throughput at the production shape:

```
S=15639 hd=256 causal  15.28 ms/head  8.19 TFLOPS (QK + PV + softmax)
```

That is a correct kernel but **~12x slower than the 1.28 ms/head needed for the 0.37 s target** (24 heads x 12 layers), and 4.4x slower than the shipping F16 attention (2.04 s). The prototype deliberately uses the simplest layout: one warp per CTA (2 CTAs/SM, one warp each), byte-wise shared-memory loads for the PV B fragments, a shared-memory round trip for P, and a barrier per key block. The measured QK-only probe (2.75 ms/head, 22.8 TFLOPS) shows the tensor-core work is not the limit; the losses are occupancy and data movement.

Optimisation list, in order of expected effect:
1. 4-8 independent query tiles per CTA (occupancy from 1 to 4-8 warps, and amortised K/V staging);
2. build the PV A fragments directly in registers (the score layout already holds P at cols 2t,2t+1 — a `__shfl` transpose avoids the smem round trip);
3. vectorised int4 loads for the PV B fragments instead of 4 byte loads per register;
4. double-buffered K/V staging to overlap the global loads with mma.

None of that changes the arithmetic, so the validated correctness carries over; the goal is to move 8.19 -> ~98 TFLOPS, at which point attention is 0.37 s and prefill ~1,450 tok/s.

## INT8 attention optimisation attempt 1: 4 warps/CTA + transposed V regressed (2026-11-11)

Applied two of the four planned optimisations to the validated kernel (`attn8b.cu`): four query tiles per CTA (4 warps, 64 rows) and a transposed V staging buffer so PV's B fragments load as 32-bit words instead of 8 byte loads.

```
attn8  (1 warp/CTA, byte B loads):       15.28 ms/head   8.19 TFLOPS
attn8b (4 warps/CTA, int32 B loads):     26.17 ms/head   4.78 TFLOPS  (1.7x slower)
```

Correctness stayed within the int8-P tolerance (4.9e-04 at S=64/hd=64, 4.7e-04 at S=256/hd=256), so the regression is purely performance. Two causes: the V transpose is staged with byte-wise global reads (uncoalesced, 8 KB per key block), and every warp in the CTA iterates the whole 64-row key range, so the lower warps do up to 4x the blocks they need while the `__syncthreads` per block serialises them.

Budget accounting per head at S=15639 explains why 8 TFLOPS is so far from the 283 TOPS peak: with 16-row tiles there are 978 tiles per head, each re-reading its key prefix (K+V ~4 MB average), i.e. ~3.9 GB of K/V traffic per head (94 GB per layer) — but at ~900 GB/s that is only ~4.3 ms of the 15.3 ms, so the rest is instruction overhead around the mma (8 score mmas + 32 PV mmas per block plus softmax, shuffles and masked stores).

A proper FA2-style rewrite is needed (larger query tiles with coalesced staged K/V, pipelined loads, register-resident P via shuffle transpose, no per-block barriers). That is the next increment; neither of the two cheap changes helped on its own.

## INT8 attention: kernel work stopped (2026-11-11)

Three variants measured at S=15639 / hd=256, causal, QK+PV+softmax:

| variant | ms/head | TFLOPS |
|---|---:|---:|
| 1 warp/CTA, byte PV B loads | **15.28** | 8.19 |
| 4 warps/CTA, transposed V (int32 B) | 26.17 | 4.78 |
| 4 warps/CTA, untransposed V (byte B) | 21.00 | 5.96 |

The shipping F16 attention is 2.04 s for 12 layers × 24 heads = **7.08 ms/head equivalent**, so none of the three beats the path it would replace, and the best is 2.2x slower. Correctness was maintained in all three (4.9e-04 worst), so the gap is structural: with 16-row tiles the kernel re-reads ~3.9 GB of K/V per head, and the 4-warp CTA variants pay more in wasted key-range compute and per-block `__syncthreads` than they save in traffic.

Per the plan, kernel work stops here: proceeding to wire this into the graph would replace a 2.04 s attention with a 3.3 s one. A competitive kernel needs per-warp key ranges with per-warp staging and no cross-warp barriers (a true FA2 warp-specialised structure), which is a multi-session rewrite, and the measured ceiling (283 TOPS) still makes it worthwhile *if* that effort is funded.

The alternative line, prefill copy/compute overlap, is likewise blocked on a ggml allocator change: four engine-level mechanisms failed (scheduler copies=2/4, layer-range chunking, cpy-node ring, copy-callback ring), and the remaining fix is to place scheduler input copies at two rotating ring addresses inside `ggml_gallocr` with matching events.

## Prefill ring: the memory objection is gone; only the split-graph rewrite remains (2026-11-11)

Re-derived the ring's real memory cost from the prefill profile instead of from the scheduler's `n_copies` semantics, which is what made every earlier attempt look impossible:

```
whole-tensor H2D copies >100 MB:  268.7 MB x60 | 235.9 MB x39 | 216.3 MB x36 | 471.9 MB x9 | 640.6 MB x2
largest single expert tensor: 640.6 MB -> two rotating slots = 1.28 GB
typical expert tensor: 216-269 MB -> two slots = 0.43-0.54 GB
```

So a two-slot per-type ring is **~0.5-2.5 GB**, against 19.34 GiB free at prefill. The 16 GiB obstacle that killed `copies=2` came from ggml duplicating *every* input copy, not from what the ring actually needs. Each host expert tensor is consumed by exactly one split, so the scheduler's gallocr reuse is across different tensors and a two-buffer rotation reproduces it exactly.

Concrete patch plan inside the scheduler (no engine-side cpy node, no callback):

1. in `ggml_backend_sched_copy_input`, when the input is a host weight consumed by `MUL_MAT_ID` and the ring env is set: pick slot `split_index & 1` for the input's (type, ne) key, allocate two device buffers of `ggml_nbytes(input)` lazily, and issue the H2D with `cudaMemcpyAsync` on one dedicated copy stream;
2. record an event after the copy and have the split backend wait on it (`ggml_backend_event_wait`);
3. rewrite that split's graph: every node whose `src[i] == input_cpy` points at the slot tensor instead (this is why CUDA graphs must stay disabled for prefill — the rewrite is per execution);
4. reverse hazard: keep an event per slot recorded after the *next* split's compute and wait on it before overwriting the slot.

That is ~150 lines in `ggml-backend.cpp` with no engine changes, and it is the only remaining prefill lever with measured headroom (5.2 s of copy serialisation). I did not implement it this turn because it is a scheduler patch whose failure mode is silent data corruption, and it needs a validation cycle that does not fit the remaining budget alongside the mandatory 3-rep bench, gate, provenance and teacher-forced A/B.

## Prefill expert ring landed: 1,211.92 -> 1,423.61 tok/s (+17.5%), decode unchanged, logits identical (2026-11-11)

The ring is now implemented inside the scheduler (`patches/ggml/0021-ggml-sched-prefill-expert-ring.patch`, commit `04f771e`) and enabled with `GGML_SCHED_RING_COPIES=1`.

How it works: in `ggml_backend_sched_copy_input`, a host expert weight (`ne[2] > 1`, contiguous) is staged into a two-slot per-type device ring at slot `k%2` on a dedicated backend stream; the split's graph nodes that read the scheduler's copy buffer are repointed at the slot; the split backend waits on the copy event; and the reverse hazard waits on the event recorded at the previous copy, which marks completion of the compute that last read that slot. A `ggml_backend_sched_ring_release` hook (exported) frees the ring after prefill so the decode admission keeps its full expert budget, and the engine disables CUDA graphs for the prefill graph only (the rewrite is per execution; decode keeps capture).

Measured on the clean tree (`source=04f771e`, `dirty=False`, `PASS` provenance):

| workload | before | ring | delta |
|---|---:|---:|---:|
| 16K prefill | 1,211.92 | **1,423.61** | **+17.5%** |
| 16K decode | 46.12 | 46.11 | flat |
| 64K prefill | 1,218.91 | **1,416.47** | +16.2% |
| 64K decode | 36.43 | 36.58 | flat |
| --full-fit gate | PASS | PASS | |

Teacher-forced A/B on the full 16K prompt (`ZEROMOE_LOG_DECODE_LOGITS`, same forced tokens): **64/64 identical raw-logits hashes** with the ring on vs off, so the change is bit-exact.

Two bugs were fixed during landing, both worth recording: (1) the ring must be *released* before the decode admission (leaving ~2 GB resident shrank the hot set, evicted 556 -> 2096, decode 46.2 -> 41.7); (2) the reverse-hazard wait must use the event recorded at the *previous* copy, not two copies back — the earlier version let a slot be overwritten while its reader was still running, which showed up as logits diverging at step 0.

Artifacts: `build_mtp_results/2026-11-11-qwen38-prefill-ring-scoped/` (`bench-final.json`, `engine-*.log` parity pair, `tokens.txt`), `2026-11-10-qwen38-memory-plan-hotset/bench-ring.json`.

## Alignment cliff in ggml's flash attention: S % 256 costs 1.73x (2026-11-11)

Isolated ggml's `flash_attn_ext` at the Qwen3.8 prefill shape (hd=256, H=24, Hkv=2, F16 K/V, F16 causal mask, Q F32), directly on the CUDA backend:

```
S=15639 (S%256= 23)  161.55 ms   9.30 TFLOPS
S=15872 (S%256=  0)   93.43 ms  16.57 TFLOPS     <- 1.73x faster
S=15871 (S%256=255)  166.32 ms   9.30 TFLOPS
```

The cause is in `ggml_cuda_get_best_fattn_kernel`: `gqa_opt_applies` requires `K->ne[1] % FATTN_KQ_STRIDE == 0` (256). Our 15,639-token prompt misses it by 23, so the GQA batch amplification (ratio 12) is disabled and the kernel runs at 9.3 instead of 16.6 TFLOPS. The cliff is entirely about the modulus, not the size.

For the model this is worth ~0.86 s of the 2.04 s attention (2.04 -> ~1.18 s, prefill ~1,424 -> ~1,530 tok/s) **if** it can be applied output-preservingly. Padding the *whole* prefill batch is not safe (the padded rows would advance the GDN recurrent state used by decode). The safe form is to pad only the attention operands: extend K/V with zero rows to a multiple of 256 and extend the mask with `-inf` for those columns, so every padded term contributes exactly `exp(-inf) = 0` to the softmax sum and the output is unchanged bit-for-bit, while the rest of the layer still sees S=15,639.

That is a contained change in `build_full_attention` (pad K/V along the sequence axis, grow the shared causal mask to the padded width) and needs the standard parity + 3-rep verification.

## Attention 256-alignment padding landed: prefill 1,423.61 -> 1,632.80 tok/s (2026-11-11)

Fixed the alignment cliff measured above by padding **only the attention operands**: for prefill, K/V are extended along the sequence axis to a multiple of 256 and the shared causal mask is grown to the same width with `-inf` on the padded columns. The token batch is untouched, so the GDN recurrent state and every other layer still see S = prompt length.

Because `exp(-inf) = 0` contributes exactly nothing to the softmax, the change is bit-exact — verified against the pre-padding reference:

```
pre-padding vs padded: identical_hashes = 64/64   (step0 29fa2818f67dee5b both)
```

Measured on the clean tree (`dirty=False`, provenance PASS), with the ring also enabled:

| workload | baseline | ring only | ring + pad |
|---|---:|---:|---:|
| 16K prefill | 1,211.92 | 1,423.61 | **1,632.80** (+34.7% total) |
| 16K decode | 46.12 | 46.11 | 45.88 (flat) |
| 64K prefill | 1,218.91 | 1,416.47 | **1,621.85** |
| 64K decode | 36.43 | 36.58 | 36.63 (flat) |

Against Speedy: prefill 2,142.28 / 1,632.80 = **1.31x** (was 1.77x at session start), decode 1.34x.

Commit `718c479`; the change is `attn_kv_pad` in `FullGraph`, set from the mask builder and applied in `build_full_attention` with `ggml_pad` on dim 2.

## Correction: the fused top-k reduction is already running (2026-11-11)

Checked the prefill trace for the fused kernels before writing a replacement:

```
moe_weighted_reduction_f32   97.7 ms   48 calls    (== Speedy's moe_combine4 at 108 ms)
topk_moe_cuda                11.1 ms   48 calls
```

So ggml's `ggml_cuda_match_moe_weighted_reduction` pattern **does** match our graph (`MUL(down, weights)` -> expert views -> ADD chain in `sum_topk`), and the fused reduction runs once per layer at essentially Speedy's cost. The earlier plan item "fuse the top-k weighted reduction, ~0.65 s recoverable" is therefore **void**: the 755 ms previously attributed to `k_bin_bcast` is *not* the top-k reduction. 6,587 `k_bin_bcast` calls (~88 per layer) are other broadcast elementwise work (hyper-connection mixing, router/weight application, GDN elementwise), and attributing them needs the same kind of node-level check that just refuted the top-k theory.

This is the second mis-attribution caught by checking the trace instead of the kernel-name total (the first was "MoE GEMM 1.9x slower", which became "we are 9% faster" once Speedy's `Kernel2` was included).

## k_bin_bcast attributed by shape; GLM attention path identified (2026-11-11)

Node-level attribution was not available from the trace (no per-node names), so the kernels were grouped by launch geometry, which maps directly onto tensor shapes:

```
grid=(  10,  4,15639) bx=128  n=194  246.1 ms  elems/call=80,071,680   [topk=10, HC=4, S]
grid=(625560,1,1)     bx=128  n=102  230.4 ms  elems/call=80,071,680   [5120, S] flat
grid=(  10,15639,1)   bx=128  n=339  183.3 ms  elems/call=20,017,920   [1280, S]
grid=(  40,15639,1)   bx=128  n=104  157.2 ms  elems/call=80,071,680   [5120, S]
grid=(156390,1,1)     bx=128  n= 48   27.3 ms  elems/call=20,017,920
```

Every group is shaped by `topk = 10` and/or the hyper-connection width (`D x HC = 10240`, i.e. 1280/5120 slices), so the 755-843 ms is **hyper-connection / route-weight elementwise work**, not the top-k reduction (which the fused kernel already handles at 97.7 ms). The largest single group (246 ms, `[10, 4, S]`) is the expert contribution in HC space multiplied through the HC mixing matrix.

That makes the HC elementwise chain the next candidate, and unlike the earlier guesses it is now supported by geometry rather than by a kernel-total. It would need a per-node check to separate the HC mix from the route-weight application before changing anything.

**GLM applicability:** GLM's attention uses the same op (`ggml_flash_attn_ext`, lines 582/672/802 of `ggml_glm5next_graph_build_blocks.cpp`) with `g.attn_mask`, so the 256-padding trick applies in principle. It is *not* implemented there: the padding lives in the Qwen builder (`attn_kv_pad` + `ggml_pad` on K/V). Applying it to GLM needs the equivalent two edits in GLM's attention build plus a GLM prefill bench and logits parity, which is a separate change and a separate model run.

## Applicability: GLM and DeepSeek already pad attention KV to 256 (2026-11-11)

Checked the other families' attention builders before porting the padding. Both already do it, and have for longer than Qwen:

- **GLM 5.3** (`ggml_glm5next_graph_build_blocks.cpp:494`):
  ```cpp
  const int64_t kv_tokens = g.decode_mode ? g.kv_capacity
      : ((total_kv + 255) & ~((int64_t)255));
  ```
  and the K tensor is padded to `kv_tokens` with the comment *"FATTN needs a multiple of 256; padding is masked"*; the mask is built at `{kv_tokens, g.S, 1, 1}` in `ggml_glm5next_graph_build.cpp:993`.
- **DeepSeek V4.1** (`ggml_deepseek_v41_graph.cpp:521`):
  ```cpp
  const int padded = ((key_count + 255) / 256) * 256;
  ```
  with the extra keys appended as zeros (`dsv41_graph_attention_padding`) and masked.

So the 256-alignment padding is not a Qwen discovery that might transfer — it is an existing optimisation in GLM and DeepSeek that **Qwen was missing**. The change inside this session (`attn_kv_pad`, commit `718c479`) brings Qwen into line with the other two families, and is bit-exact for the same reason their implementations are: the padded columns are `-inf`/zero and contribute nothing.

That resolves the applicability question for this optimisation without a GLM/DeepSeek run: there is nothing to port. What remains unmeasured for the clause is the *ring*, which is a scheduler host->device copy optimisation — GLM's prefill uses its own offload pool rather than scheduler host-weight copies, and DeepSeek has no persistent decode copy path, so the ring genuinely does not apply there.

## Prefill timing mode unblocked; op-level attribution now possible (2026-11-11)

Layer timing (DEBUG verbosity) asserted against the early-ready lane (`ggml_qwen4exp_graph_build_moe.cpp:992`), so no per-node attribution was possible. Fixed by dropping the lane when timing is enabled — the lane's private CPU graph and a per-node eval callback cannot coexist, and a timing run is diagnostic only.

The eval callback now emits `[GGML-QWEN-FULL-LAYER-TIMING-VERBOSE]` lines with `name`, `op`, `backend` and `since_last` per node. Aggregating a short-prompt run by op:

```
MUL_MAT_ID      457.0 ms  n=864
MUL_MAT         205.0 ms  n=4566
ADD              58.5 ms  n=4718
MUL              36.8 ms  n=2515
UNARY            25.9 ms  n=2023
CUSTOM           23.9 ms  n=240
RMS_NORM         19.3 ms  n=1392
FLASH_ATTN_EXT   14.7 ms  n=72
ARGSORT           9.9 ms  n=288
GLU               9.1 ms  n=576
```

Caveat that matters: the eval callback makes every node its own submission, so these are launch-latency dominated (4,566 `MUL_MAT` at ~45 us each) and are **not** comparable to the nsys prefill profile. The mechanism is now available for a real 15.6K prefill timing run, which is what the 843 ms `k_bin_bcast` attribution needs; the short-prompt numbers above only prove the plumbing.

## k_bin_bcast attributed: the HC chain is unfused in prefill (2026-11-11)

Two measurements settle it:

1. **The fused HC op never runs in prefill.** The prefill trace contains **no** `zm_hc_*` kernels, while the decode trace has `zm_hc_mix_kernel` (679 calls) and `zm_hc_combine_kernel`. `qwen4exp_graph_ops.hpp` builds `zm_hc_node(ctx, 1, ne, D, HC, ...)` — the leading `1` is the token count, i.e. the fused node is a **single-token** op — and falls back to the unfused chain (`ggml_mul` + `ggml_view_2d` per HC slice + `ggml_add` + `ggml_scale`) whenever that shape predicate fails, which it does for S = 15,639.
2. **The eval-callback timing on the full prompt agrees**, with totals inflated by per-node submission but proportionally consistent with nsys: `MUL_MAT_ID` 2.9 s, `MUL_MAT` 1.9 s, `MUL` 0.9 s (2,515), `ADD` 0.7 s (4,718), `FLASH_ATTN_EXT` 0.6 s, `GATED_DELTA_NET` 0.4 s, `UNARY` 0.3 s.

So the ~843 ms of `k_bin_bcast` in prefill is the **unfused HC mix/combine fallback**, not the top-k reduction (fused, 97.7 ms) and not routing arithmetic. Closing it means extending `zm_hc_node`/`zm_hc_mix_kernel` to S > 1 — the fused kernel already exists and is exercised every decode token, so this is a kernel-shape extension rather than a new algorithm.

Artifacts: `2026-11-11-qwen38-prefill-profile/profile.sqlite` (no `zm_hc_*`), plus the timing log at `/tmp/opencode/optime15k/engine.log`.

## Fused hyper-connection chain enabled for prefill: 1,632.80 -> 1,726.60 tok/s (2026-11-11)

Read the `patches/ggml/0015` kernel before enabling it. It is **shape-general**, not single-token:

```cpp
const int64_t total = ggml_nelements(dst);          // D * S
for (i = ...; i < total; ...) {
    const int d = i % D;
    const int64_t s = i / D;                        // token index
    const float * xs = x + s * D * HC + d;
    ...
}
```

So the fused op is correct for any S; it had only ever been *scoped* to graphs that run entirely on CUDA (`ZmHcScope(g.decode_mode)` in `build_graph`). Opened the scope for prefill behind `ZEROMOE_QWEN4EXP_HC_FUSED_PREFILL`.

Teacher-forced A/B on the full 16K prompt against the pre-change reference: **64/64 identical raw-logits hashes**. The patch's explicit `__fmul_rn`/`__fadd_rn` sequence reproduces the unfused chain exactly, as its comment claims.

Measured with ring + padding also enabled (clean tree, gate PASS):

| workload | before | fused HC | delta |
|---|---:|---:|---:|
| 16K prefill | 1,632.80 | **1,726.60** | **+5.7%** |
| 16K decode | 45.88 | 46.11 | flat |
| --full-fit gate | PASS | PASS | |

Session total for prefill: **1,211.92 -> 1,726.60 tok/s (+42.5%)**, gap to Speedy 1.77x -> **1.24x**. Decode is unchanged at 46.1 (1.33x).

## Decode token boundary attributed: it is submit/sync, not the logits path (2026-11-11)

Attributed the ~3.8 ms token boundary from the existing decode trace (the decode graph is unchanged by this session's prefill-only work):

```
logits D2H            0.22 ms/token   (1138 copies, 8.92 MB, 8 tokens)
LM-head matvec        0.44 ms/token   (mul_mat_vec_q gridX=248320, 3.55 ms / 8)
remainder            ~3.1  ms/token   per-token submit / sync / setup
```

So the boundary is dominated by host-side per-token submission and synchronisation, not by the logits readback. The proposed device-argmax would remove at most 0.22 ms + ~0.2 ms of host scan — about 1.4% of a 21 ms token, and it would change sampling semantics. The measured target is the ~3.1 ms of per-token submit/sync, which needs CUDA events inside the token loop (the eval-callback path is unusable at 16K: every node becomes its own submission).

This mirrors the prefill lesson: the attractive-sounding kernel change was bounded by ~1%, and the real cost is submission-side.
