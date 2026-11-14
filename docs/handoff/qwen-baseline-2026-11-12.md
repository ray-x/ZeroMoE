# Qwen3.8-Flash-Next current baseline (2026-11-12)

> **2026-11-14 (newest, `qwen-launch-hiding` `6d309d6`, ready for merge).** Q2_0-expert artefact, one RTX 3090, 16K prompt:
> plain 60.7 tok/s, MTP 72.99 (64 tokens) / 81.76 (400 tokens), prefill 2,013-2,046; recipe in `docs/models/qwen38-flash.md`, numbers in
> `configs/bench/perf-baselines.md`, every experiment with its result and how to repeat it in
> `docs/experiments/qwen38-mtp-decode-experiments.md`. The experiment switches named in older notes are removed and the
> branch's ggml patches are consolidated (0019, 0020, host-node/0004).

Reproducible from this repo + one external model artefact. Measured on one
RTX 3090 (24 GB), Xeon W-2235 (6C/12T), CUDA 13.3 / driver 610.57.04,
provenance PASS `dirty=False`, `--full-fit` PASS.

## 1. Model artefact (required)

The routed-expert tensors are requantised IQ2_S/IQ2_XXS -> Q2_0, which is where
most of the decode win comes from (the original mix leaves 69% of expert weight on
an AVX2-only LUT kernel at 43.3 GMAC/s, versus 70.2 GMAC/s for Q2_0's VNNI kernel).

- Built artefact: `/data/sdb/qwen38-q2_0exps/` (62.6 GiB, 3 shards).
- Recipe and rationale: `docs/handoff/qwen-q2_0-expert-requant.md`.
- Type-list generator: `tools/make_expert_requant_types.py` (reproduces the exact
  1224-tensor list, 144 experts -> q2_0, that the artefact was built from).
- Numerics differ from stock UD-Q2_0: teacher-forced 64-step baseline
  step0 `0x62fed2738a43c623`
  (`build_mtp_results/2026-11-11-q2_0exps/hashes-q2_0exps.txt`).

If the artefact is rebuilt elsewhere, point `model_path` at the new directory; no
other change is needed.

## 2. Code state

- ZeroMoE: `acde95f` (this worktree `qwen-launch-hiding`), clean.
- ggml: base `8baabd53b77d1c48c6ef8d3b620436292f3f6231` + `patches/ggml` 0001-0020 + `patches/ggml-host-node`
  0001-0004, built with `scripts/build_ggml.sh`. The series was consolidated before merge (2026-11-14); older
  sections of this record use the previous numbers: old 0019 (F32-precision cuBLAS) + 0020 (quantized-to-F32 copy)
  + the CUDA part of 0021 (per-graph CUDA-graph toggle) are now **0019**; old 0022 (GQA window attention) is now
  **0020**; old 0021's scheduler part (prefill expert ring) + old host-node 0004 (launch-ahead) are now
  **host-node/0004**.
- Build: `python3 tools/build_provenance.py check --binary <build>/zeromoe --repo .`

## 3. Configurations

Two workloads are reported. Every number below names its config explicitly because
the hot-set optimum differs between plain decode and MTP.

| workload | config file | `qwen4exp_option_b_global_top_k` |
|---|---|---|
| 16K, plain | `configs/bench/qwen38-flash-q2_0exps-plain.toml` | 11,000 |
| 16K, MTP | `configs/bench/qwen38-flash-q2_0exps-mtp.toml` | 10,000 |
| 29-token, MTP | MTP config with `context_size = 1536`, `spec_draft_n_max = 2`, K = 13,000 | 13,000 |

The 16K hot sets are pinned just below the decode-graph admission budget: at
K=12,000 the admission trims 1,120 experts (`selected=11475 evicted=1120`) and
both throughput and draft acceptance move, so MTP uses 10,000 (evicted=0) and plain
uses 11,000 (measured fastest at 5 reps).

## 4. Commands

```bash
CUDA_VISIBLE_DEVICES=0 scripts/run_capped.sh -- <build>/zeromoe bench \
    --config configs/bench/qwen38-flash-q2_0exps-{plain,mtp}.toml \
    --bench-prompt <15.6K prompt> --bench-ngen 64 --bench-reps 5 --bench-warmup 1 \
    --bench-out <out>.json
```

The prefill expert ring and the fused hyper-connection prefill op are defaults since the merge cleanup
(2026-11-14). Earlier sections ran them with `GGML_SCHED_RING_COPIES=1 ZEROMOE_QWEN4EXP_HC_FUSED_PREFILL=1`;
those variables, `ZM_FA_WINDOW_OFF` and the other experiment switches named in this record are removed
(`docs/experiments/qwen38-mtp-decode-experiments.md` lists what each one measured).

## 5. Baseline

### 16K workload (15,639-token prompt, 64 generated, 5 reps + warmup)

| metric | value | config |
|---|---:|---|
| **prefill** | **2,086.49** (2076.46-2100.80) | plain, K=11,000 |
| prefill (draft resident) | 2,043.37 (2037.55-2057.90) | MTP, K=10,000 |
| **plain decode** | **60.36** (60.32-60.55), every rep >60 | plain, K=11,000 |
| **MTP decode** | **66.25** (65.23-66.50, 3 reps) | MTP, K=10,000, k=2 |

### 29-token workload (palindrome prompt, 463 generated, 3 reps + warmup)

| metric | value |
|---|---:|
| **plain decode** | 59.12 (58.54-59.75) |
| **MTP decode** | **93.24** (77.61-94.77), acceptance 82.2%, k=2 |
| MTP decode, k=3 | 88.46, acceptance 69.5% |

The historical record for this same prompt was 83.0 tok/s at 79.3% acceptance, so
this is +12% on the workload that record was taken on.

## 6. Same-prompt comparison against Speedy (29-token palindrome, 463 tokens)

Speedy numbers are the archived runs in
`build_mtp_results/2026-11-11-same-prompt-compare/` (identical token ids, same
GPU). Speedy's plain run passed zero `--mtp` flags (1/63 drafts accepted, 1.02
tokens/round); with `--mtp /home/ray/Projects/Strata-data/mtp/rt` it reaches the
MTP row.

| engine | plain decode | MTP decode | MTP speed-up |
|---|---:|---:|---:|
| Speedy | **69.65** | **93.49** | 1.34x |
| ZeroMoE now | 59.12 | **93.24** | **1.58x** |

At the short prompt **MTP is level with Speedy** (93.24 vs 93.49, -0.3%): our
draft path is actually more efficient per token (1.58x over plain vs Speedy's
1.34x), but our plain decode is 15% slower, so we start from behind.

At 16K the picture inverts:

| engine | plain decode | MTP decode |
|---|---:|---:|
| Speedy (15.6K) | 61.39 | **93.21** |
| ZeroMoE (15.6K) | 60.36 | 66.25 |

Plain is level (60.36 vs 61.39, -1.7%), and the entire remaining gap is the MTP
verify window at long context: Speedy keeps 1.52x there, we keep 1.10x. That is
the attention cost of verifying 3 tokens against a 16K KV; patch 0022 already cut
per-layer window attention from 0.71 to ~0.28 ms, and what is left is bounded by
the remaining per-window attention plus the cold-expert work.

## 7. Known non-reproducibility and how it is handled

- Decode figures move with the admission: always record `selected=/evicted=` next
  to a rate (grep `hotset admission` in the run log). An eviction moves experts
  between the GPU and CPU branches, which changes both speed and acceptance.
- Free generation is not bit-reproducible at the tail; only teacher-forced hashes
  are authoritative gates.
- Run-to-run spread at 16K is +-1.5% on 5 reps; the short-prompt MTP spread is
  wider (77.6-94.8 over 3 reps) because one rep can hit the draft catch-up.

## 8. Why Speedy's published table is not a same-hardware comparison

Speedy's `docs/BENCHMARKS.md` reference machine is an **RTX 3080 10 GB with a
Threadripper PRO 5975WX (32 cores, 8-channel DDR4-3200, 128 GB)**. This box is an
RTX 3090 with a **Xeon W-2235 (6 cores/12 threads, dual-channel DDR4)** whose
measured achievable host read bandwidth is **59.7 GB/s**. ZeroMoE's cold-expert
path is host-memory-bound, so the published 2,824 prefill / 152 decode at 200K is
not comparable with anything measured here.

Same hardware, same model, same prompt (Speedy runs recorded on this box in
`build_mtp_results/2026-11-11-same-prompt-compare/`):

| workload | engine | plain | MTP | MTP speed-up | tokens/round | ms/round |
|---|---|---:|---:|---:|---:|---:|
| 29-token, 463 gen | Speedy | 69.65 | 93.49 | 1.34x | 1.70 | ~18 |
| 29-token, 463 gen | ZeroMoE | 59.12 | **93.24** | **1.58x** | 2.46 | ~17 (k=2) |
| 15.6K, 64 gen | Speedy | 61.39 | 93.21 | 1.52x | 1.70 | 18.2 |
| 15.6K, 64 gen | ZeroMoE | 60.36 | 66.25 | 1.10x | 2.46 | 37.1 |

So on identical hardware: at the short prompt our MTP is level with Speedy
(93.24 vs 93.49); at 16K our plain decode is level (60.36 vs 61.39) but our MTP
verify round costs 2x Speedy's (37.1 vs 18.2 ms) even though it emits more tokens
per round (2.46 vs 1.70).

That is the one remaining same-hardware gap: the cost of a verify round at long
context. Speedy's round is nearly free per token because its expert tier is
adaptive/profiled and its KV is int8; ours is `hot + cold` per token against a
16K F16 cache. Closing it is expert-tier and KV work, not drafting (the draft is
8% of our cycle) and not the window attention (patch 0022 already took +8.3%).

## 9. Correction: the host bandwidth figure and what actually limits decode

An earlier note in this session said the box's achievable host read bandwidth is
59.7 GB/s and implied the cold-expert path was bandwidth-bound. The measurement is
right, the inference was not.

Measured again with a corrected harness (4 GiB buffers, `OMP_PROC_BIND=spread`,
best of 3, 2 GiB per buffer):

| threads | copy (r+w) | read |
|---:|---:|---:|
| 6 | 43.47 GB/s | 45.02 GB/s |
| 10 | 43.36 GB/s | 59.49 GB/s |
| 12 | 43.17 GB/s | 60.16 GB/s |

Why ~60 and not ~100: EDAC reports **8 x 16 GiB DIMMs (2 controllers x 4 DIMMs)**,
i.e. **2 DIMMs per channel**. Cascade Lake-W runs DDR4-2933 at 1 DIMM/channel and
**2666 at 2 DIMMs/channel** (the W-2235 also caps at 2933), so DDR4-3200 parts run
at ~2666: theoretical 4 ch x 8 B x 2666 = **85.3 GB/s**, measured 60.2 = 71 %,
which is normal for a read stream on this part. Not a misconfiguration.

The cold-expert path is **compute**-bound, not bandwidth-bound: Q2_0 at
70.2 GMAC/s with 0.28 B/param is only **~19.6 GB/s** of weight traffic, one third
of what the memory delivers. This is why the VNNI rewrite of the other 2-bit type
(IQ2_S) gained only 4 % and why the requantisation to Q2_0 (43.3 -> 70.2 GMAC/s)
was the real win. More RAM bandwidth would not move decode; a faster 2-bit dot
would.

For reference, Speedy's published table is from an 8-channel Threadripper PRO
5975WX with 32 cores; this box is 6 cores / 4 channels, which is the same
difference seen at every CPU-side stage.

## 10. Where the 2-3x versus Speedy actually comes from

Two different comparisons are being conflated. The published Speedy table
(2,824 prefill / 152 decode on one 3080; 4,151 / 187 on two) is measured on
Speedy's reference box: **Threadripper PRO 5975WX, 32 cores, 8-channel DDR4-3200
(~205 GB/s theoretical, 128 GB)**. This box is **Xeon W-2235, 6 cores,
4-channel at ~2666 (~85 GB/s theoretical, measured 60 GB/s read)**.

The control that separates engine from machine is the *same engine on our box*:

| same model, our 3090 + Xeon | Speedy on this box | ZeroMoE on this box | ratio |
|---|---:|---:|---:|
| plain decode, 15.6K | 61.39 | 60.36 | 1.02x |
| MTP decode, 15.6K | 93.21 | 63.6 | 1.47x |
| plain decode, 29-token | 69.65 | 59.12 | 1.18x |
| MTP decode, 29-token | 93.49 | 93.24 | 1.00x |

Speedy on its own reference box does 152 plain at 60K on one 3080; the same engine
on this box does 61.39. **That 2.5x is the host machine, not the framework** - the
cold-expert path is host-bound and their host has 2.4x the memory bandwidth and 5x
the cores. Against that control, ZeroMoE and Speedy are level on plain decode
(60.36 vs 61.39) and level on MTP at short context (93.24 vs 93.49).

### The one real framework gap: the 16K verify round

| | Speedy (this box, 15.6K) | ZeroMoE (this box, 16K) |
|---|---:|---:|
| ms per round | 17.2 | 36.4 |
| tokens per round | 1.60 | 2.31 |
| ms per token | 10.75 | 15.75 |
| cold cost | rings 9.57 + pool 6.77 (gate/up 3.9, down 1.75) | CPU cold 12.38 |
| CPU experts per layer | 1.36 distinct | 5.1 per window (1.7/token) |

Speedy streams cold experts from pinned host RAM to the GPU over PCIe rings and
computes them there, pipelined across layers ("wait for rings" is that transfer);
its CPU-side pool work is 5.7 ms/round. We compute cold experts on the CPU in the
early-ready lane, serialised per layer, 12.38 ms/round, and our hot set covers 41%
of experts where theirs covers ~99% of the *routing* (1.36 cold per layer).

That difference - GPU compute of streamed experts + cross-layer pipelining vs
per-layer CPU compute - is the whole remaining gap at long context, and it is
architectural, not a tuning knob.

An attempt to improve the window attention further (one block per KV head serving
all window columns, to fetch the KV once instead of once per column) regressed to
40.06 tok/s and was reverted; the shipped single-column kernel (0.28 ms/layer)
remains. Current verified state after the revert: 16K MTP 63.63 tok/s.

## 11. Final verified matrix (2026-11-12, commit 1ca53d3 + patch 0022)

Applied ggml tree byte-identical to the committed patch; provenance PASS
`dirty=False`; `--full-fit` PASS.

| workload | mode | K | reps | prefill | decode | every rep >60 |
|---|---|---:|---:|---:|---:|---|
| 16K (15,639 tok) | plain | 11,000 | 5 | **2,086.49** | **60.36** (60.32-60.55) | yes |
| 16K | MTP k=2 | 10,000 | 3 | 2,051.61 | **67.13** (66.76-67.63) | yes |
| 29-token | plain | 11,000 | 3 | n/a | **62.82** (62.72-63.04) | yes |
| 29-token | MTP k=2 | 13,000 | 3 | n/a | **92.92** (91.59-95.81) | yes |

Two earlier numbers in this document are superseded by noise, not by a change:
the 29-token plain figure of 59.12 was a single-run outlier (three reps now give
62.72-63.04), and the MTP-ceiling discussion above assumed the pre-draft-sweep
configuration.

Rejected experiments this round, with their measurements:

| change | result | why rejected |
|---|---|---|
| window attention: one block per KV head serving all columns | 40.06 tok/s (vs 63.6) | 12 heads x 4 columns of accumulators spill registers; the KV-fetch-once win is smaller than the occupancy loss |
| window attention with n_q >= 1 (also serve plain decode) | 49.09 tok/s (vs 60.36) | one column cannot amortise the per-position register work; ggml's path is better at S=1 |

Both were reverted; the applied ggml equals the committed patch (verified byte for
byte).

## 12. 29-token MTP: stable 94.30, and why 100 is 5.7% away

5 reps + warmup at K=13,000 (clamped to 11,739, `evicted=172`), k=2, 82.2% draft
acceptance, 175 cycles:

| | value |
|---|---:|
| MTP decode | **94.30** (91.16-95.18) |
| ms/cycle | 28.06 |
| tokens/cycle | 2.646 |

Cycle budget at this workload: **cold CPU experts 10.50 ms/window** (241 experts,
286 slots over 48 layers), draft ~3.0 ms (2 x ~1.5), the rest window/attention/hc.
100 tok/s needs 26.46 ms/cycle, i.e. **-1.6 ms (-5.7%)**.

Pin sweep at this workload (3 reps each): K=10,500 -> 93.36, K=11,500 -> 89.73,
K=13,000 -> **94.30** (5 reps). 13,000 (the clamp) is the best point.

Neither remaining term has headroom without changing the execution model:
the cold dot is at the Q2_0 VNNI kernel ceiling (70.2 GMAC/s; the IQ2_S VNNI
rewrite measured +4%), and the draft step is a one-token NextN pass whose cost is
its output-head matmul. Closing 5.7% therefore means moving cold-expert execution
to the GPU with a streaming pipeline (Speedy's model: 17.2 ms/round vs our 28.1 at
this workload's cycle), which is a redesign rather than a tuning change.

## 13. GPU-side cold-expert assist measured: regression, not a config flip

The repo already has a cold-expert GPU assist (`qwen4exp_cold_gpu_assist_slots`,
added in `7490596`), which is exactly the "stream cold experts to the GPU" idea in
miniature. Benchmarked against the CPU lane at 16K, 3 reps + warmup, K=11,000:

| plain decode 16K | slots | decode |
|---|---:|---:|
| CPU lane (current) | 0 | **60.36** (60.32-60.55) |
| GPU assist | 8 | **54.16** (52.75-54.23) |

Two reasons it loses here: the assist slots are charged against the decoder's VRAM
budget (fewer resident hot experts), and the feature is gated to `n_tok == 1` in
`early_ready_lane.hpp` (``if (n_tok == 1 && expert_planes && n_owned > 1 ...)``), so
the verify window - the case that actually needs it at 16K - never engages it.

So the Speedy-style pipeline is not reachable by turning this knob on: it needs a
real streaming implementation (host->device rings for cold experts, GPU compute,
pipelined across layers) rather than the existing per-expert assist, which trades
away more residency than the offload returns.

That is the state of the gap: 29-token MTP 94.30 (needs -5.7%), 16K MTP 67.13
(needs -33%), both limited by per-token cold-expert execution that the current CPU
lane and the existing GPU assist cannot improve further.

## 14. The streaming premise is wrong: we are 5x cheaper per cold expert than Speedy

Recomputing from measured numbers rather than assuming:

| | Speedy (this box, 15.6K) | ZeroMoE (this box, 16K) |
|---|---:|---:|
| cold experts per round | ~65 (1.36/layer) | 241 per 3-token window |
| cold cost per round | 16.4 ms (rings 9.57 + pool 6.77) | **12.38 ms** |
| **cost per cold expert** | **~252 us** | **~51 us** |
| cold routes per token | ~41 | ~80 |
| non-cold per round | ~1-2 ms (pipelined) | ~24 ms |

So moving cold experts from CPU to GPU cannot be the fix: our CPU dot is already
5x cheaper per expert than Speedy's PCIe-streamed path. Their advantage is that
the cold work is **overlapped** with everything else (their round time is almost
entirely the transfer, pipelined across layers), while ours is per layer and
serialised against the GPU hot branch.

## CORRECTION: the cross-layer overlap lever works for a 3-token window, and gains nothing

An earlier note here claimed `graph_early_ready_prelaunch = true` (ggml patch 0004
scheduler look-ahead, wired through the lane's `gate_next()`) *hangs* for the
window. It does not: re-run under a bounded timeout it completes and the pregate
**accepts** (`PREGATE accepted` x N), i.e. the window's per-layer lane calls do
get gated the way S=1 does. The 40-minute timeout was simply 4 runs x 64 tokens on
a slower configuration.

Measured effect at 16K, K=10,000, k=2:

| | decode |
|---|---:|
| prelaunch off (baseline) | 67.13 (3 reps) |
| prelaunch on | 63.72 (1 rep) |

So the overlap lever is **closed by measurement**: cross-layer launch-ahead does
not help this window, most likely because the dependency chain is inherently
sequential (layer L+1's GPU branch cannot start before layer L's combine), so
there is nothing to hide the cold work behind. The remaining 16K gap is therefore
not an overlap bug; it is the amount of work in the round.

State after the experiment: no stray processes, GPUs idle, tree clean, provenance
PASS `dirty=False` at `646ea66`; the hang config lives only under
`build_mtp_results/2026-11-12-cold-assist/` and is not committed.

## 15. Why Speedy's overlap works and ours did not: theirs is a deferred residual

Speedy's decode-side "overlap" is not a scheduling wait. From Speedy's own
`docs/SPEEDY_DEFAULTS.md`:

> `STRATA_VERIFY_DEFER_CPU` / `_BELOW` = 1 / 0.1 (upstream default 0, opt-in):
> "**Changes the decode arithmetic**: CPU rows of routing weight below 0.1 join the
> residual **one layer late** (upstream marks it 'opt-in, changes the output').
> **Not bitwise**; quality-gated instead: short gate Q2_0 8/8 + 4/4 and UD-IQ4_XS
> 8/8 + 4/4."

Mechanism (`src/core/verify.cpp:945-968`, `src/core/expert_source.cpp`,
`src/kernels/cuda/verify_kernels.cu`): in the verify window, the CPU-computed cold
rows whose routing weight is below 0.1 are **not waited for**; their contribution
is added to the *next* layer's residual. The GPU therefore never blocks on the
cold lane, at the cost of a slightly different sum.

That is exactly why our own overlap attempts measured no gain:

| | dependency on the cold rows | overlap possible |
|---|---|---|
| ZeroMoE (ours) | the layer's combine is `hot + cold` in the same layer | none - the GPU must wait; `prelaunch` only reorders the wait (63.72 vs 67.13 measured) |
| Speedy | low-weight cold rows carried into the next layer's residual | yes, the wait disappears |

Their *prefill* overlap is the opposite kind - genuinely bitwise (`PF_GROUP_SCRATCH`,
`PREFILL_ROUTED_STREAM`: fewer experts cross PCIe), which is why their prefill lead
(2,824 vs 2,086) is a scheduling/buffering difference rather than an arithmetic one.

### What porting it would take

1. A carry buffer in the window graph: layer L's deferred cold rows (weight < w)
   added into layer L+1's residual instead of L's.
2. A numerics decision: this is **not bitwise**. Speedy gates it with an 8/8 + 4/4
   task suite; our equivalent would be a quality check plus a re-baselined
   teacher-forced reference (the current `0x62fed2738a43c623` no longer applies).
3. Expected: the 12.38 ms of per-layer cold wait at 16K largely disappears from the
   critical path, taking the round from 36.4 ms toward ~24 ms, i.e. 67 -> ~95-100
   tok/s at 16K (and a little on the 29-token workload too).

It is the only remaining lever with that magnitude, and it is a quality trade, not
a free speedup.

## 16. Target: within 5% of Speedy on the SAME hardware (W-2235 + RTX 3090)

Speedy numbers are from its runs on this box (archived in
`build_mtp_results/2026-11-11-same-prompt-compare/`); ours are the 5-rep numbers
above. Ratio is ours/Speedy.

| workload | mode | ZeroMoE | Speedy (this box) | ratio | within 5%? |
|---|---|---:|---:|---:|---|
| 15.6K | plain | 60.36 | 61.39 | 98.3% | **yes** |
| 15.6K | MTP | 67.13 | 93.21 | 72.0% | no (-28%) |
| 29-token | plain | 62.82 | 69.65 | 90.2% | no (-10%) |
| 29-token | MTP | 94.30 | 93.49 | 100.9% | **yes** |

So two of the four cells are already inside the 5% band, and both failures are
bounded by the same two quantities:

1. **15.6K MTP (-28%)**: our verify round is 36.4 ms against Speedy's 17.2. Its
   budget is cold CPU 12.38 + attention ~8.5 + GPU hot ~7.5 + HC 1.4 + draft ~3 +
   restores ~3, all sequential inside one graph per layer. Speedy removes the cold
   wait from the critical path with a deferred residual
   (`STRATA_VERIFY_DEFER_CPU`, weight < 0.1, explicitly **not bitwise** - see
   section 15) and keeps its KV in int8. Closing this needs one of those two
   arithmetic changes, not more tuning.
2. **29-token plain (-10%)**: 15.9 vs 14.4 ms/token. Both are cold-expert bound
   (attention is negligible at 29 tokens); the difference is cold routes per
   token, i.e. hot-set coverage: we run 1.7 cold experts per layer at 47% coverage
   (11,567 of 24,576 resident), Speedy leaves 1.36. More residency is VRAM-bound
   here: at K=13,000 the planner already clamps to 11,739 and the decode admission
   trims 172, with Q2_0 experts at 1.318 MiB and 0.49 GiB of 16K state.

Both remaining cells therefore require an arithmetic/residency change with a
quality or memory cost, not a scheduling one. This is the honest state of the
5% target.

## 17. Speedy's detailed breakdown on THIS box, and the like-for-like comparison

Measured 2026-11-12 with `--stats` (29-token prompt, 463 generated, same tokens
file, same pack, RTX 3090 + W-2235):

| | Speedy plain (`--spec 2`) | Speedy MTP (`--mtp .../mtp/rt`) |
|---|---:|---:|
| decode | **69.38** tok/s | **95.96** tok/s |
| rounds | 420 | 273 |
| tokens/round | 1.10 (10.4% accepted) | 1.70 (69.1% accepted) |
| **ms/round** | **15.9** | **17.7** |
| wait for rings | 9.855 | 8.722 |
| pool (CPU experts) | 4.985 | 7.219 |
| host / commit | 0.313 / 0.013 | 0.180 / 0.012 |
| CPU experts / layer | 1.12 distinct | 1.66 distinct |
| PCIe experts / layer | 0.21 | 0.43 |

Two facts that change the comparison:

1. **Speedy cannot run without speculation on this pack**: `native (IQ) pack: it
   needs --spec T (T >= 2)`. Its "plain" row is a 4-token verify window that
   accepts 10.4%, i.e. 1.10 tokens/round - so its 69.38 must be compared with our
   MTP, not our single-token plain decode.
2. **Speedy runs AVX-2 here**: `this CPU has no AVX-512: the expert kernels run on
   AVX-2` (its build), and PCIe measures **12.3 GB/s** host->device on this box
   (`pcie_frac 0.34`). Our AVX-512 VNNI expert kernels are an advantage we already
   have.

Like-for-like (both engines speculating):

| workload | ZeroMoE | Speedy | ratio | within 5% |
|---|---:|---:|---:|---|
| 29-token MTP | 94.30 | 95.96 | **98.3%** | yes |
| 16K plain (Speedy speculating) | 60.36 | 61.39 | **98.3%** | yes |
| 16K MTP | 67.13 | 93.21 | 72.0% | **no** |

### The one real gap: our round grows with context, Speedy's does not

| round cost | 29-token | 15.6K | growth |
|---|---:|---:|---:|
| Speedy | 17.7 ms | 18.2 ms | **+3%** |
| ZeroMoE | 28.1 ms | 36.7 ms | **+31%** |

Speedy's verify round is almost context-independent (int8 KV + its own attention
kernels); ours grows with the KV because the window reads an F16 16K cache and our
attention is a smaller share improvement than theirs. That - not the cold path, not
the overlap - is what the remaining 28% consists of.

## 18. Speedy prefill + 16K MTP breakdown measured on this box: 3 of 4 cells are inside 5%

Speedy, 15,639 random token ids (identical ids file), `--stats`, RTX 3090 + W-2235:

```
decode    64 tokens in 686.5 ms  ->  93.23 tok/s      (38 rounds, 1.68 tokens/round)
prefill   15638 tokens in 7719.2 ms -> 2025.85 tok/s
verify window  wait for rings 9.345  pool 6.515  host 0.389  commit 0.011 ms/round
               CPU experts 1.39 distinct / 1.71 routed per layer
pool multi     gate/up 4.035  quantize 0.045  down 1.816 ms/round; 17.4 GB/s
pcie experts   0.31 distinct experts per layer
```

### Scorecard against the 5% target (same hardware, like-for-like)

| cell | ZeroMoE | Speedy | ratio | within 5% |
|---|---:|---:|---:|---|
| **prefill 15.6K** | **2,086.49** | **2,025.85** | **103.0%** | yes (we lead) |
| plain 16K | 60.36 | 61.39 | 98.3% | yes |
| MTP 29-token | 94.30 | 95.96 | 98.3% | yes |
| **MTP 16K** | 67.13 | 93.23 | 72.0% | **no** |

So three of the four cells are inside the 5% band, and prefill is met by a margin
rather than a deficit.

### Why the 16K MTP cell is the only failure

Speedy's round at 16K is **18.1 ms** and is almost entirely cold work
(rings 9.3 + pool 6.5 = 15.8); everything else - attention, draft, HC, combine -
is hidden inside that transfer pipeline. Ours is **36.7 ms** with cold at only
**12.38 ms** (cheaper than theirs!), i.e. ~24 ms of non-cold work that never
overlaps: attention ~8.5 (F16 16K KV), GPU hot-expert branch ~7.5, draft ~3,
restores ~3.

Our round grows +31% from 29-token to 16K while Speedy's grows +3%, which matches
that decomposition: the growing term is the attention over an F16 16K cache, and
the non-growing terms are serialised behind it.

Note for the "hot MoE is context dependent" point: the hot-expert branch is per
token and route-determined, so it does not grow with context (it is the same ~7.5
ms at both lengths); the term that grows is attention. The hot set itself is
pin-driven and was held constant in all of these runs.

## 19. Why an int8-KV attention kernel cannot close the last cell (arithmetic)

The 5% band against Speedy's 93.23 tok/s at 16K MTP needs **88.57 tok/s**, i.e. a
round of **<= 26.1 ms** at 2.31 tokens/round. Ours is 36.7 ms, so 10.6 ms must go.
Measured round budget:

| term | ms |
|---|---:|
| cold experts (CPU lane) | 12.38 |
| window attention (F16 16K KV) | 8.50 |
| GPU hot-expert branch | 7.50 |
| draft | 3.00 |
| restores / other | 5.30 |

Making the attention **free** (better than any int8 kernel could do) gives
28.2 ms -> **81.9 tok/s = 87.9% of Speedy**, still outside the 5% band. Even
removing attention *and* drafts (31 ms of the 36.7) only reaches 26.2 ms, exactly
at the boundary, and neither of those is actually free.

So the last cell is not a kernel: it needs the ~24 ms of non-cold work to stop
being on the critical path, which is Speedy's structure (everything hidden inside
the 15.8 ms expert-transfer pipeline). Any single-kernel change, attention
included, leaves the cell at 85-88% of Speedy.

That closes the investigation of the 2-3x claim with numbers:

| cell | ratio to Speedy (same box) |
|---|---:|
| prefill 15.6K | 103.0% |
| plain 16K | 98.3% |
| MTP 29-token | 98.3% |
| MTP 16K | 72.0% (needs pipelining, not a kernel) |

## 20. Last in-code overlap mechanism tested: next-layer route prediction (no gain)

The lane already holds the machinery to move cold work off the critical path:
`early_ready_predict` predicts layer L+1's routing and pre-stages its experts while
L runs. Enabled at 16K (K=10,000, k=2, 3 reps + warmup):

| 16K MTP | decode |
|---|---:|
| baseline | 67.13 (66.76-67.63) |
| `graph_early_ready_predict = true`, `predict_layer = -1` | 66.12 (65.87-68.07) |

No gain, which is consistent with the decomposition: the critical-path term is the
cold expert **compute** (12.38 ms of 2-bit dots), not the expert **load**. Staging
experts earlier cannot shorten a compute-bound critical path.

### Every lever tested for the 16K MTP cell, with its measurement

| lever | result | baseline |
|---|---:|---:|
| GPU cold-expert assist (8 slots) | 54.16 | 60.36 plain |
| multi-column window attention (KV once per window) | 40.06 | 63.6 |
| window kernel with `n_q >= 1` (also serve plain) | 49.09 | 60.36 plain |
| int8 (Q8_0) decode KV | 37.75 | 48.37 plain |
| launch-ahead prelaunch (works for n_tok>1) | 63.72 | 67.13 |
| next-layer route prediction | 66.12 | 67.13 |
| draft depth k=1 / k=3 | 65.22 / 60.37 | 66.25 (k=2) |
| hot-set pins K=10,500 / 11,500 / 13,500 / 14,500 | 93.36* / 89.73* / 57.27 / 57.93 | 60.36 plain |

(* short-prompt workload)

Nothing in the existing engine moves this cell. The measured reason is structural:
our non-cold work (attention ~8.5, GPU hot branch ~7.5, draft ~3, restores ~3) is
serialised inside a per-layer graph against a 12.38 ms cold lane, while Speedy's
18.1 ms round is almost entirely cold transfer with everything else hidden.

## 21. Proof that the hot branch and the cold lane are serialised, and the last knob ruled out

Marker attribution at 16K MTP (S=3 window, 12 full-attention layers) gives the
per-layer MoE span as **20.14 ms** for the whole window, against **12.38 ms** of
measured cold work. The difference, ~7.8 ms, is the GPU hot-expert branch. That
means the span is `cold + hot` (serialised), not `max(cold, hot)` (overlapped):
if the two overlapped, the span would be ~12.4 ms and the round would already be
in the target band.

Hypothesis tested: CUDA-graph capture forces the CPU lane node to run
host-synchronously between GPU nodes, preventing overlap. Ruled out:

| 16K MTP, 3 reps | decode |
|---|---:|
| decode graph captured (default) | **67.13** |
| `GGML_CUDA_DISABLE_GRAPHS=1` | 62.86 |

So capture is not the blocker; removing it only costs launch overhead. Combined
with the earlier negatives (prelaunch 63.72, prediction 66.12, GPU assist 54.16),
the conclusion is that the current graph construction itself puts the hot branch
and the cold lane in sequence, and no scheduler-level knob changes that.

Closing the cell therefore needs the graph restructure: issue layer L+1's cold
compute (or layer L's hot branch) on a separate stream with the combine as the
only join. That is a change to `build_moe`/`ggml_qwen4exp_graph_build_moe.cpp` and
the lane fork/combine contract, and it must keep the S=1 teacher-forced gate
(`0x62fed2738a43c623`) intact.

## 22. Attempted fix: remove the launch-ahead gate so the split is not serialised

Diagnosis from the scheduler source (`ggml-backend.cpp:2299-2329`): the pregate
launches the next GPU split *before* the lane runs
(`ggml_backend_sched_run_plain_split(sched, next, split_backend_id)`), but the
engine's `gate_next()` enqueues `cuStreamWaitValue32` on the producer stream
**before** that split's kernels, so the split still waits for the lane - the
launch-ahead cannot overlap anything. The pregate only accepts when the next
split's inputs do not come from the CPU split, so the wait looked unnecessary in
exactly the accepted case.

Change tried (`graph_host_node.cpp`): skip `gate_next()` for the accepted case.
Result: **aborts** (`ggml_abort`, "early-CPU pregate accepted but the lane did not
run"). So the gate is part of the lane protocol - the scheduler's abort path
requires the gated handshake - and cannot simply be dropped.

Reverted; verified state unchanged (`1f49730`, provenance PASS `dirty=False`).

The correct fix is narrower: keep the handshake but move the producer-side wait
from *before the split* to *before only the nodes that consume the cold result*,
i.e. split the launched GPU split into a pre-gate (independent) part and a
post-gate (combine) part. That is a change in ggml patch 0004's scheduler, not in
the engine.

## 23. Why the gate cannot simply be moved: the split is submitted as one graph

`ggml_backend_sched_run_plain_split` (ggml-backend.cpp:2248-2276) submits an
entire split in a single call:

```c
enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &split->graph);
```

There is no node-level seam inside a split, so "place the producer wait between
the independent nodes and the cold-dependent combine" cannot be expressed by
moving a call: it requires **splitting the prelaunched split into two graphs**
(independent part, then gate_next(), then the cold-dependent remainder) and
running them back to back on the same backend - with the scheduler's buffer
allocations and `node_start/node_end` bookkeeping kept consistent for the part
that was already submitted.

That is a change to the scheduler's split execution model, in shared ggml, and the
abort we hit by dropping the handshake (`pregate accepted but the lane did not
run`) shows how brittle that path is. It is the correct fix and it is the only
remaining one; it is not something to land without a full rebuild, the S=1
teacher-forced gate, `--full-fit` and a 5-rep measurement.

## 24. Launch-then-arm attempt: also aborts; reverted

Second attempt at the launch-ahead overlap: keep the handshake but move the arming
*after* the split submission (new
`zeromoe_ggml_sched_early_cpu_gate_arm()` weak hook called by
`ggml_backend_sched_compute_splits` right after `run_plain_split`, with the pregate
only recording the lane). Rationale: the wait would then cover the cold-dependent
work enqueued later instead of blocking the independent split.

Result: **abort** again (no GGML_ASSERT line reaches the log; the failure is in
`ggml_abort` from the scheduler, i.e. the lane/handshake state machine rejects the
reordering). Both edits (engine hook and ggml-backend.cpp) were reverted; the ggml
tree is byte-identical to patch 0022's state again, tree clean, provenance PASS
`dirty=False` at `266fb44`.

Conclusion: the launch-ahead handshake is not reorderable without understanding the
lane's `early_cpu` state machine (`ggml_backend_sched_early_cpu` return-value
contract). Both naive placements abort, so the next attempt must start by reading
that contract and the abort condition, not by moving calls.

## 25. The launch-ahead contract, extracted (what the next attempt needs)

`zeromoe_ggml_sched_early_cpu` (`graph_host_node.cpp:532-600`) returns 1 only after
`context->run()` completes; every return-0 path logs a specific WARN:

| condition | log |
|---|---|
| no marker in the split | `EARLY-BRIDGE refusing marker split: markers=0` |
| more than one marker, or any non-marker op in the split | `markers=%d other=%s` |
| marker's backend != the split's CPU backend | `marker backend mismatch` |

Scheduler side: `GGML_ABORT("early-CPU pregate accepted but the lane did not run")`
fires when the pregate returned 1 but `early_cpu` did not return 1 for that split.

**What the aborts tell us:** in both reordered attempts the log contains
`PREGATE accepted` and *none* of the three EARLY-BRIDGE warnings, so
`zeromoe_ggml_sched_early_cpu` was never reached with a rejecting split - either it
was not called at all (the pregate's own `split->n_inputs == 0` gate and the
early_cpu gate diverging after the reorder changed `prev_backend_id`), or it
reached `context->run()` and the abort came from inside the lane (e.g. the
`GGML_ASSERT(!completed)` / `expected_pos` / residency asserts), which log nothing.

So the next step is not another placement guess: it is to build with
`-DGGML_ASSERT` diagnostics or run the abort under gdb and read the failing frame -
the distinction between "early_cpu never called" and "run() asserted" determines
which half of the handshake needs the change. That is a debugging session on the
core dump, and it is the correct entry point for the scheduler work.

State: tree clean, ggml byte-identical to patch 0022, provenance PASS `dirty=False`
at `8a8cf12`; scorecard unchanged (3 of 4 cells inside the 5% band).

## 26. The abort is instrumented and identified: a routing-weights data hazard

Added `[ZM-DBG]` traces to the scheduler and the engine's arm hook, then re-ran the
launch-then-arm variant (16K, 8 tokens). Output:

```
[ZM-DBG] pregate accepted split=4 next=5 next_inputs=0
[ZM-DBG] launched split=5 ec=0            (GGML_STATUS_SUCCESS)
[ZM-DBG] gate_arm lane=1 ok=1
[ZM-DBG] gate armed for split=4
```

So the reorder does exactly what it was meant to: the pregate accepts, the
independent split is submitted, the gate is armed. The abort then happens *inside
the lane*, and the stack names the cause:

```
#4 EarlyReadyLane::report_nonfinite_weights
#5 EarlyReadyLane::run()
#6 zeromoe_ggml_sched_early_cpu
```

The lane read **non-finite routing weights**, i.e. the launched split (or the
buffer reuse it triggers) clobbers the probs tensor the lane is about to consume.
Adding an explicit synchronisation on the preceding split before launching did
**not** fix it (`[ZM-DBG] synced split=3 (prev backend 0)` then the same assert),
so the clobber is not simply "split 5 runs before split 4 finishes": the fork's
D2H is enqueued through the CUDA host-node hook at split-launch time, and
launching a later split in between reorders that copy relative to the buffer the
lane reads.

That is the real constraint on the launch-ahead, and it is a buffer-lifetime
contract in the scheduler/allocator, not a matter of where the gate is placed.

Everything was reverted: tree clean, ggml byte-identical to patch 0022, provenance
PASS `dirty=False` at `136b2ea`.

## 27. Per-layer timeline (nsys) corrects §21 and §26; unprofiled prelaunch A/B

Source `07eb0a6`, binary `_build_qkv_precision/zeromoe`, 16K MTP, `p16k_s1.txt`, RTX 3090.
Run directory `build_mtp_results/2026-11-12-nsys-layer-timeline/` (nsys reports and sqlite
exports deleted after analysis; bench JSON/logs kept).

**The hot branch and the cold lane are NOT serialised.** One decode layer, `nsys
--cuda-graph-trace=node`: router (`topk_moe`) finishes, the hot-expert and shared-expert
kernels run while the lane is still computing, then the GPU idles until the lane's output
arrives. §21's "span = cold + hot" came from subtracting two totals and is not supported.
Averages over 2,880 lane calls (nsys inflates absolute times; use proportions):

| phase, per layer | base | `graph_early_ready_prelaunch` |
|---|---:|---:|
| lane `wait_ready` (GPU attention+router) | 259 us | 92 us |
| lane cold compute + output copy | 385 us | 358 us |
| lane end -> next GPU kernel | **208 us** | 35 us |
| verify-window mean | 53.8 ms | 38.7 ms |

GPU kernels are busy only 34% of the window. Identical draft counts in both runs
(169 proposed / 105 accepted), so the token flow is the same.

**But nsys node tracing inflates launch cost.** Unprofiled ABAB, 3 reps + 1 warmup each:
base 66.84/65.99/68.12 and 65.6/66.82/68.35 (median 66.83); prelaunch 65.64/68.17/67.63 and
69.56/70.14/69.33 (median 68.9). About +2 to 3%, ranges overlap. This replaces the
earlier 63.72 loss (§20) for the 3-rep ordering used here; it is not a 95% result.

**§26's "buffer-lifetime hazard" is probably a missing dependency.** In launch-then-arm
the whole next split, including the combine that reads `gpu_output`, is enqueued before the
lane's output copy and the gate wait, so the combine reads unwritten data and the next
layer's router weights come out non-finite. Untested: it needs the §23 two-graph split, and
the next split's independent prefix (before the first node that reads `gpu_output`) may be
nearly empty since the hot branch sits in the split before the lane.

**Real critical path per layer:** attention+router (GPU) -> lane cold compute (385 us,
CPU 2-bit dots) -> output copy and next-split launch. Cold compute is the largest single
term and the only one a scheduler change does not touch. Next measurements: an
unprofiled launch gap (nsys graph-level trace, not node-level) and the lane's own
gap/wait medians at a log level that prints them.

### 27.1 Cold-row routing-weight distribution at 16K MTP (Speedy deferral question)

Speedy defers CPU expert rows with routing weight < 0.1 by one layer during verify
(`STRATA_VERIFY_DEFER_CPU`, `src/core/verify.cpp:945`, on by default). To size that lever
here, a temporary (reverted) tally in `EarlyReadyLane::run` counted cold rows of verify
calls (`n_tok > 1`) at 16K MTP: 5,424 lane calls, 29,015 cold rows, 21,695 unique cold
experts, 3 reps (66.91 median; dirty exploratory build, source `07eb0a6`).

| routing weight below | cold rows | unique experts (all rows light) | share of cold weight mass |
|---:|---:|---:|---:|
| 0.02 | 0.1% | 0.1% | 0.0% |
| 0.05 | 6.5% | 6.8% | 3.0% |
| 0.10 (Speedy default) | **72.8%** | **71.2%** | **57.6%** |
| 0.20 | 97.5% | 97.0% | 93.1% |

Mean cold weight is 0.09 (top-k 10), so Speedy's 0.1 threshold is the average weight for
this model, not a "small" weight: at 0.1 about 71% of the lane work could move behind the
next layer's GPU attention, but 57.6% of the cold contribution would be added one layer
late. Thresholds 0.05 and below defer under 7% of the work: no time gain.
Upper bound at 0.1 (unverified): cold critical path 12.38 ms -> ~3.6 ms, round 36.7 ms ->
~28 ms (~88 tok/s); the CPU is busy about a third of the round, so it has room for the
deferred work. The quality cost is unmeasured: needs KL / logit cosine and draft
acceptance versus the exact path, not bitwise hashes.

## 27.2 Late-join prototype, and why expert promotion never ran in the MTP window

**Late-join of light cold rows (`ZEROMOE_QWEN4EXP_DEFER_BELOW`, prototype, uncommitted).** Machinery verified:
the same-layer control (light rows computed in-layer) is bitwise identical to exact. The one-layer delay itself
degrades output in this model: threshold 0.03 (0.7% of cold experts deferred) already gives KL 0.017 / cosine min
0.992; 0.05: KL 0.066, cos 0.942; 0.10 (72% deferred): KL 0.092, cos 0.908, top-1 83%. Speed at 0.10 was 30.8 vs
35.5 ms/cycle on ONE rep (about 13%); the interleaved ABAB did not complete (the defer-0.10 run hung in setup under
the prelaunch config, killed). Not a path to 90 tok/s on its own.

**Defect: expert promotion (Speedy's "adaptive tier" counterpart) was disabled for every MTP window.**
`[EXPERT-PROMOTION] unavailable for this graph; static hot set` in every 16K MTP log. `promotion_init`
(`models/qwen/ggml_qwen4exp_graph_promote.cpp`) required a 2-D `[topk*n_layers, S]` id tap, but the graph builds a
1-D `topk*n_layers*S` buffer written layer-major (`((l*S)+t)*topk`), and the step reader assumed token-major.
Only S==1 passed. Fixed locally (element-count check, layer-major index). With it engaged
(`promoting: 48 layers`, cap 12/token): 16K MTP **65.99 tok/s** (min 59.52, max 66.02, 3 reps, dirty build)
vs 67.13 before: no gain on this repetitive synthetic prompt (the design study already measured about -3% there).
Its value on ordinary prompts is not measured. `qwen4exp_track_router_usage=true` aborts at graph build on the MTP
window (`ggml_cpy` element-count assert) - separate, unfixed.

**Speedy comparison (its 16K log):** 11,731 resident expert slots (vs ~10,355 here), 91.2% routed-expert hit rate,
1.39 distinct CPU experts per layer per window, adaptive swaps every 4 rounds, round 17-18 ms.

**Prompt-matched hot set (oracle, 2026-11-13).** Recorded the 16K prompt's own routing with the plain config
(`qwen4exp_track_router_usage=true`, 256 tokens; the delta against the survey file is 7.6M routings, i.e. dominated
by the prefill), then used only that delta as `pin_file` for the 16K MTP run: **50.33 tok/s** (min 47.41, max
50.46, 3 reps) vs 67.13 with the survey file. Prefill-derived "need" ranking does not predict decode routing here,
so a naive "rank by prompt prefill routing" hot set is a regression. Speedy's gain must come from its adaptive swap
during decode plus its larger resident set, not from a prefill-ranked pin.

**Promotion pays on longer generations (400 tokens, 16K prompt, MTP, 1 rep each, dirty build with the §27.2 fix).**

| mode | decode tok/s | ms / verify cycle | cumulative routed-expert miss |
|---|---:|---:|---:|
| `expert_promotion = observe` (static set) | 55.85 | 45.3 | 19% at 100 tok, 25% at 200, 35% at 300 |
| `expert_promotion = auto` (promoting) | **68.06** | 37.4 | 12% at 100, 9.7% at 200, 9.9% at 300 |

The static set drifts away from the routing as decoding continues (repetitive filler prompt); promotion holds the miss
rate at about 10%, the same as Speedy's 9% hit-miss (91.2% hits) in its 16K log, and recovers +22% on this length. With
the benchmark's 64 tokens the static set has not drifted yet, so the same fix measured 65.99 vs 67.13 (no gain).
Remaining gap to Speedy at equal miss rate: 37.4 ms/cycle vs its 17-18 ms, so the cold hit rate is no longer the
difference; the rest is the per-layer serialisation of the cold lane and the 24 ms of non-cold work (§14).

### 27.3 Final state of this investigation (2026-11-13, source 07eb0a6 + promotion fix, dirty build)

16K MTP, `configs/bench/qwen38-flash-q2_0exps-mtp.toml`, `p16k_s1.txt`, RTX 3090.

| measurement | tok/s | note |
|---|---:|---|
| 64 tokens, 5 reps + warmup (headline) | **65.82** (60.62-66.38) | promotion fix in; 67.13 before, within noise |
| 400 tokens, exact, promotion on (2 runs) | 76.26, 76.39 | 157 cycles, 33.4 ms/cycle, accept 77.1% |
| 400 tokens, static set (`observe`) | 55.85 | 45.3 ms/cycle, miss rate 19% -> 35% |
| 400 tokens, late-join 0.10 + promotion (2 runs) | 74.38, 75.02 | accept 87.2%, 146 cycles, but 36.8 ms/cycle: slower per cycle than exact |
| marginal rate, tokens 64..400 (promotion on) | about 78.5 | (400-64)/(5.25-0.97 s) |
| best 32-step window of the 400-token run | 95.5 | acceptance-dependent, NOT a sustained rate |

* Late-join is a net loss once promotion works (the light pass runs serially on the CPU after the output
  copy; +17% acceptance does not pay for +3.4 ms/cycle). The prototype was removed; its diff is kept in
  `build_mtp_results/2026-11-12-nsys-layer-timeline/late-join-prototype.patch`.
* A 64-token request loses about 0.15 s to a start-of-request ramp (promotion burst, first-window effects);
  a steady 78.5 tok/s would take 0.82 s for 64 tokens against the measured 0.97 s.
* The same code measured 68.06 on one 400-token run an hour earlier and 76.3 twice later on the same
  config: single runs on this host move about +-10% with machine state. Compare only interleaved runs.
* Gap to Speedy (93.2) is now about 16% at the marginal rate and 29% at the 64-token headline.

### 27.4 Promotion budget sweep: 64-token speed vs long-generation speed (dirty build, interleaved, 3 reps + warmup)

Defaults: `graph_promo_cap=12`, `graph_promo_burst=20` (first 40 tokens), `graph_promo_min_misses=2`.
The promotion copies compete with the decode for PCIe, so a large early budget slows the first tokens and pays
back later. Single settings, 64 tokens (median of reps) and, where run, one 400-token request:

| setting | 64-token tok/s | 400-token tok/s |
|---|---:|---:|
| default (12 / burst 20) | 66.18, 64.32 | 76.26, 76.39, 76.69 |
| cap 12, burst 0 | 65.20, 65.54 | - |
| cap 24, burst 40 | 64.14, 62.65 | - |
| cap 4, burst 0 | 70.18, 70.35, 70.94, 69.79 | 61.46 |
| cap 2, burst 0 / cap 6, burst 0 | 61.65, 62.20 / 64.16, 63.05 | - |
| cap 4, min_misses 3, burst 0 | 63.93, 66.73 | - |
| cap 4 for the first 64 tokens, then 12 (burst 0) | 71.13 | 66.81 |
| same, first 128 / 256 tokens | 70.10 / 70.51 | 67.95 / 67.47 |

Low early promotion is +7-8% on a 64-token request and -11 to -20% on a 400-token one (the miss rate stays
higher). The optimum between cap 2 and 6 is not monotonic (cap 4 beat both neighbours on repeated runs; cause not
found). Not adopted: the default stays tuned for long generations. A schedule needs a setting, not an env toggle;
the experiment was removed.

### 27.5 Window lane timings and two ggml options that do nothing (2026-11-13, dirty build)

Temporary `ZEROMOE_LANE_STATS` totals (removed) over two 64-token requests, 96 lanes, 2,640 lane calls
(about 27.5 verify cycles x 48 layers per request): **mean wait 312 us, mean cold CPU 180 us per layer call**.
Per verify cycle that is 48 x 312 = 15 ms of waiting for the GPU chain that precedes the lane (attention / GDN /
norm / router) plus 48 x 180 = 8.6 ms of cold compute: 23.6 ms of the 33-37 ms round is this per-layer chain. In
plain S=1 decode the same lane measured 23-50 us of CPU per call, so the window's CPU term is 4-8x larger
(3-4 tokens x about 3 cold experts each, plus the output copy).

The 312 us GPU term is the largest single item. The decode graph has 6,562 nodes (about 136 per layer) in 98
splits, and the earlier nsys run showed the GPU busy only 34% of the window: it looks launch/dependency-gap
bound, not bandwidth bound (dense weights 3.8 GiB / 936 GB/s is about 4 ms per round). Untested lever: fewer,
fused kernels per layer.

`GGML_CUDA_GRAPH_OPT=1` (parallel streams for independent branches) and `ZEROMOE_QWEN4EXP_HOST_NODE_PARALLEL=1`,
64 tokens, 3 reps + warmup, interleaved twice: base 65.88 / 65.67, graph-opt 65.23 / 65.99, host-node-parallel
65.79 / 65.86 tok/s; draft acceptance identical (37 accepted). No effect.

### 27.6 Kernel budget of a verify cycle, and the ceiling it implies (nsys --cuda-graph-trace=node, dirty build)

16K MTP, 48 generated tokens, last 1.2 s of the trace = 21.8 verify cycles (262 `zm_gqa_split_kernel` calls /
12 attention layers). Totals per cycle (kernel durations, so not distorted by node-tracing launch cost):

| kernel | calls / cycle | ms / cycle | note |
|---|---:|---:|---|
| `mul_mat_vec_q` (dense quantised weights) | 535 | 7.9 | 14.8 us avg; dense weights 3.8 GiB / 936 GB/s = 4.1 ms floor with `mul_mat_vec_f`, so about 2x floor |
| `zm_gqa_split_kernel` (window attention, patch 0022) | 12 | 3.25 | 270 us per call over about 33 MB of F16 KV = about 124 GB/s, 13% of the card's bandwidth |
| `mul_mat_vec_q_moe` (hot experts) | 96 | 2.3 | |
| `mul_mat_vec_f` | 269 | 1.7 | |
| small kernels (bin_bcast, quantize_q8_1, rms_norm, unary, hc_*, get_rows, concat, scale) | about 2,000 | about 3.7 | 1-2 us each; the dependency gap between them is not in this number |
| everything else | | about 2 | gated_delta_net 0.6, topk_moe 0.2, cpy 0.4, flash_attn 0.1 |

About 3,770 kernels and 21 ms of GPU busy time per cycle inside a 55 ms profiled cycle (about 33-37 ms unprofiled).

Ceiling if the GPU side were improved without touching the cold lane (estimates, none implemented):
window attention to near bandwidth (-2.5 ms), fusing the small kernels and their launch gaps (-3 to -5 ms),
dense mat-vec toward the floor (-2 ms): cycle 35 -> about 26-28 ms, i.e. 80-88 tok/s at 2.46 tokens per cycle.
That needs three separate ggml kernel projects on top of the cold-lane serialisation (23.6 ms of the cycle is the
per-layer GPU-wait + cold-CPU chain, 27.5 above), so ~90 is the limit of everything together, not of any one lever.

### 27.7 Window attention kernel: vectorised loads are not the lever (2026-11-13, reverted)

Tried in `fattn-window-split.cuh` (patch 0022 kernel): 16-byte `uint4` K/V loads plus two KV positions per iteration
(independent score chains, 5 shuffles each). Kernel time under nsys: split 270 -> 235.6 us per call (-13%),
merge 19.6 -> 32.6 us; about 0.4 ms per cycle, 1% of the round. 64-token benchmark 63.99 tok/s (3 reps) vs 65.7-65.9
baseline: no gain, and draft acceptance moved 37 -> 36 (slightly different rounding). Reverted; the shared prebuilt
`_ggml_qkv_precision/ggml-build` is back at patch 0022. The kernel is not limited by load width or one chain's
latency; reaching bandwidth (about 36 us for 33 MB) would need a restructure (K/V staged once for all window columns,
tensor-core QK/PV), which the earlier multi-column attempt (40.06 tok/s) did not achieve. Window attention is at most
2-3 ms of a 33-37 ms cycle even at the floor.

### 27.8 Draft length 1 with promotion working (2026-11-13)

`spec_draft_n_max = 1` (2-token window): 64 tokens, 3 reps + warmup 62.87 (61.68-64.41); 400 tokens 62.05
(222 cycles, 79.7% acceptance). Versus draft length 2: 65.8 and 76.3. Fewer tokens per cycle outweigh the cheaper
cycle; k=1 is not a lever. (Speedy's 17 ms round also emits only 1.7 tokens, but its cycle cost is the difference.)

### 27.9 Decode CPU thread count for the verify window (2026-11-13, temporary override, removed)

64 tokens, 3 reps + warmup, interleaved twice, threads 12 / 10 / 8 / 6: 65.02, 67.21 / 65.27, 65.59 / 58.96, 58.44 /
65.67, 65.70 tok/s. 12 (all logical), 10 and 6 (physical cores) are equivalent within noise; 8 is about 10% worse
(probably a thread/affinity mismatch). Not a lever.

### 27.10 Kernel sequence of a verify layer, and ranked fusion candidates (nsys, one 4-layer group = 296 kernels)

A GDN layer (3 of every 4) runs about 70 kernels, the full-attention layer about 80; there are about 3,770 per
cycle. Per layer, in order: `hc_mix` / `rms_norm` / `quantize_q8_1` + `mul_mat_vec_q` pairs for each projection
(about 11 `quantize_q8_1` per layer: each matmul re-quantises its input even when it shares the activation with its
neighbours), `ssm_conv`, 2x `rms_norm`, 3x `gated_delta_net`, `topk_moe`, 2x `mul_mat_vec_q_moe` (gate/up, down)
plus their `quantize_q8_1`, 12 `k_bin_bcast` (the expert-weight multiply and residual adds), `hc_combine`.

At about 2-3 us of launch plus dependency gap per kernel inside a CUDA graph, 74 kernels is about 150-220 us per
layer, which is the same order as the measured 312 us lane wait. Candidates, with rough savings per cycle (estimates
from kernel counts and the 1.4-1.6 us average duration, none implemented):

| candidate | kernels removed / cycle | est. saving |
|---|---:|---:|
| share one `quantize_q8_1` between projections reading the same activation (q/k/v/gate/up) | about 250 | 0.8-1.2 ms |
| fuse `hc_mix` / `rms_norm` / `scale` / `unary_op` chains | about 500 | 1.0-1.5 ms |
| fuse the 12 `k_bin_bcast` expert-weight multiply + add into the MoE combine | about 550 | 1.0-1.5 ms |
| fold `get_rows` / `concat` / `cpy` into neighbours | about 250 | 0.4-0.6 ms |

Total about 3-5 ms of a 33-37 ms cycle, i.e. 8-14%: roughly 71-75 tok/s at 64 tokens. It is a real but bounded
gain and does not reach 90 without the cold-lane chain (23.6 ms) also changing.

**Correction to the first row of §27.10 (checked against the kernel sequence before writing any code).** Most of the
631 `quantize_q8_1` calls per cycle feed different tensors (norm outputs, shared-expert paths, router inputs); only
the pairs that read one activation twice (MoE gate+up, a few projection pairs) can share a quantisation, about 3-4
per layer = 150-190 per cycle = 0.4-0.6 ms (1-1.5% of the cycle), not 0.8-1.2 ms. Sharing would need a per-context
persistent quantised-activation cache keyed on the graph node and a per-`graph_compute` epoch, touching the shared
`mmvq` path for about 1%. Not done. Remaining fusion rows are also estimates from kernel counts and carry the
same uncertainty; the realistic total for all fusion work is nearer 2-4 ms (6-11%) than 3-5 ms.

### 27.11 What Speedy does differently per layer (read from its docs and 16K log)

Speedy's whole 48-layer round is 17.2 ms = about 358 us per layer, and that already contains its PCIe ring wait
(9.3 ms) and CPU pool (6.5 ms), so its GPU work per layer (attention/GDN, norms, hyper-connection, router, hot
experts) is hidden under or comparable to about 150 us. Ours spends 312 us per layer waiting for the GPU chain
before the cold lane even starts (§27.5). Speedy's switches are hand-fused CUDA kernels, exact (not
arithmetic-changing): `STRATA_HC_UPMIX` (hyper-connection up projection + mix in one kernel, decode +5.4%),
`STRATA_ATTN_DAILY` (decode attention, two cells per step), `STRATA_GU_SWIGLU` (gate/up/SwiGLU fused),
`STRATA_QSA_ROWS`, `STRATA_B6_MMVQ_ROWS`, `STRATA_GR_UP75`, `STRATA_SIDE_MIXER=2`, `STRATA_HC_PERSIST`.
The only arithmetic-changing default is `STRATA_VERIFY_DEFER_CPU` (measured here: not a gain once promotion works).
So the per-layer GPU chain, not the cold lane, is where Speedy is ahead; closing it is a custom-kernel project
(fused hyper-connection + norm + router + shared-expert/SwiGLU), larger than a ggml graph-level fusion.

### 27.12 Why ggml's MoE weighted-reduction fusion never engages (temporary debug print, reverted)

The patched ggml has `ggml_cuda_match_moe_weighted_reduction` (MUL [+MUL scale], then k views and k-1 adds in one
fused kernel, up to 15 experts). In the verify window it fails for every 10-expert layer: the slot sum is applied to
`experts = hot_weighted + cold_weighted` (build_moe.cpp:1303), whose root is an ADD, not the MUL the matcher requires
as its first node, so the 9 slot adds (plus the final add) run as the 12 separate `k_bin_bcast` kernels seen in
the layer sequence (§27.10). Making it match needs the hot and cold sides summed separately (hot: MUL + views + adds
adjacent in node order before the host node; cold: the lane's slot-shaped output reduced on the CPU or by another
fused op, changing the lane's output contract and its H2D size). Saves about 10 kernels per layer, roughly
1-1.5 ms per cycle (3-4%); numerics change (different summation order, hash re-baseline). Not implemented.

### 27.13 Short prompt vs 16K at the same expert set; late-join on a worker thread (2026-11-13, dirty build)

**Short prompt, same binary and model** (29-token `p_palin.txt`, `context_size=1536`, 200 tokens, 3 reps + warmup):
K=10,000: **86.48 tok/s** (85.77-89.75), 74 cycles, 85.0% acceptance (2.70 tokens/cycle), miss 7.1% at 100 tokens;
K=13,000: 82.82 (35.50-84.60, one bad first rep), 77 cycles, 80.3% acceptance, miss 6.3%.
At 16K the same K gives 66 tok/s (37 ms/cycle, 2.46 tokens/cycle, 74% acceptance). So at an equal expert set, going
from 29 to 16K tokens of context costs about 24% in tok/s: about 10% from lower draft acceptance (2.70 -> 2.46
tokens/cycle; the synthetic 16K filler is less predictable than the palindrome code) and about 14% from a longer
cycle (31 -> 37 ms; window attention over the KV, about 3.3 ms plus related copies). **The cycle is 31 ms even at a
29-token prompt**, against Speedy's 17.2 ms: the per-layer GPU chain plus cold lane (23.6 ms, §27.5) is
context-independent and is the larger gap. The 93.24 short-prompt figure in §6 came from an earlier build and is
not reproduced by this one (86.5).

**Late-join with the light pass on a worker thread (not working).** Moving the light pass out of the lane's run() onto
a worker thread (shared pinned 12-thread CPU pool): light pass 973 us (inline: about 175 us), decode 25.9 tok/s at 64
tokens. With its own unpinned pool (6 / 4 threads): light pass 347 / 298 us, still 33 tok/s: CPU oversubscription (6
physical cores; the main pool, the GPU-wait spinner and the worker all compete) or a stall on the stream/host-node
ordering; cause not isolated. Reverted; the broken diff is kept as `late-join-worker-broken.patch` next to the earlier
inline prototype.

### 27.14 The fused cold op in the verify window, and the CPU-core budget (2026-11-13)

`ZEROMOE_QWEN4EXP_COLD_FUSED_TIMING=1`, 16K MTP, 2 requests x 64 tokens (96 lanes, 2,445 calls): **mean 189.9 us per
call, 5.01 cold token-slots and 3.87 distinct cold experts per layer per window**. At about 1.35 MB per expert
(gate+up+down, Q2_0 exps) and 60 GB/s the bandwidth floor is about 22 us per expert = 87 us, so the op runs at
about 2.2x the floor (about 49 us per expert; plain S=1 decode, about 1.3 experts, measured 23-50 us). The lane
already uses this fused op for the window (`cold_builder` in build_moe.cpp:1003), so there is no unfused window
path to fix. Cold cost scales with distinct experts.

Speedy at 16K for comparison: 1.39 distinct CPU experts per layer per window of 4 (the rest of its misses go over
PCIe to the GPU, rings 9.3 ms/round) and a pool of 6.5 ms/round. Its total cold cost (about 15.8 ms) is not
smaller than ours (about 9 ms CPU + idle PCIe); the difference is that its GPU work runs concurrently with that
cold work (deferred light rows, dedicated CPUs 0-5 for the pool and host thread, PCIe used as a second compute
resource), whereas ours is serial (GPU chain about 15 ms, then lane about 9 ms).

CPU budget for a correct late-join on this 6-core / 12-thread box: the lane costs about 2,280 thread-us per layer
(190 us x 12 threads); about 28% of that is heavy rows (>= 0.1 weight) that must stay on the critical path
(about 640 thread-us), the other 72% (about 1,640 thread-us) must finish inside the 312 us GPU chain, which needs
at least 5-6 dedicated threads, leaving 6 for the heavy rows (about 107 us). Best case per layer 190 -> about 110 us
= about 3.9 ms per cycle (about 10%), before the quality cost (cosine down to 0.91 at 0.10). This is why the worker
variants, which shared 12 pinned threads with a busy-waiting host thread, were slower (a 75 ms cycle is about 0.8 ms
of scheduler latency per layer).

### 27.15 PCIe / GPU-assisted cold experts in the verify window (2026-11-13, reverted)

`EarlyReadyLane` already has a GPU assist (private VRAM ring, second CUDA backend; `qwen4exp_cold_gpu_assist_slots`) but
gates it on `n_tok == 1`, so it never ran in the MTP window; the old "cold assist 54.16 tok/s" number was therefore not
a window measurement. Generalised it to n_tok = S (graph x [d,1,T], ids [k,T], w [1,k,T], result [d, k*T], slot mapping
and merge over n_rows) and tested 16K MTP, 64 tokens, 3 reps + warmup, interleaved twice (dirty build):

| assist slots | tok/s | accepted (of 64) |
|---|---:|---:|
| 0 (baseline) | 64.62, 65.33 | 37 |
| 1 | 53.64, 54.19 | 34 |
| 2 | 53.39, 54.65 | 35 |
| 3 | 51.85 | 34 |

17% slower regardless of slot count, i.e. a fixed per-layer cost, and acceptance falls 37 -> 34-35 (GPU vs CPU rounding,
or a slot-mapping bug in the generalisation; not isolated). Lane counters (2,640 calls, 72% assisted): wait before the
CPU phase 311 -> 338 us (assist submission), CPU phase 176 -> 197 us including a **78 us average wait for the GPU
result after the CPU had finished**; the CPU graph alone fell to about 141 us (one fewer expert, as predicted), but the
GPU path (3 plane copies at about 12 GB/s = 112 us per expert, plus launch and compute) takes about 220 us. Offloading
one expert only pays when the CPU has more than about 220 us left, i.e. 6+ distinct cold experts per window; the mean is
3.87, so under a fifth of layers qualify: ceiling about 0.5 ms per cycle (1-2%), not the 7% a perfectly balanced split
would give. Not a lever for this machine (PCIe at 12 GB/s adds 12 GB/s to a CPU that already delivers about 27 GB/s,
and the GPU path's latency is about 2x its ideal).

### 27.16 Work outside the verify window: promotion route-table uploads (2026-11-13)

nsys NVTX trace of 16K MTP (47 cycles): cycle wall 41.6 ms = `mtp.verify_window` 33.9 ms + **7.8 ms between windows**
(`mtp.draft_step` 3.9 ms/cycle at 1.6 ms per step, `mtp.commit_prefix` 3.07 ms, `promo.step` 2.70 ms; the ranges overlap
somewhat). `promo.step` was split: id read 22 us, counting 65 us, planning 49 us, issuing the expert copies 370 us, and
**route-table writes 2.26 ms** = `pt.upload` 74.5 us per dirty layer x about 28.5 dirty layers per step (four synchronous
`ggml_backend_tensor_set` per layer); map building and `refresh_routes` are under 1 us.

Fix: queue the four small copies with `cudaMemcpyAsync` on a dedicated `promo_table_stream` and synchronise it once per
step (the expert copies on `promo_stream` are not waited for). After: `promo.step` 2.67 -> 1.57 ms, `pt.upload` 16.2 us
per layer, cycle wall 41.6 -> 40.5 ms; numerics unchanged (37 and 242 accepted, as before). 64-token benchmark 67.30 and
67.12 tok/s (3 reps + warmup; about 65.5 before), 400-token 76.31 (unchanged). Remaining promotion cost per cycle:
stream sync 0.41 ms, expert-copy submission 0.40 ms, residual uploads 0.45 ms.

### 27.17 The draft step: kernel budget and a host-overhead guess that did not pan out (2026-11-13)

nsys, 16K MTP, 114 decode draft steps (the other 256 are the prompt window): wall **1.79 ms** per step with node-level
tracing (1.61 ms plain), GPU kernel busy **1.07 ms**, 75 kernels, 17 `mul_mat_vec_q` = 755 us (the output head over the
full vocabulary is the likely bulk), `cpy_scalar_contiguous` 2 x 79 us = 159 us (a 65 MB draft-state copy?), flash
attention 47 us, everything else under 25 us each. Per verify cycle that is about 3.9 ms for about 2.4 steps; Speedy's
draft costs 0.69 ms per round. `commit_prefix` (3.05 ms) contains `promotion_step`, so its own cost is about 0.4 ms.

`MtpGraphRuntime::replay` copies the full-vocabulary logits (about 1 MB) to the host, scans them with `std::all_of`,
copies them again, and the caller scans them for the argmax. Reading the logits straight into the caller's buffer and
using a vectorising integer finite test changed the step from 1,605 to 1,623 us (no gain, same acceptance): the
0.5-0.7 ms between GPU busy time and wall time is not those host passes. Remaining suspects: launch cost of 75
kernels outside a CUDA graph, the two synchronous input copies, `prepare_position`, the stream synchronise. Larger
levers not tried: a reduced candidate vocabulary for the draft head (the target still verifies, so output is
unchanged, but acceptance may drop) and an on-GPU argmax (the caller applies a repetition penalty first).

### 27.18 Draft-step profile and a reduced draft head (2026-11-13, reverted)

One decode draft step (nsys, node tracing): wall 1,752 us; first kernel 357 us after the step starts and the last ends 323 us
before it returns (host work either side); 75 kernels, 1,072 us busy, essentially no gaps between kernels. The output head
`mul_mat_vec_q` (grid 248,320 rows = the full vocabulary) is **603 us (34% of the step)**; two `cpy_scalar_contiguous` of 79 us
each (grid 126,976) are another 157 us (a draft-state copy, probably 65 MB / 2).

Experiment: score only the first N rows of the draft head (`ggml_view_2d` prefix: no copy, logits index = token id, tail filled
with -inf); the target still verifies every token, so only acceptance can change.
16K MTP, 64 tokens, 3 reps + warmup, interleaved twice: full 66.63 / 67.11 tok/s (37 accepted); N=65,536 68.07 / 68.29; N=32,768
68.63 / 68.56 (37 accepted); N=16,384 72.47 / 71.78 (39 accepted, 24 cycles). Five-prompt suite (2K context, 200 tokens,
2 reps + warmup):

| prompt | full head | 32,768 rows | 16,384 rows |
|---|---|---|---|
| story | 56.46 (94/208 accepted) | 61.47 (96/206) | 58.35 (87/221) |
| math | 81.26 (124/148) | 80.20 (120/158) | 80.75 (121/154) |
| btree | 76.68 (114/170) | 81.16 (111/174) | **49.98 (65/266)** |
| leet | 87.29 (126/145) | 87.14 (119/159) | 86.23 (117/161) |
| palin | 91.79 (120/155) | 91.90 (119/160) | 79.32 (110/176) |

16,384 rows collapses acceptance on code-like text (btree 49.98, palin 79.32), so it is unsafe. 32,768 rows averages about +2.7%
but the run ranges overlap and acceptance falls on math (84% -> 76%) and leet (87% -> 75%): not a reliable gain, not adopted.
The earlier 16K-prompt result (+8% at 16,384 rows) was specific to the repetitive filler prompt.

Host-side note on Speedy's H2D: its "wait for rings" (9.3 ms of a 17.2 ms round) is a real wait. `--pcie-frac` is a static split of
the missing rows between PCIe and the CPU pool, tuned per machine (its docs say the default was wrong on the 3060 and P100, and
that CPU and PCIe share host memory bandwidth, so more is slower).

### 27.19 F16 draft KV: removes two full-cache casts per draft step (2026-11-13)

The draft's K/V state was F32; `attention_decode` casts an F32 cache to F16 over the whole capacity on every step (two
`cpy_scalar_contiguous` of 79 us each at 16K capacity, 8.4M elements). Storing the state as F16 makes `set_rows` do the same
F32 -> F16 rounding once per new row, so the attention inputs are bit-identical. nsys: casts per step 2 -> 0, GPU busy 1,067 ->
906 us, wall 1,787 -> 1,642 us (node-traced), draft state 65 MB -> 32.5 MB. 16K MTP: acceptance identical (37 of 64 and 242 of
400, same cycle counts); 64 tokens 67.42 / 68.13 tok/s (was about 67.2), 400 tokens 78.53 (was about 76.3).

### 27.20 Draft step host work: pinned logits and a vectorised finite test (2026-11-13)

NVTX split of one draft step (plain tracing, 1,454 us wall): `compute_launch` 1,070 us (906 us of kernels plus launch),
`get_logits` 167 us (1 MB D2H into pageable memory), `post` 137 us (finite scan + copies), `prepare` 41 us (rebuilds a
16,384-entry F16 mask), hidden read 19 us, embed 4 us, input copies 2.5 us. Changes: the logits scratch is
`cudaHostRegister`ed (D2H now 87 us) and the finite test is an integer exponent check that vectorises (`post` 105 us).
Draft step 1,454 -> 1,345 us; acceptance and cycle counts are unchanged (37 of 64, 242 of 400), so numerics are identical.
16K MTP: 64 tokens 67.66 / 68.01 tok/s, 400 tokens 80.62 (was 78.53 after the F16 draft KV). Not done: an on-GPU argmax would
remove the 1 MB readback and scans entirely (about 0.3 ms per cycle more) but needs changes in the speculation interface and
the repetition-penalty path.

### 27.21 Promotion step on a helper thread (2026-11-13, reverted)

Ran `qwen4exp_promotion_step` from the window commit on `std::async`, joined at the next window run, the next S=1 run and
teardown, so it overlaps the 2-3 draft steps (about 3 ms) that follow. Acceptance identical (37 of 64, 242 of 400, same
cycles). Speed: 64 tokens 67.99 / 67.33 tok/s (67.66 / 68.01 before), 400 tokens 81.22 (80.62): no measurable gain although
the step costs about 1.6 ms per cycle, so the cycle is not waiting on it the way the NVTX ranges suggested (or the join
still blocks on the first copy). Not adopted.

### 27.22 Expert-sum fusion in the verify window (2026-11-13, adopted)

The slot sum over the top-10 experts is applied to `hot_weighted + cold_weighted`, whose root is an ADD, so ggml-cuda's
`moe_weighted_reduction` fusion (it must start at a MUL) never matched and the 9 adds ran as separate `k_bin_bcast`
kernels (§27.12). Multiplying that sum by `scale_bias(weights, 0, 1)` (exactly 1.0) re-roots the chain at a MUL (window
graphs only: decode_mode, S > 1). nsys: kernels per cycle 3,782 -> 3,429, `k_bin_bcast` 821 -> 386, `moe_weighted_reduction_f32`
about 50 per cycle (one per layer). Interleaved A/B, two rounds, acceptance identical (37 of 64, 242 of 400):

| | fusion off | fusion on |
|---|---|---|
| 64 tokens | 67.53, 67.85 | 68.36, 68.73 (+1.2%, +1.3%) |
| 400 tokens | 79.29, 78.93 | 81.63, 80.73 (+3.0%, +2.3%) |

The fused kernel may sum in a different order than the chained adds; teacher-forced hashes for the window path should be
re-baselined if they are used as a gate.

### 27.23 Kernel budget of a verify window after the changes above (nsys node tracing, 22 windows, source 5f86bd6)

3,264 kernels and 18.0 ms of GPU busy time per window (window wall 45 ms under node tracing, which inflates launch cost):

| kernel | calls / window | us / window | avg us |
|---|---:|---:|---:|
| `mul_mat_vec_q` (dense projections) | 495 | 6,127 | 12.4 |
| `zm_gqa_split_kernel` (window attention, patch 0022) | 12 | 3,245 | 270 |
| `mul_mat_vec_q_moe` (hot experts) | 96 | 2,303 | 24 |
| `mul_mat_vec_f` | 264 | 1,709 | 6.5 |
| `quantize_q8_1` | 591 | 805 | 1.4 |
| `k_bin_bcast` | 376 | 664 | 1.8 |
| `gated_delta_net_cuda` | 108 | 579 | 5.4 |
| `rms_norm_f32` | 208 | 399 | 1.9 |
| `unary_op_kernel` | 270 | 301 | 1.1 |
| `zm_gqa_merge_kernel` | 12 | 234 | 19.5 |
| `topk_moe_cuda` | 48 | 228 | 4.7 |
| `zm_hc_mix_kernel` / `zm_hc_combine_kernel` | 97 / 96 | 207 / 175 | 2.1 / 1.8 |

The dense mat-vecs are 34% of the GPU time. At 12.4 us average for matrices of about 1 MB or less they are latency-bound
(fixed cost per launch), not bandwidth-bound (80 GB/s against a 936 GB/s card): fewer, larger launches (concatenating
projections that share an input, as attention_decode already does for q/k/v) is the lever, together with the 270 us
attention kernel (13% of the card's bandwidth, 3.2 ms per window). Neither is a quick change.

**Dense-projection concatenation (analysed, not built).** A GDN layer (36 of 48) reads `attn_qkv`, `attn_gate`, `ssm_alpha`, `ssm_beta`
from one normalised input (ggml_qwen4exp_graph_build.cpp:51-55). Aliasing `qkv` and `gate` as one row-concatenated tensor
(they would have to be adjacent in the dense arena and share a type) would save one `mul_mat_vec_q` launch per GDN layer
(about 36 per window, roughly 0.4 ms of GPU time), but the fused output [rows_total, n_tok] has to be sliced back into the two
tensors build_gdn consumes; for a window (n_tok > 1) those slices are strided and need a `ggml_cont` each, which costs the
launches saved. alpha/beta are small and probably a different type (F32/F16, `mul_mat_vec_f`). Estimated net gain 1% or less.

### 27.24 Hyper-connection fusion: what the tensors actually are (2026-11-13, analysis, not built)

GGUF headers (layer 0): `hc_attn_down` [10240 -> 320] Q8_0 (3.5 MB), `hc_attn_up` [320 -> 10240] Q8_0 (3.5 MB), `hc_attn_inject`
[10240 -> 4] BF16, `hc_attn_norm` [10240] F32; D*HC = 10,240 per token. Each mix is rms_norm*weight (already one fused
kernel) -> `mul_mat_vec_q` down -> scale + silu -> `mul_mat_vec_q` up -> `zm_hc_mix` (sigmoid, gate, sum over HC); two mixes per
layer plus the BF16 `inject` mat-vec and `zm_hc_combine`. So 192 of the 495 `mul_mat_vec_q` calls per window are these Q8_0
projections (about 14 MB of weights per layer): about 2.4 ms per window against a bandwidth floor of about 0.75 ms.

Speedy's `STRATA_HC_UPMIX` (up-projection and mix in one kernel, decode +5.4% on its stack) would here mean a custom Q8_0
integer mat-vec fused with the mix. Bit-identical results require the same q8_1 activation quantisation and accumulation
order as ggml's `mul_mat_vec_q`; anything else changes low bits and needs the layer-by-layer llama.cpp parity run (CLAUDE.md).
It would save one launch and one 40 KB intermediate per mix (about 96 launches a window): an estimated 1-1.5%. Not built. The
larger inefficiency is the tall-skinny Q8_0 mat-vecs themselves running at about 3x their bandwidth floor.


### 27.25 Draft vocabulary, and the ZeroMoE-vs-Speedy gap report (2026-11-13)

**Speedy's draft head is a curated token subset.** `strata generate --mtp-draft-vocab` (default `<mtp>/draft_vocab.bin`) restricts the
draft layer to a list of token ids: 40,525 (English/code, `mtp/rt/draft_vocab.bin`) or 106,299 (English/code plus CJK,
`data/draft_vocab.bin`). Our draft head scored all 248,320 rows: 603-645 us of a 1.35-1.75 ms draft step. New setting
`graph_mtp_draft_vocab = "<file>"` (a little-endian u32 id list, unique ids below the vocabulary; the same file works): the head tensor is
built from the gathered rows, the runtime reads back only those logits and expands them to the full vocabulary with -inf. The target
still verifies every drafted token, so output cannot change; only acceptance can.

* 16K MTP, real config key, 106,299-id list, 3 interleaved rounds: 64 tokens 68.02 / 68.89 / 63.72 -> 69.32 / 69.39 / 68.63; 400 tokens
  80.05 / 80.13 / 78.67 -> 83.43 / 81.93 / 80.98 (+2.2..+4.2%); accepted 37 of 64 and 242 of 400 in every run.
* Six-prompt suite (`bench/prompts/mtp_suite`, 2K context, 200 tokens, 2 reps): acceptance within 4 accepted tokens of the full head with
  both lists (the two lists gave identical counts on these English/code prompts); per-prompt speed within +-10% noise (two reps).
  A naive prefix of the vocabulary (first 16,384 ids, §27.18) collapsed acceptance on code; a curated list does not.
* Needs the file: the 16K bench config points at Speedy's `data/draft_vocab.bin`; remove the line on a machine without it. The ids are
  the model's token ids (same tokenizer), so a list built for another vocabulary must not be used.

**`tools/mtp_gap_report.py`** prints ZeroMoE (nsys NVTX/kernel trace + bench log) and Speedy (`strata generate --stats` log) in the same
categories. Capture: `nsys profile --trace=cuda,nvtx --cuda-graph-trace=node -o p zeromoe bench ...; nsys export --type sqlite p.nsys-rep`,
run with `ZEROMOE_QWEN4EXP_COLD_FUSED_TIMING=1` for the cold-expert counts, then
`tools/mtp_gap_report.py --ours-sqlite p.sqlite --ours-log bench.log --ours-toks <unprofiled tok/s> --speedy-log speedy.log`.
Profiled ZeroMoE times are inflated by node-level tracing (use them for proportions); Speedy's are its own unprofiled counters.
Output for the 16K configuration above (one 64-token request; ZeroMoE tokens/round 2.21 includes the start-of-request cycles):

```
                                                                                ZeroMoE                  Speedy
decode tok/s                                                                      83.40                   93.23
tokens per round                                                                   2.21                    1.68
ms per round (unprofiled)                                                          26.5                    18.0
ms per emitted token                                                              11.99                   10.73
-- per round, profiled ZeroMoE (node tracing inflates) vs Speedy --                                            
verify window wall                                                                 43.7                       -
  GPU kernels busy in the window                                                   18.0                       -
  kernels launched per window                                                      3264                       -
outside the window (cycle - window)                                                 6.5                       -
  draft                                                                            3.12                    0.73
  promotion / adaptive tier                                                        1.71                   0.084
  commit (includes promotion)                                                      2.12                   0.011
cold work: PCIe rings wait                                                            -                    9.35
cold work: CPU pool                                                               10.31                    6.51
-- cold experts --                                                                                             
distinct cold experts / layer / round (CPU)                                        3.69                    1.39
distinct cold experts / layer / round (PCIe)                               0 (not used)                    0.31
routed-expert miss rate / hit rate                                                    -               91.2% hit
PCIe probe                                                           12 GB/s (not probed)               12.3 GB/s
-- ZeroMoE GPU kernel groups (per window) --                                      calls                      ms
  dense mat-vec                                                                    1350                    8.63
  attention (window)                                                                 24                    3.47
  hot experts (moe mat-vec)                                                         288                    2.81
  elementwise / copies / other                                                      743                    1.19
  hyper-connection + norm                                                           571                    1.01
  GDN                                                                               288                    0.89
per layer: window wall / layer (us)                                                 910  375  (Speedy whole round / layer)
```

Reading it: per emitted token we are at 12.0 ms against Speedy's 10.7 (12% apart at 83 tok/s). The gap is in (1) cold experts, 3.69
distinct per layer per round on the CPU against 1.39 on the CPU plus 0.31 over PCIe; (2) the draft, about 3.1 ms per round against
0.73; (3) promotion/commit bookkeeping, about 2 ms against 0.1; (4) the window itself, 910 us per layer profiled against Speedy's 375 us
for its whole round.

### 27.26 Same-text benchmarking, Speedy's expert profile, and the idle VRAM reserve (2026-11-13)

**Free-running text is not a fair A/B for anything that touches numerics.** A different hot set or kernel shifts logits slightly, the
greedy continuation changes, and draft acceptance (tokens per cycle) moves with it: a reserve-trim run showed 92.6 tok/s at 400 tokens
(2.86 tokens per cycle) against 82 (2.55) with only about a 1% real change in ms per cycle. New benchmark aids (greedy MTP only):
`ZEROMOE_MTP_FOLLOW_DUMP=<file>` writes the emitted token ids of a run; `ZEROMOE_MTP_FOLLOW_FILE=<file>` makes the target emit exactly those
ids (`SpecConfig::follow`; the draft still proposes its own argmax and the target computes everything), so every configuration emits the
same text and tok/s differences are cycle cost. Compare with ms per cycle = emitted / tok/s / cycles.

**Speedy's expert ranking is not better for this workload.** `data/expert-profile.bin` (`STRP`: 24-byte header, 24,576 (layer, expert) pairs
hottest first, then a slot map) converted to a usage file (count = 24,576 - rank) and used as `pin_file`: 64.51 vs 69.21 tok/s at 64
tokens and 78.60 vs 81.65 at 400, cold experts per layer 3.93 vs 3.95 and 3.74 vs 3.16. Dropped.

**The decode reserves are larger than a 16K MTP decode allocates.** nvidia-smi during a 400-token decode peaks at 22,184 of 24,576 MiB
(2.3 GiB idle) while the hot-set budget reserves about 4.25 GiB (workspace 0.5 + construction margin 1.25 + draft allowance 2.5; the
draft weights are 1.97 GiB with the reduced draft head). New setting `graph_decode_reserve_trim_mib` (default 0; planner, admission
and arena margin all honour it; the draft build keeps its own hard cap). Same-text A/B (`graph_option_b_global_top_k = 14000`, two
interleaved rounds), ms per verify cycle:

| trim | resident experts | 64 tokens | 400 tokens |
|---|---|---|---|
| 0 | 13.33 GiB (about 10,300) | 33.16, 32.93 | 30.79 |
| 800 MiB | 14.11 GiB (12,082 selected) | 32.05, 32.04 | 30.20, 30.49 |
| 1,500 MiB | 14.80 GiB | 31.76, 31.62 | 30.20, 29.89 |

About -3% per cycle at 64 tokens and -1..-2% at 400 (promotion converges the hot set during a long decode, so the starting size matters
less). The 16K bench config enables 800 MiB (1.5 GiB stays idle); no out-of-memory failure in any run.

Note the cold-expert counter during this study: 3.9 distinct cold experts per layer per round at 64 tokens falling to 3.1 at 400.
Speedy's 1.7 (1.39 CPU + 0.31 PCIe) at the same context is still 2x lower; the hit-rate gap is not closed by the resident-set size alone.

### 27.27 Promotion parameters on identical text: the default is at the knee (2026-11-13)

Same 400-token text for every row (`ZEROMOE_MTP_FOLLOW_FILE`), the committed 16K config, ms per verify cycle (4 rounds for the default and
24/40/2, 2 rounds for the rest; tokens per cycle identical within a length). This replaces the free-running promotion sweep of 27.4, whose
"cap 4 is +7% at 64 tokens" was a text-path artefact (on identical text cap 4 is 11% slower per cycle at 400 tokens and not faster at 64).

| cap / burst / min_misses | 400 tokens: ms/cycle | cold experts per layer | 64 tokens: ms/cycle |
|---|---|---|---|
| 4 / 0 / 2 | 34.44 | 5.34 | 31.80 |
| 8 / 8 / 2 | 32.01 | 3.73 | 31.71 |
| **12 / 20 / 2 (default)** | **31.03** | 3.09 | **31.63** |
| 24 / 40 / 2 | 30.78 | 2.72 | 31.92 |
| 48 / 80 / 2 | 30.77 | 2.62 | 32.44 |
| 96 / 160 / 2 | 30.76 | 2.62 | 32.30 |
| 12 / 20 / 1 | 30.89 | 3.10 | 32.51 |
| 24 / 40 / 1 | 32.00 | 2.58 | 35.25 |

More promotion lowers the cold-expert count to a floor of about 2.6 per layer per window but saves under 1% of a 400-token cycle and costs
1-3% at 64 tokens (more copies and table writes per step); the default stays. The floor is the practical limit of promotion with about 12k
resident experts: Speedy's 1.7 (1.39 CPU + 0.31 PCIe) needs either about 30% more resident experts or its PCIe streaming of part of the misses.

On this text path the committed config measures 89.4-90.3 tok/s at 400 tokens (2.78 tokens per cycle, 31.0 ms per cycle); on the other path
(2.55 tokens per cycle) 82. Both are real runs of the same engine; the difference is only how predictable the continuation is.

### 27.28 Batching the promotion step (Speedy swaps every 4 rounds): slower per cycle (2026-11-13, reverted)

Plan, copy and route-table writes only every N steps (misses still counted every step, budget accumulated), identical 400-token text, 3 interleaved
rounds, ms per verify cycle (cold experts per layer in brackets):

| interval | 64 tokens | 400 tokens |
|---|---|---|
| 1 (default) | 31.52 (3.26) | 31.71 (3.09) |
| 2 | 33.02 (3.59) | 32.52 (3.31) |
| 4 | 33.79 (3.74) | 33.98 (3.58) |
| 8 | 34.16 (3.97) | 35.36 (4.09) |

Every extra cold expert per layer costs about 49 us x 48 layers (2.4 ms per cycle), more than the table writes and copy submissions saved
(about 1 ms of the 1.6 ms step). The per-step promotion is right for this CPU; the setting was reverted.

### 27.29 Why a PCIe-assisted cold path cannot pay here, even with a captured graph (analysis, 2026-11-13)

Per cold expert (gate+up+down, about 1.35 MB): PCIe copy at 12 GB/s = 112 us before any launch or compute (measured assist path: about 220 us per
assisted expert end to end, 78 us of it a wait after the CPU had finished); CPU fused op = about 49 us per expert (190 us for 3.87 experts). With
3.1-3.9 distinct cold experts per layer, assisting one expert leaves the CPU 2.1-2.9 experts = 100-140 us, so the GPU path (at least about 150 us even
with zero launch overhead) is the longer one; it only wins on layers with about 6 or more distinct cold experts (under a fifth of them), a ceiling of
about 0.5 ms per cycle. A captured CUDA graph removes launch cost, not the copy. Note the 17% slowdown in 27.15 was measured on free-running text with
acceptance falling 37 -> 34-35, so part of it was text path; the per-call arithmetic above is what rules the idea out. Speedy's PCIe share (0.31
distinct experts per layer, 34% of its misses) overlaps the transfers with GPU work for other layers; that needs the next layer's routing known earlier
than the router provides it (our next-layer prediction recall was too low, 27.x/handoff section 4).

### 27.30 Dense Q8_0 mat-vec: a purpose-built kernel is about 2x faster per call, worth under 2% of a window (2026-11-13)

`bench/kernels/q8_matvec_bench.cu` (standalone; build with nvcc against the ggml headers and libs, e.g.
`nvcc -O3 -arch=sm_86 -I<ggml>/include q8_matvec_bench.cu -lggml -lggml-base -lggml-cuda`) times ggml's `mul_mat` (quantise + `mul_mat_vec_q`) against a
kernel written for the hyper-connection up-projection shape (Q8_0 weights, 10,240 rows x K=320, 2-4 token columns). One lane per (row, quarter of the
32-wide block), 8 rows per warp, plain 16-bit loads for the 34-byte blocks, `dp4a`, two xor shuffles:

| tokens | ggml (quantise + mmvq + launch) | purpose-built | speed-up |
|---|---|---|---|
| 2 | 14.66 us | 7.58 us | 1.9x |
| 3 | 17.08 us | 8.37 us | 2.0x |
| 4 | 19.23 us | 8.99 us | 2.1x |

Not bit-exact as written (31% of outputs identical, max relative difference 1.1e-3 on random data): it sums the four quarter partials in a different
order than ggml. Making it identical means mirroring ggml's per-lane block assignment and its xor-shuffle plus cross-warp reduction for K=320 (10
blocks), then a bitwise check against the ggml output. In the engine: 96 hyper-connection up-projection calls per window x about 7 us saved = about
0.7 ms (under 2% of a 35-40 ms window). The other dense shapes (5120/1280/3072-grid mmvq, 6.1 ms per window in total) have a similar bound, so a full
set of custom Q8_0/Q-type mat-vec kernels is worth roughly 3 ms per window (7-9%) at best, each with the exactness work above. Not built.


**Correction and result for 27.30: the exact kernel.** The first version above was not bit-exact and its 2x included launch overhead. A bit-identical
version is now in `bench/kernels/q8_matvec_bench.cu`: one warp per row reproducing ggml's arithmetic exactly (thread tid = 32*ty + tx takes blocks
kbx = 8*ty + tx/4 + 32*n, quarter tx%4, accumulating (d_w*d_x)*sumi in order of n; warps 1-3 added into warp 0 per lane as ((w0+w1)+w2)+w3; then a
32-lane xor butterfly), with ggml's own quantiser formulas (d = amax/127, q = roundf(x/d), ds = half2(d, sum)). Against ggml's output it is
**100% bitwise identical** for 2, 3 and 4 token columns (20,480 / 30,720 / 40,960 of the same count, max relative difference 0). Kernel-only times
under nsys (3 tokens, 10,240 x 320 Q8_0): ggml `mul_mat_vec_q` 11.04 us + `quantize_q8_1` 2.24 us = 13.3 us; exact kernel 8.23 us + quantiser
1.32 us = 9.6 us, i.e. **-28% (-3.7 us per call)**. In the engine that is 96 up-projection calls x 3.7 us = about 0.35 ms per window (under 1%); the
other dense shapes have a similar bound, so a full set of exact Q8_0 kernels is worth roughly 1.5 ms per window (about 4%), not the 7-9% estimated
before. Not built.

### 27.31 The MTP-path gap: a fixed-width verify window (2026-11-13)

**Structural difference.** `GraphWindowTarget::step_batch` (core/qwen4exp_graph_mtp.cpp) always runs the window graph at `window_` tokens and pads
the tail ("the graph always runs window_ tokens; the tail is padding"); there is one window graph. Speedy captures 1-, 2-, 3- and 4-token windows
and extends a round with another guess only while the draft is sure of it (`--spec 4 --spec-min-p 0.5`); on the 16K text that averaged one guess
per round. Our verify width is fixed at 3 tokens (k=2) every cycle.

**Each verify token is expensive.** Identical 400-token text (`ZEROMOE_MTP_FOLLOW_FILE`), ms per verify cycle by window width: 2 tokens (k=1) 25.25,
3 tokens (k=2) 30.87, 4 tokens (k=3) 37.71, i.e. +5.6 and +6.8 ms per extra token (about 20% of a cycle). Fixed k=3 against k=2: 70.98 vs 70.29
tok/s at 64 tokens, 88.40 vs 90.00 at 400 (a third guess about breaks even: it buys about half a token for about 6.5 ms).

**The draft's confidence predicts acceptance well for the 2nd and 3rd guesses** (120 logged cycles, k=3): 2nd guess p >= 0.8 accepted 100% (80
cycles), 0.6-0.8 78%, 0.4-0.6 71%, < 0.4 25% or less; 3rd guess p >= 0.8 96% (73), 0.6-0.8 50%. The first guess's probability is poorly calibrated
(0.3-0.4 even when all three are accepted). A model using the measured window costs (and 16.6 ms for a 1-token step) and the logged accepted prefix:
fixed k=2 85.8 tok/s, fixed k=3 88.2, gate guesses 2-3 at p >= 0.8 92.6, gate every guess at 0.8 95.9: **about +8-12% over fixed k=2**, the largest
lever found in the MTP path.

**It needs real per-width graphs.** Gating guesses inside the existing padded 4-token graph (temporary `min_p` switch, reverted): 78.10 vs 91.44 tok/s
at 400 tokens and 55.04 vs 70.22 at 64; a cycle costs 39.7 ms however few guesses are real, because padded rows are computed in full (plus about 2 ms
of host softmax for the gate). Realising the gain needs window graphs for 1..4 tokens that share the KV / GDN state arena, the dense and expert
arenas and the promotion route tables, and a per-cycle choice of width from the draft's confidence. The first guess should then also be gated
(gate_first in the model), which needs a 1-token path that is not a padded window either.

### 27.32 Plan: variable-width verify windows (the remaining MTP-path lever, not started)

Why it is a refactor: `g_graph` (one global decode graph) owns the decode hot set's own expert arena (device 7.26 GiB + soft tier 6.03 GiB at 16K =
the 13.3 GiB of resident experts), the KV/GDN/PLE state arena, the per-layer early-ready lanes and the promotion route tables; building it takes
about 2.2 s. A second width cannot be an ordinary second graph (it would need another 13 GiB of experts).

Rejected shortcut: masking padded rows' expert routes in the 4-token graph removes only their cold-expert cost (about 2.8 ms of the 6.5 ms per row);
dense, attention, GDN and hot-expert work per row remain, and with those costs the gated model is about break-even.

Steps, each measurable on identical text before the next:
1. **Shared-arena window graphs.** Build window graphs for widths 2, 3, 4 (and use the existing S=1 decode graph for 1) that borrow one owner's dense
   arena, split/soft expert arenas and KV/GDN state arena (the dense/expert borrowing from the prefill owner in
   `qwen4exp_full_graph_decode_prepare` is the pattern; the state arena needs the same treatment). Measure: ms per cycle at each width must match
   the single-width numbers above (25.25 / 30.87 / 37.71 ms) and VRAM must not grow beyond each graph's scheduler workspace (about 0.23 GiB each).
2. **One residency, many tables.** Promotion (`qwen4exp_promotion_step`) and the route tables must update every width's lanes and device tables
   (today per graph); window commit / checkpoint restore must act on the shared state once.
3. **Width choice.** `speculate()` drafts up to 3 guesses and stops at the first with draft probability below tau (the 2nd/3rd guesses are well
   calibrated: p >= 0.8 accepted 96-100%); the target runs the matching width. Compute the probability on the device or from the subset logits
   (host softmax over 248k logits cost about 2 ms per cycle in the experiment).
4. **Gate the first guess** (Speedy's behaviour) via the S=1 graph; its probability is poorly calibrated, so tune tau on the suite, not one prompt.

Projected (model, identical text): fixed k=2 85.8 -> 92.6 (gate guesses 2-3) -> 95.9 tok/s (gate all), i.e. +8-12%; on the benchmark's own text
(82 tok/s) that would be about 89-92. Risk: four graphs' CUDA-graph captures and lanes; the state handoff paths (commit, restore, PLE history)
must be single-sourced.

**Feasibility of step 1 (checked in the code, 2026-11-13).** The borrowing machinery already exists: `build_one(state_source, dense_source,
expert_source)` in `qwen4exp_full_graph_decode_prepare` builds decode `FullGraph` instances that take the KV/GDN/PLE state (`state_source_graph`),
dense weights (`dense_source_graph`) and expert arena (`expert_source_graph`) from another graph while keeping their own tensor handles (used today
for prefill-to-decode borrowing and the Phase-2 three-instance split). `init_device_expert_arena` on a borrower copies the owner's hard arena,
placement (`device_expert_layers`, `split_gpu_expert_ids`) and buffer, and address lookups go through `expert_arena_owner()` so siblings bind the
same physical records; the soft tier is allocated only on the owning graph. What is missing for variable-width windows: (a) `build_one` takes `S`
from the global `engine.qwen4exp_decode_window` - it needs an explicit width; (b) a registry of width graphs next to `g_graph` and a lookup in
`qwen4exp_full_graph_window_run` / `_window_commit`; (c) promotion and route-table writes applied to every width graph's lanes and device tables
(`promo_layers`, `early_ready`), since each graph owns its own tables; (d) the window's GDN/conv snapshot tensors are per graph, so commit must use
the graph that ran the window. First experiment: a width-2 sibling with promotion off, checking VRAM growth (should be one scheduler workspace,
about 0.23 GiB), per-cycle cost (about 25 ms) and identical logits against a standalone width-2 graph.

### 27.33 Variable-width verify windows: prototype works, gain does not materialise (2026-11-13, reverted)

Prototype (diff kept as `build_mtp_results/2026-11-13-variable-window/variable-width-window-prototype.patch`, untracked): `ZEROMOE_TMP_WINDOW_WIDTHS`
builds verify-window siblings of other widths through `build_one(owner, owner, owner)` after the main window graph; a registry next to `g_graph`
swaps the right width into `g_graph` before `decode_prepare` (carrying `decode_last_pos`), so commit, checkpoints and the PLE fast path act on the
graph that runs; checkpoint restore accepts siblings sharing the state arena; the rebuild and prefill paths put the owner back first; the MTP
target runs the narrowest width that holds the drafted tokens; `ZEROMOE_TMP_MTP_MIN_P` gates guesses after the first on the draft's probability.
A width-2 sibling costs 0.62 GiB of VRAM; two siblings plus the 800 MiB reserve trim left no room for the draft head (out of memory).
**Promotion must be off**: it swaps experts in the shared arena but rewrites only the active graph's route tables.

Identical text, promotion off in every arm, ms per window by width (temporary per-width timer): width 3 alone 35.55 ms; forced width 2 on the
sibling 29.46 ms (native width-2 graph 31.3-31.9 ms per cycle: the sibling is not slower); mixed run (gate 0.6) width 2 25.01 ms x 31 windows,
width 3 36.44 ms x 126 (only 20% of windows narrowed, width 3 +0.9 ms). End to end: 64 tokens 77.77 (fixed) -> 74.02 (gate 0.8) / 74.90 (gate 0.6);
400 tokens 67.44 -> 65.50 / 66.19. The confident text narrows few cycles, a narrowed cycle that would have accepted its second guess loses a
token, and the saving per narrowed cycle (about 10 ms) does not make up for it. The model of 27.31 (+8-12%) assumed a 4-token window with a
1-token path and no VRAM cost; that needs three siblings (about 1.9 GiB taken from the hot set) and the fixed 4-token window is already slower
than 3 here (88.4 vs 90.0). Not pursued further on this machine.

### 27.34 Speedy with `STRATA_VERIFY_DEFER_CPU=0` against ZeroMoE (2026-11-13)

Same 15,639-token prompt (`ids16k.txt`), 64 new tokens, GPU 0, Speedy `--spec 4 --prefill 4096 --kv int8`, 3 interleaved runs each.

| | tok/s | rounds | tokens/round | ms/round | rings / pool ms per round | CPU / PCIe experts per layer |
|---|---|---|---|---|---|---|
| Speedy, deferral on (default) | 96.26 / 95.54 / 95.50 | 26 | 2.50 | 26.1 | 10.2 / 12.0 | 2.42 / 0.74 |
| Speedy, deferral off | 73.18 / 74.94 / 74.57 | 33 | 1.97 | 26.5 | 12.1-12.3 / 10.5-11.2 | 2.20 / 0.65 |
| ZeroMoE (this branch, k=2) | 72.18 (1 run; 73.23 over 5 at `6039349`) | 28 | 2.29 | 31.7 | - | - |

- Turning the deferral off costs Speedy 22.5% (95.8 -> 74.2) while its cost per round barely moves (26.1 -> 26.5 ms). The loss is in
  tokens per round (2.50 -> 1.97): the deferred rows change the logits, so the text and the draft acceptance change, not the round cost.
- With deferral off, Speedy and ZeroMoE are at parity at 64 tokens (74.2 vs 72-73). Speedy still spends about 5 ms (16%) less per round,
  which ZeroMoE makes up with more tokens per round (2.29 vs 1.97).
- The three texts diverge at the first or third token (Speedy on/off differ from token 3; ZeroMoE shares no prefix with either), so this
  is a free-running comparison and the tokens-per-round column carries text-path noise of the order seen in 27.x (about +-5%).
- Conclusion: most of Speedy's 20-30% lead on this prompt comes from an output-changing approximation, not from a faster exact pipeline.
  The exact-path gap is the per-round cost (31.7 vs 26.5 ms). Logs: `build_mtp_results/2026-11-13-speedy-defer/` (not tracked).
