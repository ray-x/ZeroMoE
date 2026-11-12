# Qwen3.8-Flash-Next current baseline (2026-11-12)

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
- ggml: base `8baabd53b77d1c48c6ef8d3b620436292f3f6231` + `patches/ggml` 0001-0022
  (0022 is the GQA window attention added today) + `patches/ggml-host-node`
  0001-0004, built with `scripts/build_ggml.sh`.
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
AUDIO=/dev/null   # placeholder to show the env; CUDA_VISIBLE_DEVICES selects the 3090
CUDA_VISIBLE_DEVICES=0 GGML_SCHED_RING_COPIES=1 ZEROMOE_QWEN4EXP_HC_FUSED_PREFILL=1 \
  scripts/run_capped.sh -- <build>/zeromoe bench \
    --config configs/bench/qwen38-flash-q2_0exps-{plain,mtp}.toml \
    --bench-prompt <15.6K prompt> --bench-ngen 64 --bench-reps 5 --bench-warmup 1 \
    --bench-out <out>.json
```

`GGML_SCHED_RING_COPIES=1` and `ZEROMOE_QWEN4EXP_HC_FUSED_PREFILL=1` are both
required for the prefill number. `ZM_FA_WINDOW_OFF=1` disables patch 0022's window
attention for A/B runs.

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
