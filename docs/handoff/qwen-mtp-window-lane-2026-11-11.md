# Qwen4Exp MTP: the verify window was not using the early-ready lane

2026-11-11. Source `qwen-launch-hiding`, commits `eea0dd5`, `a9af1f2`,
`423c8a4`. Artifacts: `build_mtp_results/2026-11-11-bisect/`.

## Result

| workload (16K, 15,639-token prompt, 64 generated, 3 reps + warmup) | before | now |
|---|---:|---:|
| decode plain | 48.37 | 48.09 (unchanged, within noise) |
| **decode MTP (k=2)** | **48.49** | **55.78** (55.78-56.04) |
| prefill plain | 2,024.04 | 2,010.68 (2005.81-2020.07) |
| prefill with MTP resident | ~1,970 | 1,996.6 |

29-token prompt, 463 generated, k=3, 12,000 requested hot (clamped 10,345):
MTP 50.39 -> **54.78** (63.4 -> 58.3 ms/cycle), acceptance unchanged
(145 cycles / 433 drafted / 317 accepted = 73.2%).

Gates on the 3-rep 16K MTP run: `[MOE-GRAPH-GATE] policy=required
memory_plan=fits graph_decode_runs=97 layered_s1_forwards=0
legacy_s1_expert_dispatches=0`; `tools/check_full_graph_moe_run.py --full-fit`
PASS; `tools/build_provenance.py check` PASS `dirty=False` at `423c8a4`.
Teacher-forced plain-path A/B: 64/64 identical, step0 `0x29fa2818f67dee5b`.

## What was wrong

`early_requested` required `g.S == 1`, so every MTP verify window built its
cold-expert branch as an ordinary in-graph CPU node: per layer the GPU waited
for the D2H of the layer input, the entire cold FFN on the CPU, then the H2D of
the result, serialised against the hot branch. Cold MoE was 85-97 ms of a ~100 ms
window (29-token prompt) and 58.6 ms at 15.6K.

`EarlyReadyLane` is `n_tok`-aware end to end -- `prepare()` sizes the private CPU
graph `[d,1,n_tok]`, the route tables `[n_tok,k]` and the cold output, and `run()`
unions the owned experts across the token rows before the residency load -- so
only the caller gate excluded windows. Enabling it for `S <= 8` is the fix.
Window numerics are unchanged (same fused operator, same routes): the per-run
draft counters match the pre-change build exactly (145 cycles / 433 drafted /
317 accepted).

`[MOE-GRAPH-GATE]` also reported `graph_decode_runs=0` for MTP even though every
window replays the decode graph, so the onboarding gate could not see the
deploys that actually ran. Each successful window replay is now accounted like
the S=1 path (`a9af1f2`).

## Draft reserve: 3 GiB -> 2.5 GiB (`423c8a4`)

The shared Q4_K_M draft loads 2,414,401,280 B of weights plus 2 MiB state and
~1.2 MiB workspace = 2.25 GiB, so the 3 GiB budget held 0.75 GiB that is never
allocated. That reserve is charged against the trunk hot set in the planner,
auto-K and decode admission; at 16K it cost ~350 hot experts.

`[OPTION-B] global top-K reduced 12000 -> 10460` (was 10107). Gain 54.00 ->
55.78 (+3.3%). `device_budget` is a ceiling check (weights+state+workspace must
fit), not an allocation size, so 2.5 GiB is safe with a 0.25 GiB cushion.

## Measured and rejected this round

| change | 16K MTP decode | verdict |
|---|---:|---|
| `graph_early_ready_prelaunch = true` (launch-ahead, patch 0004) | 53.67 | pregate engages, but slower; keep off |
| window cold experts via the unfused ggml path | 52.10 | fused operator is 7% better; keep it |
| `spec_draft_n_max = 3` | 49.84 | acceptance drops to 65.1% at 16K |
| draft reserve 3 GiB (previous) | 54.00 | 0.75 GiB of dead reservation |

## Where the remaining 4.2 tok/s is (55.78 -> 60)

Correction to the earlier record: our v0.0.1 binary (`ea2b200`, built here
against the same ggml) measures **49.43 tok/s** on the 29-token prompt, not 83.
At a pinned hot set of 9,000 experts v0.0.1 is 61.6 ms/cycle and HEAD was 71.9
before this change / 65.9 after, so ~4.3 ms/cycle of code-level difference
remains unexplained -- a 159-commit bisect is the way to find it, and it must
patch the window-lane gate into every candidate to be homogeneous.

Other levers, in order: trim the planner's over-provisioned construction reserve
(`kConstruction` 1 GiB + `kSafety` 256 MiB, worth ~+350-700 hot experts), and
the draft step cost (1.25 ms/draft vs Speedy's 0.23 ms/draft).

### Re-measured after the reserve probe: 56.16 (55.03-56.35), 3 reps

16K window split (S=3, markers): `attn=8.52 hc=1.38 moe=28.7-39.4 gap=0.07
total=38.7-49.4 ms`. Cold MoE is still ~10 ms/token -- the same as an S=1 token.
At ~5 distinct cold experts x 48 layers x 1.3 MB per token that is ~30 GB/s,
i.e. 75-85% of achievable DDR4 bandwidth, so the cold path is at the hardware
limit and the only way to cut it is MORE HOT EXPERTS.

## Negative results this round (all measured, all rejected)

| change | 16K MTP decode | why it failed |
|---|---:|---|
| auto-K reserve aligned to the planner (no 256 MiB safety, 32 MiB/slot workspace) | 54.76 | +269 hot experts but `[QWEN4EXP-PLAN] required=23.21 available=23.33` left 0.12 GiB free, and with no free VRAM **expert promotion cannot move experts** -- promotion is worth +2.2% here (on 55.78 vs off 54.58), so the static gain lost more than it won. Reverted (`9376600`). |
| `qwen4exp_option_b_global_top_k = 10000` | 52.69 | non-monotonic: k=10,729 -> 54.76, k=10,460 -> 55.78, k=10,000 -> 52.69, k=9,200 -> 55.31. The auto-K clamp at 10,460 is already the best point. |
| `expert_promotion = "off"` | 54.58 | promotion is a real +2% at this workload even at 64 generated tokens. |

## The bisect is not viable (measured, not assumed)

`ea2b200 -> 271fee4` at a pinned 9,000-expert hot set was launched with an
era-aware promotion key. Both mid-range candidates (`5674aa3`, `8ee02f9`)
measure **157 ms/cycle (19.8 tok/s)** because at those revisions the early-ready
lane is not instantiated at all for this model (0 `[OPTION-B-EARLY-READY]`
lines; the mixed-quant Q2_0/Q8_0 cold path only became lane-eligible in
`c52d777`). That is a 2.5x swing that swamps the 17% signal, and it is
non-monotonic across the range, so bisect cannot converge on the 4.3 ms/cycle.
The v0.0.1-vs-HEAD comparison itself is sound (both endpoint runs show the 48
lane lines), but locating it needs a hand-rolled, per-commit-patched sweep, not
`git bisect`.

## What >60 actually needs

Cycle is 47.8 ms for 2.67 tokens (81% acceptance, k=2). 60 tok/s needs
44.4 ms. The static hot set cannot simply be raised: the reserve accounting and
the k sweep above show the trunk is already at the VRAM/promotion balance point.
The one remaining source of ~1.0-1.5 GiB is the **draft checkpoint itself**:
ours allocates 2.31 GiB of device state (2,414,401,280 B weights + 65,011,712 B
state) against Speedy's 900 MiB. A Q3_K_M/Q2_K requant of the same NextN head
would free ~0.5-0.8 GiB for hot experts *and* speed up the draft steps, at the
cost of draft acceptance (currently a strong 81% at k=2 vs Speedy's 57% at k=3).
That is an artifact decision, so it needs the user's call.

## The draft-artifact axis is closed (measured)

Requantizing the same NextN head with `llama-quantize --allow-requantize`:

| draft quant | file | device weights | acceptance (k=2) | 16K decode |
|---|---:|---:|---:|---:|
| **Q4_K_M (current)** | 1.91 GB | 2,414,401,280 B | **81.2%** | **56.16** |
| Q3_K_M | 1.36 GB | 1,866,734,208 B | 67.9% | 48.90 |
| Q5_K_M | 2.13 GB | — | — | does not fit (draft weights+KV > admitted free VRAM) |
| Q6_K | 2.36 GB | — | — | does not fit |

Draft quality dominates: a 0.5 GiB VRAM saving (+~350 hot experts, ~+1%) costs
13 points of acceptance (-12%). Higher quality does not fit at any reserve this
workload can afford. The rejected quantizations were deleted; the Q4_K_M
checkpoint is untouched.

## The live admission evicts 900 experts, and reclaiming them is a net loss

`[OPTION-B] decode hotset admission: selected=10460 evicted=900 resident=13.33
GiB budget=13.34 GiB available=18.07 GiB`: the graph-build-time budget is
1.4 GiB smaller than the startup plan assumed (the post-prefill free figure is
18.07 GiB, not ~19.5), so 900 of the planned experts are evicted.

Raising the budget back (0d004e8, reserve aligned to the planner) made decode
**slower** (54.76 vs 56.16) despite +269 resident experts, because promotion
needs free VRAM to move experts and that change left 0.12 GiB. `graph_alloc_floor_mib`
768/512 does not move this budget at all (13.34 GiB unchanged; it only bounds
the separate decode-graph admission). So the decode hot set is NOT the limiter:
free-VRAM headroom is, because it is what lets promotion work.

## Status vs the target

| | target | best verified |
|---|---:|---:|
| 16K prefill | > 2,000 | **2,010.68** |
| 16K decode MTP | > 60 | **56.16** (55.03-56.35, 3 reps) |
| 16K decode plain | > 60 | 48.09 |

Every lever tried is measured and recorded above. The cold MoE is at 75-85% of
achievable DDR4 bandwidth, the draft is at its quality/size optimum, and the
decode hot set is bounded by the free VRAM that expert promotion itself needs.
Reaching 60 at this workload therefore needs one of: more VRAM headroom on the
device, a faster Q2_0 cold-expert kernel (the current one is ggml patch 0016 at
2.2x per thread), or a cheaper per-window fixed cost (attention is 8.52 ms of a
47.8 ms cycle at batch 3).

## Why the cold-expert path is slow: the experts are IQ2_S and their dot has no VNNI kernel

Direct `ggml_vec_dot` micro-benchmarks at the expert shape ([2560x640] gate/up,
[640x2560] down, weights cache-resident, 12 threads):

| weight type | gate/up GMAC/s | down GMAC/s |
|---|---:|---:|
| **IQ2_S (what this model uses, `type=22`)** | **43.3** | 41.4 |
| Q2_0 (our patch 0016 adds a VNNI kernel) | 70.2 | 62.1 |
| Q4_0 | 61.8 | — |

`ggml/src/ggml-cpu/arch/x86/quants.c` has exactly one IQ2_S dot variant:
`#if defined(__AVX2__)` with a 1024-entry `iq2s_grid` lookup, `maddubs_epi16`
and `madd_epi16`, falling back to the generic scalar loop otherwise. There is no
AVX-512 / VNNI path, unlike Q2_0 (patch 0016), IQ1_S (0013) and IQ3_XXS (0017)
in our own series.

Consequence for the targets: the cold path is ~58% of the MTP cycle. At the
IQ2_S rate it costs ~26 ms/window; at the _Q2_0_ kernel's rate the same bytes
would cost ~16 ms, which is the difference between the current 58.3 tok/s and
~74 tok/s (and would lift plain decode from 47.8 to ~69). So the missing VNNI
IQ2_S kernel is exactly the size of the remaining gap.

## Thread count and parity (corrected)

An earlier note blamed the 12-thread decode setting for breaking teacher-forced
parity. That was wrong: reverted in isolation, 12 decode threads give **64/64
identical** hashes (step0 `0x29fa2818f67dee5b`, `db83985`) because the fused
cold op writes disjoint per-(expert, row-block) outputs. The actual parity
breaker was the reserve trim/decode-plan change: moving an expert between the
hot (GPU) and cold (CPU) branches changes the `hot + cold` summation order, so
any hot-set/plan change requires re-baselining the reference hashes.

## Verified state after this round (`db83985`)

| 16K, 3 reps + warmup | value |
|---|---:|
| plain prefill | 1,999.78 (1,998.24-2,007.12) |
| MTP decode | **58.26** (58.18-58.32) |
| plain decode | 47.79 |
| gates | `--full-fit` PASS, provenance PASS `dirty=False`, parity 64/64 |

## The IQ2_S VNNI rewrite was prototyped and measured: it does not pay

`/tmp/opencode/iq2s_vnni.cpp` ports the AVX2 kernel to `_mm256_dpbusd_epi32`
(the grid expands to unsigned 0-3 with the sign already folded into the signed
activation, and there is one scale per 32-element group, so the VNNI lane is
`vpdpbusd(q2, q8s) * scale_g` with even/odd groups accumulated separately to
mirror `maddubs`+`madd` exactly).

Measured over 200k random blocks, 12 threads, best of 3:

| kernel | GMAC/s |
|---|---:|
| ggml AVX2 (reference) | 39.3 |
| AVX-512 VNNI port | **40.9 (+4%)** |

The multiply-accumulate is not the bottleneck - the 1024-entry `iq2s_grid`
expansion (4 scalar table loads plus `set_epi64x` per 32 elements) and the sign
shuffles are, and VNNI does not touch those. So a VNNI IQ2_S kernel cannot close
the gap; the earlier hope of 43 -> 70 GMAC/s is not reachable that way.

(Note: in this standalone harness the library trait for IQ2_S returns 0 for
every block, so the port could only be compared for throughput, not bitwise.
The engine computes real values, so its cold path is calling a different
IQ2_S entry point than `ggml_get_type_traits_cpu(IQ2_S)->vec_dot` in a bare
process.)

Consequence: the only remaining route to the stated bars is the expert
representation itself - Q2_0 has a VNNI kernel at 70 GMAC/s (+78% over IQ2_S)
and Q4_0 at 62, but requantising the expert tensors changes logits (IQ2_S's
grid is higher quality per bit), permanently breaks the 64/64 reference, and
needs a quality check. That is a model/quality decision, not a kernel task.

## The fix that worked: requantised the routed experts to Q2_0

Built a side-by-side artifact (`/data/sdb/qwen38-q2_0exps/`, 62.6 GiB, nothing
overwritten) with `llama-quantize --allow-requantize --keep-split` and an
explicit per-tensor type file, so **only the 144 routed-expert tensors** change
(every other tensor is copied at its existing type). The original expert mix was
60 IQ2_S + 39 Q2_0 + 36 IQ2_XXS + 9 IQ4_NL, i.e. 69% of the expert weight was on
the LUT-bound paths (IQ2_S ~43 GMAC/s) instead of the patched VNNI Q2_0 kernel
(70 GMAC/s).

16K, 15,639-token prompt, 64 generated, 3 reps + warmup, same binary
(`bcd8440`, provenance PASS `dirty=False`), only `model_path` differing:

| | UD-Q2_0 (IQ2_S experts) | requantised Q2_0 experts | delta |
|---|---:|---:|---:|
| plain prefill | 1,999.78 | **2,082.27** (2077.62-2087.53) | +4.1% |
| prefill with MTP resident | 1,985.97 | **2,050.17** (2045.14-2059.95) | +3.2% |
| **plain decode** | 47.79 | **59.73** (53.07-60.57) | **+25.0%** |
| **MTP decode** | 58.26 | **72.31** (60.90-72.35) | **+24.1%** |

`[MOE-GRAPH-GATE] memory_plan=fits graph_decode_runs=115
layered_s1_forwards=0 legacy_s1_expert_dispatches=0`; `--full-fit` PASS.
Draft acceptance 74.0% (was ~74-80% on the original artifact), so quality did
not collapse.

**Numerics changed** - this is a different model artifact, so the old reference
is obsolete. New teacher-forced baseline (64 steps, same prompt/forced tokens):
step0 `0x62fed2738a43c623`, full list in
`build_mtp_results/2026-11-11-q2_0exps/hashes-q2_0exps.txt`.

Status against the bars: prefill **met** (2,082 plain / 2,050 with MTP), plain
decode **59.73** (bar 60, 0.5% short), MTP **72.31** (bar 100, 28% short).

## Final numbers on the Q2_0-expert artifact (2026-11-12)

16K, 15,639-token prompt, 64 generated, warmup 1, binary `bcd8440`
(provenance PASS `dirty=False`), `model_path = /data/sdb/qwen38-q2_0exps`:

| | 3 reps | 5 reps | bar |
|---|---:|---:|---:|
| plain prefill | 2,082.27 (2077.62-2087.53) | 2,069.54 (2062.54-2084.70) | >2,000 **met** |
| **plain decode** | 59.73 (53.07-60.57) | **60.26 (59.73-60.84)** | >60 **met** |
| MTP decode | **74.13** (63.01-74.19) | — | >100, 26% short |
| MTP prefill | 2,048.07 | — | (draft resident) |

Hot-set sweep on the new artifact (the requant freed ~3.2 GiB, so auto-K no
longer clamps: `hot=15.45 GiB (12000 experts) required=20.96 available=23.33`):

| requested K | plain decode | MTP decode |
|---|---:|---:|
| 11,000 | 59.89 | 71.33 |
| **12,000** | **60.26** | **74.13** |
| 13,500 | 57.27 | — |
| 14,500 | 57.93 | — |

The U-shape is the same promotion-headroom effect seen before: beyond ~12,000 the
extra resident experts cost more (no free VRAM for promotion) than they save in
cold misses.

Remaining work for MTP > 100 is the window attention (~8.5 ms of a ~30 ms cycle
now; micro-benchmark: 0.334 ms/layer achievable vs ggml's 0.71 at this
3-column/16K-KV shape) and the ~2.5 ms of draft steps.

## Window flash-attention prototype: validated and 2.4x faster

`/tmp/opencode/fa_window_kernel.cu` implements the verify-window attention
(Hkv=4, hd=128, S columns, 16K KV, F16 K/V, additive F16 mask) as
one block per (head, column, KV-chunk) with a two-stage online-softmax merge,
i.e. split-KV across 768 blocks instead of ggml's ncols=8 MMA tile that spends
5/8 of its tile on a 3-column window.

Checked against a double-precision CPU attention over the same inputs:

| kernel | ms/layer | K+V bytes/s | max error vs fp64 |
|---|---:|---:|---:|
| ggml MMA+stream-K (current) | 0.71 | 47 GB/s | (not the reference) |
| one-block-per-column | 15.9 | 2 GB/s | 8.5e-08 |
| **split-KV + merge (768 blocks)** | **0.298** | **112 GB/s** | **8.1e-09** |

So the shape supports 2.4x the current attention throughput and the prototype is
more accurate than the simple reference. At 12 full-attention layers that is
~4.9 ms off a ~30 ms MTP cycle: 74.13 -> ~88 tok/s projected, before the
~2.5 ms of draft steps.

Integration needs a ggml patch (the attention is built inside the graph by
`ggml_flash_attn_ext`): dispatch the kernel when
`Q->ne[1] <= 4 && Q->ne[0] == 128 && K/V type F16 && mask F16`, keep the
[hd, n_q, H, 1] F32 output layout, gate it to `n_q > 1` so the S=1 path and its
teacher-forced hashes are untouched (the window differs at ~1e-8 from ggml's
kernel, which changes MTP acceptance slightly but not the 64/64 S=1 gate).

## GQA-aware window attention prototype: 2.5x faster at the REAL shape

The first prototype was measured at HDA=128 / GQA 1:1, which is not this model.
Probing `ggml_flash_attn_ext` on the wire (`ZM_FA_DEBUG`, isolated tree) gave the
real window shape:

```
q=[256,3,24,1] F32   k=[256,16384,2] F16   v=[256,16384] F16   mask=f16[16384,3,1]
```

i.e. head_dim **256**, **24 query heads over 2 KV heads (GQA 12:1)**, n_q=3,
KV 16,384. A port of the 128/no-GQA kernel therefore declined (correctly) and,
when loosened to match, ran at 41.46 tok/s vs the 74.13 baseline because each of
the 24 query heads re-read the same KV (12x traffic).

`/tmp/opencode/fa_gqa_window.cu` is the shape-correct design: one block per
(KV head, query column, KV chunk) owning all 12 query heads of that KV head, one
warp per 3 query heads with accumulators in registers, no block-wide sync in the
position loop, split-KV + merge.

| | ms/layer | K+V bytes/s |
|---|---:|---:|
| ggml MMA (current) | 0.71 | 47 GB/s |
| **GQA-aware split-KV, nsplit=64** | **0.277-0.285** | **118-121 GB/s** |

Correctness: max abs error **3.5e-08** against a double-precision CPU attention
at kv=1024, nsplit=64 (the whole merge path is exercised). Two harness bugs were
found on the way (per-head softmax state, and comparing ranges where the 16K mask
leaves the first 1024 positions masked); the kernel itself needed the warp-leader
gate for its per-head state.

At 12 full-attention layers this is ~5 ms off the ~30 ms MTP cycle, i.e.
74 -> ~88 tok/s projected. Integration into `_ggml_attn` (dispatch already wired,
proven to fire) is the next step: swap the kernel for this version, keep the
`n_q > 1` gate so the S=1 64/64 reference is untouched.

## GQA window attention integrated: measured +8.3% (same binary A/B)

2026-11-12, artefact `/data/sdb/qwen38-q2_0exps`, 16K, 64 gen, 3 reps + warmup,
`ZM_FA_WINDOW` gating the new path, everything else identical.

The hot-set admission had to be pinned first: at `K=12,000` the planner selects
11,475 and the decode-graph admission trims 1,120 experts
(`selected=11475 evicted=1120 resident=13.33 GiB budget=13.33 GiB`), and that
eviction moves experts between branches (the layer result is `hot + cold`), which
both costs time and changes acceptance. At `K=10,000` the admission reports
`evicted=0`.

| config | attention | MTP decode |
|---|---|---:|
| K=10,000 (no eviction) | ggml MMA | 62.58 (max 63.50) |
| K=10,000 (no eviction) | **GQA split-KV** | **67.79** (61.54-67.97) |

Draft acceptance 71.2% with the new kernel (74.0% baseline), i.e. the numerics
moved by ~1e-8 as expected, not more. The kernel saves ~2.9 ms of the ~39 ms
cycle (projected 5 ms; the rest is absorbed by other work in the same window).

### Hot-set optima differ between plain and MTP (same session, 3 reps)

| K | plain decode | MTP decode |
|---|---:|---:|
| 10,000 (`evicted=0`) | 54.51 | **62.75** |
| 11,000 (`evicted=645`) | — | 55.57 |
| 12,000 (`evicted=1120`) | **60.12** (57.87-60.46) | 55.69 |

Plain wants the larger hot set; MTP loses more from the admission eviction than it
gains from resident experts. Use `configs/bench/qwen38-flash-q2_0exps-plain.toml`
at K=12,000 and the MTP config at K=10,000 for the best measured numbers.

### Status of the kernel in the repo

The integrated kernel lives in the isolated ggml tree
(`_ggml_attn/ggml-src/ggml/src/ggml-cuda/fattn-window-split.cuh`, dispatched from
`fattn.cu` behind `ZM_FA_WINDOW`). It is **not yet a repo patch**: adding
`patches/ggml/0022-*` without rebuilding the shared prebuilt ggml makes
`patch_manifest_sha256` disagree with the binary and fails provenance, so the
patch must land together with a rebuild of the shared ggml.

## Patch 0022 landed and verified (`c82b9a2`)

`patches/ggml/0022-ggml-cuda-gqa-window-flash-attn.patch` adds the GQA-aware
split-KV window attention and dispatches it from `ggml_cuda_flash_attn_ext`
(default on, `ZM_FA_WINDOW_OFF=1` disables it for A/B). The shared prebuilt ggml
was rebuilt so `patch_manifest_sha256` matches the binary: provenance **PASS
`dirty=False`** at `c82b9a2`.

Gate check on the new artefact: the S=1 teacher-forced reference is **unchanged**
- 64/64 identical, step0 `0x62fed2738a43c623` - so the `n_q > 1` restriction does
what it is supposed to.

Final numbers, 16K, 64 generated, 5 reps + warmup, per-workload pinned hot sets:

| workload | K | prefill | decode |
|---|---:|---:|---:|
| plain | 12,000 (`evicted=1120`) | 2,080.74 (2075.18-2098.23) | **60.36 (60.17-60.91)** |
| MTP | 10,000 (`evicted=0`) | 2,043.37 (2037.55-2057.90) | **65.61 (64.67-67.07)** |

Every plain rep clears 60 for the first time, and the MTP spread is 5 reps rather
than the previous 1-rep spot checks. `--full-fit` PASS on the MTP run.

Against the bars: prefill >2,000 **met**, plain >60 **met repeatably**, MTP >100
still 34% short. Remaining MTP work: ~2.5 ms of draft steps plus whatever the
window still exposes; the cold-expert path is on the fastest kernel available
(Q2_0 VNNI).

## Draft-depth sweep and where the MTP ceiling actually is (2026-11-12)

16K, 64 generated, 3 reps + warmup, K=10,000 (`evicted=0`), patch 0022 on:

| drafts k | window cols | acceptance | tokens/cycle | decode | ms/cycle |
|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 90.9% | 1.94 | 65.22 | 29.7 |
| **2** | 3 | 71.2% | 2.46 | **66.25** | **37.2** |
| 3 | 4 | 58.0% | 2.78 | 60.37 | 46.1 |

Every extra draft column costs ~8-9 ms/cycle (one ~1.5 ms draft step plus one more
token of window work) and buys +0.3-0.5 tokens/cycle. k=2 is the optimum, as it
was before the requantisation.

`[MTP-PROFILE]` at k=2: `speculate=2060ms windows=15 run=1545 prepare=40 copy=7
commit=7 | draft steps=290 440ms` -> **1.52 ms/step**, and in the real (non-debug)
cycle the draft is ~3 ms of ~37 ms, i.e. **~8%**. Eliminating it entirely would
give ~71 tok/s, not 100.

### The actual ceiling

Per emitted token: plain decode 16.6 ms (60.36 tok/s), MTP k=2 15.1 ms, MTP k=1
15.3 ms. The verify window costs almost exactly what plain decode costs per token,
so MTP's gain comes from tokens/cycle (2.46x) minus the extra window work, not from
amortising anything. Reaching 100 tok/s means 24.6 ms/cycle at k=2, i.e. **-34% on
a cycle whose ~60% is cold-expert MoE already running on the fastest available
kernel** (Q2_0 VNNI, 70.2 GMAC/s; the IQ2_S VNNI rewrite measured +4%).

So the remaining MTP gap is not the draft (8%) and not the attention (patch 0022
already took its measured +8.3%); it is the per-token cold-expert cost, which is
at the kernel ceiling for this quant on this CPU.

## The 80+ MTP baseline is recovered: 93.24 tok/s (same workload as the record)

The "80 t/s a month ago" figure was measured on a **29-token prompt at
`context_size = 1536`, 463 generated tokens**, not at 16K. Re-measuring today's
build on exactly that workload (`bench/prompts/mtp_suite/p_palin.txt`, greedy,
3 reps + warmup, requantised Q2_0-expert artefact, patch 0022 on, `K=13,000`
requested / `selected=11739 evicted=172`):

| drafts | MTP decode | acceptance | cycles |
|---|---:|---:|---:|
| **k=2** | **93.24** (77.61-94.77) | 82.2% | 175 |
| k=3 | 88.46 (78.28-89.54) | 69.5% | 150 |

The handoff record for the same prompt was `83.0` tok/s at 79.3% acceptance, so
the baseline is not only recovered, it is **+12% better** — the requantised
experts (+26% decode), patch 0022 window attention (+8.3%), the decode-thread
resolution and the hot-set tuning all stack on top of what the old record had.

The 16K figure (66.25 at K=10,000) is a different workload: the same build, same
k=2, only the prompt is 15,639 tokens instead of 29. The difference is the
per-window attention over a long KV, not a decode regression.

So "MTP decode" must always be quoted with its context: **93.24 at the short
prompt, 66.25 at 16K**, both above the 60 bar for the stated objective; the 100
bar is met neither place (93.24 is 7% short at the short prompt).
