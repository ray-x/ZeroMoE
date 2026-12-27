# Qwen 3.8 Flash: decode and MTP experiments (2026-11-10 to 11-14)

What was tried to speed up Qwen 3.8 Flash decode (plain and MTP) on one RTX 3090, what each experiment measured, and
what to expect if it is repeated. Read this before starting a similar experiment. The raw records, with every
number and command, are `~/Projects/ZeroMoE-handoff/qwen-baseline-2026-11-12.md` (section numbers below, "§27.15" etc.); the
current recipe and baseline are in `docs/models/qwen38-flash.md`.

## Setup the numbers refer to

| | |
|---|---|
| Host | Xeon W-2235 (6 cores / 12 threads, AVX-512 VNNI), 8 x 16 GiB DDR4 at 2666 MT/s (60 GB/s measured read), RTX 3090 24 GiB (PCIe about 12 GB/s), Linux |
| Model | `/data/sdb/qwen38-q2_0exps/` (62.56 GiB, 3 shards): Qwen3.8-Flash-Next UD-Q2_0 with the routed experts requantised to Q2_0 (`docs/models/qwen38-flash-q2_0-expert-requant.md`), 48 layers, 512 experts, top-10 |
| Draft | `mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf` (1.9 GB) scoring Speedy's 106,299-token draft vocabulary, k = 2 (3-token verify window) |
| Configs | `configs/bench/qwen38-flash-q2_0exps-{plain,mtp}.toml` |
| Prompts | `bench/prompts/long_context/p16k_s1.txt` (15,639 tokens, "16K"); `p_palin.txt` (29 tokens, "short") |
| Reference | Speedy (`~/github/Speedy`, binary `strata`) on the same box and model pack |

Execution model that every result below depends on: attention, router and the hot (VRAM-resident) experts run on
the GPU; the cold experts of each layer run on the CPU in the early-ready lane, after the GPU part of the same
layer. Per layer and verify window: GPU chain about 312 us, then CPU cold lane about 180-190 us, serial
(§27.5). Expert promotion copies frequently missed experts into VRAM after each step.

## Measurement rules (learned the hard way)

1. **Compare on identical text.** Anything that changes numerics (hot-set size, a kernel, summation order) changes
   the greedy continuation, and draft acceptance moves with the text: tokens per cycle ranged 2.46-2.86 across
   configurations with about 1% real cost difference (§27.26). Record a run with `ZEROMOE_MTP_FOLLOW_DUMP=<file>`,
   replay it with `ZEROMOE_MTP_FOLLOW_FILE=<file>`, and compare **ms per verify cycle** = emitted / tok/s / cycles
   (cycles from the `[MTP-GRAPH] cycles=` line). Free-running tok/s carries about +-5% text noise.
2. **Interleave A and B** (ABAB, 2-3 rounds, warmup rep). A box with other agents drifts by several percent.
3. **64 and 400 tokens are different workloads.** 64 tokens is dominated by the start of the request (hot set
   not adapted yet, first windows); 400 tokens shows the steady state after promotion converges. A change can be
   +7% at one and -15% at the other (§27.4).
4. **Bit-exact changes are gated by teacher-forced hashes**: `ZEROMOE_LOG_DECODE_LOGITS=1` with
   `ZEROMOE_TEACHER_FORCE_TOKEN_FILE`, diff the per-step `fnv64=`. Expect 64/64 identical. For MTP, identical
   accepted counts and cycle counts on the same text are a cheap first check.
5. **Freeze the hot set for A/B of non-placement changes**: `ZEROMOE_QWEN4EXP_HOTSET_GROW_OFF=1` keeps the live
   grow from admitting a different set in each run.
6. **nsys node tracing inflates launch cost** (`--cuda-graph-trace=node`): use it for proportions and kernel
   counts, take speed from unprofiled runs. `tools/mtp_gap_report.py` turns an nsys sqlite plus a bench log and a
   Speedy `--stats` log into a side-by-side budget.
7. **Check build provenance** (`tools/build_provenance.py check`) and the full-fit gate
   (`tools/check_full_graph_moe_run.py --full-fit`) before quoting a number.

## Cost model (use it to predict an experiment before building it)

- tok/s = tokens per cycle / ms per cycle. At 16K, k = 2: about 31-32 ms per cycle, 2.3-2.8 tokens per cycle.
- Window width (same text, §27.31): 2 tokens 25.25 ms, 3 tokens 30.87 ms, 4 tokens 37.71 ms. Each extra verify
  token costs 5.6-6.8 ms (about 20% of a cycle), so a draft guess must be accepted more than about 20% of the time
  to pay for itself.
- One distinct cold expert per layer per window costs about 49 us x 48 layers = 2.4 ms per cycle (§27.28). The
  Q2_0 cold dot runs at 70 GMAC/s (VNNI), about 2.2x the 60 GB/s bandwidth floor: the CPU path is compute bound.
- Distinct cold experts per layer per window: 3.9 at 64 tokens, 3.1 at 400 tokens, floor about 2.6 with heavy
  promotion (§27.27). Speedy: 1.39 CPU + 0.31 PCIe.
- Short prompt vs 16K at the same expert set: about 10% from acceptance (text) and 14% from cycle cost (window
  attention over 16K KV, about 3.3 ms). The 31 ms cycle exists even at a 29-token prompt (§27.13).

## Experiments

Verdict: **adopted** (in the code), **rejected** (measured, reverted), **kept off** (in the code, default off).

### Expert residency and promotion

| Experiment | Result | Verdict | Expect if repeated |
|---|---|---|---|
| Requantise routed experts IQ2_S/IQ2_XXS to Q2_0 | 16K plain 47.8 -> 59.7, MTP 58.3 -> 72.3, prefill back above 2,000 | adopted (model artefact) | The CPU cold dot speed decides decode; the type with the fastest CPU kernel wins, not the smallest |
| VNNI IQ2_S dot kernel | 40.9 vs 39.3 GMAC/s (+4%) | rejected | The 1024-entry grid expansion, not the MAC, bounds IQ2_S |
| Expert promotion in the MTP window (it was silently off: the id tap was 1-D layer-major, the reader expected 2-D) | Enabled; part of every later number | adopted (`4e09648`) | Check the log for `promoting: 48 layers`, not `unavailable for this graph` |
| Promotion cap / burst / min_misses sweep, same text (§27.27) | Default 12 / 20 / 2 at the knee; more promotion lowers cold experts to 2.6 but saves < 1% at 400 and costs 1-3% at 64 | rejected (default kept) | The earlier free-running "cap 4 is +7%" was text noise |
| Batch the promotion step every N steps (§27.28) | N = 2/4/8: +3% to +11% per cycle | rejected | Each extra cold expert costs more than the bookkeeping saved |
| Promotion step on a helper thread (§27.21) | No change (67.99 vs 67.66) | rejected | The cycle does not wait on the step the way NVTX suggests |
| Async route-table uploads (§27.16) | promo step 2.67 -> 1.57 ms, +2-3% at 64 tokens | adopted (`a4ca33f`) | |
| Decode reserve trim 800 MiB (`graph_decode_reserve_trim_mib`, §27.26) | About -3% ms per cycle at 64 tokens, -1-2% at 400 | adopted (bench config) | About 1.5 GiB still idle at peak; going further risks OOM on other prompts |
| Speedy's expert profile as the pin file | 64.5 vs 69.2 tok/s | rejected | Its ranking is for its own placement |
| Hot-set size (global top-K) | 13,000-14,000 best; the planner clamps to what fits | tuned | Plain and MTP have different optima (MTP needs room for the draft) |

### Cold-expert execution

| Experiment | Result | Verdict | Expect if repeated |
|---|---|---|---|
| GPU/PCIe-assisted cold experts in the window (generalised `cold_gpu_assist_slots`, §27.15) | 17% slower at every slot count; acceptance 37 -> 34-35 | rejected | One expert over PCIe at 12 GB/s takes about 220 us; it only pays when the CPU has more than 220 us left (6+ cold experts), under a fifth of layers |
| Late-join of light cold rows (Speedy's `STRATA_VERIFY_DEFER_CPU`, rows with weight < 0.1 join one layer late, §27.2) | About 13% faster on one rep; KL 0.092, cosine 0.908, top-1 83% at 0.10; 0.03 already cosine 0.992 | rejected (changes output) | Not exact. Speedy runs it by default: with it off Speedy drops 95.8 -> 74.2 tok/s and is level with ZeroMoE (§27.34) |
| Late-join on a worker thread | 26-33 tok/s | rejected | Oversubscribes the 6 cores; needs dedicated cores |
| Next-layer route prediction (prefetch) | 66.12 vs 67.13 | rejected | The critical path is cold compute, not cold load |
| Launch-ahead (submit the GPU split after the lane before the lane runs; `graph_early_ready_prelaunch`, ggml host-node/0004) | 63.72 vs 67.13; launch-then-arm variants abort on a routing-weights buffer hazard | kept off | The serial split is submitted as one graph, so the wait has no node seam; an exact overlap needs the split restructured |
| Decode thread count 12 / 10 / 8 / 6 | Equal within noise except 8 (-10%) | rejected | |

### GPU kernels and graph

| Experiment | Result | Verdict | Expect if repeated |
|---|---|---|---|
| GQA-aware split-KV window flash attention (ggml patch 0020) | 0.71 -> 0.28 ms per full-attention layer, MTP +8.3% | adopted | Selected only for n_q 2-4, head_dim 256, GQA 12 |
| Window attention, one block per KV head for all columns | 40.06 vs 63.6 | rejected | Register spill outweighs fetching KV once |
| Window attention also for n_q = 1 | 49.09 vs 60.36 | rejected | ggml's S = 1 path is better |
| Vectorised loads in the window attention kernel (§27.7) | No gain | rejected | |
| int8 (Q8_0) K/V for prefill attention | 37.75 tok/s; logits change | rejected | Even free attention would leave the 16K cell at 88% of Speedy |
| Expert-sum fusion in the window (multiply by `scale_bias(w, 0, 1)` so ggml's `moe_weighted_reduction` matches, §27.22) | Kernels per cycle 3,782 -> 3,429; +1.2% at 64, +2.5% at 400 | adopted (`c520cf4`) | Summation order may differ: re-baseline window hashes |
| Fused q/k/v mat-vec for full-attention layers | 0% | rejected (code removed) | Launches are not the bound at this layer count |
| Fused hyper-connection op in prefill | Prefill +5.7%, bit-exact | adopted (default) | |
| `GGML_CUDA_GRAPH_OPT=1`, host-node parallel gate | No effect | rejected | |
| CUDA graphs disabled | 62.86 vs 67.13 | rejected | Graph capture is required for decode |
| Serial scheduler (one split per backend transition) | 46.22 vs 46.31 | rejected (code removed) | Host split submission is not the bound |
| Purpose-built Q8_0 mat-vec (`bench/kernels/q8_matvec_bench.cu`, §27.30) | 28% faster kernel-only, under 2% of a window | not integrated | |
| Prefill expert ring (two-slot device ring for host expert copies, prefetch of the next split) | Prefill 1,212 -> 1,727 tok/s with padding and fused HC, bit-exact | adopted (default for Qwen) | |
| CUDA graph capture of the prefill graph | Neutral (1,708.8) | rejected (code removed) | A one-shot graph is captured on its only execution |

### MTP draft and verify window

| Experiment | Result | Verdict | Expect if repeated |
|---|---|---|---|
| Draft length k = 1 / 2 / 3, same text | 76.1 / 90.0 / 88.4 tok/s at 400 tokens | k = 2 kept | A third guess buys about half a token for 6.5 ms |
| F16 draft KV (§27.19) | Two full-cache casts per draft step removed; bit-identical; +1-3% | adopted (`a0016b8`) | |
| Pinned draft logits, integer finite check (§27.20) | Draft step 1,454 -> 1,345 us; identical | adopted (`468c7d1`) | An on-GPU argmax would save about 0.3 ms per cycle more (needs interface changes) |
| Draft head scores a prefix of the vocabulary (§27.18) | Faster but acceptance collapses on code | rejected | |
| Curated draft vocabulary (`graph_mtp_draft_vocab`, Speedy's 106,299-id list, §27.25) | +2-4%; acceptance unchanged on the suite | adopted (bench config) | Target verifies every token, so output cannot change |
| Variable-width verify windows (1-4 tokens chosen by draft confidence, §27.33) | 77.77 -> 74.02 / 74.90 tok/s | rejected | Narrowing loses tokens on cycles that would have accepted; the 4-token sibling graph needs about 1.9 GiB of hot set |
| Draft prompt window (`graph_mtp_prompt_window`, draft catches up on only the last N prompt tokens) | Prefill draft cost bounded | adopted | |
| Top-p without sorting the vocabulary (2026-12-27, `core/top_p.hpp`): one vectorised pass, then a sort of the few tokens that can belong to the set | Temperature 0.7, 3 drafts, UD-Q2_0, RTX 3090, 200 tokens: story 65.4 -> 49.1 ms per cycle (35.8 -> 45.0 tok/s), btree 56.0 -> 42.7 (43.9 -> 55.5). 0.66 ms per call against 22.7 ms for a full sort of 248,320 tokens | adopted | No effect at temperature 0 |

## What is left, and what to expect

- **Exact output, same CPU:** the remaining gap to Speedy with its deferral off is about 5 ms per cycle (26.5 vs
  31.7 ms). Candidates: fewer GPU kernels per layer (about 3,400 per window, GPU busy about a third of the window),
  draft step cost (about 1.1 ms vs 0.43 ms per token), per-step bookkeeping (about 1.6 ms). Expect 10-15% in total.
- **Overlapping the CPU lane with the next layer's GPU work** is the only lever worth about 25-30% (it hides the
  180-190 us lane per layer), but layer l+1 needs the full hidden state of layer l, so it is exact only if
  nothing downstream depends on the cold rows. Checking that the router of layer l+1 picks the same experts is
  not enough: attention, KV writes and expert inputs still see a different hidden state. Any version of it is an
  approximation and needs an explicit decision to accept output that differs from llama.cpp.
- **Hardware:** PCIe streaming of cold experts does not pay at 12 GB/s on this box; a host with more cores or
  memory channels moves the CPU lane directly (Speedy's published 152 tok/s is on a 32-core, 8-channel host).
