# Qwen3.8-Flash-Next: session handoff (2026-11-11 / 11-12)

> **2026-11-14 (newest, `qwen-launch-hiding` `6d309d6`, ready for merge).** Q2_0-expert artefact, one RTX 3090, 16K prompt:
> plain 60.7 tok/s, MTP 72.99 (64 tokens) / 81.76 (400 tokens), prefill 2,013-2,046; recipe in `docs/models/qwen38-flash.md`, numbers in
> `configs/bench/perf-baselines.md`, every experiment with its result and how to repeat it in
> `docs/experiments/qwen38-mtp-decode-experiments.md`. The experiment switches named in older notes are removed and the
> branch's ggml patches are consolidated (0019, 0020, host-node/0004).

> **Update 2026-11-13 (source `6039349`, provenance PASS `dirty=False`).** 16K MTP, `p16k_s1`, `configs/bench/qwen38-flash-q2_0exps-mtp.toml`:
> 64 tokens **73.23 tok/s** (5 reps, 70.75-73.96; was 67.13) = 79% of Speedy's 93.23; 400 tokens **81.89** (3 reps, 81.70-82.27) = 88%.
> **Free-running tok/s moves about +-5% with the generated text alone**: anything that shifts numerics (hot-set size, kernels) changes the
> greedy continuation and the draft acceptance (tokens per cycle 2.46..2.86 across configurations, e.g. 83.96 at 400 tokens with the
> previous hot set). Compare configurations on identical text (`ZEROMOE_MTP_FOLLOW_DUMP/FILE`) and in ms per verify cycle (27.26).
> What moved it (`qwen-baseline-2026-11-12.md` sections 27.2-27.26): expert promotion now runs in the MTP window (it was silently
> disabled), asynchronous promotion table uploads, F16 draft KV, pinned draft logits, ggml's expert-sum fusion now matching in the
> window, a curated draft vocabulary (`graph_mtp_draft_vocab`, Speedy's own list) and 800 MiB less decode reserve
> (`graph_decode_reserve_trim_mib`). Rejected with numbers: late-join of light cold rows, a prompt-ranked hot set, Speedy's expert ranking,
> GPU/PCIe assisted cold experts (17% slower), a prefix draft head, thread-count and ggml stream options, a vectorised attention kernel.
> Compare against Speedy category by category with `tools/mtp_gap_report.py`. The remaining gap: 3.1-3.9 distinct cold experts per layer
> per round against Speedy's 1.7 (it also streams 0.3 over PCIe), the serial per-layer GPU chain (about 3,300 kernels per window), about 2 ms
> per round of promotion/commit bookkeeping, and the draft (about 3 ms against 0.73).


Worktree: `.worktrees/qwen-launch-hiding`, branch `qwen-launch-hiding`.
Final state: tree clean, `tools/build_provenance.py check` **PASS `dirty=False`**,
`tools/check_full_graph_moe_run.py --full-fit` PASS on the decode runs.

Two objectives were pursued in sequence; the second superseded the first.

| objective | status |
|---|---|
| prefill > 2,000 / decode > 60 tok/s | **met** (see §2) |
| MTP > 100 tok/s | not met (94.30 at 29-token, 67.13 at 16K) |
| within 5% of Speedy on the same hardware | **3 of 4 cells met**, 16K MTP is 72% |

---

## 1. The headline result: the experts were on the wrong quant

The UD-Q2_0 checkpoint does **not** use one type for its routed experts. Measured
from GGUF headers: **60 IQ2_S, 39 Q2_0, 36 IQ2_XXS, 9 IQ4_NL**. Only Q2_0 has a
VNNI CPU kernel in our ggml (patch 0016); IQ2_S has a single AVX2 grid-LUT path.

Byte-identical `ggml_vec_dot` benchmarks at the expert shape (12 threads):

| weight type | gate/up GMAC/s |
|---|---:|
| IQ2_S | 43.3 |
| Q2_0 | **70.2** |
| Q4_0 | 61.8 |

Writing a VNNI IQ2_S dot was prototyped and measured at **40.9 vs 39.3 GMAC/s
(+4%)** - the 1024-entry grid expansion, not the MAC, is the bottleneck. So the
requantisation, not a kernel, was the lever:

| 16K, 3/5 reps | stock UD-Q2_0 | Q2_0-expert artefact |
|---|---:|---:|
| plain prefill | 1,999.78 | **2,082.27** |
| plain decode | 47.79 | **60.26** |
| MTP decode | 58.26 | **74.13** |

Recipe (reproducible, nothing of the original modified):
`tools/make_expert_requant_types.py` + `llama-quantize --allow-requantize
--keep-split --tensor-type-file ...`. Full detail:
`docs/handoff/qwen-q2_0-expert-requant.md`.

## 2. Final verified numbers vs the bars

16K workload = 15,639-token prompt, 64 generated, warmup 1, K pinned per workload
(`selected=/evicted=` logged in every run).

| cell | ZeroMoE | bar | Speedy (this box) | ratio |
|---|---:|---:|---:|---:|
| prefill 15.6K | **2,086.49** (5 reps) | >2,000 | 2,025.85 | **103.0%** |
| plain decode 16K | **60.36** (5 reps, min 60.32) | >60 | 61.39 | 98.3% |
| MTP 29-token | **94.30** (5 reps) | - | 95.96 | 98.3% |
| MTP 16K | **67.13** (3 reps) | - | 93.23 | **72.0%** |
| MTP 16K, user bar 100 | - | >100 | - | not met |

## 3. Engine changes landed this session

| commit | change | measured effect |
|---|---|---|
| `eea0dd5` | MTP verify window uses the early-ready lane (was gated to S==1) | MTP 48.49 -> 52.33 (+8.7%) |
| `a9af1f2` | window replays counted as graph decode runs (gate line) | `--full-fit` PASS for MTP |
| `423c8a4` | draft reserve sized from the measured footprint (3 -> 2.5 GiB) | +3.3% |
| `db83985` | decode graphs take every logical thread, prefill keeps `omp_max_threads` | +3.8% decode, prefill unchanged |
| `c82b9a2` | **ggml patch 0022**: GQA split-KV window attention (n_q 2-4, hd 256, GQA 12:1) | 0.28 vs 0.71 ms/layer; +8.3% MTP |
| `1eccb3e` | committed requant recipe + bench configs + type-list generator | reproducible win |
| `f504857`..`a3705a6` | docs/measurement records (see §5) | - |

Also landed and then **reverted after measurement** (all recorded with numbers):
reserve trims that broke teacher-forced parity (`0d004e8`/`9376600`), and two
launch-ahead reorderings (§5).

## 4. Why 16K MTP is the only cell outside 5%

Round budget at 16K MTP (36.7 ms vs the 26.1 ms needed for 88.57 tok/s):

| term | ms |
|---|---:|
| cold experts (CPU 2-bit dots) | 12.38 |
| window attention (F16 16K KV) | ~8.5 |
| GPU hot-expert branch | ~7.5 |
| draft (2 x 1.52 ms) | ~3.0 |
| restores / other | ~5.3 |

* The marker span is 20.14 ms against 12.38 ms of cold work: the GPU hot branch
  and the CPU cold lane are **serialised**, not overlapped (`max` would be 12.4).
* Speedy's round is 18.1 ms and is almost entirely expert transfer (rings 9.3 +
  pool 6.5); everything else is hidden in its pipeline.
* Our round grows **+31%** from 29-token to 16K; Speedy's grows **+3%**.

Levers measured and rejected (each with its number): GPU cold assist 54.16,
multi-column attention 40.06, `n_q>=1` attention 49.09, int8 Q8_0 KV 37.75,
launch-ahead prelaunch 63.72, next-layer prediction 66.12, CUDA graphs disabled
62.86, draft k=1/k=3 65.22/60.37, hot-set pins 10.5k/11.5k/13.5k/14.5k
93.36*/89.73*/57.27/57.93 (*short prompt). Arithmetic: even free attention gives
only 81.9 tok/s = 87.9% of Speedy.

## 5. The open defect, fully localised (this is where to resume)

The launch-ahead (`graph_early_ready_prelaunch`, patch 0004) is the only mechanism
that can overlap the cold lane with GPU work, and it is blocked by a
**buffer-lifetime hazard**, not by gate placement:

* `ggml_backend_sched_run_plain_split` submits a split as ONE graph
  (`ggml-backend.cpp:2268`) - there is no node-level seam.
* Instrumentation of the reordered path shows everything works
  (`pregate accepted split=4`, `launched split=5 ec=0`, `gate_arm ok=1`) and then
  the lane aborts in `EarlyReadyLane::report_nonfinite_weights` - it reads routing
  weights the launched split has already clobbered.
* An explicit sync of the preceding split does **not** fix it: the fork's D2H is
  enqueued through the CUDA host-node hook at split-launch time, so launching a
  later split reorders that copy relative to the lane's read.

**Fix to implement next (two options, both scoped):**
1. Give the lane's routing inputs (`input`, `ids`, `weights`) a dedicated pinned
   buffer that no later split can alias, copied at the fork's own execution; or
2. Emit an explicit D2H of those inputs at the end of the layer's GPU split.
Then arm the gate **after** the launch (as reordered) - the instrumentation proves
that part works - and verify with `report_nonfinite_weights` no longer firing,
then the S=1 64/64 gate and a 5-rep measurement. Target: round <= 26.1 ms.

## 6. Artefacts and how to reproduce

* **Model artefact**: `/data/sdb/qwen38-q2_0exps/` (62.6 GiB, 3 shards), built per
  `docs/handoff/qwen-q2_0-expert-requant.md`. Rebuildable with
  `tools/make_expert_requant_types.py`.
* **Configs**: `configs/bench/qwen38-flash-q2_0exps-{mtp,plain}.toml`
  (16K; K=10,000 for MTP, 11,000 for plain) and `configs/bench/qwen38-flash-q2_0-mtp.toml`
  (short-prompt workload, `context_size = 1536`).
* **Command**:
  ```bash
  CUDA_VISIBLE_DEVICES=0 GGML_SCHED_RING_COPIES=1 ZEROMOE_QWEN4EXP_HC_FUSED_PREFILL=1 \
    scripts/run_capped.sh -- <build>/zeromoe bench --config <cfg> \
      --bench-prompt <prompt> --bench-ngen 64 --bench-reps 5 --bench-warmup 1 --bench-out <out>.json
  ```
* **Teacher-forced baseline** for the requantised artefact: step0
  `0x62fed2738a43c623`, 64-step list in
  `build_mtp_results/2026-11-11-q2_0exps/hashes-q2_0exps.txt`. The stock-artefact
  reference `0x29fa2818f67dee5b` no longer applies to it.
* **Run directories**: `build_mtp_results/2026-11-12-stable-baseline/`,
  `-window-cost/`, `-short-prompt/`, `-draft/`, `-cold-assist/`, `-overlap/`,
  `-speedy-16k/`, `-speedy-breakdown/`.
* **Primary records**: `docs/handoff/qwen-baseline-2026-11-12.md` (§1-26, the
  authoritative log of every measurement and rejected variant),
  `docs/handoff/qwen-q2_0-expert-requant.md`, and
  `docs/handoff/qwen-mtp-window-lane-2026-11-11.md` (window-lane fix).

## 7. Caveats a new session must know

* **Decode figures drift a few percent with machine state.** Always report the
  spread and pin the hot set; record `selected=/evicted=` (grep `hotset admission`).
  A 1-rep reading can be 5-8% off the 5-rep median.
* **Any change to the memory plan changes the teacher-forced reference**: moving an
  expert between the hot (GPU) and cold (CPU) branches alters the `hot + cold`
  summation order. Re-baseline the hashes when you touch reserves/hot sets.
* **Free generation is not bit-reproducible at the tail**; only teacher-forced
  hashes are gates. Draft acceptance therefore varies 72-82% run to run on the same
  build.
* **Two standalone prototypes were lost to a reboot** (`/tmp/opencode`, not in the
  repo): the IQ2_S VNNI dot and the cold-dot benchmark. Their *measurements* are
  recorded above and in §1/§4; the GQA window kernel survives as patch 0022. If
  those numbers matter, re-derive them (the harnesses were ~150 lines each).
* **Speedy comparison caveats**: its published 2,824/152 figures are from a
  Threadripper PRO 5975WX + 8-channel DDR4-3200 box. On this box (Xeon W-2235,
  4-channel at ~2666, 60 GB/s measured) Speedy measures 2,025.85 / 61.39 / 95.96 /
  93.23. It also runs experts on **AVX-2** here (`this CPU has no AVX-512`) and its
  PCIe measures 12.3 GB/s. The `gpu-unlock` module was not used on either side.
  Speedy **cannot** run without speculation on this pack (`--spec T >= 2`), so its
  "plain" number is a 4-token verify window at ~10% acceptance - compare it with
  our MTP, not our single-token plain decode.

## 8. Cleanup performed

* Removed scratch trees `_ggml_attn/`, `_build_attn/`, `_ggml_v001/` and
  deregistered the two temporary worktrees `_bisect`, `_v001_baseline` (776 MB).
* The experimental ggml trees were byte-identical to patch 0022 or fully reverted;
  the shared prebuilt ggml (`_ggml_qkv_precision/ggml-build`) is at patch 0022.
* Working tree clean; no uncommitted changes.
