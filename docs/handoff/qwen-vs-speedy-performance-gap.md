# Qwen3.8 Flash: Zero vs Speedy performance gap (handoff)

Originally written 2026-11-09 at branch `qwen-launch-hiding`, commit `e0e6316`; updated 2026-11-10 from the dirty worktree at
`86d5d219`. The latest matched run artifacts and GDN snapshot fix are linked below. Detailed numbers and every experiment are in
`docs/design/qwen-launch-hiding.md`; the multi-node cluster work is a separate thread (end of this file).

## 1. What we are comparing

* **Zero** = this engine (graph path, ggml, early-ready CPU cold-expert lane). **Speedy** = `~/github/Speedy` (a fork of Strata).
* Same machine, same files, same prompt, run back to back:
  * RTX 3090 24 GB on **PCIe 3.0 x16** (Speedy's own probe measures 12.3 GB/s host to device), Xeon W-2235 (6 cores / 12 threads),
    125 GB RAM, DDR4 read bandwidth measured at about **63 GB/s** (6 threads).
  * Model: Qwen3.8-Flash-Next **UD-Q2_0**, 3 GGUF shards, 66 GB, in `/home/ray/vllm-workspace/qwen3.8-flash-next/UD-Q2_0`
    (48 layers: 36 GDN + 12 attention; 512 experts, top-10; D=2560). MTP draft: `mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf`.
  * Prompt: Speedy-style synthetic Python filler, 15,6xx tokens (`bench/make_speedy_prompt.py K SEED OUT`;
    `bench/prompts/speedy_style/p16k_s1.txt`), cold, 64 generated tokens, plain decode (no MTP).
* Speedy's published numbers (README: 152 tok/s decode, 2,000+ prefill) are on a 3080 10 GB, 32-core 8-channel Threadripper,
  PCIe 4.0, ISTA Q2_0 (37.6 GB) **with MTP**. They are not comparable to our machine. Only the same-machine A/B below counts.

### Result (same machine)

| | Speedy | Zero | gap |
|---|---:|---:|---:|
| prefill, 15.6K tokens | 7.35 s = **2,125 tok/s** | 20.46 s pre-fix; **14.40 s** latest (1,085 tok/s) | 1.96x latest |
| plain decode at 16K context | **61.7 tok/s** (16.2 ms/round) | **33.47 tok/s** (29.9 ms/token) latest | 1.84x |
| plain decode, short context | not measured | 41-52 tok/s (promotion on) | |
| MTP decode at 16K / 32K | not run (no MTP pack built) | 35-39 / 35 tok/s | |

## 2. Where the gap is

### 2a. Prefill (largest gap; main scratch cause partly fixed)

The table below records the pre-snapshot Zero baseline. Both engines were PCIe-bound on the same 12.3 GB/s link:

| | Speedy | Zero before GDN snapshot fix |
|---|---:|---:|
| chunks | 4 x ~3.9K tokens | 3 x ~5.2K tokens |
| experts streamed over PCIe | 54,100 (~76 GB total) | every expert, every chunk (~56 GB/chunk, ~168 GB) |
| expert uses served from the VRAM cache | 33,900 | 0 |
| VRAM borrowed for prefill activations | 1.84 GiB (1,304 cache slots) | ~13 GiB for a 4.9K chunk |

The older **~2.78 MiB per token plus ~1.6 GiB fixed** estimate (13.27 GiB at S=4,885) included a GDN lifetime problem. Each of
the model's 36 GDN layers exported its final convolution history as a small `CONT` of a view into the full prompt-sized
`conv_in`. The graph added these snapshot copies after the final logits root, keeping all 36 large concatenations live until
the end of the graph.

The older tensor dump of one 4,885-token chunk (`ZEROMOE_PREFILL_TENSOR_DUMP`-style, since removed) also showed large routed-MoE
intermediates, f32 `[2560,10,S]` = 477 MiB each (`MUL_MAT_ID` down output and the weights `MUL`), plus gate/up/GLU `[~703,10,S]` = 131 MiB
each, per layer. In split layers the hot branch and the cold (op-offloaded) branch **each build these for all S x 10 route slots**
(inactive slots are masked, not dropped). This remains the next scratch target after the GDN lifetime fix.

Fix: make the small recurrent state/history snapshots explicit graph outputs while each GDN layer is built. This preserves the
operation values and teacher-forced trace, while allowing the full `conv_in` buffer to die after `SSM_CONV`. Measured no-probe
scheduler workspace fell from 1.70 to 0.73 GiB at S=512; the full S=15,639 graph now reserves 7.83 GiB. A same-input run produced
192/192 byte-identical hidden, router-probability, route-ID, and route-weight traces versus the previous ZeroMoE run. That ZeroMoE
baseline still matches llama.cpp at only 51.796938% of routed IDs (worst hidden relative RMS 0.346866); this change preserved the
existing numerical behavior, but did not resolve the pre-existing teacher mismatch.

Latest matched 15.6K run: 14.40 s / 1,085 tok/s, with one prefill graph and 4,561 prefill-ranked experts (6.33 GiB) resident on
the measured repetitions. It is about 30% faster than the 20.46 s pre-fix run, but still about 1.96x slower than Speedy's 7.35 s.
The latest run did not measure complete PCIe bytes, so keep the old 76/168 GB transfer figures labeled as pre-fix results. Exact
TOML, prompt, logs, repeated timings, and build provenance: [matched 16K run](../../build_mtp_results/2026-11-10-qwen38-gdn-snapshot-prefill-16k-benchmark/).

Design intent already exists: `plan_expert_vram_split()` plans per phase (prefill ranks `prefill_pin_file`, decode ranks `pin_file`;
`ggml_qwen4exp_graph_expert_bind.cpp:800`, `ggml_qwen4exp_graph_placement.cpp:414`). In a long prompt the prefill set shrinks to
"whatever VRAM the scratch leaves" when its estimate is too high. The new conservative admission estimate is 0.55 MiB/token plus
the fixed headroom; the graph allocation check still rejects a batch before reserve if its estimate exceeds available VRAM. The
remaining work is to shrink the routed hot/cold `[D, topk, S]` intermediates and reduce PCIe traffic. The <=9 s target is still open.

### 2b. Plain decode (1.9x at 16K, partly understood)

Speedy needs 16.2 ms/round against Zero's current 29.9 ms/token (33.47 tok/s on the latest 16K matched run).

* Speedy per round: 10.1 ms waiting on GPU rings, 4.9 ms CPU pool, 0.5 ms host; **1.0 distinct CPU experts per layer** per round.
* Zero: GPU kernels ~9 ms/token; the CPU cold-expert lane costs ~150-200 us per layer x 48 serial, in small jobs of 1-3 experts, about
  10 GB/s per job against a 63 GB/s memory ceiling. So the lane is limited by job size and per-layer hand-off latency, not bandwidth.
* Speedy's `STRATA_VERIFY_DEFER_CPU=1` (documented as changing the output) joins a layer's CPU expert rows into the residual one
  layer late, hiding CPU time behind GPU time. Zero has no deferral.
* Speedy runs 5 pool workers pinned one per physical core with the host thread draining too. Zero's thread count is a minor lever
  (see below), so this alone is not the gap.
* Speedy's adaptive tier swapped 659 experts in 64 tokens; it ships `data/expert-profile.bin` (24,576 ranked pairs) as the starting
  set and swaps only when a candidate beats the victim by `--adapt-min-gain` (default 1.5).

### 2c. MTP at long context

16K: 35-39 tok/s, 32K: 35 tok/s, about 1.0-1.4x plain. Reasons seen: a verify cycle (3 drafts + 1) costs ~82 ms at 16K, about 2.7x a
single-token step, because each of the 4 tokens routes to its own experts and the CPU lane does close to 4x the work; and the decode
planner trims 2.5-3K experts from the hot set to fit the KV state and a 3 GiB reserve for the MTP draft head. Draft acceptance is fine
(~70%).

## 3. Resolved so far (source state recorded per item)

| item | result |
|---|---|
| decode graph rebuilt on every token after a long prefill (KV capacity = prompt+1) | 0.29 -> 33 tok/s at 16K; `env_decode_kv_capacity` now adds 1,024 headroom (5375971) |
| decode refused to build at 32K with 12,000 hot experts | admission now trims the lowest-ranked experts (largest layers first) and keeps floor + 0.5 GiB (+3 GiB with MTP) (924e11b, d9ed97e) |
| MTP draft catch-up stepped one token at a time over the whole prompt (15.8K-32K steps) | `graph_mtp_prompt_window` (default 2,048): draft steps 15,782 -> 2,190, acceptance unchanged (19c3bc8) |
| bench marked MTP requests invalid | MTP emit path records per-token step times and TTFT (924e11b) |
| `expert_promotion = auto` left promotion off without MTP | now on: story +66%, math +40%, code prompts ~0 (+-4%), repetitive 16K filler -3% (6f06e7e) |
| prefill projected the 248K-wide vocab head for every token | only the last token now; no speed gain, workspace -0.2 MiB/token (b3f7d5a) |
| Q2_0 hot-down MMQ split used unsafe dummy routes | capability table now selects the negative-ID skip path; 1,088-token no-reserve repro stays finite (dirty, uncommitted worktree; `build_mtp_results/2026-11-09-qwen38-optionb-prefill-teacher-forced/`) |
| Qwen4Exp prefill retained every full GDN `conv_in` for late history snapshots | snapshots now expand beside their layer; S=512 workspace 1.70 -> 0.73 GiB, S=15,639 graph 7.83 GiB; 192/192 saved teacher-forced Zero traces unchanged (dirty, uncommitted worktree) |
| "PCIe 3.0 explains prefill" | wrong; Speedy has the same link. Bytes streamed explain it |
| "slow plain decode after prefill" | was CPU contention from another session's compile (load 15); the preflight checks GPU and RAM, not CPU load |
| decode thread count | 6 -> 8 -> 10 threads: 30.7 / 32.6 / ~33 tok/s; minor |
| a "hot-set shrink regression" | not real; same cause as above |

## 4. What to explore next (priority order)

1. **Prefill routed-MoE compute and transfers.** The GDN snapshot lifetime fix enables one S=15,639 graph and 6.33 GiB of
   prefill-ranked experts, but matched prefill is still 14.40 s. Next reduce hot/cold `[D,topk,S]` intermediates or group routed
   expert rows, and measure complete PCIe bytes. Preserve the current operation order and compare teacher-forced hidden states,
   routes, and weights. Success: 15.6K prefill <= ~9 s.
2. **Decode CPU-lane hand-off.** The latest matched run is 33.47 tok/s after adding a mixed-quant fused cold FFN to EarlyReadyLane
   (up from 32.39 tok/s, about 3.3%). Measure cold-expert throughput per core (kernel vs the
   63 GB/s ceiling); evaluate a deferred CPU join only as an opt-in, with teacher-forced A/B against llama.cpp before accepting any
   output difference; review whether the 48 serial per-layer hand-offs can overlap. Success: plain 16K decode >= ~50 tok/s.
3. **MTP at long context.** Reduce the draft-head reserve (3 GiB is applied even when the draft is already resident), check that
   fewer trimmed experts raise tok/s, and look at the verify cycle cost (union of 4 tokens' cold experts).
4. **Adaptive promotion tuning vs Speedy's tier**: try an `adapt-min-gain`-style threshold and a shipped starting profile; the
   defaults here cost -3% on repetitive input and gain 40-66% where the survey covers poorly.
5. **Finish the Speedy side:** build Speedy's MTP runtime pack (not done) to compare MTP per cycle, and rerun at 32K+ (their tiers are
   55K / 111K / 185K tokens).

Not worth repeating: PCIe-generation theories, logits slicing, thread sweeps, GPU model.

## 5. How to reproduce

**Measurement hygiene (this host is shared; other sessions compile and run DeepSeek benches):** wait until both GPUs show < 2 GB used
and the 1-minute load average is < 3 before timing. The engine's preflight checks GPU/RAM only. A 56 GB probe dump in `/tmp`
(tmpfs here) once blocked the preflight; never write big files to `/tmp`. See memory notes `shared-host-multiple-agents`,
`feedback-clean-up-test-data`.

**Zero run:** build tree `.worktrees/_build_launch_hiding` (`cmake . && make zeromoe`; the provenance stamp fails if HEAD moved after
configure). Config: copy `configs/bench/qwen38_ud_q2_0_two_gpu_whole_layers.toml`, delete the `graph_gpu1_*` lines and the second
`[[gpus]]` block, set `log_path`, `context_size` (65536 for the 16K/32K tests) and `qwen4exp_option_b_global_top_k = 12000` (use
10000 if you want to avoid the admission trim). Then
`CUDA_VISIBLE_DEVICES=0 scripts/run_capped.sh -- <build>/zeromoe bench --config X.toml --bench-prompt bench/prompts/speedy_style/p16k_s1.txt --bench-ngen 64 --bench-reps 1 --bench-warmup 0 --bench-out out.json`.
MTP: `configs/bench/qwen38-flash-q2_0-mtp.toml` with the model and draft paths set. Promotion override must be the TOML key
`expert_promotion` (the environment override did not take effect).

**Speedy run:**
* Build: `~/github/Speedy/build` was configured with `-DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_MMQ_KQUANTS=ON
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_GGML_DIR=/data/sdb/speedy-ab/llama.cpp-3cf0325` (no GitHub access here; the pinned llama.cpp
  commit `3cf03257` was exported with `git archive` from `~/Projects/llama.cpp`).
* Pack (1.5 GiB, experts are read in place): `STRATA_GGUF_PY=/data/sdb/speedy-ab/llama.cpp-3cf0325/gguf-py
  /home/ray/vllm-workspace/.venv/bin/python tools/iq_pack.py --gguf <shard1> --out /data/sdb/speedy-ab/packs/ud-q2_0 --compat-bf16`
  (rounds 195 small Q8_0 projections to BF16; fine for speed, not bit-exact).
* Prompt tokens: tokenise the text with Speedy's `tools/strata_tokenizer.py` using the pack's `tokenizer/` dir.
* Run (`ulimit -l unlimited` first; the per-layer embedding table is in shard 3):
  `./build/strata --pack /data/sdb/speedy-ab/packs/ud-q2_0 --native <shard1> --ple-gguf <shard3> --ple-io mmap --expert-profile data/expert-profile.bin --expert-cache auto --prefill 4096 --spec 2 --kv int8 --max-context 20000 --max-new 64 --gpu 0 --tokens-file p16k.tokens`
  (a native pack requires `--spec >= 2` and an explicit `--prefill`; read `prefill ... tok/s` and `decode ... tok/s` from its summary).
* The Speedy artifacts (1.7 GB under `/data/sdb/speedy-ab` + the 357 MB build) can be deleted once this comparison is no longer needed.

## 6. Gotchas learned

* The early-ready lane needs the scheduler's normal path: CPU pass-through nodes, a scheduler eval callback, or any op that merges
  into the lane's CPU split trips `EarlyReadyLane::fallback` ("requires the scheduler bridge").
* Decode runs as a captured CUDA graph; a device synchronise during capture is rejected.
* `ZEROMOE_QWEN4EXP_PROBE_DUMP` writes tens of GB (every layer); do not point it at tmpfs.
* nsys works (`--trace=cuda`), set `--delay` so the window covers the phase you want (prefill starts ~20 s after launch).
* CLAUDE.md rules apply: benchmark native-kernel binaries only, teacher-forced comparisons, no Co-Authored-By trailers.

## 7. Latest completed work and pause point (2026-11-10)

The mixed-activation CPU cold FFN is now connected to Qwen's `EarlyReadyLane`: gate/up IQ2_S projections use Q8_K activations,
while the Q2_0 down projection uses Q8_0. Six focused synthetic cases, including the Qwen3.8 shape, were bit-identical. The
matched no-instrumentation 16K run measured 33.47 tok/s decode (p50 29.145 ms, p95 38.800 ms), versus 32.39 tok/s before this
change. Prefill remained 14.40 s / 1,085 tok/s. Exact run artifacts and provenance are in
[`2026-11-10-qwen38-coldfused-mixed-decode-16k-benchmark`](../../build_mtp_results/2026-11-10-qwen38-coldfused-mixed-decode-16k-benchmark/).

The latest log reports `memory_plan=unknown`, 252 successful decode-graph runs, zero layered one-token forwards and zero legacy
single-token expert dispatches. It is not full-fit onboarding evidence. The last system-level teacher-forced comparison still
shows only 51.796938% routed-ID agreement with llama.cpp, worst hidden relative RMS 0.346866, and route-weight relative RMS
0.233243. The GDN snapshot change is byte-identical to the pre-change ZeroMoE trace; neither that nor the six synthetic cold-FFN
cases fixes the existing llama.cpp mismatch.

One input to the current prefill ranking needs cleanup: the configured `prefill_pin_file` contains 19,133 records, of which
7,648 are rejected because their layer IDs exceed this model's range; 11,485 compatible rows remain. Option B reports 87.944%
pooled historical coverage on its selected valid rows and admits 4,561 experts (6.33 GiB) on each measured repetition. Confirm
the survey provenance and regenerate/split it for this exact 48-layer GGUF before using its coverage as a future tuning result.

**Paused at the user's request.** No benchmark process remains active. The source remains dirty in
`/home/ray/Projects/ZeroMoE/.worktrees/qwen-launch-hiding` at `86d5d219`; no commit was made for this work. The build binary was
validated with `tools/build_provenance.py`: SHA-256 `b1183447a9da128ccdb3e80a775f4b51bf31cb064ced70eb783d53447bdb55ce`,
GGML base `8baabd53b77d1c48c6ef8d3b620436292f3f6231`, patch manifest SHA-256
`f25302cd61439c296db63d56e238e2583321a6eed71f3eb36a95650af05d453d`.

Next work, in order:

1. Fix the pre-existing teacher-forced mismatch against llama.cpp. Start from the saved per-layer traces and compare the first
   differing pre-layer hidden state, routed IDs, and weights using the exact llama.cpp operation sequence.
2. Reduce routed-MoE prefill scratch and traffic while preserving the operation sequence. Focus on grouped expert rows or fused
   weighted output; the earlier hot/cold top-k reduction changed accumulation order for only about 60 MiB saved, and graph
   microbatching increased scratch and regressed speed. Target <=9 s at 15.6K; collect complete PCIe transfer bytes.
3. Continue decode work on serial cold-expert handoff and job size; current 33.47 tok/s remains below the user's 50 tok/s target.
   Any deferred CPU join stays opt-in until teacher-forced A/B demonstrates correctness.
4. Run the required matched llama.cpp performance comparison on the same GGUF, RTX 3090, 15,639-token active prompt, 64-token
   generation, context and thread count; the relative performance gate has not been run for this snapshot.
5. After any resumed implementation/measurement, update this file and `qwen4exp-mtp-current.md`. Preserve all current dirty
   source and the persistent benchmark artifacts; the 1.7 GB Speedy artifacts are still needed by the reproduction steps above.

## 8. Separate thread: multi-node cluster

The expert-split-across-processes work (`net/`, `tools/expert_worker.cpp`, `models/qwen/remote_expert_lane.*`, design
`docs/design/qwen-expert-split-cluster.md`) works on one host (loopback, parity checked) at best ~36 tok/s, about 78% of one node;
no second GPU host exists, so there is no real two-host measurement. Whole layers + remote worker aborts for layers 12 and 13 (exit
134). Established facts are in `docs/design/qwen-launch-hiding.md` ("what is established"): the layer input is already entirely
non-finite at the lane's snapshot (`qwen_early_ready_fork_l13`, 2,560 of 2,560); it is not the expert weights/arena, the CUDA
kernels, the inactive-route sentinel, stale workspace or the remote worker's replies. Next probe has to run inside the lane. Parked.

## 9. Resumed: positive memory plan and auto-K (2026-11-10)

The decode plan is no longer `Unknown`. Qwen4Exp now validates the exact GGUF architecture and tensor topology, prices the dense arena, F32 KV/GDN/PLE state, selected decode hot set, workspace and construction reserve, and reports `fits`/`insufficient` with positive byte counts. It also auto-sizes the global Option-B K from the context, decode batch and free VRAM, and re-admits the hot set against live free VRAM when a fresh split arena is built.

At 65,536 context the requested K=12,000 is clamped to 10,356 (14.64 GiB selected; 22.77 of 23.33 GiB required), and the full-fit gate passes. This is the same 15,639-token workload and K knob, so it preserves the benchmark shape; it does not change the 9 s prefill or 50 tok/s decode targets. The earlier `memory_plan=unknown` rows are therefore historical, not a statement about the current binary.

Full-fit validation is single-rep, no-warmup evidence only: prefill 14.21 s / 1,100.45 tok/s and decode 32.95 tok/s at 64K context; 14.28 s / 1,095.44 tok/s and 40.89 tok/s in a 16K-context run. Do not compare either to the matched 14.41 s / 33.47 tok/s run. Source is committed on `qwen-launch-hiding`; each artifact's `zeromoe.build-info.json` and `provenance-check.txt` record the exact tree and binary. Artifacts: `build_mtp_results/2026-11-10-qwen38-memory-plan-hotset/`, `2026-11-10-qwen38-fullfit-16k-context/`, `2026-11-10-qwen38-auto-k/`.

## 10. Speedy same-box re-test (2026-11-10)

Re-ran Speedy on the same RTX 3090, pack and prompt to confirm the earlier reference. Speedy `1c7a0b62`, binary `1001d703...`, `--prefill 4096 --spec 2 --kv int8 --max-context 20000 --max-new 64`: prefill 15,627 tokens in 7.295 s (**2,142.28 tok/s**), decode 64 tokens at **61.39 tok/s**, TTFT 8,220 ms. The earlier run was 2,125 tok/s and 61.7 tok/s, so the reference reproduces within about 1%.

Against the latest matched ZeroMoE run (1,085.39 tok/s prefill, 33.47 tok/s plain decode), the gap is **1.97x prefill and 1.83x decode** on this hardware. The Speedy run is single-shot; the ZeroMoE figure is a three-rep median after one warmup. Evidence: `build_mtp_results/2026-11-10-speedy-samebox-recheck/`.
