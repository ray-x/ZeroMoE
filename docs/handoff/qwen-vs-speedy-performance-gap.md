# Qwen3.8 Flash: Zero vs Speedy performance gap (handoff)

Written 2026-11-09 at branch `qwen-launch-hiding`, commit `e0e6316` (worktree `.worktrees/qwen-launch-hiding`, build tree
`.worktrees/_build_launch_hiding`). Detailed numbers and every experiment are in `docs/design/qwen-launch-hiding.md`; this file is
the summary for a new session. The multi-node cluster work is a separate thread (end of this file).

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
| prefill, 15.6K tokens | 7.35 s = **2,125 tok/s** | ~19.4 s = **~800 tok/s** | 2.6x |
| plain decode at 16K context | **61.7 tok/s** (16.2 ms/round) | **33 tok/s** (~30 ms/token) | 1.9x |
| plain decode, short context | not measured | 41-52 tok/s (promotion on) | |
| MTP decode at 16K / 32K | not run (no MTP pack built) | 35-39 / 35 tok/s | |

## 2. Where the gap is

### 2a. Prefill (biggest ratio, understood)

Both engines are PCIe-bound in prefill (same 12.3 GB/s link). Speedy simply moves far fewer bytes:

| | Speedy | Zero |
|---|---|---|
| chunks | 4 x ~3.9K tokens | 3 x ~5.2K tokens |
| experts streamed over PCIe | 54,100 (~76 GB total) | every expert, every chunk (~56 GB/chunk, ~168 GB) |
| expert uses served from the VRAM cache | 33,900 | 0 |
| VRAM borrowed for prefill activations | 1.84 GiB (1,304 cache slots) | ~13 GiB for a 4.9K chunk |

Why: Zero's prefill scratch memory is **~2.78 MiB per token plus ~1.6 GiB fixed** (allocator workspace 13.27 GiB at S=4,885). That
does not fit next to the ~17 GiB hot-expert set, so before a long prefill Zero releases the soft tier (6 GiB, in segments) and then
the whole decode arena, and streams every expert in every chunk, then rebuilds the arena for decode.

Tensor dump of one 4,885-token chunk (`ZEROMOE_PREFILL_TENSOR_DUMP`-style, since removed): the largest tensors are the routed-MoE
intermediates, f32 `[2560,10,S]` = 477 MiB each (`MUL_MAT_ID` down output and the weights `MUL`), plus gate/up/GLU `[~703,10,S]` = 131 MiB
each, per layer. In split layers the hot branch and the cold (op-offloaded) branch **each build these for all S x 10 route slots**
(inactive slots are masked, not dropped). One layer's live MoE set is ~2.7 GB = 0.55 MiB/token. Per-op totals over the graph:
MUL 19 MiB/token, ADD 11.5, MUL_MAT 8.1, MUL_MAT_ID 7.0, UNARY 6.5, RMS_NORM 5.6 (allocator reuse brings the live peak to 2.78).

Design intent already exists: `plan_expert_vram_split()` plans per phase (prefill ranks `prefill_pin_file`, decode ranks `pin_file`;
`ggml_qwen4exp_graph_expert_bind.cpp:800`, `ggml_qwen4exp_graph_placement.cpp:414`). In a long prompt the prefill set shrinks to
"whatever VRAM the scratch leaves", which is close to nothing. Break-even arithmetic (our numbers, not yet run): each GiB kept
resident shrinks the chunk by ~370 tokens, adds chunks, and each extra chunk re-streams ~50+ GB. **Keeping experts resident only pays
after the scratch drops.** Target: <= ~0.5 MiB/token and a small fixed part (the fixed 1.6 GiB is the staging buffer for one layer's
offloaded experts), which would let ~11-12K hot experts stay resident (Speedy's situation).

### 2b. Plain decode (1.9x at 16K, partly understood)

Same hot-set size (12,000 vs Speedy's 12,355 experts) and Speedy still needs 16.2 ms/round against our ~30 ms/token.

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

## 3. Resolved so far (all committed on `qwen-launch-hiding`)

| item | result |
|---|---|
| decode graph rebuilt on every token after a long prefill (KV capacity = prompt+1) | 0.29 -> 33 tok/s at 16K; `env_decode_kv_capacity` now adds 1,024 headroom (5375971) |
| decode refused to build at 32K with 12,000 hot experts | admission now trims the lowest-ranked experts (largest layers first) and keeps floor + 0.5 GiB (+3 GiB with MTP) (924e11b, d9ed97e) |
| MTP draft catch-up stepped one token at a time over the whole prompt (15.8K-32K steps) | `graph_mtp_prompt_window` (default 2,048): draft steps 15,782 -> 2,190, acceptance unchanged (19c3bc8) |
| bench marked MTP requests invalid | MTP emit path records per-token step times and TTFT (924e11b) |
| `expert_promotion = auto` left promotion off without MTP | now on: story +66%, math +40%, code prompts ~0 (+-4%), repetitive 16K filler -3% (6f06e7e) |
| prefill projected the 248K-wide vocab head for every token | only the last token now; no speed gain, workspace -0.2 MiB/token (b3f7d5a) |
| "PCIe 3.0 explains prefill" | wrong; Speedy has the same link. Bytes streamed explain it |
| "slow plain decode after prefill" | was CPU contention from another session's compile (load 15); the preflight checks GPU and RAM, not CPU load |
| decode thread count | 6 -> 8 -> 10 threads: 30.7 / 32.6 / ~33 tok/s; minor |
| a "hot-set shrink regression" | not real; same cause as above |

## 4. What to explore next (priority order)

1. **Prefill scratch memory (target ~5x less per token).** Restructure the prefill MoE: one branch per route slot instead of hot + cold
   each covering all S x 10 slots; grouped per-expert compute over sorted token lists; no f32 `[2560,10,S]` intermediates (fused or
   narrower); shrink the fixed staging buffer. Then let the prefill hot set (from `prefill_pin_file`) stay resident and re-measure
   chunk size and bytes streamed. Success: 15.6K prefill <= ~9 s on this machine. Needs a teacher-forced parity check (see CLAUDE.md
   validation rules) because the MoE path changes. Smaller first step worth trying: stop building the masked duplicate for the empty
   branch.
2. **Decode CPU-lane hand-off.** Measure cold-expert throughput per core (kernel vs the 63 GB/s ceiling); try a deferred CPU join as an
   opt-in (changes output slightly: needs the owner's approval, A/B against llama.cpp-style teacher-forced logits); review whether the
   48 serial per-layer hand-offs can overlap. Success: plain 16K decode >= ~50 tok/s.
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

## 7. Separate thread: multi-node cluster

The expert-split-across-processes work (`net/`, `tools/expert_worker.cpp`, `models/qwen/remote_expert_lane.*`, design
`docs/design/qwen-expert-split-cluster.md`) works on one host (loopback, parity checked) at best ~36 tok/s, about 78% of one node;
no second GPU host exists, so there is no real two-host measurement. Whole layers + remote worker aborts for layers 12 and 13 (exit
134). Established facts are in `docs/design/qwen-launch-hiding.md` ("what is established"): the layer input is already entirely
non-finite at the lane's snapshot (`qwen_early_ready_fork_l13`, 2,560 of 2,560); it is not the expert weights/arena, the CUDA
kernels, the inactive-route sentinel, stale workspace or the remote worker's replies. Next probe has to run inside the lane. Parked.
