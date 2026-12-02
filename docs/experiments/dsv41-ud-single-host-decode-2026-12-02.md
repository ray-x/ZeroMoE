# DeepSeek V4.1 Flash UD-IQ2_XXS, single host A: plain decode 6.3 -> 15.8 tok/s and where the rest goes (2026-12-02)

Host A: RTX 3090 (PCIe x16) + RTX 5060 Ti (x8), Xeon W-2235 (**PCIe 3.0**: `nvidia-smi` max link gen 3 on both), 125 GiB RAM, model on a Samsung 980 PRO NVMe.
Binary `d664fbc6-dirty` (branch `feature/dspark-general-optimization` + the uncommitted allocator/prefetch diff), ggml 8baabd53b + this branch's patch series.
Workload: 958-token prompt, 64 tokens, temperature 0, plain decode (no speculation). Artifacts (untracked): `build_mtp_results/2026-12-02-dsv41-ud-host-a/`
(`r1`..`r6`, config template, `run.sh`, reference copies of the Cachy surveys and request).

## Results

Numbers and run table: `configs/bench/perf-baselines.md`, section "UD on host A". Short form: Cachy (3090 + 2080 Ti, model on SATA SSD) 6.30 tok/s ->
host A, same settings 13.00 -> second-GPU pool 14.0 GB 15.02 -> 15.29 GB 15.79 / 15.51 (repeat). The 32.05 tok/s on record for GSQ-RCO is a DSpark result, not plain decode (corrected 2026-12-02: plain single-host GSQ-RCO is about 15-20 tok/s; remeasured 20.2 on the survey-matched prompt, see the control run below).

## Why the other host was 2x slower (measured)

Same file sizes, same counters (1.9 GB disk reads, 20 GB uploads per request). `disk_read` went 74.7 -> 12.5 ms/token. On Cachy `/home/ray/models` is
`sda`, a Micron 1100 SATA SSD (about 430 MB/s effective); here it is NVMe (about 2.4 GB/s). The host-side swap setup also differs: this host has 125 GB zram swap at
swappiness 100, and a load without `scripts/run_capped.sh` (`MemorySwapMax=0`) is stopped by the memory guard (swap-out 194-280 MiB/s against the 128 limit).

## Where a token goes now (nsys, run `r6-nsys`, decode window only)

Under nsys the same run decodes at 13.2 tok/s (74.6 ms/token), so use the proportions, not the milliseconds.

| per token | value |
|---|---|
| 3090 kernels busy | 19.8 ms (3,693 kernels; `mul_mat_vec_q` 12.2 ms) |
| 5060 Ti kernels busy | 5.8 ms (481 kernels; `mul_mat_vec_q` 5.5 ms) |
| host blocked in stream synchronisation | 41.0 ms (402 syncs per token, about 10 per layer) |
| H2D to the 3090 | 129 MB in 10.6 ms (12 GB/s: the x16 PCIe 3.0 limit) |
| H2D to the 5060 Ti | 76 MB in 11.2 ms (6.8 GB/s: the x8 PCIe 3.0 limit) |
| disk reads (untraced counters) | 8.6 ms, 1.28 GB per request |

The GPUs are busy about a third of the token. The rest is the per-layer round trip (route readback, miss handling, upload, stream sync) plus the synchronous SSD reads.
Both uploads are link-bound, so the lever is fewer or overlapped uploads, not faster copies.

## Room for improvement (estimates, not measured)

1. Hide the SSD reads (8.6 ms, 15% of the token): prefetch from SSD into DDR ahead of the layer. The pilot that would feed it does not run under GPU hyper-connections (zero candidates in the last Cachy run).
2. Overlap the uploads with compute (up to about 11 ms exposed if both links run in parallel, from the H2D table): needs the same next-layer route candidates.
3. Fewer misses: all experts cannot be resident (165 GB experts against about 105 GB DDR + 28.7 GB VRAM, 85.3% maximum coverage). Remaining VRAM headroom: 1.24 GB on the 5060 Ti, 1.95 GB on the 3090 after the cache (graph floor 1 GiB). About 3 GB more DDR pool is possible only by raising `host_ram_gb` / `ram_pinned_budget_gb` against the guard.
4. Expert tensors in the UD shards are not 4096-aligned (`ALIGN-WARN`, 40 of 40 layers): reads are staged through a scratch buffer. An aligned repack, as done for GSQ-RCO and GLM, would allow direct reads; the gain is inside the 8.6 ms.

A combined upper bound of about 38-40 ms/token (25 tok/s) would need items 1 and 2 to work fully; item 3 and 4 are single-digit percentages. The earlier 31 ms/token reference was a DSpark figure; the plain GSQ-RCO control (below) is the reference.

## Update: the SSD reads came from prefill evicting survey experts (measured, then fixed)

All 3,901 experts of the exact survey are resident at startup (2,650 in VRAM, the rest in the DDR preload), yet decode still read 128 experts from the SSD.
Cause: `RAMSafetyManager::preload_ram_slot` stamped `last_used_clock = ++global_clock` in load order with `hit_count = 0`, and preload walks each layer hottest
first, so the hottest experts were the *oldest*. The RAM tier is plain LRU ("no pinning exists for this tier"), and the 958-token prefill loads about 2,500 experts of its own (2,517
evictions in the session), evicting the oldest first. Decode then read the survey's experts back from disk.
Fix (`memory/ram_manager.hpp`, `core/engine_runner_preload.cpp`): a preloaded expert the usage file lists gets a clock bonus of 2^40 plus its count x 2^24, so unlisted
experts are evicted first and, among listed ones, the least used first. Unit test `test_ram_preload_history_retention`; native harness passes.
Result on the exact survey: 15.79 -> 18.1 tok/s, disk reads 1.28 GB -> 0.067 GB, 128 -> 7 misses. On a generic (other-prompt) survey: 10.0 tok/s, which is the number to expect for text the survey
has not seen.

## Update: the existing router pilot as an SSD prefetcher (run `r9-hostpilot`, GPU hyper-connections off)

The only pilot (`prefetch_next_layer`, depth 1) runs inside the host hyper-connection node, which the default GPU path never calls. With `graph_decode_gpu_hc = false` it ran: 13,830 predicted experts,
233 SSD prefetches (4.26 ms each, 2.18 GB), 2,098 RAM->VRAM upload requests (20.4 GB). On-demand disk reads per token fell about 28% (0.87 GB over 59 tokens against 1.28 GB over 63; the tokens are not identical),
decode was 93 ms/token (host HC costs about 35 ms/token), and the request ended with `evict_lru found NO victim for layer=4` (the new RAM->VRAM prefetch code in the uncommitted diff
exhausts the dynamic slots; it must be fixed before it is used). The DSV41 cache node does not record predicted-versus-used routes, so the per-layer accuracy table printed empty.
A depth-1 pilot leads the use by about 1.4 ms while one read takes about 4 ms. Not worth building a GPU-path pilot until a generic survey still shows SSD misses worth hiding.

## Update: DDR pool of 115 GiB does not fit this host

Run `r8` (`host_ram_gb = 125.5`, `ram_pinned_budget_gb = 123`) was killed by the kernel OOM killer during prefill: `zeromoe` anon-rss 112.7 GiB (pool 103.5 GiB, 10,880 slots, plus about 9 GiB of other engine memory)
on 125.5 GiB. With `host_ram_gb = 128` the startup preflight refuses (needs 4.3 GB margin over `MemAvailable`). The working pool is about 98 GiB (110 GB budget, 10,280 slots).

## Update: unseen prompts ran at 2-6 tok/s; the cause was DDR retention and too few dynamic VRAM slots (measured)

A nine-prompt session (survey = the bench request) decoded at 2.1-6.1 tok/s on everything but the survey's own prompt. The decode counters showed 25-103 SSD reads per token (up to 1.09 GB/token); a natural
1,419-token decode read 1,329 GB (88 experts per token) and never improved. Two engine behaviours explain it: the DDR copy of an expert does not survive its promotion to VRAM (`move_on_promotion = true`) and a
VRAM-evicted expert is not demoted back (`vram_evict_demote_to_ram = false`), and 2,650 of the 2,896 VRAM slots are static pins (`freeze_usage_stats`), leaving about 6 dynamic slots per layer.
Setting `move_on_promotion = false` and `vram_evict_demote_to_ram = true` cut SSD reads 10-40x (203 -> 5 GB on the math prompt) and raised unseen-prompt decode from 3-6 to 7-8 tok/s; lowering
`pinned_vram_capacity` to 1,000-1,500 cut uploads about 2x more and reached 10-11 tok/s (table in `configs/bench/perf-baselines.md`). The survey-matched prompt loses about 1-2 tok/s (14.1 -> 12.1-13.5).

Tooling: `deepseek_route_trace_file` (root key) writes an ordered binary route trace (`ZRT1`: prefill/decode route ids per layer, plus records of the real VRAM misses and SSD reads of every decode call);
`tools/expert_cache_policy_sim.py` replays it. With the DDR copy kept, the simulator reproduces the engine: SSD reads within about 1-2 per token and uploads within about 10%. On a 11-request trace it estimates
the miss cost per token (4.3 ms per SSD read, 0.9 ms per upload) at 94 ms with 2,650 pins and 6 dynamic slots per layer, 55 ms with 2,000 pins, 45 ms with 1,000 pins, and 45 ms with no pins; LRU beat LRFU for the dynamic slots
at every split. The simulator's drop-on-promotion mode over-predicts the engine's SSD reads (it bounds them), so only the keep-the-copy mode is calibrated.
Not run: the 16,384-token decode (stopped at a 1,419-token natural decode: about two hours at 2.4 tok/s), policy replay on the 3-prompt seed survey, DSpark.

## Update: how much can the cache still gain (simulator and pilot measurements, 2026-12-02)

Trace `t3-routes` (11 requests, 3,659 decode tokens), pure dynamic VRAM tier of 2,896 slots, decode uploads per token (`tools/expert_vram_study.py`): uniform LRU 37.4; scan-resistant SLRU 34.5 (-8%);
optimal per-layer slot sizes with LRU 36.2 (-3%); Belady 16.2. Policy and allocation tweaks are worth at most about 10%; the 2.3x gap to Belady is knowledge of the future.
DDR tier: Belady is 1-4 ms/token better than LRU, so DDR policy is not a lever once the copy is kept.

Prediction from route ids alone (`tools/expert_prefetch_study.py`: the 6 experts of layer l predict layer l+1 by online co-occurrence): top-12 covers 14% of the VRAM misses and 96% of what it would fetch is wasted. Not usable.

The router pilot (next layer's router on the current hidden state; `tools/expert_pilot_recall.py` on run `sE-pilot`, host hyper-connections, 34,476 layer predictions, first 2 tokens of each request skipped):

| top-K | routed experts found | real VRAM misses covered | real SSD reads covered | predicted but not routed |
|---:|---:|---:|---:|---:|
| 4 | 54.1% | 23.9% | 17.2% | 18.9% |
| 6 | 69.1% | 33.4% | 19.0% | 30.9% |
| 8 | 76.5% | 47.3% | 34.8% | 42.6% |
| 12 | 83.4% | 62.1% | 52.7% | 58.3% |
| 16 | 86.8% | 69.7% | 62.5% | 67.5% |

The same run had the engine's own prefetch active (top-6/8, RAM->VRAM upload of predicted experts missing from VRAM): 11,063 prefetch uploads for the btree request (108 GB) against 116 GB of demand
uploads without it; total uploads rose to 169 GB, so about half the prefetched bytes were used (51%), and decode (host HC) was 8.7 tok/s against 11.0 with GPU HC and no pilot. A blind prefetch into the small
dynamic VRAM pool moves about 1.45x the data to take about 47% of the uploads off the demand path and can evict useful experts. SSD reads fell from 12.5 to 8.5 GB for the same request.
Estimate (not measured): a pilot on the GPU path with prefetch that does not pollute the dynamic slots could remove about half of about 25 ms/token of upload stalls, and hints for DDR-only SSD prefetch
(top-16, 62% of the SSD reads) about 8-10 ms/token, for roughly +10-25% decode.

## Update: DSpark feasibility on UD, single host (simulator, `tools/expert_block_verify_study.py`, trace `t3-routes`)

Verify steps of k consecutive tokens (union of their routed experts per layer; 1,000 pins, DDR copy kept, miss cost 4.3 ms per SSD read + 0.9 ms per upload, compute floor 34 ms per token) were replayed
per committed token. Accesses fall (878k -> 697k for block 3) but uploads per committed token do not: 41.4 for plain, block 2, block 3 and block 5 alike, because the experts that miss VRAM are mostly different
for each token. So speculation does not reduce miss cost per committed token here. It can only amortise the 34 ms compute floor, and only if a k-token verify step costs about one plain step:

| case | upload / SSD per committed token | tok/s, no amortisation | tok/s, ideal (verify = one plain step, free draft) |
|---|---|---:|---:|
| plain | 41.4 / 1.9 | 12.6 | 12.6 |
| block 3 (2.25 tokens/step, offline acceptance on GSQ-RCO) | 41.4 / 1.9 | 12.6 | 16.5 (+31%) |
| block 5 (2.73) | 41.4 / 1.9 | 12.6 | 17.3 (+37%) |
| block 3, draft's ~7.2 GB of experts take 750 VRAM slots | 59.8 / 1.9 | 10.4 | 13.0 (+3%) |

Rejected drafts' experts, the larger batched compute, the draft pass and the unknown acceptance of a draft head against the UD target are all excluded, so these are ceilings. The 2026-11-16 single-host record
(`docs/design/dspark-support.md`: T(2), T(4), T(6) passes all lost to plain decode even with a free draft) was for the GSQ-RCO profile, which had far fewer misses. There is also no accepted UD-compatible draft head on
record (the UD-head-with-GSQ-features replay was discarded). Conclusion: not worth the work on one host; a 3090 + 5060 Ti has no VRAM for the draft without cutting the pools.

## Update: pilot prefetch measured in the engine (rejected), diverse survey (rejected)

The replay's best configuration (depth 2, VRAM top-4, SSD hints top-16) was built as three temporary root keys and run on the short 4-request set; the pilot only runs with host hyper-connections
(`graph_decode_gpu_hc = false`), so the baseline is the same path with the pilot off. Decode tok/s (bench / btree / math / review), warm-mean ms/token of the last request, pilot node cost, SSD GB per request (btree / review):

| pilot | tok/s | pilot ms/token | SSD GB (btree / review) | uploads GB (btree / review) |
|---|---|---:|---|---|
| off | 10.9 / 10.3 / 10.1 / 8.1 | 0 | 12.1 / 26.2 | 112 / 141 |
| depth 2, hints only (top-16) | 9.4 / 9.0 / 8.6 / 7.9 | 5 | 7.9 / 16.8 | 114 / 121 |
| depth 2, VRAM top-4 + hints top-16 | 9.0 / 8.1 / 8.2 / 7.7 | 6-11 | 9.2 / 17.6 | 150 / 160 |
| depth 1, VRAM top-4 + hints top-16 | 9.0 / 8.4 / 7.8 / 7.4 | 10-16 | 7.2 / 16.5 | 129 / 148 |
| depth 3, VRAM top-4 + hints top-16 | 8.6 / 7.9 / - / - | 6-7 | 9.3 / - | 158 / - |

Every variant is slower than no pilot, although SSD traffic falls about a third. The replay modelled a free pilot and demand uploads that never wait behind prefetches; the engine pays 5-16 ms per
token for the pilot's router on the host, the other host nodes slow by 3-17 ms (`hc_engram` 11.4 -> 14-30 ms: CPU and memory contention with six prefetch workers), and prefetched uploads share the copy
queue with demand uploads (uploads rise from 112 to 150 GB, about half unused). Even the hints-only run, which adds no uploads, loses 13 ms/token. A GPU-path pilot would remove the 5-8 ms router cost but not
the contention, so the projected net gain is about zero. Item dropped; the temporary keys were removed again, the default pilot (next layer, its own k) is unchanged.

Survey from diverse prompts (simulator, 1,000 pins, trace `t3-routes`): a survey built from all 11 requests, which includes the requests being evaluated, gives the same overall miss cost as the benchmark survey (45 ms/token both).
It helps most prompts by 1-5 ms and costs the first (benchmark) request 61 ms because its own pins and DDR set are displaced. Not worth doing.

Retention change on other families: `preload_ram_slot` is called only from the RAM-tier preload in `core/engine_runner_preload.cpp`. The Qwen 3.8 log reports `[PIN] Preloaded 0 VRAM-pinned + 0 VRAM-unpinned + 0 RAM` and
the GLM master log has no RAM preload line, so neither family runs it with the configs used here. This is read from logs and code, not from a gate run; MiMo and Ling were not checked.

## Update: the CPU lane for decode misses (split strategy), 2026-12-02

Decode misses can be computed on the CPU from the DDR copy instead of uploaded (`deepseek_v41_decode_moe_strategy = "split"`: every other DDR miss goes to the CPU lane; `"cpu"`: all of them).
With the code as found, `split` lost (7.3-9.6 tok/s against 9-12 for upload-only): the lane took 1.3-2.3 ms per call where a layer's quant types had a grouped ggml kernel (IQ2_XXS / IQ3_XXS / IQ2_XS gate and up, layers 10-24 only)
and 2.7-4.1 ms per call on the scalar single-thread path elsewhere (IQ2_S and IQ1_S gate/up, 25 of 40 layers). Added grouped ggml-dot kernels for IQ2_S and IQ1_S gate/up
(`matmul_iq2_s_ggml_q8k_grouped`, `matmul_iq1_s_ggml_q8k_grouped` in `backends/cpu/kernels_cpu.cpp`) and multi-threaded down projections for IQ2_XXS / IQ2_XS / IQ3_XXS / IQ2_S (`core/cpu_expert_executor.cpp`).
Every layer except the one with Q2_K down now takes the grouped path (`scalar=0` in `[DSV41-CACHE-MOE-CPU]`), at about 1.3 ms per call (1.2 experts per call) with 0.5 ms of merge wait.

Same session shape as above (1,000 pins, copy kept, 4 requests, tok/s bench / btree / math / review, GPU hyper-connections), same binary, back to back:

| strategy | tok/s | warm ms/token | uploads GB (btree / review) |
|---|---|---|---|
| `h2d` (upload every miss) | 12.3 / 11.1 / 11.0 / 10.1 | 77 / 88 / 88 / 97 | 114 / 129 |
| `split` (half the misses on the CPU) | **13.1 / 11.9 / 12.0 / 10.4** | 72 / 81 / 81 / 94 | 53 / 63 |
| `cpu` (all misses on the CPU) | 11.8 / 10.5 / 11.0 / 8.7 | 80 / 92 / 88 / 112 | - |

`split` halves the PCIe traffic and gains 3-9%; `cpu` is slower because the lane (about 1.1 ms per expert, one worker thread) becomes the critical path. Full-graph gate PASS for `split` and `cpu`.

CPU lane breakdown (temporary timers, removed): per call of about 1.2 experts, setup 0.004 ms, gate+up 0.79 ms, activation 0.016 ms, down 0.44 ms; layers 10-24 (IQ2_XXS) 1.12 ms, the other layers 1.33 ms. The lane's team size is fixed per job
(half the logical CPUs = 6 for decode), so `omp_max_threads` and `OMP_NUM_THREADS` do not change it, and `OMP_WAIT_POLICY=active` did not either (1.30 ms). It is compute-bound on the IQ table-lookup dots (about 6.5-9 GB/s of weights on 6 threads), so the
lane stays at about 1.1 ms per expert; that is slightly more than an upload (0.9 ms on the 3090, 1.55 ms on the x8 5060 Ti) but runs in parallel with the PCIe and the GPU work, which is why `split` wins and `cpu` does not.

## Update: host RAM, 2026-12-02 (free_dense_host_copies, larger DDR pool)

Process memory after load (smaps, 118.6 GB budget): 104.7 GiB anonymous, of which the expert arena 91.4 GiB; the engine also kept a host copy of every dense tensor (8.42 GB) after uploading them to the GPU.
New root key `free_dense_host_copies` (default false) frees the host copy of every uploaded dense tensor except norms, routers, Engram/PLE, `attn_q_a`/`attn_q_b` (host QKV node), indexer, hyper-connection tensors, the token embedding and
the LM head (freeing `output.weight` made the first generated token the BOS id: the prompt's last logits are computed on the host). 247 copies, 4.44 GB. `resident()` (`models/graph/graph_core.hpp`) now also accepts a tensor that only
has a device pointer (callers that read `host_ptr` check it). The pool sizing (`calculate_safe_cache_capacity`) now charges only dense tensors whose host copy still exists, so `host_ram_gb` means real host use.

The DDR tier is sized from `host_ram_gb` minus the resident host tensors and about 5.5 GB of slack, not from `ram_pinned_budget_gb` (114 -> 120 changed it by 80 slots). Same session shape as above (split strategy, 1,000 pins):

| setting | pool | tok/s bench / btree / math / review | lowest MemAvailable |
|---|---|---|---|
| `host_ram_gb` 118.6, copies kept | 98 GiB, 10,280 slots | 13.1 / 11.6 / 11.8 / 11.1 | 10.2 GiB |
| copies freed, `host_ram_gb` 118.6 | 98 GiB | 13.1 / 11.6 / 12.2 / 11.7 | - |
| copies freed, `host_ram_gb` 125 | 104 GiB, 10,920 slots | 13.1 / 12.4 / 13.1 / 10.9 | 8.4 GiB |
| copies freed, pool sizing fix, `host_ram_gb` 121 (the config's setting) | 104 GiB | **14.4 / 12.4 / 12.9 / 11.2** | 8.0 GiB |

Limit: the kernel OOM-killed a run with 123 GB budget at 112.7 GiB resident; the memory guard stops allocations at 4.6 GB available. At 104 GiB of pool the lowest MemAvailable is 8 GiB, so about 3.5 GiB of headroom to the guard.
A pool of about 104 GiB (111.5 GB) is the practical ceiling on this 125.5 GiB host; 120 GB is not reachable with the experts, the 4 GB of host dense tensors that stay and about 5.5 GB of other process memory. Full-graph gate PASS.

Sparse second-drive mirror for the coldest experts (`gguf_tool mirror-subset`, loader support exists; `mirror_model_path`): dry run with the multi-prompt usage file and `--hot-gib 126`: cold set 20.11 GiB, 2,071 experts;
fraction 0.5 puts 10.06 GiB / 1,022 experts on the mirror drive. Not created (creation was blocked and needs a decision on the destination, `/home/ray/zeromoe-mirror-ud` on the KIOXIA NVMe, 130 GB free).

## Correction and GSQ-RCO plain control (2026-12-02, same host, binary and request set)

The 32.05 tok/s I used as GSQ-RCO's plain decode all session is a DSpark (speculative) number; the plain figure on record is 15-20 tok/s. Every "UD is 1.9-2x slower than GSQ-RCO" statement above compared UD plain with a DSpark result and is withdrawn, as is the "34 ms compute floor is GSQ-RCO's whole token".
GSQ-RCO shards were read from the USB drive at startup only (138.2 GB in 295 s); decode and prefill read 0 bytes from it (100% of experts resident, DDR 101.4 GB + VRAM 32.8 GB, 3,726 VRAM slots with 3,566 pinned).
Plain decode, tok/s bench / btree / math / review: GSQ-RCO (repo config: 2,539 pins, every miss uploaded) 20.2 / 13.3 / 9.0 / 9.4 (warm 43 / 70 / 106 / 101 ms), uploads 30 / 142 / 255 / 240 GB per request; UD (best config) 13.1 / 11.6 / 12.2 / 11.7 (warm 72 / 84 / 79 / 83 ms), uploads 24 / 55 / 52 / 60 GB.
Prefill of the 958-token prompt: GSQ-RCO 98 tok/s (9.7 s), UD 15.8 tok/s (60.7 s of SSD-bound CPU-lane work). GSQ-RCO's repo settings were not tuned for unseen prompts; the tuned run follows.

## Two-host UD, plain decode (2026-12-02, first measurement; `bench/deepseek41/cluster/run-pair.sh`, split 20/20, 10 GbE)

Host A: RTX 3090 + RTX 5060 Ti, layers 0-19, 63.7 GiB of experts, 3,469 VRAM slots (1,000 pinned) + 7,680 DDR slots: 100% resident, 0 real expert fetches in 877 decode calls.
Host B (`cachy-2080`): RTX 3090 + RTX 2080 Ti, layers 20-39, 82.4 GiB of experts (layers 20-39 hold the IQ2_S / IQ3_XXS experts), 2,205 VRAM slots (1,000 pinned) + 7,260 DDR slots: 100% covered, 18 of 1,163 calls fetched one expert.
Both hosts ran `d664fbc6-dirty` with the same working diff (a separate worktree on B), UD model from each host's own disk, `split` miss strategy, CPU lane on, `move_on_promotion = false`, `host_ram_gb` 94; the benchmark prompt (959 tokens), 128 free-running tokens, full-graph gate PASS on both hosts.

| | value |
|---|---|
| prefill, 959 tokens | 31.2 s = **30.7 tok/s** (single host 15.8) |
| decode (steps >= 3, n = 125) | **A 23.8 ms + B 41.0 ms + link 0.6 ms = 65.4 ms/token, 15.3 tok/s** (p50 60.2 ms, p95 103.7 ms); decode wall 14.4 tok/s |

Single-host UD on the same prompt is 13.1 tok/s, so two hosts gain 17% on decode and 94% on prefill. Host B is the bottleneck (41 ms for 20 layers, 2.0 ms/layer, against 1.2 ms/layer on A) although almost nothing misses, so this is compute on B's half
(heavier IQ2_S / IQ3_XXS experts, an RTX 2080 Ti with 11 GB, 20 CPU threads for the lane), not cache misses. Layer 20 must stay on B, so the split cannot move layers off B. The recorded GSQ-RCO two-host plain figure is 29.2 tok/s
(B ~16 ms there). Not measured: DSpark on UD (no UD-compatible draft head on record), a long unseen document, and where B's 41 ms goes (nsys on B is the next step).
Config problems hit on the way (each cost a run): 800 / 4,000 pinned slots left no dynamic slots, strict full-residency mode sizes slots from a 22 GB worst-case stride, host A's model directory included the Engram file so the model inventories differed, `host_ram_gb` 106 exceeded the runner's 100 GB cap, and the CPU lane was off.

## Cold-expert mirror on the second NVMe (2026-12-02, created and measured; not enabled in any config)

`gguf_tool mirror-subset ... --hot-gib 126 --fraction 1.0` wrote 2,071 cold experts (20.11 GiB) to `/home/ray/zeromoe-mirror-ud` (KIOXIA KXG60ZNV1T02), sparse files; `--verify` compared all 2,071: 0 failures. Usage ranking: decode routes of the 11-request trace.
Back-to-back runs, same binary, best single-host config with and without `mirror_model_path` (tok/s bench / btree / math / review):

| | tok/s | disk read ms/token | disk GB per request |
|---|---|---|---|
| no mirror | 14.3 / 12.1 / 13.2 / 11.0 | 4.9 / 12.9 / 10.5 / 16.7 | 1.7 / 10.0 / 11.4 / 19.1 |
| mirror | 13.9 / 12.4 / 13.3 / 11.6 | 5.6 / 13.0 / 9.9 / 14.5 | 1.9 / 10.2 / 10.5 / 16.9 |

The mirror served 16.9 of 165.3 GB read (10.3%; the total includes the preload). The rate differences are within the session-to-session noise of about 0.5 tok/s (one run each); no clear gain. The loader opens all 6 shards from the mirror; the Engram placeholder there is empty (sparse) and only experts listed in `mirror_subset.tsv` are read from it.

## GSQ-RCO against UD, per-kernel breakdown (2026-12-02, same binary, bench request, 128 tokens, both traced; `tools/dsv41_decode_breakdown.py`)

Per token: total 59.9 (GSQ-RCO) / 81.6 ms (UD). Some GPU working 31.5 / 42.6 ms, neither GPU active 28.3 / 39.1 ms. Kernel time: dense matvecs 7.5 / 10.1, expert matvecs 7.8 / 7.5, everything else 7.3 / 7.2 ms (UD's experts are not slower to compute).
Experts missing from VRAM 29.8 / 45.8 per token (3,726 against 2,896 VRAM slots), CPU-lane merge wait 7.2 / 11.9 ms, cache-node upload step 1.3 / 6.3 ms, H2D to the x8 5060 Ti 1 / 65 MB (0.2 / 9.7 ms busy). The costs overlap.
GSQ-RCO's full-residency mode gives it a shared dynamic pool on the 3090 only; UD (not fully resident) has dynamic slots on both GPUs and assigned decode misses to the pools round robin.

## Preferred upload GPU for decode misses (`deepseek_miss_upload_device`, default -1 = round robin; one run per variant)

| variant | tok/s bench / btree / math / review | warm ms/token | H2D to the 3090 / 5060 Ti (session) |
|---|---|---|---|
| round robin, 1,000 pins | 13.8 / 12.6 / 13.1 / 12.0 | 68.9 / 76.9 / 74.0 / 81.2 | 97 / 152 GB |
| prefer device 0, 1,000 pins | **14.8 / 13.0 / 13.9 / 12.2** | 63.5 / 74.4 / 69.8 / 79.7 | 180 / 73 GB |
| prefer device 0, 1,400 pins | 15.0 / 13.1 / 13.3 / 12.1 | 62.6 / 73.9 / 72.7 / 80.3 | 190 / 85 GB |

Preferring the 3090 gains 2-7% in warm ms per token on all four prompts (about the session noise on two of them). The 5060 Ti still receives 73 GB: when the 3090's slots for a layer are all held, the upload falls back to it. 1,400 pins changes little. Full-graph gate PASS.

## GPU layouts for the slow second card (2026-12-02; tok/s bench / btree / math / review, same binary and four-request session)

| layout | settings | run 1 | run 2 | warm ms/token (run 1) |
|---|---|---|---|---|
| A: round robin (before) | 1,000 pins | 13.8 / 12.6 / 13.1 / 12.0 | 14.35 / 12.3 / 13.05 / 11.1 | 68.9 / 76.9 / 74.0 / 81.2 |
| B: decode misses prefer the 3090 | `deepseek_miss_upload_device = 0` | 14.8 / 13.0 / 13.9 / 12.2 | | 63.5 / 74.4 / 69.8 / 79.7 |
| C: B with 1,400 pins | | 15.0 / 13.1 / 13.3 / 12.1 | | 62.6 / 73.9 / 72.7 / 80.3 |
| **D: pins-only 5060 Ti** | B + `deepseek_pin_device = 1`, 1,600 pins, floor 40/layer | **16.0 / 13.35 / 13.8 / 12.7** | **16.6 / 13.5 / 13.4 / 12.65** | 58.4 / 72.4 / 69.8 / 76.3 |
| E: dense + pins on the 5060 Ti, 3090 experts only | roles swapped, 3090 cache 22 GB | 13.8 / 11.5 / 11.5 / 10.7 | | 68.2 / 84.2 / 83.9 / 90.8 |

D moves almost all miss uploads to the 3090 (5060 Ti: 15 GB per session against 152 GB). E loses because the dense matvecs run on the card with half the bandwidth (prefill 14 tok/s). E also exposed a bug, fixed: the VRAM expert-cache cap derived from the core GPU's
free memory was applied to every GPU (`core/engine_runner_cache.cpp`; the 3090 was cut from 22 to 9.9 GB). Means of the two runs, D against A: bench 16.3 / 14.1 (+16%), btree 13.4 / 12.4 (+8%), math 13.6 / 13.1 (+4%), review 12.7 / 11.55 (+10%). D is now in `configs/bench/deepseek_v41_ud_iq2xxs_generic_dual_gpu.toml` (not yet run from that file).

## Layout D settings on GSQ-RCO (2026-12-02, one run each, same binary and short request set; no gain)

| GSQ-RCO run | bench | btree | math | review | warm ms/token |
|---|---|---|---|---|---|
| A: tuned (split, host 121 GiB) | 20.1 | 14.5 | 10.5 | 11.0 | 43.2 / 63.5 / 90.5 / 85.3 |
| D: A + pin floor 40, `deepseek_pin_device = 1`, miss upload 0 | 20.45 | 14.5 | 10.9 | 11.4 | 42.5 / 63.7 / 86.8 / 82.3 |

D is within -0.3% to +4% of A; an earlier run with A's settings differed from A by 1-6%, so this is noise. Both runs are free-running and their output texts differ, so routes are not matched.
GSQ-RCO runs in strict full-residency mode: both logs show 3,566 pins whatever `pinned_vram_capacity` asks for (1,000 in A, 1,600 in D), 160 dynamic slots all on the 3090, none on the 5060 Ti,
and 15.19 GB uploaded to the 5060 Ti in both. The UD change that D makes (keep dynamic slots and miss uploads off the x8 card) is therefore already how GSQ-RCO runs. The "1,000 pins" in the earlier tuned GSQ-RCO run had no effect for the same reason.

## The generic config, run unmodified (2026-12-02, one run, short request set)

`configs/bench/deepseek_v41_ud_iq2xxs_generic_dual_gpu.toml` as written (under `scripts/run_capped.sh`, `OMP_NUM_THREADS=10`): bench / btree / math / review 16.0 / 13.5 / 13.6 / 12.3 tok/s
(layout D runs: 16.0 / 13.35 / 13.8 / 12.7 and 16.6 / 13.5 / 13.4 / 12.65), prefill of the 958-token prompt 15.96 tok/s, all four requests answered, exit 0.
Two blemishes: its `log_path` is under `logs/`, which the logger does not create, so in a checkout without that folder the log goes to stderr; and the memory guard logged one
"blocking host allocations" line near the end of the load (MemAvailable 27 GB, PSI some avg10 4.17%) that the two layout D runs did not log.
