# DeepSeek V4.1 Flash UD-IQ2_XXS, single host A: plain decode 6.3 -> 15.8 tok/s and where the rest goes (2026-12-02)

> This is a dated log. Current settings and rates: the last two sections ("Expert pack files and the IQ2_S AVX-512 kernel"
> and "Cleanup for merge", 2026-12-05). Rates before 2026-12-04 predate a DDR pin leak that gave wrong expert weights.
> Peak rates: `configs/bench/perf-baselines.md`, "pack files + IQ2_S AVX-512".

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

Tooling (removed 2026-12-05, see "Cleanup for merge"): `deepseek_route_trace_file` (root key) wrote an ordered binary route trace (`ZRT1`: prefill/decode route ids per layer, plus records of the real VRAM misses and SSD reads of every decode call);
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

(Correction 2026-12-13: the 32.05 tok/s is plain decode on a best-case in-sample request, not DSpark; see perf-baselines.) The 32.05 tok/s I used as GSQ-RCO's plain decode all session is a DSpark (speculative) number; the plain figure on record is 15-20 tok/s. Every "UD is 1.9-2x slower than GSQ-RCO" statement above compared UD plain with a DSpark result and is withdrawn, as is the "34 ms compute floor is GSQ-RCO's whole token".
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

**Correction (2026-12-03): this mirror is not on a second drive.** `/home/ray/zeromoe-mirror-ud` is on `/home`
(Samsung 980 PRO, the model's own drive); the KIOXIA is mounted at `/data`. The comparison below therefore never tested
reading from two drives, and says nothing about whether a second drive helps. The reads were also buffered.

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

## Two-host UD at b57d9b47: pins on the slow cards, and the first DSpark run (2026-12-02, one run each)

`bench/deepseek41/cluster/run-pair.sh`, split 20/20, 10 GbE, 959-token prompt, 512 free-running decode tokens, both binaries clean at b57d9b47. "Layout D" on both hosts: `deepseek_pin_device = 1`,
`deepseek_miss_upload_device = 0`; host A 1,600 pins, floor 80/layer (5060 Ti); host B 800 pins, floor 40/layer (2080 Ti). DSpark: Lucebox Q2K/Q4K draft on the 5060 Ti (`MDRAFT=1 PIPE=1 DSPARK=0.55`),
target shard UD 00002, 5060 Ti cache 14.5 -> 9.5 GB, host A 1,040 pins, floor 52.

| run | tok/s, warm | tok/s, decode wall incl. warm-up | A / B ms per token | H2D GB to 3090 + second card, A | same, B |
|---|---:|---:|---|---|---|
| plain, previous settings (1,000 pins) | 16.5 | 16.3 | 22.7 / 37.3 | 23.6 + 20.5 | 30.7 + 17.3 |
| plain, layout D on both | 17.0 | 16.7 | 21.4 / 36.8 | 26.9 + 14.0 | 38.7 + 8.2 |
| DSpark pipelined, layout D | 24.1 | 23.7 | (pipelined) | 36.7 + 9.2 | 40.0 + 8.2 |

- Pins on the 2080 Ti: host B 37.3 -> 36.8 ms (-1%). Its uploads moved from the 2080 Ti to the 3090 (total 48.0 -> 46.9 GB), so B's time is not set by the upload link.
- DSpark: 394 of 511 guesses hit (77%), 271 draft passes at 5.5 ms; +42% over the layout D plain run, +45% over the control (decode wall). The recorded GSQ-RCO two-host figures are 41.5 against 29.2.
- Caveats: the three runs generate different text (first difference at token 11 or 17; the UD setting computes some experts on the CPU lane, whose rounding differs from CUDA), so tokens and routes are not
  matched and the DSpark run is not shown to be token-identical to plain. All three texts are coherent on the same task. The layout D +3% is within what one unmatched pair can resolve.
- Prefill of the 959-token prompt is about 31 tok/s in the plain runs.

## Why UD prefill is 6x slower than GSQ-RCO (2026-12-03, single host, 958-token prompt)

`graph_cache_moe_cpu_cold = false` (prefill only; decode has its own switch) on the generic config does not work: all four requests failed, `evict_lru found NO victim for layer=0`. Each layer's prefill needs
its VRAM-missing experts either on the CPU lane or in free slots, and the GPU-only path does not run them in rounds.

| prefill, from the logs of earlier runs | UD (generic config) | GSQ-RCO (tuned) |
|---|---:|---:|
| time | 60.0 s | 9.9 s |
| layer 0: routed experts already in VRAM / staged / spilled to CPU | 70 / 33 / 241 | 245 / 160 / 69 |
| expert computations on the CPU lane | 7,346 (40 layers) | 408 (18 layers) |
| CPU lane worker time, per expert | 47.2 s, 6.4 ms | 1.4 s, 3.4 ms |

UD's compact layout gives each layer its own VRAM region (about 72 slots, 33 free beside the pins), so prefill can stage only 33 experts per layer. GSQ-RCO has a 160-slot staging pool shared by all layers and
holds far more of each layer's experts. The earlier wording "SSD-bound CPU-lane work" was wrong: the time is mostly CPU compute (a run with only 150 SSD reads still took 22 tok/s). Both use the lane's scalar path.

## UD prefill: upload experts in rounds (2026-12-03, `deepseek_prefill_expert_rounds`, default 0)

Experts that get no VRAM slot in a layer's route step are no longer computed on the CPU lane. The layer's graph has N extra rounds on the graph GPU: each releases the previous round's slots, uploads the next batch
of those experts from DDR into this layer's slots and runs the expert FFN with the other routes masked (negative expert ids, batched MMQ skip, patches/ggml/0006). What exceeds N x slots stays on the CPU lane.
Prefill graphs with the CPU lane only; decode graphs are unchanged. Rounds are built only if all three expert types of the layer take the MMQ path.

Host A (RTX 3090 + RTX 5060 Ti), UD-IQ2_XXS, generic dual-GPU config with and without `deepseek_prefill_expert_rounds = 12` (root key), build b57d9b47 plus this change. Four-request session, two runs per arm,
decode tokens forced to the first run's tokens (`ZEROMOE_GENERATED_TOKEN_DIR` / `ZEROMOE_TEACHER_FORCE_REQUEST_DIR`).

| request (prompt tokens) | prefill s, CPU lane | prefill s, rounds | decode tok/s, CPU lane | decode tok/s, rounds |
|---|---:|---:|---:|---:|
| bench (958) | 60.20 / 59.97 | 22.14 / 22.09 | 15.99 / 15.99 | 16.21 / 15.77 |
| btree (39) | 3.90 / 3.80 | 2.81 / 2.80 | 13.54 / 13.58 | 13.20 / 13.24 |
| math (73) | 7.21 / 7.21 | 4.25 / 4.28 | 13.67 / 13.78 | 13.67 / 13.43 |
| review (107) | 10.59 / 10.77 | 5.90 / 5.85 | 12.27 / 12.09 | 12.19 / 12.09 |
| all (896 decode tokens) | 81.9 | 34.9 | 13.31 / 13.28 | 13.19 / 13.06 |

- Prefill: 14.4 -> 33.7 tok/s over the 1,177 prompt tokens, 15.9 -> 43.3 on the 958-token prompt. No expert went to the CPU lane; a layer needed at most 8 rounds, so 4 of the 12 built were empty.
- Decode with forced tokens: -1.3% over all requests (btree -2.5%). The free-running runs had read 3-7% lower; that was different generated text.
- Numerics, layer-0 MoE output of all 958 tokens (identical input), CPU lane vs rounds: cosine median 0.999999, min 0.99984; relative L2 median 1.4e-3, max 1.8e-2. The CPU lane vs a run with no rounds on layer 0
  was bit-identical. The difference is in the range expected from CPU vs CUDA activation rounding (`ggml-cpu-activation-rounding.md`). Only layer 0 was compared, and not against llama.cpp.
- The first version left IQ1_S out of the allowed types, so layers 0-9 stayed on the CPU lane: 30.1 s on the 958-token prompt.
- Not tried: other round counts, building only the rounds needed, rounds on the second GPU's slots, longer prompts, two hosts, GSQ-RCO.

## Follow-up (2026-12-03): read-ahead, prefill survey, long prompts, two hosts

Common setup: build b57d9b47 plus uncommitted changes, UD-IQ2_XXS, governors `performance` on both hosts. Single host =
RTX 3090 + RTX 5060 Ti; two hosts add RTX 3090 + RTX 2080 Ti (layers 20-39) over 10 GbE. One run per arm unless noted.

### Single-host prefill, tok/s (rounds = 12 in every arm)

Original requests (the survey may have been recorded on them; its provenance is not known):

| prompt tokens | rounds | read-ahead 1 | read-ahead 4 | survey | survey + read-ahead 4 |
|---:|---:|---:|---:|---:|---:|
| 958 | 43.4 | 45.6 | 47.6 | 67.9 | 63.9 |
| 39 | 13.8 | 14.2 | 13.7 | 12.7 | 14.4 |
| 73 | 17.3 | 19.2 | 18.9 | 17.8 | 19.6 |
| 107 | 18.4 | 21.3 | 20.2 | 18.1 | 20.8 |

Prompts written after the survey (system Python source, license text, bash manual), in run order:

| prompt tokens | rounds | read-ahead 4 | survey | survey + read-ahead 4 |
|---:|---:|---:|---:|---:|
| 1040 | 43.0 | 46.6 | 48.9 | 54.9 |
| 867 | 59.6 | 66.4 | 61.2 | 68.0 |
| 1060 | 70.0 | 75.7 | 69.7 | 75.5 |

- `deepseek_prefill_read_ahead = N`: the next layer's pilot router pushes experts with at least N votes to the SSD
  prefetcher. 8-11% on unseen prompts; total SSD reads rise (2,555 -> 3,800 on the 958-token prompt).
- The survey as `prefill_pin_file` mostly helped the original 958-token prompt; on unseen text it helped the first
  request (+14%) and little afterwards. It also took decode from 13.3 to 12.2-12.5 tok/s (free-running, not matched).
- The first request after startup is the slow one; later ~1k-token prompts reach 60-70 with rounds alone.

### Long prompts (4,462 and 3,793 tokens)

- Whole-prompt prefill (the default) fails with the generic config: the graph needs 2.9-3.4 GiB on the 3090.
- `prefill_batch_tokens` is a trap on this model: only the first chunk is batched, the rest runs one token at a time
  (no prefill continuation in the graph). 512: 13.4 / 13.5 tok/s; 1024: 15.1 / 15.8; 2048: killed by the host OOM killer
  during startup (cause not established).
- `moe_cache_gb` 11 (3090) and 13 (5060 Ti), `host_ram_gb = 100`, rounds 16: whole prompt works, 82 / 110 tok/s. Not a
  usable default: with forced decode tokens decode fell 13.26 -> 9.25 tok/s and the 958-token prefill 43.4 -> 35.3
  (DDR held 8,920 experts instead of 10,960; four settings changed at once).

### Two hosts, 959-token prompt, 512 free-running decode tokens, rounds = 12

| host B config | prefill tok/s | plain decode | pipelined DSpark |
|---|---:|---:|---:|
| `host_ram_gb = 94`, no rounds, B on `powersave` (2026-12-02) | 31.1 | 17.0 | 24.1 (77% accepted) |
| `host_ram_gb = 94`, rounds | 41.2 | 19.7 | - |
| `host_ram_gb = 94`, no rounds, `performance` | - | - | 30.45 (77%) |
| `host_ram_gb = 110`, `ram_pinned_budget_gb = 80` | 70.2 | 20.8 | 21.8, 21.7 (74%) |
| `host_ram_gb = 110`, `ram_pinned_budget_gb = 100` | 67.6 | 21.0 | 29.1 (74%) |

- With 110 GB neither host reads an expert from SSD in prefill or decode.
- Pitfall: `ram_pinned_budget_gb` must cover the DDR cache. At 80 GB, 214 expert slabs stayed pageable on host B and
  deferred `cudaHostUnregister` cost 5.7 s over 512 tokens (DSpark wait for host B 12.2 ms per token instead of 1.2).
  Check `[RAM slab persistent pin] ... stayed pageable` is 0.
- The last two rows had a model download running on host B over Wi-Fi (about 26 MB/s, 0.16 core).
- Free-running text differs between configs (acceptance 74% vs 77%), so these are not matched A/B runs.

### Two-host decode: per-host miss strategy (2026-12-03)

`nsys` on host A (plain decode, `split`): GPUs busy about half of host A's turn; about 55 MB of experts copied from pinned
DDR to the 3090 per token, only 4% of that copy time overlapping any kernel. The copies come from
`v41_cache_routes_node` (`upload_expert_async` for misses, and RAM-to-VRAM promotion inside `claim_or_wait`); the graph
stream waits for the needed ones, which queue behind the others on one copy stream.

Plain decode, fixed decode tokens (512), `host_ram_gb = 110` / `ram_pinned_budget_gb = 100` on host B, rounds = 12:

| `deepseek_v41_decode_moe_strategy` A / B | tok/s | A ms/token | B ms/token |
|---|---:|---:|---:|
| split / split | 20.7, 20.7 | 24.0 | 23.7-23.8 |
| cpu / cpu | 18.6 | 28.0 | 25.2 |
| h2d / h2d | 20.6 | 21.5 | 26.5 |
| **h2d / split** | **22.2, 22.0** | 21.1 | 23.5-23.7 |
| h2d / split, `promote_hit_threshold = 1000000` | 21.6 | 21.3 | 24.4 |

Pipelined DSpark, free-running, one run each: split/split 28.98 tok/s (74% accepted), h2d/split 30.12 (71% accepted).
The model download on host B had finished for these two DSpark runs.

### Rejected: early next-layer expert upload in decode (removed)

The next layer's router was run on this layer's FFN input and its top-k experts that were in DDR but not in VRAM were
uploaded one layer early (`deepseek_decode_prefetch_experts`). The first runs did nothing (`prefetched=0`): the decode
graph never set the layer bound the code tested. With that fixed, fixed decode tokens:

| single host (3090 + 5060 Ti, `split`), k | 0 | 4 | 8 | 16 | 0 again |
|---|---:|---:|---:|---:|---:|
| decode tok/s | 12.98 | 12.46 | 9.34 | 4.75 | 13.03 |
| uploaded ahead / used, per token | - | 27 / 19 | 74 / 33 | 199 / 45 | - |

| two hosts, host A `h2d` with the pilot, host B unchanged | 0 | 4 | 8 | 0 again |
|---|---:|---:|---:|---:|
| plain decode tok/s | 22.1 | 21.2 | 19.3 | 22.0 |
| host A ms/token | 21.05 | 22.80 | 27.31 | 21.20 |

Wrong guesses cost more copy time than right guesses saved. The code and the setting are removed.

### Miss upload device (no effect)

`deepseek_miss_upload_device = -1` (round robin over both GPUs) instead of 0, on host A, host B or both: 22.0, 22.0,
22.1 tok/s two-host plain decode, the same as the control.

### Two-host decode: settings with no gain (fixed decode tokens, one run each, control 22.0-22.1)

| change | decode tok/s | prefill tok/s |
|---|---:|---:|
| host B `pinned_vram_capacity` 800 -> 1600 | 21.3 | 74.3 |
| host B `omp_max_threads` 10 -> 16 | 22.1 | 69.1 |
| host B `full_moe_vram_dynamic_slots` 160 -> 320 | 22.0 | 68.9 |
| host B `promote_hit_threshold` 3 -> 16 / 64 / 256 | 21.8 / 21.7 / 21.7 | - |
| host A `promote_hit_threshold` 3 -> 64 | 22.0 | - |

`nsys` on host B (copied there temporarily): in decode, about 133 MB per token go host -> 3090 (11.5 expert-sized
copies, while 10.5 of 14 misses are computed on the CPU lane: promotion of DDR hits). In the 959-token prefill, 52 GB go
host -> 3090 (4.2 s busy at link speed) while any GPU runs a kernel for only 1.45 s of 7.9 s. Extra prefill rounds use
only the graph GPU; the second GPU's slots are all pinned on both hosts, so it cannot take rounds as configured.

### Single host: what must come from SSD

146.1 GiB of experts; VRAM holds 28.7 GiB, DDR 98-105 GiB at `host_ram_gb = 121`, so at most 86-90% can be resident.
`host_ram_gb = 124`, `host_ram_startup_margin_gib = 3` (fixed decode tokens, one run each):

| | 121 | 124 |
|---|---:|---:|
| experts in DDR | 112.4 GB | 115.2 GB |
| SSD expert reads, decode (896 tokens) | 2,555 | 1,932 |
| SSD reads on the first 958-token prompt | 2,555 | 2,329 |
| decode tok/s | 12.98 | 13.43 |
| prefill tok/s, 958 tokens | 43.3 | 44.6 |
| lowest MemAvailable warning | 15.8 GB | 16.0 GB |

**124 is not usable.** That run had short prompts only. With the held-out prompts (1,040 / 867 / 1,060 tokens) and
read-ahead 4, the kernel OOM killer killed the server during the second request, with and without the survey (anon RSS
about 112 GiB). The first request gave 47.8 tok/s (55.2 with the survey), against 46.6 (54.9) at 121. Keep 121.

### Two-host prefill: copy rounds against the CPU lane (959 tokens, one run each)

Host A `deepseek_prefill_expert_rounds = 12` throughout; host B varied. The CPU lane runs while the rounds copy and compute.

| host B rounds | 0 | 1 | 2 | 4 | 12 |
|---|---:|---:|---:|---:|---:|
| prefill tok/s | 53.0 | 73.1 | 71.4 | 69.6 | 68.5 |
| experts computed in rounds / on the CPU lane | - | 1405 / 1581 | 2726 / 273 | 2989 / 0 | 2989 / 0 |

### Single host: `host_ram_gb` between 121 and 124 (held-out prompts, read-ahead 4 + survey, `drop_pages = false`)

| host_ram_gb | outcome | lowest MemAvailable | first request, 1,040 tokens |
|---:|---|---:|---:|
| 121 | all three prompts served | not logged | 54.9 tok/s |
| 122 | no kill, but the memory guard blocked host allocations on the second request and the graph build failed | 6.7 GiB | 53.8 tok/s |
| 123 | kernel OOM kill | 5.9 GiB (0.5 s samples) | - |
| 124 | kernel OOM kill | not logged | 55.2 tok/s |

121 is the highest setting that served the whole set.

`drop_pages = true` at 124 (same prompts) was still OOM-killed. At the lowest sampled MemAvailable (6.0 GiB): anonymous
memory 111.3 GiB, unreclaimable kernel slab 3.3 GiB, file cache about 5.1 GiB, shared (`/dev/zero` mapping in ZeroMoE)
1.0 GiB, free 0.65 GiB.

Host A rounds, with host B at 1 round:

| host A rounds | 0 | 1 | 2 | 4 | 12 |
|---|---:|---:|---:|---:|---:|
| prefill tok/s | 64.4 | 76.1 | 74.9 | 74.5 | 73.1 |

Best: 1 round on both hosts, 76.1 tok/s (68.5 with 12 on both). Host B with `omp_max_threads = 16` at 1 round: 72.6 with
host A at 12 (73.1 with 10 threads), no gain. These runs generate only 32 tokens, so their decode rates are not used.

### Linux file cache: `drop_pages` (held-out prompts, `host_ram_gb = 121`, model files evicted before each run, one run each)

| | `drop_pages = false` | `drop_pages = true` |
|---|---:|---:|
| model files still cached after exit | 2.72 GiB (shards 2-5) | 1.28 GiB (shards 3-4) |
| prefill tok/s, 1,040 / 867 / 1,060 tokens | 54.5 / 67.6 / 75.5 | 50.8 / 59.6 / 67.7 |

`drop_pages` leaves some pages behind and cost 7-12% prefill here. Cache size was measured after the process exited; it is
larger while loading (about 14.7 GiB of shard data part-way through one load) and the kernel reclaims it under pressure.

### `direct_io = true` for DeepSeek V4.1 (aligned-window staging, uncommitted), `host_ram_gb = 121`, one run

6/6 shards opened with O_DIRECT, no read errors. The kernel OOM-killed the server on the third held-out prompt (buffered
121 served all three in four earlier runs). First two prompts: 51.5 / 60.1 tok/s (buffered with the same settings:
54.9 / 68.0). Model files cached after exit: 1.09 GiB. At the kill: anonymous 112 GiB, unreclaimable slab 3.3 GiB,
reclaimable slab 1.6 GiB, **file cache still about 5.0 GiB**, shared 1.0 GiB, free 0.55 GiB. So the file cache seen at
these OOM kills is not mainly expert reads; its owner is not identified. Output equality with buffered reads not checked.

### All model reads with O_DIRECT (2026-12-03, uncommitted code)

Changes: `direct_io = true` now also covers the Engram sidecar (never mmap'd then) and the DSpark draft, in addition to
the DeepSeek V4.1 shards and the mirror. Verification run (`host_ram_gb = 118`, mirror on the KIOXIA, held-out prompts):
every open .gguf descriptor O_DIRECT, none mmap'd, no OOM, no errors, prefill 48.6 / 59.6 / 67.2 tok/s, 87% / 13% of
expert bytes from model / mirror.

It still left 1.2 GiB of expert planes cached. Cause: on this btrfs volume (kernel 6.18.60) an O_DIRECT read into memory
whose pages are not yet faulted is served through the page cache (40 x 5 MiB into untouched buffers: 200 MiB cached; into
written buffers: 0 MiB; xfs left nothing in a similar test). The engine's staging buffers were first written by the read
itself. Fix: `direct_io::prefault_read_destination` touches staging buffers at allocation and unstaged io_uring
destinations before the read. The model files also carry the btrfs compression attribute (`lsattr` `c`; 1.1 MiB of
extents actually compressed).

After the prefault fix (same settings): **7.2 MiB** of the model cached after the run (5.6 MiB headers and metadata,
1.1 MiB `ffn_gate_inp`, 0.5 MiB other), 0 of the mirror, against 1.2 GiB before. No OOM, no errors, prefill 48.8 / 59.7 /
67.4 tok/s (unchanged by the fix). Not yet checked: output equality with buffered reads, decode rate, a same-RAM buffered
control (buffered at 121 gave 53.4 / 66.4 / 76.3).

### Direct against normal reads at `host_ram_gb = 118` (mirror on the KIOXIA, evicted cache, one run each unless noted)

Forced decode tokens, four trace requests, normal / direct / normal: the same sampled token at all 896 decode steps in both
comparisons; logits are not bitwise identical even between the two normal runs, so bitwise equality cannot be used.

| | normal | direct | normal again |
|---|---:|---:|---:|
| decode tok/s | 12.09 | 11.21 | 12.02 |
| prefill tok/s, 958 / 39 / 73 / 107 tokens | 63.7 / 15.0 / 19.2 / 20.7 | 64.0 / 14.2 / 18.1 / 17.2 | 64.1 / 14.7 / 19.3 / 20.7 |
| prefill tok/s, held-out 1,040 / 867 / 1,060 | 53.7 / 65.3 / 74.3 | 48.8 / 59.7 / 67.4 | |

Direct reads cost about 7% decode and 9% held-out prefill. Normal reads at 118 served every set with no OOM and matched
121 on the held-out prompts (53.4 / 66.4 / 76.3). The 958-token trace prompt is part of the survey, so its 64 tok/s is
not an unseen-prompt figure.

### One drive against two, cold-expert mirror really on the second drive (KIOXIA `/data`, 2026-12-03)

2,071 cold experts (20.11 GiB), verified 0 failures. Normal reads, `host_ram_gb = 118`, evicted cache before each run.

| | one drive | two drives |
|---|---:|---:|
| decode, forced tokens, 4 requests | 12.26 | 12.09 / 12.02 |
| prefill, held-out 1,040 | 54.6 / 54.4 | 53.7 / 53.6 |
| prefill, held-out 867 | 66.6 / 66.7 | 65.3 / 65.0 |
| prefill, held-out 1,060 | 75.5 / 75.3 | 74.3 / 74.3 |

Held-out decode: one drive 10.83 / 10.58, two drives 10.78 / 10.81. No gain from the second drive; prefill was 1.5-2% lower
with it in both repeats.

### Direct reads with a larger expert pool (2026-12-03, mirror on the KIOXIA, one run each)

| `host_ram_gb`, reads | pool slots | held-out prefill 1,040 / 867 / 1,060 | held-out decode | forced-token decode | lowest MemAvailable |
|---|---:|---:|---:|---:|---:|
| 118 normal | 10,680 | 53.7 / 65.3 / 74.3 | 10.8 | 12.0-12.1 | |
| 118 direct | 10,680 | 48.8 / 59.7 / 67.4 | | 11.2 | |
| 120 direct | 10,880 | 50.5 / 60.4 / 68.7 | 10.3 | 11.5 | 7.3-8.2 GiB |
| 121 direct | 10,960-11,000 | 51.8 / 60.6 / 68.9 | 10.6 | 11.7 | 6.5-7.3 GiB |

No OOM kill and no errors at 120 or 121. A larger pool recovers part of the direct-read cost, not all of it.

### Drive speed (2026-12-03)

The report's `Disk read (expert)` GB/s divides bytes by per-call read times added up, so it is not what a drive delivers
(1.1-1.9 GB/s there). Idle drives, O_DIRECT, same cold-expert byte ranges (3 MiB pieces):

| reads in flight | 1 | 6 | 32 |
|---|---:|---:|---:|
| Samsung 980 PRO (PCIe 3.0 x4 here) | 2.29 | 3.48 | 3.56 GB/s |
| KIOXIA KXG60 | 2.17 | 3.05 | 3.06 GB/s |

During a direct-read engine run the drive counters showed bursts: 55 GB from the Samsung in 90 s, about 3.4 GB/s while
busy (approximate counter), at most 2.8 GB/s over any quarter-second.

### Expert read layout, DDR size and where decode time goes (2026-12-03, no engine change)

All 46,080 expert planes of the UD shards start off a 4 KiB boundary (alignment 32; most per-expert sizes are 2,048 mod
4,096), so the direct runs staged 100% of reads (51,417 of 51,417) through a scratch buffer. `mirror_subset.tsv` mirrors
send a whole expert to one drive (`resolve_replica`), so the two-drive test never read one expert from both drives. Both
NVMe drives sit on separate CPU root ports (PCIe 3.0 x4 each).

Emulation (`reademu.py` in the results directory; Python, O_DIRECT, idle drives, cold experts, three planes at once),
ms per expert at 1 / 2 / 8 experts per batch:

| read | 1 | 2 | 8 |
|---|---:|---:|---:|
| staged copy, one drive (today) | 4.67 | 4.47 | 4.19 |
| rounded window straight into place, one drive | 3.56 | 3.34 | 3.07 |
| staged copy, gate+up Samsung / down KIOXIA | 3.49 | 3.31 | 3.06 |
| straight into place, split | 2.35 | 2.15 | 1.93 |

The engine already has the split (`REPLICA_SPLIT` + `mirror_coverage_file`); it needs a KIOXIA copy of all `down` planes
(56.5 GiB, not created). "Straight into place" needs no repack: the rounded window can be read into the slot with a few
KiB of slack per plane (upload paths that assume contiguous planes must be checked).

Held-out decode at 118 (10.8 tok/s, about 93 ms/token): SSD reads about 10 ms/token (2.5 experts), uploads 375 MB/token.
DDR size (trace `t3-routes`, 1,600 pins, 2,896 VRAM slots, `ddrsize.py`), SSD expert reads per decode token at 101.6 /
104.6 / 110.3 / 114.1 GiB of DDR experts: 1.10 / 0.94 / 0.65 / 0.49 (survey = first request).
Idle host: 6.0 GiB `Cached`; files over 50 MiB account for 1.0 GiB; btrfs metadata on `/home` is 3.2 GiB (share in
cache not measured).

### Dropped caches, and the cost of pinning (2026-12-03)

`drop_caches` on the idle host: `Cached` 5.81 -> 0.34 GiB, `SReclaimable` 3.86 -> 0.06, `MemFree` 112.0 -> 121.9, but
`MemAvailable` only 120.6 -> 121.3. A direct-read run at `host_ram_gb = 121` started from that state: cache at the
tightest point 2.2 GiB (4.5-5.3 before), lowest `MemAvailable` 6.7 GiB (6.5-7.3 before), prefill 51.8 / 61.1 / 69.3 and
decode 10.61, as before. Leftover file cache is not what limits the expert pool.

At the tightest point: anonymous 111.2 GiB, unreclaimable slab 3.07 GiB (0.18 idle), growing with the pool.
`pinoverhead.py`, 16 GiB registered with `cuMemHostRegister`: one range costs 198 MiB and no slab; 1,681 separate
9.7 MiB ranges cost 329 MiB (slab +344 MiB, about 210 KiB each). Huge pages do not change either (registration is
faster). The engine registers 12,280 expert slabs one by one, so the slab growth is mostly that; one large arena would
save about 1 GiB (extrapolated, not built).

### Down planes of the cold experts on the second drive (2026-12-03): no gain

`/data/zeromoe-mirror-ud-split` (KIOXIA, 13.68 GiB, `mk-cold-split.py`, 3,720 down planes verified): the experts
`generic-buf118.toml` does not preload (93 per layer), used through `mirror_model_path` + `mirror_coverage_file`
(`REPLICA_SPLIT`). `host_ram_gb = 118`, model evicted before each run, one run each. KIOXIA read nothing during
startup (0.00-0.05 GB) and 13.4-18.1 GB during requests; same sampled token at all 896 forced steps in every comparison.

| | held-out prefill 1,040 / 867 / 1,060 | held-out decode | forced-token decode |
|---|---:|---:|---:|
| normal, one drive | 54.1 / 67.7 / 75.8 | 10.49 | 12.16 |
| normal, split | 51.3 / 66.1 / 74.7 | 10.72 | 12.34 |
| direct, one drive | 49.0 / 58.6 / 66.4 | 10.58 | 11.30 |
| direct, split | 48.8 / 59.1 / 67.1 | 10.33 | 11.47 |

The read emulation predicted about 1.4x per cold expert; why the engine shows none is not known.

### What the DDR tier re-reads, and per-layer slots (2026-12-03, replay of `t3-routes`, `ddr-alloc.py`)

Both the cold set and the DDR cache are per layer (top 40 pinned, next 251 preloaded of 267 slots; `global_topn` with a
floor of 40 uses up all 1,600 pins). Replayed SSD expert reads:

| | loaded at startup, pushed out | read in the run, pushed out again | never loaded, first read |
|---|---:|---:|---:|
| prefill | 38% | 30% | 32% |
| decode | 32% | 38% | 30% |

| DDR allocation (same total) | prefill reads | decode reads / token |
|---|---:|---:|
| 267 slots per layer (today) | 6,093 | 1.18 |
| layers sized by global survey ranking (264-300) | -4% | -5% |
| best per-layer sizes with hindsight (bound) | -12% | -12% |
| one shared LRU pool | -6% | +5% |

### VRAM pins: global top-N against 40 per layer (2026-12-03): no gain

`pin_global_floor_per_layer` 40 (all 1,600 pins fixed per layer), 8 (320 fixed, 1,280 global) and 1 (40 fixed, 1,560
global), `generic-buf118.toml`, normal reads, one run each, evicted cache; same sampled token at all 896 forced steps.

| floor | held-out prefill 1,040 / 867 / 1,060 | decode held-out / forced | uploads GB held-out / forced | SSD expert reads held-out / forced |
|---:|---:|---:|---:|---:|
| 40 | 54.1 / 67.7 / 75.8 | 10.49 / 12.16 | 144.1 / 271.5 | 1,303 / 3,428 |
| 8 | 54.7 / 67.5 / 75.4 | 10.48 / 12.16 | 145.6 / 276.0 | 1,163 / 3,563 |
| 1 | 54.2 / 67.4 / 76.3 | 10.69 / 12.03 | 143.4 / 278.7 | 1,175 / 3,513 |

Average share of each layer's recorded traffic covered by its pins: 65.13% (40), 65.05% (8 and 1); the most uniform
layer fell from 54% to 49%. The floor stays at 40.

## 2026-12-04: profile of one unseen request (nsys, prompt `02-prose`, 867 tokens; tracing costs about 20% in decode)

Prefill, 12.8 s:

- Kernels busy: 3090 14%, 5060 Ti 4%. Copies: 52% / 2%. Some kernel or copy in flight: 72%. No kernel/copy overlap.
- 80 GB host to the 3090 at 12.4 GB/s (6.42 s, 8,254 copies). 3090 kernels 1.83 s, about 1.1 s of it expert MUL_MAT_ID.
- Main thread: `pread` 9.7%; the prefill round node's synchronous `upload_expert` about 36%; host router and cache
  bookkeeping with both GPUs idle.

Decode:

- Kernels busy 20% / 3%, copies 29% / 0%; both GPUs idle about half the time; no overlap.
- CPU-lane merge wait 21.5% of wall; SSD about 10 ms per token; ggml `sched_copy_input` stream syncs 22%.
- CPU lane: 6 threads 33-47% busy, about 49 experts and 50-58 ms of lane time per token, 1.05 ms per expert; upload plus
  GPU is also about 1 ms per expert.

### Split strategy with the CPU lane taking floor(n/2) instead of ceil(n/2) (tried, reverted)

| run | decode ceil -> floor | merge wait ms | uploads MB/token |
|---|---|---|---|
| forced tokens, 1 | 12.38 -> 12.49 | 26.1 -> 3.8 | 530 -> 786 |
| forced tokens, 2 | 12.38 -> 12.62 | 25.5 -> 3.2 | 529 -> 781 |
| unseen prompts, 1 | 11.01 -> 11.08 | 17.2 -> 2.5 | 362 -> 524 |
| unseen prompts, 2 | 10.82 -> 11.24 | 17.6 -> 2.5 | 374 -> 512 |

The wait moved from the CPU lane to PCIe. No gain beyond noise; all 896 forced tokens matched. Reverted.

### Splitting DDR misses in lane-read layers too (2026-12-13, tried, reverted)

In a layer where the CPU lane reads SSD experts, every DDR miss goes to the GPU. Applying the every-other split there as
well (temporary switch, removed) was run interleaved on/off/on/off: `refactor/spec-shared` `aefad365`, ggml 1.2.0
`a48159cd`, RTX 3090 + RTX 5060 Ti, UD-IQ2_XXS with packs, held-out prompts and forced tokens, `host_ram_gb = 118`
(110 GiB, the user's setting from 2026-12-13), pinned 117.

| split in lane-read layers | decode per prompt | all three | uploads MB/token | CPU experts/token | DDR misses to GPU in lane layers (3 prompts) |
|---|---|---:|---:|---:|---|
| off (current) | 13.62 / 14.38 / 12.30, 13.61 / 14.35 / 12.32 | **13.38 / 13.37** | 383 | 46.5 | 743 / 944 / 1,427 |
| on | 13.17 / 13.61 / 11.52, 13.15 / 13.60 / 11.52 | 12.70 / 12.69 | 349 | 52.4 | 284 / 371 / 601 |

-5%, 384/384 forced tokens in all four runs. Uploads fall 9%, but the lane (reading 7-14 ms plus 34-43 ms of compute
per token) becomes the critical path, although `merge_wait_ms` still reads 0.0: that counter does not show lane-bound
decode. With the floor(n/2) and cost-split results above, the every-other split sits at the balance point between the
CPU lane and the 3090 link; moving work either way loses. The off rows are the reference at `host_ram_gb = 118`:
13.38 tok/s, the same as the 119 baseline (13.35), prefill 62.2-62.6 / 73.1 / 81.1-81.3.

## 2026-12-04: replays for plan items 2 and 4 (trace `t3-routes`, 11 requests, no engine run)

Item 2, which experts DDR keeps (SSD expert reads; today: 6,093 in prefill, 1.18 per decode token):

| policy | prefill | decode |
|---|---:|---:|
| do not keep prefill misses | -20% | +24% |
| survey count as a standing priority | -4% | +46% |
| segmented LRU, 50% / 80% protected | +1% / -6% | +2% / +1% |
| least-used out (several variants) | -14..-15% | +21..+45% |
| perfect foresight (bound) | -57% | -56% |

Nothing beats today's policy in both phases. Closed; today's policy stays.

Item 4, survey built from half of the requests and scored on the other half:

| | decode VRAM misses | SSD reads decode | SSD reads prefill |
|---|---:|---:|---:|
| whole survey from routes | -11% / -18% | 0% / +46% | +14% / +39% |
| VRAM pins from routes, DDR order unchanged | -10..-11% / -17..-18% | 0% / 0% | 0% / 0% |

### VRAM pins from recorded decode routes (engine A/B, unseen prompts, fixed decode tokens, two runs each)

`mk-route-pins.py` takes each layer's 40 pins from the decode routes of `t3-routes` (1,119 of 1,600 differ from the
current file); the rest of the file keeps its order. RTX 3090 + RTX 5060 Ti, UD-IQ2_XXS, `b57d9b47` plus the
uncommitted changes.

| | current file | route pins |
|---|---|---|
| decode tok/s | 10.59 / 10.65 | 10.87 / 11.07 |
| uploads MB per token | 372 / 372 | 343 / 343 |
| CPU-lane experts per token | 49.7 / 49.7 | 47.3 / 47.2 |
| SSD expert reads per token | 3.09 / 3.09 | 3.20 / 3.13 |
| prefill tok/s (1,040 / 867 / 1,060) | 54.5 / 67.1 / 76.1 | 55.1 / 66.8 / 76.3 |

Same sampled token at all 384 forced steps. About +3% decode, at the noise bar; not made the default.

### Prefill rounds also on the 5060 Ti (`deepseek_prefill_helper_slots`, default 0)

Each prefill round also loads part of its deferred experts into staging slots on the 5060 Ti, over that card's own
link, computes them there and returns one partial sum per layer. 24 slots; unseen prompts, fixed decode tokens.

| prompt tokens | off, two runs | 24 slots, two runs | gain |
|---:|---|---|---:|
| 1,040 | 54.0 / 54.0 | 56.0 / 56.2 | +4% |
| 867 | 66.7 / 66.5 | 71.0 / 70.7 | +6% |
| 1,060 | 75.9 / 75.7 | 78.8 / 79.0 | +4% |

Decode is unaffected (10.3-10.8 in all four runs). Same sampled token at all 384 forced steps in both pairs. Per-layer
merge outputs (867-token prompt) differ between off and on by no more than between two off runs; layer 0 differs by
9.5e-5 relative RMS. The estimate before the change was +18%.

#### Why 24 slots gained so little, and the better settings

nsys, 867-token prompt, 24 slots: the two cards' uploads overlap (3.45 s at once; 3090 3.84 s, 5060 Ti 4.53 s), but

- the batch is split by slot count (33 : 24) while the links run at about 11.4 and 6.3 GB/s, so every round waits about
  9 ms for the 5060 Ti's copies;
- 12 rounds are always built. With a helper about 5 are used, and each empty round still runs kernels on both cards
  (about 2.7 ms; roughly 0.9 s of a 12.4 s prefill).

Unseen prompts, fixed decode tokens, two runs each; no expert went to the CPU lane in any run; 384/384 sampled tokens
equal to the helper-off run.

| rounds / helper slots | 1,040 | 867 | 1,060 | decode |
|---|---|---|---|---|
| 12 / 0 (before) | 54.2 / 53.8 | 67.0 / 66.8 | 75.6 / 76.0 | 10.54 / 10.59 |
| 9 / 0 | 54.6 / 54.7 | 67.7 / 67.7 | 76.5 / 76.8 | 10.56 / 10.59 |
| 12 / 18 | 58.0 / 58.0 | 74.3 / 74.2 | 83.1 / 83.6 | 10.44 / 10.42 |
| **7 / 18** | **60.3 / 60.2** | **77.6 / 77.6** | **87.6 / 87.4** | 10.34 / 10.41 |

7 / 18 is +11%, +16% and +15% on prefill. Decode read 1-2% lower in every helper run (all six, 10.32-10.50, against
10.54-10.83 without): under the 3% noise bar, cause not looked at. 7 rounds x (33 + 18) = 357 covers the 344 experts a
layer can have without a pin on the 3090; a smaller count would put the overflow on the CPU lane.

## 2026-12-04: two DDR-load bugs (wrong expert weights); earlier numbers are affected

- `ggml_deepseek_v41_graph.cpp` pinned every batch-loaded DDR block twice and released it once. Slots stayed pinned
  until none was evictable.
- `RAMSafetyManager::claim_or_wait` then silently reused slot 0, even pinned or loading. Several experts shared one
  block and all but the last were computed with another expert's weights, in prefill and decode.

Both are fixed: the extra pin is gone, and a claim that finds no evictable slot now returns `NoSlot`, which loads into a
temporary block. Verified against the CPU-lane reference (867-token prompt): layer 0 routes identical, layer-1 outputs
differ by more than 0.02 only where routes flipped (31 of 31, plus one token at 0.024), 128/128 decode tokens equal.

Every DeepSeek V4.1 rate above this section was measured with the leak. It also froze the DDR cache on the experts
preloaded or used first, which halved decode SSD reads on short sessions.

Fixed build, three unseen prompts with forced decode tokens (RTX 3090 + RTX 5060 Ti, UD-IQ2_XXS):

| variant | prefill 1040 / 867 / 1060 tok/s | decode tok/s | decode SSD reads/token |
|---|---|---:|---:|
| flagged DDR slots evicted first (old rule) | 53 / 55 / 63 | 9.00 | 6.06 |
| old rule in prefill only (kept, `keep_copied_experts`) | 53 / 56 / 63 | 9.38 | 4.92 |
| rule off everywhere | 53 / 51 / 58 | 10.0 | 3.44 |
| helper, 7 rounds / 18 slots (two runs) | 59-60 / 63 / 71 | 9.3 | 5.0 |
| helper + overlap, 14 rounds (two runs) | 58 / 60-61 / 68 | 9.3 | |
| overlap without helper, 22 rounds | 57 / 59 / 67 | 9.4 | |

- "Flagged" is `also_in_vram` (the expert was also copied to VRAM); such slots were the first DDR victims.
- Tried and removed: protecting the hottest preloaded experts from prefill (replay predicted -40% SSD reads, engine
  showed none); clearing the flag when VRAM evicts the expert (5.7-5.8 reads, little gain); overlapping prefill uploads
  with compute (slower; the upload wait fell but the total did not).
- The DDR replay does not reproduce the engine's misses (3.86 predicted, 6.06 measured): do not rely on it alone.

### Prefill SSD reads

With the helper, prefill waits 3.7-4.5 s of 14-18 s on SSD reads. The Samsung 980 PRO reads about 25 GB per prompt,
busy in 97-98% of 0.25 s samples at 1.7 GB/s on average (raw O_DIRECT on idle drives: 2.3 GB/s at 1 read in flight,
3.5 GB/s at 6). The main batch read fell back to primary-only preads above 64 requests (about 21 experts), so a mirror
was mostly unused there. Large batches are now read by the `expert_fetch_threads` threads (one request each, same
two-drive split, own O_DIRECT copy-out); batches up to 64 requests stay on the ring.

Held-out prompts 1,040 / 867 / 1,060, RTX 3090 + 5060 Ti helper (7 rounds, 18 slots), UD-IQ2_XXS,
`host_ram_gb = 118`, split copy `/data/zeromoe-mirror-ud-split` (14 GiB, 3,720 down planes), model evicted before
each run, one run each, uncommitted code on 492e9a1b. Same 384/384 forced-decode tokens in every run.

| prefill tok/s | one drive | split |
|---|---:|---:|
| buffered | 60.0 / 63.4 / 71.3 | 61.1 / 64.6 / 73.4 |
| direct | 54.3 / 62.9 / 71.2 | 59.4 / 64.4 / 73.1 |

Decode 9.27-9.45 tok/s in all four. The split copy carried 29 / 13 / 14% of prefill bytes. Sending large batches
through the ring in 64-request groups instead gave 48.8 / 57.5 / 64.9 direct on one drive (buffered 59.2 / 63.5 /
70.4): the ring runs 8 io-wq workers, and every direct read is staged (experts are not 4 KiB-aligned) and copied out
by one thread after the group completes. Which of the two costs more was not separated.

Raw O_DIRECT reads of down planes: Samsung 3.56 GB/s, KIOXIA 3.15, both at once 6.68 (6 reads in flight each).

### One expert on the CPU

Standalone (`ggml_vec_dot_iq2_xxs_q8_K`, D 5120, F 2560, one token, warm OpenMP team): 2.62 ms on 1 thread, 0.73 on 4,
0.51 on 6, 0.49 on 12; grouping 2-8 experts per call changes nothing (0.50-0.51). The engine's decode lane takes
1.08 ms per expert (18,980 experts). The cause of the gap is not known yet.

## 2026-12-04: plain decode, where a token goes and what was tried

Goal set by the user: prefill 80, plain decode about 15, DSpark about 20 tok/s on host A. DSpark has no single-host
decode loop (only `core/cluster_range_net.cpp`), so plain decode comes first.

`nsys` on the current build (5 s of decode, forced tokens, `host_ram_gb = 120`, split strategy, 5 lane threads, 105
ms/token): 3090 kernels 19.4 ms, host->3090 uploads 337 MB in 27.7 ms (12.2 GB/s), 5060 Ti kernels 2.8 ms, either GPU
doing anything 48.9 ms; `cudaStreamSynchronize` blocked 41 ms over 374 calls. Engine counters for the same setting: SSD
wait 18 ms/token (4.5 reads), CPU-lane merge wait 17-19 ms/token (49.7 experts on the CPU of 79 misses).

Held-out prompts, one run per row unless noted, same 384/384 tokens in every completed run:

| setting | decode tok/s | prefill 1,040 / 867 / 1,060 |
|---|---:|---|
| split, uploads to the 3090 (5 runs) | 9.56-9.75 | 59.9-60.2 / 64.7-65.2 / 73.3-73.4 |
| no promotion (`promote_hit_threshold = 1e9`, `ram_vram_promote_top_k = 0`), 2 runs | 10.24, 10.42 | 59.9-60.1 / 58.7-58.9 / 67.0 |
| all misses on the CPU (`cpu`) | 7.34 | 60.4 / 76.1 / 79.2 |
| upload every miss (`h2d`) | 8.97 | 60.4 / 61.2 / 70.0 |
| uploads round-robin over both GPUs | 9.72 | 60.2 / 64.9 / 73.2 |
| no promotion + `cpu` | 5.37 | 59.9 / 59.4 / 68.8 |

CPU lane. 4, 5 and 6 threads gave the same decode rate (9.58 / 9.65 / 9.56, two runs each) and 1.00-1.04 ms per expert.
The UD shards mix quant types per layer (gate/up IQ1_S, IQ2_XXS or IQ2_S; down IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, one
Q2_K), so the earlier IQ2_XXS-only standalone figure (0.51 ms) did not describe this model: with the real types the
standalone kernel takes about 0.61 ms on 6 threads and 0.70 on 5. The engine uses about 2.39 instructions per cycle
against 2.97 standalone for about the same instructions. Not the cause: 4 KiB pages, forced OpenMP spinning, extra idle
OpenMP teams. In the thread samples, two lane threads shared a physical core in 69% of samples with two or more running.

Pinning one lane thread per physical core, first core left to the main thread (temporary key `deepseek_cpu_lane_pin`):
decode 9.90 / 9.93 against 9.75 in the same session, 0.943-0.949 ms per expert against 0.975, merge wait 14.0 ms against
16.1. About +2%. Pinning through `OMP_PLACES`/`OMP_PROC_BIND` instead stopped both runs at load in the memory guard.

Pinned lane + no promotion, 2 runs: decode 10.56 / 10.52 tok/s, prefill 59.7-59.9 / 58.6-58.8 / 67.0, same tokens.

One layer on the 3090 (nsys event order): attention and routing 0.33 ms, then the layer's expert uploads one after the
other (10.6 MB, 0.87 ms each), then expert compute 0.23 ms (it starts only after the last upload), then about 0.45 ms
waiting for the CPU lane. Overlapping resident-expert compute with the uploads would save at most about that 0.2 ms per
layer. Estimate (not measured): plain decode tops out around 11-12 tok/s with this quant on this host.

Prefill depends on the decode before it. After a `cpu`-strategy decode the next prompts prefilled at 76.1 / 79.3 and
75.8 / 79.1 tok/s (2 runs), against 64.7 / 73.1 after a pinned split decode in the same session; the first prompt was
60 in all. The difference is SSD wait in those prefills (2.2 and 2.8 s against 4.2 and 3.9 s). What differs in DDR is
not established (`cpu` decode also reads more from the SSD, 6.7 against 4.5 experts per token, and runs at 7.2 tok/s,
so it is not a usable setting).

Decode read-ahead (not kept). The next layer's router on this layer's FFN input, top-N ids, experts found only on disk
handed to the prefetch workers. Same tokens in all runs:

| variant | decode tok/s | SSD reads/token | main-thread own-read ms/token | ms per CPU expert |
|---|---:|---:|---:|---:|
| off (4 runs) | 9.81-10.10 | 4.5 | 18.4 | 0.89-0.93 |
| top-6, pinned lane (1 run) | 9.89 | 6.2 | 9.1 | 1.02 |
| top-3, pinned lane (1 run) | 9.99 | 4.8 | 12.8 | 0.97 |
| top-6, unpinned lane (1 run) | 9.24 | 6.2 | 8.7 | 1.19 |

The own-read time falls, but one layer of lead (about 2.6 ms) is less than an expert read, so the main thread then
waits for reads still in flight, and the read threads slow the CPU lane.

### Main thread, lane reads, GPU merge (2026-12-04, later)

RTX 3090 (CUDA 0) + RTX 5060 Ti (CUDA 1), `DeepSeek-V4.1-Flash-UD-IQ2_XXS` (`/home/ray/vllm-workspace/ud-model-shards`),
branch `feature/dspark-general-optimization` at `492e9a1b` plus the uncommitted changes. Three unseen prompts
(1,040 / 867 / 1,060 tokens), 128 forced decode tokens each; every run below sampled the same token at all 384 steps.

- Blocking CUDA sync (`graph_cuda_schedule = "blocking"`): decode 9.76 / 9.83 against 9.90, prefill 3-8% lower, but the
  CPU expert fell from 0.94 to 0.82 ms: the spinning main thread takes a lane core. Not kept.
- Main thread pinned to the first core during decode compute (part of `deepseek_cpu_lane_pin`), and the per-layer
  decode log lines moved to DEBUG (one summary line per request, `[DSV41-DECODE-LANE]`): **10.52 / 10.50** tok/s,
  0.78-0.80 ms per CPU expert, prefill unchanged.
- Lane reads (`deepseek_decode_lane_reads`): experts found only on disk are read by the CPU lane and computed there,
  instead of being read by the main thread before the GPU uploads: **10.74 / 10.72**.
- GPU merge (`deepseek_decode_gpu_merge`): the CPU lane writes into mapped pinned memory and raises a flag; a one-block
  kernel in the CUDA graph waits on the flag and adds the lane's sum, instead of a CPU merge node that split the graph
  (splits per token 201 -> 121): **10.93 / 10.94 / 10.96** (three runs), per prompt 12.4-12.5 / 12.7-12.9 / 10.4.
  Prefill 59.8-60.0 / 64.2-64.6 / 73.9-74.1.

nsys, GPU merge, per decode token: the merge kernel spends 21.1 ms waiting for the lane, 219 uploads take 32.2 ms of
the 3090's copy engine, `mul_mat_vec_q` 18.4 ms. The lane (CPU experts plus the SSD reads it now does, 4.3 reads and
about 22 ms per token) and the PCIe uploads are the critical path.

Decode read-ahead on top of the GPU merge (top-3 / top-6, one and two runs): 10.82 / 10.79 / 10.80 against 10.93 / 10.96.
Again not kept; the code is removed.

Exclusive DDR / VRAM tiers (one run each, same session as a 10.95 GPU-merge run): about 1,290 experts (13 GB) are
in DDR and VRAM at once. That is the 1,296 dynamic VRAM slots; the preload already leaves the pinned ones out of DDR.
A replay (`ddr-exclusive.py`, `t3-routes`) gives DDR SSD reads per decode token of 1.18 / 0.83 / 0.56 / 0.33 / 0.16
for 0 / 16 / 32 / 48 / 64 extra slots per layer, so the copies cost real capacity. The existing switches do not
recover it:

| | decode tok/s | SSD reads per token |
|---|---:|---:|
| copy on promotion (today) | 10.95 | 4.34 |
| `move_on_promotion = true` | 10.12 | 6.29 |
| plus `vram_evict_demote_to_ram = true` | 10.59 | 5.10 |

Moving frees the DDR copy, but an expert later evicted from VRAM is lost: demotion runs only for the synchronous
upload path, as a blocking D2H copy. Exclusive tiers would need demotion from the async upload path too (about 37
evictions, 380 MB D2H per token); not done.

Cost-based three-way miss split (lane 1.0 ms, lane with SSD read 3.0, upload 0.9 on the 3090 / 1.6 on the 5060 Ti per
expert; one run each): 10.58 tok/s with the usual pin layout (lane experts 24.5 per token instead of 46.7, uploads 533
MB instead of 381), against 10.95. Pins without a device preference and round-robin uploads: 10.12, prefill 54-65 (10%
lower); both together 9.84. Not kept; the code is removed. Halving the lane's share moves the wait onto the 3090 link.

Async demotion (2026-12-04, not kept). In decode, DDR copies of experts in VRAM became the first DDR victims, and an
expert evicted from VRAM whose DDR copy was gone was copied back on the GPU copy stream before the upload that
overwrote its slot (DDR slot held as loading until the copy's event). `host_ram_gb = 118` (120 is OOM-killed in the
first prefill since the 21:03 reboot, the unchanged baseline included), two runs each, 384/384 forced tokens in all:

| | decode tok/s | SSD reads per token | VRAM+DDR overlap after each prompt / at exit |
|---|---:|---:|---|
| baseline | 10.58 / 10.77 | 4.95 / 4.95 | 1,296 / 1,296 |
| demotion | 10.67 / 10.63 | 4.84 / 4.95 | 1,296 / about 1,100 |

No gain. The overlap does not cost DDR capacity when it is needed: prefill already evicts the copies first, and each
prefill refills the dynamic VRAM slots with copies again; 128 decode tokens free only about 200 of them. The 13 GB is
a reserve DDR gives up first, not lost capacity. The code is removed.

### Full down copy on the second drive (2026-12-04, evening)

`/data/zeromoe-mirror-ud-down-all` (KIOXIA, `mk-down-all.py`): the down slice of all 15,360 experts, 56.5 GiB, sparse
files at the original offsets, verified byte for byte with direct reads (0 mismatches). Used through
`mirror_model_path` + `mirror_coverage_file` (`REPLICA_SPLIT`: gate+up from the original shards on the Samsung, down
from the KIOXIA). The older mirrors (`/home/ray/zeromoe-mirror-ud`, `/data/zeromoe-mirror-ud`, the 3,720-expert
`/data/zeromoe-mirror-ud-split`) are deleted.

Single-expert loads (`load_expert_slab`, the decode lane's own reads) read only the primary file before; they now read
down from the mirror when the coverage file lists the expert. RTX 3090 + RTX 5060 Ti, UD-IQ2_XXS, `host_ram_gb = 118`,
GPU merge + lane reads, three unseen prompts, 128 forced tokens each, 384/384 same tokens in every run, two runs each.
KIOXIA share from `/proc/diskstats` (`drive-traffic.py`).

| | prefill 1,040 / 867 / 1,060 | decode tok/s | disk wait per token | KIOXIA share prefill / decode |
|---|---|---:|---:|---|
| buffered, one drive | 60.0-60.3 / 63.3-63.5 / 69.9 | 10.73-10.75 | 25.1-25.4 ms | 0 / 0% |
| buffered, split (before the decode fix) | 64.1-64.3 / 71.2-71.3 / 77.9-78.2 | 10.68-10.73 | 25.3-25.4 ms | 40 / 0% |
| direct, one drive | 53.8-55.0 / 62.8-63.0 / 69.4-69.8 | 11.00-11.04 | 23.2-23.5 ms | 0 / 0% |
| direct, split (before the decode fix) | 61.7-62.0 / 70.9-71.0 / 77.8-78.0 | 11.03-11.04 | 23.1-23.4 ms | 38-39 / 0% |
| **direct, split, decode fix** | **62.3-62.5 / 70.8 / 77.5-77.8** | **11.51 / 11.57** | **18.0-18.6 ms** | **39 / 39%** |

Per prompt, direct split with the fix: 12.94-12.96 / 13.14-13.28 / 11.26-11.31 tok/s. The earlier partial copy
reached the KIOXIA with 10-30% of prefill bytes because most SSD reads were of preloaded experts pushed out of DDR,
which it did not hold. Direct reads are now ahead of buffered in decode (+3%) and keep the file cache small; buffered
is still ahead on the first prompt's prefill.

`host_ram_gb` with direct reads + split (one run each): 119 served all three prompts (prefill 62.9 / 71.3 / 79.1,
decode 11.58, 4.71 SSD reads per token, 384/384 tokens); 120 was OOM-killed in the first prefill, as with buffered
reads since the 21:03 reboot. Direct reads do not let the pool grow: the kill is on anonymous memory, and the file
cache was reclaimable anyway.

Long session (one server, 14 requests: `trace-reqs` + the three held-out prompts, free-running, split, 118; `/proc/meminfo`
every 2 s, `memsample.py`). Buffered: file cache 65 GiB at the end of the startup preload, then 7.5-8.3 GiB in every
request, no growth over 33 minutes; lowest MemAvailable 8.2 GiB. Direct: file cache 4.3-6.8 GiB, lowest MemAvailable
7.3 GiB (anonymous memory 1 GiB higher). Neither was killed or blocked by the memory guard. Decode was faster with
direct reads in all 13 completed requests (+1-5%, e.g. 14.49 -> 14.68, 10.89 -> 11.48 tok/s). The 16k long-form
request stopped at the server's 600 s limit in both runs (12,317 tokens at 20.5 tok/s with direct reads).

### `host_ram_gb` 120 and 121 with `vm.swappiness = 150` (2026-12-05, one run each)

RTX 3090 + RTX 5060 Ti, UD-IQ2_XXS, commit `d3f0b4fd`, direct reads + full down copy, three unseen prompts, 128 forced
tokens each.

| `host_ram_gb` | result | prefill tok/s | decode tok/s per prompt |
|---|---|---|---|
| 119 (2026-12-04, swappiness 100) | 384/384 tokens | 62.9 / 71.3 / 79.1 | 12.93 / 13.33 / 11.33 |
| 120 | 384/384 tokens, no OOM kill | 64.7 / 72.0 / 80.3 | 12.87 / 13.03 / 10.37 |
| 121 | third request failed, `native graph runtime scratch allocation failed` | 66.2 / 72.5 / - | 13.12 / 13.47 / - |

120 fits again but shows no decode gain: total 11.12 against 11.58 tok/s, with the third prompt 8% slower. The cause is
not established. The user accepted 13-14 tok/s decode as good enough for now (2026-12-05); decode work stops here.

### Expert pack files and the IQ2_S AVX-512 kernel (2026-12-05)

Two 4 KiB-aligned files (gate+up, down), one record per expert, so a direct read lands in the RAM slab with no staging
copy (`memory/expert_pack.hpp`, `tools/build_expert_pack.py`, config keys `expert_pack_gate_up`, `expert_pack_down`).
Full files: 89.65 GiB gate+up on the Samsung (`/home`) and 56.49 GiB down on the KIOXIA (`/data`), verified against the
model with 0 mismatches. `patches/ggml/0037` adds an AVX-512BW+VL path to ggml's IQ2_S x Q8_K dot: bit-identical (0 of
56,033,280 IQ2_S expert rows of this model differ, synthetic activations), 1.17-1.18x on one core.

Host A: RTX 3090 (CUDA 0) + RTX 5060 Ti (CUDA 1), Xeon W-2235 (governor `performance`), 125 GiB, `vm.swappiness = 150`,
driver 620.70.06, kernel 6.18.60. Model `DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS` (5 shards, 165.30 GB, 2.396 bits/weight)
plus Engram IQ4_NL. Commit `d3f0b4fd` plus the uncommitted pack code. `host_ram_gb = 119`, direct reads, split strategy,
5 lane threads, three unseen prompts (1,040 / 867 / 1,060 tokens), 128 forced decode tokens each; every run sampled the
same token at all 384 steps and ran with no compiler on the host. Decode is per request (`REQUEST-DECODE-WALL`), "all
three" is 384 tokens over the three walls. The A side reads gate+up from the GGUF and down from the full down mirror;
the pack side reads both from the pack.

| expert reads | IQ2_S kernel | decode per prompt, run 1 / run 2 | all three | prefill, run 1 | SSD wait per token |
|---|---|---|---:|---|---:|
| GGUF + mirror | AVX2 | 13.03/13.36/11.33, 12.80/13.30/11.34 | 12.51 / 12.42 | 63.7/71.5/79.3 | 17.4-17.8 ms |
| GGUF + mirror | AVX-512 | 13.09/13.50/11.40, 13.17/13.56/11.37 | 12.60 / 12.62 | 63.6/71.4/79.2 | 17.0-17.6 ms |
| pack | AVX2 | 13.65/14.35/12.24, 13.61/13.91/12.14 | 13.35 / 13.17 | 64.5/72.7/80.8 | 11.5-11.6 ms |
| pack | AVX-512 | 13.84/14.48/12.42, 13.73/14.45/12.42 | **13.52 / 13.48** | 65.2/72.7/81.0 | 11.5 ms |

Means of two runs: pack +6.4%, IQ2_S kernel +1.2%, both +8.3% (13.50 against 12.47 tok/s). SSD reads 4.71, uploads 381 MB
and CPU experts 46.5 per token in every arm.

CPU time (`perf record -e task-clock:u`, three requests each, GGUF + mirror): the IQ2_S kernel's CPU time fell from
22.6 to 19.4 s (1.16x), the other dot kernels did not move (IQ2_XXS 14.0 -> 13.9 s, IQ1_S 9.6 -> 9.5, IQ3_XXS 8.0 -> 8.0,
IQ2_XS 3.1 -> 3.1), the five lane threads together 63.0 -> 59.5 s and the lane's elapsed time 20.2 -> 19.6 s. The main
thread spends about 45% of all CPU time spinning in the CUDA driver. IQ2_XXS already had AVX-512 (patch 0009). An IQ2_XS
AVX-512 prototype reached only 1.03x and was not turned into a patch. The "ms per CPU expert" log figure includes the
time the lane spends reading SSD-only experts, so it is not a pure compute figure.

The `nsys` trace of this build recorded no kernel table on this host, so there is no new per-kernel split of the token.

### Verification of the cleaned-up build (2026-12-05)

Commit `b9ad15bf`, the repo config, same host, prompts and forced tokens as the table above.

| run | tokens | decode per prompt | all three | prefill | memory guard |
|---|---|---|---:|---|---|
| 1 | 0/384 | - | - | - | blocked during startup (swap-out 210 MiB/s), all requests refused |
| 2 | 113/384 | - | - | 63.7 / - / - | blocked after the first prefill (MemAvailable 6.0 GB, swap-out 181 MiB/s) |
| 3 | 384/384 | 13.69/14.39/12.30 | 13.40 | 62.2/72.5/80.4 | no block |
| 4 | 384/384 | 13.66/14.36/12.31 | 13.39 | 64.7/72.6/80.6 | no block |

Runs 1 and 2 came after an Inkling-2-Mini check had read a 15.7 GB model file; for runs 3 and 4 the model files were
dropped from the file cache first (`posix_fadvise`) after five quiet minutes. The lowest MemAvailable in runs 3 and 4
was 7.8 and 8.1 GB.

Merged `master` build `f8965d34` (ggml series without 0022), 2026-12-06, same prompts and forced tokens:

| run | `host_ram_gb` | tokens | result |
|---|---:|---|---|
| 5 | 119 | 0/384 | memory guard blocked during the RAM preload (MemAvailable 18.0 GB, swap-out 151 MiB/s); other model files cached |
| 6 | 119 | 0/384 | file cache dropped first; kernel OOM kill (`global_oom`) during the first prefill: engine anonymous memory 112 GB, kernel slab about 7 GB, inactive file pages about 5 GB |
| 7 | 114 (pinned 113) | 384/384 | decode 13.20/13.73/12.01, all three 12.94; prefill 57.9/68.4/74.9; SSD reads 5.72 per token (4.71 at 119); lowest MemAvailable 11.9 GB; no block |

Stale file cache was first taken to be the cause. Run 6 shows it is not the whole cause: the config leaves too little
margin on a 125.5 GiB host, and a GB or two of other memory use decides the outcome. In run 7 another session's server
start was refused by the preflight check while this one was loading, so its rates may be slightly perturbed.

Later runs of the same build at `host_ram_gb = 119`:

| run | caches before | tokens | result |
|---|---|---:|---|
| 8 (01:28, quiet box) | model files dropped only; 4.0 GiB reclaimable slab | 0/384 | kernel OOM kill in `cudaHostRegister` during the first prefill |
| 9 (01:46) | `drop_caches` = 3 | 384/384 | decode 13.63/14.32/12.27, all three 13.35; prefill 64.9/72.7/81.3; no block or kill |
| 10 (01:56) | `drop_caches` = 3 | 384/384 | decode 13.70/12.70/12.27, all three 12.86; prefill 64.8/72.5/80.8; no block or kill |

In runs 9 and 10, sampled every second: engine RSS peaked at 110.8 GiB; unreclaimable kernel memory rose from 0.2 to
3.0-3.2 GiB while the engine pinned its RAM, and was 0.2 GiB again after exit. In run 10 `slabtop` accounted for only
about 0.6 GiB of it. Why the reclaimable slab and file pages in runs 6 and 8 were not freed is not known. Decision: 119
stays the benchmark setting, run from emptied caches; run 9 is the baseline.

Decode-lane reads (`[DSV41-DECODE-LANE-READS]`, per decode token, three prompts of run 3): 3.4-6.2 experts read from the
SSD by the lane, 7.0-12.9 ms reading against 31.3-38.3 ms for the rest of the lane, so reads are 16-25% of the lane's
time. DDR misses sent to the GPU in layers with lane reads: 730-1,399 per 127 tokens. Overlapping these reads with
computing some of those misses on the CPU has not been tried.

### Cleanup for merge (2026-12-05)

- `deepseek_cpu_lane_pin`, `deepseek_decode_lane_reads` and `deepseek_decode_gpu_merge`, named in the sections above, are
  no longer config keys: all three behaviours are always on for single-token decode (lane reads need the `split`
  strategy). Pinning is skipped when the lane would not leave a physical core free.
- The route trace (`deepseek_route_trace_file`, format `ZRT1`) and the six scripts that read it
  (`tools/expert_cache_policy_sim.py`, `expert_prefetch_study.py`, `expert_prefetch_replay.py`,
  `expert_block_verify_study.py`, `expert_vram_study.py`, `expert_pilot_recall.py`) are removed; they are in git history
  at `d3f0b4fd`. Earlier sections that cite them describe that code.
- The untracked run directories under `build_mtp_results/2026-12-02-dsv41-ud-host-a` that this document cites (run logs,
  traces, helper scripts) are deleted. Only the inputs of the held-out benchmark are kept there: `bench3.sh`,
  `generic-run.sh`, `bench3-report.py`, `req-heldout/`, `forced-heldout/`, `fixed1.tok`.
- The best measured settings are now in `configs/bench/deepseek_v41_ud_iq2xxs_generic_dual_gpu.toml`; the prefill pin
  survey it uses is `configs/bench/deepseek_v41_ud_iq2xxs_prefill_pins.txt`.
