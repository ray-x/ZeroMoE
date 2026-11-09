# DeepSeek V4.1 Flash handoff

Status as of 2026-11-07 (Australia/Sydney): **paused at the user's request**. No ZeroMoE model process is currently running. Resume from this worktree and do not infer that v53 passed because the model loaded successfully.

## Goal and acceptance

- Support DeepSeek V4.1 Flash with full-graph prefill and decode, CPU offload for DDR-resident MoE, all model experts resident in DDR or VRAM, and no duplicate graph-owned expert allocation.
- User targets: around **100 tok/s prefill** and **10 tok/s decode**. The project's full-graph onboarding rule also requires at least 90% of a matched llama.cpp decode result, a successful full-fit graph run, and teacher-forced correctness checks against llama.cpp.
- Do not test H2D decode misses. The latest profile keeps decode misses on CPU. Prefill may stage experts from DDR into already-allocated VRAM slots.

## Worktree and binary

- Worktree: `/home/ray/Projects/ZeroMoE/.worktrees/deepseek-v41-continuation`
- Branch/HEAD: `codex/deepseek-v41-continuation` / `47ef7b30ed0e7d3230cb56e252072f8a8387e573`
- The worktree is dirty and contains uncommitted DeepSeek changes plus earlier unrelated Mimo artifact deletions. Preserve those changes; do not reset or switch this work to master.
- Last checked binary: `build_dsv41_retry16/zeromoe`, SHA-256 `2846094c7dfeb3ff0b7476371b85611a8c3142d2a550355ecc572e6b2735bf08`. It passed `tools/build_provenance.py check` before this handoff document was added; rerun the check and rebuild/restamp if needed before any performance run.
- Build provenance: GGML base `8baabd53b77d1c48c6ef8d3b620436292f3f6231`; applied GGML patch manifest SHA-256 `5c4c17e7164237cf7da1570a5dcf1194fbd700df0ee3ca980bf96dcc4530f95b`; CUDA 13.3.73; NVIDIA driver 610.57.04; GCC 16.2.1; native targets 86 and 120.

## Model and v53 test profile

Model source: `/mnt/usb-ssd/DeepSeek-V4.1-Flash-1017-GSQ-RCO/`. It contains five main IQ2_XXS shards plus `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` as component six. The current mount was verified as `/dev/sdd1` (exFAT, read/write), and a 4 KiB GGUF read succeeded. v53 uses symlinks only; no model payload was copied into the worktree.

The guarded v53 profile is in `build_mtp_results/2026-11-05-47ef7b3-deepseek41-cpu-prefill-handoff-alignfix-v53/`:

- Full graph prefill/decode, `ram_preload_all_experts=true`, strict full MoE residency.
- `host_ram_gb=119.5`, 4 GiB startup margin, 5 GB request headroom, 4.5 GiB engine floor, and `MemorySwapMax=0` for the model scope.
- 128 preallocated shared dynamic VRAM slots. Permanent VRAM pins use the frozen decode usage file; `prefill_pin_file` is empty so prefill survey volume cannot displace decode-hot pins. All unpinned model experts remain resident in DDR.
- CPU decode misses (`deepseek_v41_decode_moe_strategy="cpu"`). No H2D decode request was sent.
- Workload: the same 959-token prompt and 64 generated tokens. The runner stops after its first failed request and does not retry.

## Latest v53 run: loaded, then failed before prefill

The v53 admission gate passed three samples: MemAvailable 130.49–130.53 GB against 128.795 GB required, both GPUs visible and idle, SwapUsed 1.281 GiB, no measured swap-out. The model then loaded fully:

```text
[FULL-RESIDENCY-CHECK] resident=15360/15360 identities; DDR=11749, VRAM=3611, missing=0
```

The alignment preflight also passed on both GPUs (`base_mod16=0`). Startup's decode-only pin profile logged 95.14% average historical route coverage; this is a startup estimate, not request hit rate.

The first CPU-only request returned HTTP 500 after 13.149 seconds. It processed zero prompt tokens and generated zero tokens. The error was:

```text
layer=0 GPU=0 dummy preflight failed: no unpinned dynamic slot on this GPU;
pool_slots=128 ready_same_layer=0 pinned_DDR_candidates=228 local_dynamic_slots=0 compact=1
```

Therefore v53 has **no measured prefill or decode speed** and did not pass the full-graph run checker. The engine logged that it was keeping the server alive, but a later health request failed and the process was absent at the current check; no model is now loaded. Run evidence is under the v53 artifact directory, especially `server.log`, `request-cpu-result.json`, `response-cpu.json`, `host-process-memory.csv`, `system-io.csv`, `wait-gate-result.txt`, and `full-residency-plan` log entries.

The guarded load remained within the configured safety limits: MemAvailable low-water 19.461 GiB, process VmSwap 0, SwapUsed 1.281 GiB during the request window, and no emergency stop. The process read about 129.1 GiB while loading from the USB drive; the request failed before any decode, so that load I/O is not evidence of cold SSD reads during decode.

## Previous successful speed baseline

The last successful full-residency CPU run is v51 at `build_mtp_results/2026-11-05-47ef7b3-deepseek41-cpu-fullresident-grouped-v51/`. Two 959+64 requests measured:

| Request | Prefill | Decode | VRAM route hits |
|---|---:|---:|---:|
| CPU 1 | 12.16 tok/s | 2.22 tok/s | 68.1% |
| CPU 2 | 11.54 tok/s | 2.28 tok/s | 66.0% |

CPU expert workers accumulated 13.65–14.14 seconds per request, with 12.99–13.44 seconds of merge wait. Sampled decode GPU utilization averaged 6.9–8.4% on the 3090 and 1.3–2.2% on the 5060 Ti. This points to CPU DDR expert execution and merge barriers as the measured decode bottleneck; it is far below the 10 tok/s target. v51 passed the graph-run checker, but did not pass performance acceptance or correctness/reproducibility acceptance.

## Fixes present in the current worktree, not yet validated end to end

1. Shared compact VRAM pool placement aligns the dynamic tail down to 16 bytes. The prior decimal-sized GPU0 allocation left the tail 8 bytes off alignment. A startup check now validates pool base, slot offsets/strides, alignment, and bounds before DDR preload.
2. Prefill CPU spill merging now iterates over the graph's `D x S` element count. The old code used `site.cpu_output.size()`, which is empty on the prefill scratch-buffer path and omitted CPU spill contributions.
3. The per-layer CPU/GPU merge node releases that layer's VRAM compute holds after its merged output is ready, so later graph layers can reuse the shared dynamic LRU slots.
4. The v53 profile excludes prefill survey counts from permanent VRAM pin ranking. Offline route replay found that the frozen survey had 690,480 prefill selections versus 45,360 decode selections (15.22x). With no compact per-layer byte caps applied, top-3,611 decode-survey experts covered 80.668% of captured decode routes; a prefill-merged estimate covered 62.483%, near v51's measured 66–68% hits. Ranking the exact two-request route set covered 96.634%, likely overfit. See `route-replay-estimate.txt`.
5. Focused compact-cache/alignment/hold-release and grouped CPU IQ1_M tests pass. These unit tests do not exercise the loaded full graph.

## Remaining work and resume order

1. Diagnose why layer-0 prefill sees zero unpinned shared slots despite a 128-slot reserve and a successful request-boundary reset. Add logs/tests for each slot's `pool_layer`, current identity, hold count, pin state, route owner/pool match, and unpinned-index membership immediately before and after prefill staging. Ensure a valid same-layer dummy is available without consuming all staged slots.
2. Rebuild and pass the focused tests/provenance check. The handoff file changes the worktree snapshot, so refresh the binary manifest before performance runs.
3. With the USB source mounted and the host/GPU admission gates passing, run one guarded v53 request. If it succeeds, inspect per-layer `[DSV41-CACHE-MOE-RELEASE]` counts, full residency, CPU spill merge, route hit/miss, prefill staging, and any cold SSD reads before allowing the second request.
4. Then run matched long prefill/decode measurements, `check_full_graph_moe_run.py --full-fit --require-full-graph-prefill`, teacher-forced route/hidden-state comparisons against llama.cpp, and `check_full_graph_moe_perf.py` with the exact workload and `--minimum-tps 10`. Prefill 100 tok/s, decode 10 tok/s, and matched llama.cpp performance acceptance all remain open.

Current machine snapshot at handoff: no ZeroMoE process; MemAvailable about 119 GiB, SwapUsed about 1.0 GiB; the last `nvidia-smi` check was intermittent. The model files are currently readable at the path above, but a fresh guarded admission check is required before loading.

## Update 2026-11-07 (v56): shared-slot failure fixed, first measured rates

- Root cause of the v53 layer-0 dummy failure: startup pinning (`upload_expert(..., startup_plain_copy=true)`) took the 128 shared dynamic slots (`pool_layer == -1`) and pinned them, leaving 128 unpinned per-layer slots. The reset check only counted unpinned slots, so it passed. Fix: `evict_lru(..., skip_shared_dynamic)` excludes shared slots for startup pins, and `reset_unpinned_expert_cache` now requires every unpinned slot to be in the shared reserve. Failure path also logs a `slot census` line.
- `host_ram_gb` must be at least about 118 for full residency plus 5 GB headroom (115 fails: safe budget 103.09 GB < 106.03 GB). v56 uses 118.0 (gate needs about 127.3 GB MemAvailable on a 131.6 GB host).
- v56 (`build_mtp_results/2026-11-07-47ef7b3-deepseek41-cpu-prefill-pinfix-v56/`, binary sha256 d0d0e9c6...09e6, dirty tree on 47ef7b3): 959-token prompt, 64 tokens, CPU decode misses, one request: **prefill 31.15 tok/s (30.8 s), decode 3.63 tok/s**. Single request, no llama.cpp comparison, no teacher forcing. `check_full_graph_moe_run.py` FAILS: no `[MOE-GRAPH-GATE]` summary in the log.
- Goal (user, 2026-11-07): decode about 10 tok/s, prefill above 70 tok/s.

### v56 warm-request analysis and v57 status (2026-11-07)

- v56 STATS: seq 1 (cold) prefill 31.15 tok/s, decode 3.63; seq 2 (warm) **prefill 66.48 tok/s, decode 3.77 tok/s** (p50 262 ms/token). Cold prefill lost about 7 s at layer 7 to first-touch pages.
- Decode per-layer timing (warm): layers with zero misses still take about 4.5-5 ms, a floor of about 190 ms/token (about 5.3 tok/s) before CPU waits. Layers with misses add the CPU wait (merge_wait about equal to worker_ms; GPU idle while the CPU runs).
- The decode graph is 5438 nodes / 281 splits (about 7 splits per layer): the per-layer route node and CPU merge node force backend switches and host syncs. No CUDA-graph use on this path. Reaching 10 tok/s needs about 2.5 ms/layer, so the split/sync structure is the main lever, ahead of CPU kernel speed.
- Single-expert CPU misses used the scalar path (4-9 ms) because `quant_grouped` required count >= 2. v57 binary (sha256 29ec1c48...68ca) relaxes that in `core/cpu_expert_executor.cpp` and `ggml_deepseek_v41_graph.cpp`. **Not measured**: the USB SSD re-enumerated as /dev/sde1 mid-run (stale /mnt/usb-ssd on sdd1, I/O errors) and root is needed to remount. This changes CPU rounding for those experts; it needs the teacher-forced check before it is kept.
- Next: remount, rerun v57 (two requests), compare with v56 warm; then profile/merge the per-layer splits.

### Where the decode per-layer floor comes from (code reading, 2026-11-07; unmeasured)

- Not the HC nodes: `decode_gpu_hc` is on by default and v56 logged "[GGML-DSV41-DECODE] hyper-connections on GPU".
- Remaining CPU-backend custom nodes per layer in `models/deepseek/ggml_deepseek_v41_graph_decode.cpp`: attention (`swa_node`, `qkv`, `context`, `out`, lines about 556-603) and `moe_node`/`engram_node` (about 676-701). Each pinned node is a backend split with a host sync; this matches 281 splits / 5438 nodes for 40 layers.
- Next step once the drive is back: confirm with a per-split timing (ggml sched profiling or nsys) before changing anything; the likely work is moving the qkv/context/out stages to GPU ops. Any such change needs the teacher-forced same-input A/B from CLAUDE.md section 2 because attention rounding can flip routed experts.

### v58 measurement of the v57 binary (grouped single-expert CPU misses), 2026-11-07

Run: `build_mtp_results/2026-11-07-47ef7b3-deepseek41-cpu-grouped1-v58/` (USB SSD remounted as /dev/sde1; same 959+64 workload, host_ram_gb=118.0). Three requests in the server log:

| Request | Prefill tok/s | Decode tok/s | Decode p50 ms |
|---|---:|---:|---:|
| 1 | 65.90 | 4.00 | 244 |
| 2 | 66.21 | 4.21 | 231 |
| 3 | 66.47 | 4.20 | 234 |

About +11% decode versus v56 warm (3.77). Prefill unchanged (about 66). Goal (decode about 10, prefill above 70) still unmet. The runner's own second request was skipped by the swap-out guard; no teacher-forced comparison was run, so the grouped single-expert rounding change is not yet accepted. Server stopped afterwards.

### Decode 4.2 -> 7.7 tok/s (2026-11-07; v59-v63, all single-profile, dirty tree, UNVERIFIED numerics)

Profile (v59, new attention split log): host attention was 147 of 240 ms/token; of that the grouped out-projection node was 109 ms.

| Run | Change | Prefill tok/s | Decode tok/s |
|---|---|---:|---:|
| v58 | grouped single-expert CPU misses | 66 | 4.0-4.2 |
| v60 | Q5_K `attn_output_a` out-projection on GPU | 39-47 (Engram stall) | 6.6-6.8 |
| v61 | parallel Engram miss fetch + `graph_engram_cache_mb=128` | 65.4-66.5 | 7.3 |
| v62 | `OMP_WAIT_POLICY=active` (REJECTED: worker 3.6 -> 5.0 ms, decode 6.66) | 66 | 6.7 |
| v63 | IQ2_XS grouped CPU dot (7 layers no longer scalar) | 65.7-66.4 | **7.7** (p50 126 ms) |

- Root causes: (1) `attn_output_a` is Q5_K but the GPU grouped path only accepted Q2_K, so every layer ran a 134 MB F32 CPU dot; fix = `CudaManager::grouped_output_proj_dense_host` (per-group F32-activation matvec). (2) Engram rows were read one at a time from the USB SSD with `posix_fadvise(DONTNEED)` and an 8192-row cache: about 11 s per request on a cold read; fix = parallel pread of distinct missing rows. (3) Layers 17/19/27/34/35/38/39 use IQ2_XS gate/up which had no grouped kernel.
- Targets still unmet: decode about 10, prefill above 70. Remaining decode: CPU expert misses (about 2.2 ms/expert, GPU waits), compressed context node 42 ms/token, qkv source node 17 ms/token.
- Numerics NOT validated: Q5_K GPU out-projection, grouped single-expert, and IQ2_XS grouped paths all change rounding. Compare routed experts/hidden states teacher-forced vs llama.cpp (CLAUDE.md section 2) before accepting.

### Route bisect and thread-count test (2026-11-07)

- Decode route-ID comparison, same prompt, run-to-run control v58 vs v59 = 0/2520 differing lines (deterministic). Prefill routes identical across all runs. Each rounding change flips decode routes: grouped single-expert CPU kernel 175/2520, Q5_K GPU out-projection 149/2520, IQ2_XS grouped dot 62/2520. This does not say which side is closer to llama.cpp; the teacher-forced llama.cpp comparison (reference at ~/Projects/llama.cpp, pinned 8baabd53, `scripts/validate_vs_llama.sh`, needs an idle host and loads the whole model on CPU) is still required before accepting these paths. Decision pending with the user: validate now vs optimize first.
- v63 miss profile: only 4.8% of decode routes miss and 22% of layer-steps have any miss (about 30 of 126 ms/token), so better pinning has limited headroom. Host attention (context node about 42 ms/token, per-head loop about 0.9 ms/layer) is the larger remaining cost and needs a GPU port with its own parity check.
- CPU is a 6-core/12-thread Xeon W-2235. `OMP_NUM_THREADS=6` (v64): decode 7.98 tok/s (+3.5%) but prefill 62-63 tok/s (-5%); not adopted. `OMP_WAIT_POLICY=active` (v62) was worse on both. A per-phase thread count (prefill 10, decode 6) might get both; untested.

### Per-phase CPU worker threads (v65, 2026-11-07)

The CPU-expert worker is a fresh `std::async` thread, so `omp_set_num_threads` there only changes its own team. Decode misses now use `hardware_concurrency()/2` (6 here); prefill spill keeps the process default (10). v65 (OMP_NUM_THREADS env 10): prefill 65.75 / 66.56 tok/s, decode 7.95 / 7.91 tok/s (p50 123 ms) versus v63 66.4 / 7.7. The env override used for the A/B was removed afterwards (the rebuilt binary has the fixed policy; not re-measured). Note: `main` calls `omp_set_num_threads(hardware_concurrency-2)` which overrides `OMP_NUM_THREADS` for the main thread, so the v64 env test only affected worker threads.
- Prefill idea not yet tried: per-layer H2D staging is 128 experts x 12.3 MB = 1.57 GB at about 142 ms/layer (about 5.7 s of the 14.4 s) and is not overlapped with the previous layer's compute; double-buffering the shared dynamic slots (+1.5 GB VRAM) and staging layer L+1 during layer L is the lever for the last 0.8 s.

### Prefill goal reached with 160 shared dynamic slots (v66/v67, 2026-11-07)

PCIe is the prefill limiter: the 3090 is Gen3 x16 and per-layer staging (128 experts, 1.57 GB, about 142 ms) already runs at link speed, and the 5060 Ti is Gen3 x8. Changing how many experts are staged per layer trades PCIe time against the CPU spill lane:
- v66, `full_moe_vram_dynamic_slots=96`: prefill 52.3 / 52.9 tok/s (worse; CPU spill cannot hide), decode 8.03 / 8.05.
- v67, `full_moe_vram_dynamic_slots=160`, `host_ram_gb=118.6`: **prefill 70.85 / 72.12 tok/s**, decode 7.92 / 7.95 tok/s. 160 slots leave 3566 VRAM pins (was 3611), so the DDR complement grows to 101.42 GB and 118.0 fails the safe-budget check by 0.33 GB; 118.6 passes. The guarded gate then needs about 127.9 GB MemAvailable on a 131.6 GB host (about 0.3-0.6 GB margin).
- Run: `build_mtp_results/2026-11-07-47ef7b3-deepseek41-slots160-v67/`. Same 959+64 workload, two requests, binary 236c310b... (dirty tree on 47ef7b3). Numerics paths (grouped single-expert, Q5_K GPU out-projection, IQ2_XS grouped) still not validated against llama.cpp.
- Decode still about 7.9 tok/s (goal about 10): remaining cost is host attention (context node about 42 ms/token).

### attn_score_threads sweep (v68/v69, 2026-11-07; profile already had 8)

Same v67 profile (160 dynamic slots, host_ram_gb 118.6). attn_score_threads 6: decode 7.38, context node 48 ms/token. 8 (baseline v67): decode 7.92-7.95, context node 42. 12: decode 7.23-7.29 although the context node drops to 39 ms (extra threads contend with the rest of the graph). Prefill unchanged (about 71-72). Keep 8. Thread-count tuning is exhausted.
- The per-head loop is compute-bound: about 640 keys (window + top-512 compressed) x 64 heads x 512 dims per layer, about 0.4 ms at 6-core FMA peak vs 0.9 ms measured. A GPU port needs a device mirror of the compressed KV (`state.keys`) and window cache (`KVc`) to avoid paying the savings back in H2D copies (about 1.3 MB per layer per token); estimated gain 0.9 -> about 0.25 ms/layer, i.e. about 26 ms/token (122 -> about 96 ms = about 10.4 tok/s). Needs a route-ID comparison against v65 at each step.

### Performance goals reached (v70-v74, 2026-11-07) -- NOT accepted

Goal: decode about 10 tok/s, prefill above 70 tok/s. Final binary `build_dsv41_retry16/zeromoe` sha256 b3149692a63f44620b13494544ee45372ed8aee22d069df48f44da99d83d2c90 (dirty tree on 47ef7b3), run `build_mtp_results/2026-11-07-47ef7b3-deepseek41-final-confirm-v74/`, profile = v67 (160 shared dynamic slots, host_ram_gb 118.6, attn_score_threads 8, graph_engram_cache_mb 128), 959-token prompt + 64 generated tokens, three requests:

| Request | Prefill tok/s | Decode tok/s | Decode p50 |
|---|---:|---:|---:|
| 1 | 70.37 | 10.73 | 90.6 ms |
| 2 | 71.81 | 10.81 | 91.5 ms |
| 3 | 71.66 | 10.81 | 91.0 ms |

Changes since v63 (decode 7.7): per-phase CPU worker threads; per-head compressed-layer attention on the GPU (`kernels/models/dsv41_head_attention.cu`, `CudaManager::dsv41_head_attention_host`) with per-layer device mirrors of the window and compressed keys (incremental upload, invalidated at request start in `dsv41_attention_impl`); Engram miss fetch parallelised for every lookup of 8+ rows including single-token decode.
- Honest-number caveat: requests 2 and 3 replay the same tokens, so the Engram row cache hides disk reads; request 1 (novel tokens, cold rows) is the representative number. Before the decode Engram fix, request 1 was 9.5 tok/s (`hc_engram` 12.1 ms/token) while requests 2-3 showed 10.8; after it all three agree.
- Route check: v72 request 1 decode routes == v70 (0/2520), so the device mirror is exact. Request 2 differs from request 1 by 110-160 route lines in every build including CPU-only ones, so only request 1 is a clean comparison.

NOT done (acceptance gates in CLAUDE.md section 2 still open):
1. Teacher-forced comparison against llama.cpp (reference at ~/Projects/llama.cpp, pinned 8baabd53, `scripts/validate_vs_llama.sh`). Four rounding-changing paths are unvalidated and each flips 2.5-7% of decode route lines: grouped single-expert CPU kernel, Q5_K GPU out-projection, IQ2_XS grouped dot, GPU head attention.
2. `check_full_graph_moe_run.py --full-fit --require-full-graph-prefill` now PASSES on the v74 log (it failed on the v56 log). It checks graph policy/counters only, not correctness or speed.
3. Matched llama.cpp performance (>= 90% bar) and `check_full_graph_moe_perf.py --minimum-tps` not run.
4. Nothing is committed. Run-to-run noise: single profile, one machine, three requests.

## Decode profile of the 91 ms token (v74 log, 2026-11-07)

Source: `build_mtp_results/2026-11-07-47ef7b3-deepseek41-final-confirm-v74/server.log` (request 3; 63 decode runs, warm mean 92.4 ms/token). Timers are host-side per node; MoE numbers come from the per-layer `[DSV41-CACHE-MOE]` / `[DSV41-CACHE-MOE-CPU]` log lines.

| Bucket | ms/token | Note |
|---|---:|---|
| attention_host total | 31.6 | context node 16.6 (GPU head attention incl. staging copies), out-projection 8.2, SWA/qkv-host 6.8 |
| native_qkv (Q/KV dense projections) | 15.6 | about 0.39 ms/layer, each a host-to-device round trip |
| MoE CPU merge wait | 13.0 | 11.65 cold experts/token in 9.0 layers; CPU worker 16.8 ms/token (1.44 ms per cold expert), only ~4 ms overlapped |
| MoE route + upload | 4.8 | 3.35 route, 1.43 upload |
| HC/Engram + logits | 1.8 | |
| Unattributed (GPU graph compute for resident experts, shared expert, norms, sync) | ~25 | derived: 92.4 minus the rows above; not directly measured |

Findings:
1. About 47 ms (attention 31.6 + qkv 15.6) is 120 small host-to-device round trips per token (3 per layer), each ~0.4 ms: latency-bound, not compute-bound. Making Q/KV projection, attention context and out-projection one GPU-resident chain per layer (no host staging), ideally CUDA-graph captured, is the largest lever (estimated 20-30 ms).
2. The CPU cold-expert lane costs 13 ms of exposed wait. Launching it earlier (route prediction / pilot) or pinning more of the hot set in VRAM would hide most of it (estimated 8-10 ms).
3. The ~25 ms unattributed bucket needs a per-node GPU timer (CUDA events) before tuning.
Estimated reachable decode with 1+2: about 55-60 ms/token (16-18 tok/s) if the estimates hold; not measured. Any new GPU attention/projection path changes rounding and needs the llama.cpp teacher-forced check.

## v75: fused Q/KV projection chain (commit 0709643), measured 2026-11-07

Artifact: `build_mtp_results/2026-11-07-0709643-deepseek41-fused-qkv-v75/` (binary built from clean 0709643, sha256 614287c0...ce60b9... see `zeromoe.build-info.json`; same config as v74 except `host_ram_startup_margin_gib = 3.0` because a shared host left only 127.1 GB available against the 127.9 GB gate; request headroom 5 GB unchanged). Two requests (the harness sends two), same 959+64 workload.

| | v74 | v75 |
|---|---:|---:|
| Prefill tok/s | 70.37 / 71.81 / 71.66 | 69.91 / 71.86 |
| Decode tok/s (first-to-last) | 10.73 / 10.81 / 10.81 | 10.95 / 11.07 |
| Decode p50 ms | ~91 | 89.8 / 87.7 |
| native_qkv ms/token | 15.56 | 12.56 |
| warm decode mean ms | 92.4 | 91.6 |

- Decode routes are bit-identical to v74: 0 of 2,520 route lines differ in each of the two requests (as designed: same kernels, same order, no host hops between them).
- `check_full_graph_moe_run.py --full-fit --require-full-graph-prefill`: PASS.
- Gain is small (about +2% decode, native_qkv -3 ms). Request-1 prefill (69.91) is just under the 70 tok/s target; two requests on a shared host are not enough to call it a regression or a gain. The attention timers rose (context 16.6 -> 18.0, other 6.8 -> 9.0 ms), so some of the saving is eaten elsewhere or is run-to-run noise; v74 baseline is left unchanged.
- Fusing only saved 3 of the estimated 5-8 ms; the remaining Q/KV cost is kernel time, not hop latency. Next: nsys to split the ~25 ms unattributed bucket before fusing attention.

## v76-v78: nsys profile and Q5_K attn_q_b kernel (2026-11-07)

**nsys (v76, `build_mtp_results/2026-11-07-0c585d1-deepseek41-nsys-v76/decode.nsys-rep`, capture covers prefill and decode of two requests).** The plain per-element `q5_K_kquant_matmul_kernel` ran 5,040 times on the RTX 3090 (grid O=32,768, S=1; one call per layer per token = `attn_q_b`, I=1024 so 4 blocks/row, below the `lane8` threshold of 8) at 250.6 us/call: about 10 ms/token, roughly 10% of memory bandwidth. Other large items in the capture (mostly prefill): ggml `mul_mat_q` for IQ types, `dequantize_block_iq1_m` (16,419 calls, 733 ms), `q5_K_kquant_matmul_kernel_lane8` (small shapes), `dsv41_head_attn_kernel` 130 us/call (4,788 calls, about 5 ms/token). `cudaStreamSynchronize` is 52.7% of CUDA API time (220,771 calls).

**v77 (commit 8a132a0, reverted as ec264ca).** Unrolling the 4-block loop in the per-element kernel (bit-identical arithmetic) changed nothing: routes 0/2,520 different, `native_qkv` 12.48 ms. The kernel is limited by per-element dequant work, not load latency.

**v78 (commit ed1c9a5): Q5_K uses the `lane8` kernel for 4-7 blocks/row.** Two requests, same 959+64 workload and config as v75 (startup margin 3.0 GiB):

| | v75 | v78 |
|---|---:|---:|
| Decode tok/s | 10.95 / 11.07 | **11.63 / 11.91** |
| Decode p50 ms | 89.8 / 87.7 | 84.2 / 82.0 |
| native_qkv ms/token | 12.56 | **6.82** |
| Warm decode mean ms | 91.6 | 83.9 |
| Prefill tok/s | 69.91 / 71.86 | 70.96 / 71.92 |

- `check_full_graph_moe_run.py --full-fit --require-full-graph-prefill`: PASS. Generated text starts identically and is coherent.
- This is a rounding change (different reduction tree): 438 and 407 of 2,520 decode route lines differ from v75 in the two requests (free-running, so later divergence compounds). Not compared with llama.cpp. Treat as a candidate: v74 stays the documented baseline until the teacher-forced check is run.

## v79-v82: model files on the local NVMe, head-attention interleave (2026-11-07)

- **Model location.** The six GGUFs were copied (user-approved) from the USB SSD (`/mnt/usb-ssd/DeepSeek-V4.1-Flash-1017-GSQ-RCO/`, exFAT) to the local NVMe `/home/ray/vllm-workspace/DeepSeek-V41-Flash/GSQ-RCO-IQ2_XXS/` (sizes verified equal; Engram first 2 GB compared). **Server start to `/health` dropped from about 324 s to about 62 s.** `guarded_start.sh` `MODEL_DIR` points at the NVMe folder in v79+.
- **v79** was killed by the host-pressure watchdog 54 s after launch (swap-out 165 MiB/s, MemAvailable 39 GB during preload, `emergency-stop.json`); the same config loaded fine in v80-v82. Cause not isolated (page-cache pressure from the faster disk or a neighbor's load at that moment).
- **Head-attention interleave (two output chains, 4-key unroll; commit cad5cf0, reverted as 77ba56f).** Bit-identical to v78 (0 of 2,520 route lines differ in both requests) but no speedup: `context_node` 17.5 ms vs 17.3, so the kernel is not the bottleneck of that node. Removed.
- **NVMe runs (same binary as v78 except the reverted kernel; 959+64 workload, 2 requests, startup margin 3.0):**

| Run | Disk / IO | Prefill tok/s | Decode tok/s | Decode p50 ms |
|---|---|---:|---:|---:|
| v78 | USB, buffered | 70.96 / 71.92 | 11.63 / 11.91 | 84.2 / 82.0 |
| v81 | NVMe, direct_io=true | 68.82 / 70.64 | 11.33 / 11.77 | 86.0 / 83.0 |
| v82 | NVMe, buffered | 68.32 / 70.74 | 11.07 / 11.72 | 88.2 / 82.6 |

Routes in v81 are identical to v78 (0/0), so the disk does not change numerics. Throughput is about 2-3% lower than v78 in both NVMe configs; attention host-side "other" rose 6.3 to 8.4-8.6 ms. The cause is not isolated (host state differed between runs; only two requests each), so v78 stays the best measured number and no baseline is changed. `check_full_graph_moe_run.py` PASS in all.

## Pending measurement: batched out-projection and GPU indexer scores (commits 4aaee8a, 446f685)

Both are built into `build_dsv41_retry16/zeromoe` (source 446f685) and are designed to be bit-identical to v78:
- `4aaee8a`: one launch for all Q5_K grouped out-projection A groups (`launch_q5_K_matmul_grouped`). The v84 run (`build_mtp_results/2026-11-07-grouped-outproj-v84/`) was contaminated by another session's zeromoe (host swap-out; request 1 decode 6.77 tok/s, request 2 skipped), so it gives no timing. Its request-1 decode routes matched v78 (0 of 2,520 lines differ).
- `446f685`: Lightning-indexer block scores on the GPU for single-token decode (`kernels/models/dsv41_indexer_score.cu`, mirror of the write-once indexer keys per layer). The engine builds with `-std=c++23`, which disables FMA contraction, so the kernel uses separate multiply and add; `build_dsv41_retry16/dsv41_indexer_score_test` compares it bit for bit with the host loop (1, 7, 64, 260, 1000 blocks: PASS). Host cost being removed: about 0.7 ms per CSA-layer call, roughly 5.7 ms/token.
- Estimated combined gain 4-7 ms/token (unmeasured). Gate: v85 two-request run on a quiet host, 0 differing decode route lines versus v78 (`2026-11-07-lane8q5-v78/observed-routes.log`), `check_full_graph_moe_run.py` PASS.

nsys facts used (v83, `--cuda-graph-trace=node`, ~101 ms/token under profiling): RTX 3090 busy 27%, RTX 5060 Ti 6%; about 800 host-to-device and 525 device-to-host copies per token; lane8 Q5_K matvecs 10.9 ms/token on the 3090 (mostly the 8-group out-projection), head attention 5.3, expert `mul_mat_vec_q` 5.4 (3090) + 5.4 (5060 Ti).

## v85: batched out-projection + GPU indexer scores measured (2026-11-07)

Run `build_mtp_results/2026-11-07-outproj-indexer-v85b/` (binary from source fd320bd = 446f685 code; model files on NVMe, direct_io=true, startup margin 3.0 GiB; host quiet during the run; two requests, 959+64):

| | v78 (USB) | v81 (NVMe, same kernels minus the two new changes) | v85b |
|---|---:|---:|---:|
| Decode tok/s | 11.63 / 11.91 | 11.33 / 11.77 | **12.10 / 12.66** |
| Decode p50 ms | 84.2 / 82.0 | 86.0 / 83.0 | 80.6 / 76.4 |
| Warm decode mean ms | 83.9 | 88.6 | 83.1 |
| Prefill tok/s | 70.96 / 71.92 | 68.82 / 70.64 | 68.13 / 69.93 |
| attention context_node ms/token | 17.3 | 18.7 | 15.2 |
| attention outproj_node ms/token | 8.2 | 8.5 | 7.5 |

- Gain versus the same NVMe setup (v81): decode +7% (11.33/11.77 to 12.10/12.66); smaller than the 4-7 ms/token estimate, `context_node` -3.5 ms and `outproj_node` -1.0 ms. Prefill is unchanged within noise but about 2-3% below the USB-disk v78 in both NVMe runs (cause not isolated).
- Routes: request 1 is bit-identical to v78 (0 of 2,520 decode route lines differ). Request 2 has 256 differing lines, first at token 6, layer 26 (one near-tie expert), then cascading. Not yet explained: either run-to-run non-determinism in request 2 (expert placement after prefill) or a state bug in one of the two new paths on a second request. The determinism rerun (v85c) was ruined by a neighbor's compile (HTTP 408 timeout; its partial request-1 lines still matched v78). Rerun the same binary and compare request 2 between two runs before calling the new paths bit-identical across requests.
- `check_full_graph_moe_run.py --full-fit --require-full-graph-prefill`: PASS.

Determinism reruns of v85b (v85c, v85d, v85e) are invalid: v85c hit HTTP 408 under a neighbor's compile; v85d was a duplicate-client/stale-runner mishap; v85e was stopped by the request swap-out guard (neighbor compile plus model preload). The request-2 route question (256 lines from token 6, layer 26) stays open and needs a run on a host with no other builds or runs for about 10 minutes.

Offline analysis of the request-2 question from existing logs (no new run): request 2 already differs from request 1 inside every build, at the same first line: v78 320 of 2,520 decode route lines (first at token 5, layer 30), v81 320, v85b 366 (first line identical, 230). At the v85b flip (token 6, layer 26) v78 request 1 has expert 93, v78 request 2 has 121, and v85b request 2 has 93, i.e. v85b request 2 matches v78 request 1 there. So the request-2 variation is a state effect that exists without the new paths (v78 itself differs between its two requests), and the one-line disagreement between the v85b and v78 request-2 logs is consistent with that state-dependent variation, not evidence of a defect in the batched out-projection or GPU indexer. Request 1, which does not have that state effect, is bit-identical to v78 over all 2,520 lines. Still unproven without a same-binary request-2 repeat; keep it on the list.

Cause of the v85c/d/f request cancellations (HTTP 408 "generation cancelled") -- CORRECTED: it was this session's own wait loop, not another session. The loop's give-up test used the shell variable `$SECONDS`, which in a long-lived tool shell is already large, so the loop ended ~50 s into the run and its next step (`kill <server pid>`) sent SIGTERM mid-request; the server logged `[Shutdown requested ...]` and cancelled the generation, and the client saw 408. The earlier note blaming another session's `pkill` was wrong. Use `date +%s` deadlines in wait loops.


## v86-v90: request-2/3 route differences traced to a stale GPU mirror (fixed), new best v89 (2026-11-07)

- **Root cause.** The device mirrors for GPU head attention (window and compressed keys, v70+) and the new GPU indexer keys were reset only inside `dsv41_attention_impl` at `layer 0 && pos_base == 0`. The full-graph prefill that actually runs resets the host compressed state in `ggml_deepseek_v41_graph.cpp` and never reached that branch (debug counter: `inval_calls=0`, mirror `ik_synced` still 1022 in request 2). So request 2 and later used the previous request's compressed/indexer keys for blocks the new request generates differently (mismatches started at the first decode-generated block, position 964, in request 2 only). This also affected the v70-v78 head-attention mirror: v78's request 2/3 used stale compressed keys; its request 1 is correct.
- **Fix (commit c114120).** `dsv41_head_attention_invalidate()` is now also called where the full-graph prefill resets the compressed state.
- **Evidence.** (a) v86 (GPU indexer off, batched out-projection on, old mirror reset) is bit-identical to v78 for all three requests, so the batched out-projection is exact. (b) v85g/v87/v88 (GPU indexer on, stale mirror) differ from v78 only in requests 2 and 3. (c) v89 (fix, GPU indexer on) vs v90 (fix, GPU indexer off via temporary edit, reverted): 0, 0, 0 differing decode route lines across three requests, so the GPU indexer is bit-identical to the CPU loop including after the first request. (d) v89 request 1 is bit-identical to v78 (0 of 2,520). v89 requests 2 and 3 differ from v78 (396 lines) because v78's own requests 2/3 were affected by the stale head-attention mirror. Request 2 vs 3 inside v89 differ by 22 lines (residual state variation not explained; also present without the GPU indexer, v90).
- **v89 timing (3 requests, 959+64, host quiet, models on NVMe, direct_io=true, startup margin 3.0 GiB):** decode 12.59 / 12.75 / 12.70 tok/s (p50 78.1 / 76.6 / 76.7 ms), prefill 70.46 / 71.61 / 71.66 tok/s; attention total 28.5 ms/token (context_node 14.75, outproj_node 7.44). Same fix without the GPU indexer (v90): decode 11.67 / 11.74 / 11.77. `check_full_graph_moe_run.py --full-fit --require-full-graph-prefill` PASS.

## v91: grouped out-projection A+B in one device pass (commit 9636e1a), 2026-11-07

`grouped_output_proj_ab_host`: the [groups*rank] intermediate stays on the GPU between attn_output_a and attn_output_b (one upload, one download, same kernels and order). Run `build_mtp_results/2026-11-07-outproj-ab-v91/` (clean tree, models on NVMe, 3 requests, host quiet):
- Decode 12.86 / 12.96 / 12.92 tok/s (v89: 12.59 / 12.75 / 12.70), p50 76.5 / 75.3 / 75.9 ms; prefill 70.58 / 71.81 / 71.89 tok/s.
- `outproj_node` 7.44 to 6.10 ms/token; attention total 27.3 ms/token (context_node 14.65, other 6.5).
- Decode routes bit-identical to v89 for all three requests (0, 0, 0 differing lines); graph checker PASS.

## llama.cpp teacher-forced validation: not possible at the pinned commit (checked 2026-11-07)

- The main GGUF declares `general.architecture = deepseek41` (plus `deepseek41.engram.*` keys, split.count 6). Pinned llama.cpp `8baabd53` registers `deepseek4` only (`LLM_ARCH_DEEPSEEK4`), has no `deepseek41`, and contains no Engram implementation (the only "engram" text in `src` is a comment in `llama-model-loader.h`). The Engram sidecar `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` is a 2-tensor file with architecture `deepseek41-engram` and no split metadata, so llama.cpp could not load it as shard 6 either.
- So `scripts/validate_vs_llama.sh` cannot produce a reference for this model at the pinned commit. Options: a llama.cpp revision that supports `deepseek41` + Engram (none known here), or an in-project reference: compare each rounding-changing GPU kernel against the project's CPU reference (as `tests/test_dsv41_grouped_outproj.cpp` does for the grouped out-projection) and track decode route/logit drift against a CPU-only ZeroMoE run with the same tokens.

## Kernel-level accuracy check of the Q5_K lane8 matvec (2026-11-07)

`dsv41_q5k_matvec_test` (`tests/test_dsv41_q5k_matvec.cpp`, build target `dsv41_q5k_matvec_test`, needs `LD_LIBRARY_PATH` to the ggml build) compares `launch_q5_K_matmul` (the lane8 kernel now used for attn_q_b with I=1024 and the other dense Q5_K shapes) against a float64 dot of the dequantized weights with F32 activations, next to the project's CPU AVX-512 F32 dot. Result on random Q5_K weights, 512 rows each: max abs error GPU / CPU = 1.12e-5 / 1.12e-5 (I=1024), 1.26e-5 / 1.81e-5 (2048), 1.79e-5 / 2.97e-5 (4096), 3.45e-5 / 6.37e-5 (8192) on outputs up to ~3e2 (about 1e-7 relative, float32 level). The GPU kernel is as accurate as the CPU reference, so the route differences versus the older per-element kernel (hundreds of decode route lines) are near-tie sensitivity to a different float32 rounding, not an accuracy loss in that kernel. This does not replace a model-level reference (llama.cpp cannot load this model; see above).

`dsv41_head_attention_test` (`tests/test_dsv41_head_attention.cpp`): GPU single-token head attention (H=64, qh=512, window 128, 0/64/512 selected compressed keys, positions 200 and 1500, sink included) versus a float64 reference of the same math, next to a float32 host computation using the CPU path's AVX-512 dot. Max abs error GPU / host-f32 = 1.4-1.7e-7 / 1.6-2.4e-7 on outputs of 0.14-0.37 (about 5e-7 relative): the GPU kernel is as accurate as the CPU path. Together with the Q5_K test above, the two largest rounding-changing kernels are accuracy-checked at kernel level; the end-to-end reference gap (no llama.cpp for this model) remains.

Request 2 vs request 3 (22 decode route lines): the difference is identical in v89 (GPU indexer), v90 (CPU indexer) and v91 (fused out-projection) -- same 22 lines, first at token 55 (layer 20), all in tokens 55-60 -- so it is deterministic and independent of the GPU indexer and out-projection changes. It is a state effect of the request sequence (different dynamic-cache/placement state at request 3, a late near-tie flip), not run-to-run noise from the new kernels. Not investigated further.

Native test harness (`build_dsv41_retry16/zeromoe_tests`, 2026-11-07): 36 checks print PASSED, then the run aborts inside a Q2_0 case with `GGML_ASSERT((uintptr_t)ptr % TENSOR_ALIGNMENT == 0 ...)` in `ggml-backend.cpp:2706` (ggml from `build_recovery_ggml`). The abort is in the Q2_0 path, unrelated to the DeepSeek IQ2/IQ2_XS grouped-dot tests, and was not investigated; those later DeepSeek cases were therefore not reached in this run. Run them individually before relying on the IQ2_XS grouped dot.

IQ2_XS grouped dot (`matmul_iq2_xs_ggml_q8k_grouped`) is now covered by the CPU IQ matmul native tests (`ZEROMOE_TEST_ONLY_CPU_IQ_MATMUL=1 build_dsv41_retry16/zeromoe_tests`): grouped vs single-matrix is bit-identical (max_abs=0, three matrices) and agrees with the independent GGML dequantize+F32 oracle within the same tolerance as IQ2_XXS/IQ3_XXS (max_rel 0.012-0.068; Q8_K activation rounding). The same filtered run passes all 44 checks (IQ1_M grouped vs single exact, fused pair vs grouped exact, DeepSeek grouped IQ1_M DDR executor exact). The unfiltered suite still aborts earlier in an unrelated Q2_0 case.

GPU head-attention kernel micro-optimization (bit-identical): the weighted-sum loop now computes two output chains per thread with an 8-key unroll, and the score loop batches four keys per warp iteration. `dsv41_head_attention_test` now times the kernel and compares the output bitwise with the previous version's saved output (`/tmp/claude-1000/ha_ref_<nsel>_<pos>.bin`, written on first run): 125 us to 95 us at 640 keys, 29.7 to 23 us at 128 keys, all outputs bit-identical, accuracy test PASS. Estimated ~1 ms/token at 38 layers; not measured end to end. Phase split at 640 keys: scores + softmax ~55 us, weighted sum ~40 us; both are close to L2-bandwidth-bound because all 64 heads re-read the same keys (K == V). Sharing key loads across several heads per block would cut that traffic but needs a restructured kernel (est. another ~50 us/layer).

## v92: head-attention kernel micro-optimization measured (commit 9f9ca03), 2026-11-08

`build_mtp_results/2026-11-08-hdattn-opt-v92/` (clean tree, models on NVMe, host quiet, 3 requests): decode 12.99 / 13.14 / 13.09 tok/s (v91: 12.86 / 12.96 / 12.92), p50 75.2 / 74.2 / 75.0 ms; prefill 70.60 / 71.68 / 71.83 tok/s; attention total 26.2 ms/token (context_node 13.58, was 14.65; outproj_node 6.13; other 6.49). Decode routes bit-identical to v91 for all three requests (0, 0, 0 differing lines). `check_full_graph_moe_run.py --full-fit --require-full-graph-prefill` PASS.

Head-attention multi-head-per-block variant (tried 2026-11-08, not kept): sharing each key load across G heads per block (same per-head operation order, outputs bit-identical to the single-head kernel in `dsv41_head_attention_test`) was slower at 640 keys: G=2 106 us, G=4 154 us versus 95 us for one head per block. Fewer blocks (32 / 16 on an 82-SM GPU) cost more than the reduced L2 key traffic saves, so the kernel is parallelism/latency-bound, not L2-bandwidth-bound as estimated. Reverted; single-head blocks stay.

## Host-side CUDA API cost per decoded token (nsys v83, 63 decode tokens, profiling-inflated 101 ms/token)

From `build_mtp_results/2026-11-07-nsys-graphnode-v83/decode.sqlite` (runtime API calls inside the decode window, per token): `cudaStreamSynchronize` 1,599 calls (30.1 ms, avg 18.8 us), `cudaMemcpy` (synchronous) 399 calls (12.9 ms, avg 32 us), `cudaGraphLaunch` 157 calls (9.8 ms, avg 62 us), `cudaMemcpyAsync` 618 calls (4.4 ms), `cudaLaunchKernel` 785 calls (3.8 ms), `cudaMemcpyPeerAsync` 160 calls (1.7 ms). Roughly 40 stream syncs, 10 synchronous copies and 4 ggml graph launches per layer per token. These include time spent waiting for GPU work, so they are not pure overhead, but the 3090 is busy only ~27% of the decode window (5060 Ti ~6%), so a large part is serialized host/GPU hand-offs. Next structural step (not started): cut the number of graph splits and host-staged round trips per layer (fewer CPU custom nodes, pinned device-resident intermediates, event-based instead of full-stream sync). Unit of progress so far per removed round trip: the Q/KV chain and the out-projection A+B fusion each saved ~1-3 ms/token.

## v93-v96: pinned DDR budget -- prefill 71 to 88 tok/s (2026-11-08)

The prefill breakdown of the v92 log showed 7.1 s of the 13.3 s prefill spent staging ~150 experts per layer (~74 GB total, ~10 GB/s) from DDR to VRAM, while only 15 GB of the DDR slab was page-registered (`ram_pinned_budget_gb = 15`). Raising the budget (config only, no code, no numerics change) with the same binary (source f498443, 2 requests each, host quiet, models on NVMe):

| ram_pinned_budget_gb | prefill tok/s | decode tok/s | staging upload (s) | start to /health |
|---:|---:|---:|---:|---:|
| 15 (v92, 3 requests) | 70.60 / 71.68 / 71.83 | 12.99 / 13.14 / 13.09 | ~7.1 | 58 s |
| 40 (v94) | 72.85 / 75.09 | 12.36 / 13.02 | 6.4 | 66 s |
| 90 (v95) | 84.15 / 87.73 | 12.55 / 13.16 | 4.6 | 76 s |
| 110 (v96, whole slab) | **87.11 / 89.74** | 12.86 / 13.11 | 4.4 | 76 s |

Request 1 decode routes are identical to v92 in all runs (0 of 2,520); request 2 differs from v92 by 19 lines in v95 and v96 (identical to each other: a deterministic placement effect, same kind as the earlier request-2 variation). `check_full_graph_moe_run.py --full-fit --require-full-graph-prefill` PASS for v94, v95, v96. Staging now moves ~74 GB in 4.4 s (~17 GB/s), close to the combined PCIe Gen3 x16 + x8 limit, so more prefill gain needs overlapping staging with compute (stage layer l+1 while layer l computes) or staging fewer bytes. The committed config now uses 110.

Note on earlier "HTTP 408" failures in v85c/d/f/v93: the cause was this session's wait loop (early exit on a stale runner's "skipping" line, then `kill <server pid>` mid-request), not the server. Check `pgrep -af run_request_when_ready` before launching.

## Next prefill step (not started): overlap expert staging with the previous layer's compute

Prefill facts from the v96 log (959 tokens): each layer touches essentially all 384 experts (held ~234 VRAM-resident + ~151-161 staged misses), so the set to stage for layer l+1 is known a priori (the complement of the VRAM-resident set) and does not depend on layer l's output. Staging is ~4.4 s of an ~11 s prefill (`upload_ms` summed over 40 layers) and runs synchronously per layer (`upload_expert`, cpu-cold prefill path disables `async_upload`, see `ggml_deepseek_v41_graph.cpp` ~lines 812-970); compute per layer is ~160 ms vs staging ~110 ms, so full overlap could bring prefill to ~9 s (~100+ tok/s). Obstacle: the shared dynamic region (160 slots) holds exactly one layer's staged experts (~151-161), so double buffering needs a second region of that size (+~2 GB VRAM, e.g. taken from decode pins, costing some decode hit rate) or a split scheme (stage half of layer l+1 into slots freed during layer l's merge). Needs: dedicated copy stream per GPU with per-slot events, layer l+1 route-independent prefetch of the complement set, hold/release bookkeeping so a slot is not overwritten before layer l's MoE kernel finished reading it, and a same-token-route A/B (staging order does not change numerics, so routes must stay identical).

## Prefill staging prefetch attempt (2026-11-08): measured, reverted

Implemented: after layer L's merge node released its holds, issue `upload_expert_async` for up to 160 of layer L+1's non-resident experts (DDR blocks pinned, general pool target -1; a first version with a device-targeted victim found no victim at all), wait on the copy streams at the start of layer L+1's route node. Runs v97-v99 (source commits d630dd0, 60a2558, 5f7c351, pinned budget 110, 2 requests):
- v97/v98 (device-targeted eviction): 0 prefetch uploads, results identical to v96 (prefill 88.1 / 89.5 tok/s).
- v99 (target -1): 160 uploads per layer, per-layer staged misses fell from ~138-161 to ~56-78 and staging `upload_ms` from ~4.4 s to ~2.0 s, but **prefill got slower: 74.0 / 74.9 tok/s** (v96: 87.1 / 89.7), and decode routes changed (764 and 871 of 2,520 lines versus v96), so the dynamic-cache contents/ordering altered which experts were staged vs spilled. Decode itself was unchanged (12.94 / 13.18 tok/s).
- Likely reasons (not isolated): the attention window of one layer (~40 ms) is much shorter than the ~110 ms copy of the whole complement set, so the route node's wait on the copy streams is mostly exposed; prefetched slots are unheld and can be evicted by the same prefetch burst; the prefetch itself adds host work (per-expert DDR lookups, pins, locks, event records) in the merge node.
Reverted (a6c3da0, 81e6ed6, c6f41bb). A workable overlap needs held, explicitly accounted prefetch slots (a second region) and starting the copies earlier than one layer's attention (e.g. during the previous layer's MoE), plus a same-token route A/B.

Prefetch v2 (2026-11-08, also reverted): prefetch issued at the end of the current layer's route node (so it overlaps the current layer's ~100+ ms of GPU expert compute) into the free half of a doubled shared dynamic region (`full_moe_vram_dynamic_slots = 320`, `full_moe_host_headroom_gb = 3.0` because the larger DDR complement needed 108.4 GB against a 106.7 GB safe budget at 5 GB headroom). Run v101 (2 requests, source 7ca8c22): staged misses per layer 90 (from ~150) and staging `upload_ms` 2.6 s (from 4.4 s), but prefill 81.5 / 85.7 tok/s versus 87.1 / 89.7 at v96, decode 12.08 / 12.91 tok/s (p50 81.3 / 75.9 ms; fewer decode pins: 3,339 resident slots instead of 3,566), 32 "no victim" prefetch aborts, and decode routes differ from v96 on ~2,340 of 2,520 lines (the changed pin set alters CPU/GPU expert placement). Net loss; code reverted to the 92f8c44 state. Per-layer prefill timing at v96 (959 tokens, ~275 ms/layer): attention+HC ~15 ms, router ~24 ms, expert staging ~90 ms, GPU expert compute ~120 ms, merge/other the rest; a fully hidden copy would still need the two regions to alternate without costing decode pins, which is not available within the 3090+5060 Ti memory budget at the current residency plan.

## v102: production-style run (no ZEROMOE_ROUTE_LOG, no --trace-dir), 2026-11-08

Same binary family and config as v96 (source d7372d9, pinned budget 110, models on NVMe, 2 requests, host quiet) with the diagnostic route log and tensor tracing switched off: prefill 88.50 / 90.75 tok/s (v96 with logging: 87.11 / 89.74), decode 12.93 / 13.15 tok/s, p50 75.8 / 74.3 ms. The diagnostics cost about 1.5% of prefill; the recorded baseline now uses the no-diagnostics numbers. Route comparison against earlier runs is not available for this run (the route log is the comparison source). `check_full_graph_moe_run.py` PASS.

## v104: AVX-512 IQ1_M dequantization (commit fcaca95), 2026-11-08

`perf record` of the server during a 959-token prefill (v103) showed `dequantize_row_iq1_m` (ggml's scalar reference) at 37% of CPU samples plus the F32 dot at 7%: the prefill CPU cold-expert lane dequantizes IQ1_M expert rows to F32. `dequantize_row_iq1_m_avx512` (backends/cpu/kernels_cpu.cpp, wired into `dequant_row`) expands the grid 8 values at a time with the same float add and multiply as ggml, and is **bit-identical**: native tests `ZEROMOE_TEST_ONLY_AVX512_DEQUANT_IQ=1 build_dsv41_retry16/zeromoe_tests` compare it with `ggml_dequant_row` by memcmp on random valid blocks (256 and 4096 elements per row). Run `build_mtp_results/2026-11-08-iq1m-avx-v104/` (clean tree, models on NVMe, `ram_pinned_budget_gb = 110`, no route log/tracing, 3 requests): prefill 91.56 / 94.24 / 94.30 tok/s (v102: 88.50 / 90.75), decode 13.05 / 13.22 / 13.19 tok/s, p50 74.5 / 73.5 / 74.3 ms. Graph checker PASS. Recorded as the current baseline.

IQ1_S: `dequantize_row_iq1_s_avx512` (same grid table and per-value arithmetic as ggml's `dequantize_row_iq1_s`; block = d(2) + qs[32] + qh[8 x uint16] = 50 bytes) is wired into `dequant_row` and tested bitwise against ggml (`ZEROMOE_TEST_ONLY_AVX512_DEQUANT_IQ=1`). This DeepSeek GGUF has no IQ1_S tensors, so it does not change the DeepSeek numbers; it helps IQ1_S models (e.g. Ling) on the CPU dequantize path. Profile after the IQ1_M change (v105, prefill): `dequantize_row_iq1_m_avx512` 18.8% of CPU samples (was 37% scalar), `dot_f32_avx512` 6.9%, `dequantize_row_iq2_xs_avx512` 4.0%, `dot_iq2_xxs_f32_avx512` 3.2%, `clock_gettime` 4.8%.

## v106: 192 dynamic slots (2026-11-08, no gain)

Prefill cold-expert lane at v104: 386 experts per prefill spilled to the CPU on 16 of 40 layers (CPU worker ~1.4 s total, exposed merge wait only 0.2-0.44 s). Config test `full_moe_vram_dynamic_slots = 192`, `full_moe_host_headroom_gb = 4.0` (DDR budget), otherwise v104 (2 requests): spills fell to 76 on 4 layers, but staging upload rose from ~4.4 s to ~4.64 s and prefill was unchanged within noise: 91.56 / 94.66 tok/s (v104 91.56 / 94.24 / 94.30), decode 12.95 / 13.11 tok/s. The CPU lane was already mostly hidden behind GPU work, and the extra staged experts cost as much as they saved. Keep 160 slots / 5 GB headroom. Prefill is now limited by DDR-to-VRAM staging (~4.4 s of ~10 s) and GPU expert compute (~120 ms per layer); remaining headroom needs a cache restructure (see the reverted prefetch experiments).

## Prefill staging overlap: split scheme ruled out by analysis (2026-11-08)

The "split" variant listed under the v96 notes (stage half of layer l+1 into slots freed during layer l's merge, no extra VRAM) cannot overlap anything. A staged expert's slot is held (`hold_for_compute`) until layer l's MoE kernels have read it, and the shared dynamic region (160 slots) is filled by one layer's staged set (138-161 experts), so there is no free slot to receive layer l+1's experts before layer l's kernels end; the copy would serialize exactly like the current synchronous `upload_expert` path (`ggml_deepseek_v41_graph.cpp` ~lines 925-990). Real overlap needs a second slot region, which is the v101 design already measured and reverted (fewer decode pins, changed decode routes, prefill 81.5/85.7 vs 87.1/89.7 tok/s).

Consequence: at the current 3090 + 5060 Ti residency plan the prefill ceiling is the v104 level (91.6-94.3 tok/s). Levers that remain, none tried: stage fewer bytes per layer (a smaller expert quantization for the cold set), raise GPU expert compute efficiency (~120 ms/layer on the IQ1_M kernel), or more VRAM. No code was changed; baseline v104 unchanged.

Also this session: DSpark offline study (tools/dspark_study, commit df7f826) gave 0.35 accepted tokens per step, so speculation is parked (docs/design/dspark-support.md).

## v109: nsys profile of the 959-token prefill (2026-11-08, binary source 46842a2, config = v104)

Run dir `build_mtp_results/2026-11-08-prefill-nsys-v109/` (`prefill.nsys-rep`, `prefill.sqlite`; nsys `--delay=70 --duration=170 --kill=none`; the default `--kill=sigterm` kills the server when the duration ends and gives HTTP 408). Engine stats under nsys: request 2 `prefill_ms` 10,173 (94.26 tok/s), decode 12.0 tok/s, i.e. no measurable profiling overhead and the same rate as v104 on a fresh post-reboot boot. Engine per-layer totals for that prefill: `upload_ms` 4,399, `route_ms` 890, CPU-lane exposed `merge_wait_ms` 418 (worker 1,361, 16 layers), `payload_ms` 101.

What the GPU timeline of one prefill (about 10.2 s) shows:
- GPU kernels are not the limit. RTX 3090 kernels are busy 5-19% of each second (about 1.7 s in total); the 5060 Ti 3-8%. IQ1_M experts have no mmq path in ggml-cuda: they run `dequantize_block_iq1_m` (44 us x 15,090 over two requests) plus a cuBLAS GEMM, about 0.34 s per request, so a faster IQ1_M kernel can gain at most ~3%.
- Copies run at link rate: pinned-to-3090 copies of at least 1 MiB move 35 GB at 12.3 GB/s (41 GB, 4,442 copies in the window; copy engine busy 3.23 s, burst span 3.68 s). Pageable-source copies (3.9 GB on the 3090, 3.1 GB on the 5060 Ti) run at 10.5 and 6.9 GB/s.
- The host is one thread doing everything serially: in the prefill window `cudaStreamSynchronize` takes 5.7 s (7,682 calls, avg 742 us; 4.2 s of it overlaps a running H2D or peer copy, 1.1 s a running kernel) and `cudaMemcpyAsync` 2.0 s (6,776 calls, avg 293 us; pageable sources block the host).
- `GpuTopology::upload_expert` (`core/gpu_topology.hpp` ~2897-3060) is fully synchronous per expert: `cudaHostRegister` (already registered, benign), `cudaMemcpyAsync` on `copy_stream`, then an immediate `cudaStreamSynchronize`. Bubbles between consecutive big copies inside staging bursts total only 449 ms (4,298 gaps, avg 104 us), but the engine's `upload_ms` (4.40 s) exceeds the GPU copy burst span (3.68 s) and copy-busy time (3.23 s) by 0.7-1.2 s of host overhead.
- Decode window for reference: 5.3 s for 64 tokens, GPU 3090 about 21% busy.

Candidate lever (not implemented): issue a layer's staging uploads back-to-back (the `upload_expert_async` path with per-slot events) and synchronize once, in the cpu-cold prefill path, which currently forces `async_upload = false`. It moves the same bytes into the same slots in the same order, so routes should stay identical; it needs no extra VRAM. Upper bound from this profile is 0.45-1.2 s of the 10.2 s prefill, i.e. roughly 98-106 tok/s. Not yet measured.

## v110: batched staging uploads in the cpu-cold prefill (2026-11-08): measured, reverted

Change tried (uncommitted, reverted): `GpuTopology::upload_expert` got an optional `deferred_sync_stream`; when the source slab was already page-locked it issued `cudaMemcpyAsync` on `copy_stream` without the per-call `cudaStreamSynchronize`, and the cpu-cold prefill staging loop (`ggml_deepseek_v41_graph.cpp`, `load_ids` loop) synchronized each copy stream once after the loop and released the DDR pins only then (temporary env toggle `ZEROMOE_DSV41_COLD_BATCH_UPLOAD=1`). Same bytes, same slots, same order, no extra VRAM.

Result (run dir `build_mtp_results/2026-11-08-cold-batch-upload-v110`, binary source e3de7ba + the change, config = v104, 2 requests, host quiet): prefill 93.43 / 95.07 tok/s (v104 91.56 / 94.24-94.66; v109 request 2 94.26), decode 13.13 / 13.28, engine `upload_ms` 4,290 / 4,303 versus 4,399 (-2%), `route_ms` 945 / 900. The 64 generated tokens were byte-identical to the toggle-off run (v109). The gain (+1-2%) is inside v104's own run-to-run spread, so the per-expert synchronize was not the bottleneck: the 0.7-1.2 s gap between `upload_ms` and the GPU copy span is mostly host work inside `upload_expert` (victim search under the cache lock, the VRAM-evict salvage hook, the `cudaHostRegister` call, bookkeeping), not stream round trips. Reverted; do not retry batching the syncs alone.

Next candidates from the v109 profile (none implemented): measure the host cost inside `upload_expert` per call (lock wait, `evict_lru`, `on_vram_evict`, `cudaHostRegister`) with `PERF_*` counters or a CPU sampling trace; the prefill spends 4.4 s in uploads for 41 GB that the copy engine moves in 3.2 s.

## v109 follow-up: the upload loop is not host-bound (2026-11-08)

From the v109 nsys trace (second prefill, 10.5 s window, 6,762 `cudaMemcpyAsync` + `cudaStreamSynchronize` upload pairs): the host gap between one upload's sync returning and the next upload's `cudaMemcpyAsync` starting has a median of 10 us (p90 14 us), so the victim search, cache lock and bookkeeping inside `upload_expert` are negligible; the larger gap total (1.5 s) comes from layer boundaries (a stream sync that waits for compute). Each upload costs about 1 ms of host time (a `cudaMemcpyAsync` call of about 0.29 ms plus a sync wait of about 0.69 ms) against a DMA of about 0.76 ms for 9.3 MB at 12.3 GB/s, so the copy engine runs at about 77% duty inside staging bursts. v110 (batched syncs) confirmed it: `upload_ms` moved 2% and prefill stayed inside run-to-run noise. Staging is therefore near the PCIe floor for the bytes it moves (41 GB per prefill at 12.3 GB/s is 3.3 s of the 4.4 s `upload_ms`); the remaining prefill levers are fewer bytes staged per layer or overlapping staging with compute (which needs a second slot region, measured and rejected in v99/v101), not host-side cleanup. Do not re-profile `upload_expert` host cost.

## Handoff 2026-11-08: DSpark decode investigation parked (worktree `deepseek-v41-continuation`, HEAD `06eb251`)

**State.** Production decode and prefill are unchanged: v104 baseline, decode 13.1-13.2 tok/s, prefill 91.6-94.7 tok/s (93.1 in the latest run); the 100 tok/s prefill target is not reached and the user has parked prefill ("I do not think we can further improve the prefill"). No engine-side DSpark speed has been measured: there is no engine draft, rollback state or speculation loop. All measurements are in `docs/design/dsv41-multitoken-verify.md` (steps 1-11, v113-v123).

**What exists (all developer-only, behind `ZEROMOE_DSV41_BATCH_DECODE=1`, off by default).** `models/deepseek/ggml_deepseek_v41_graph_batch.cpp`: n-token (n <= 8) decode graph unit with teacher-forced lookahead (`ZEROMOE_DSV41_BATCH_LOOKAHEAD`), logit/layer/sub-step dumps, and temporary per-node host timers (`[BATCH-NODES]`). Verify mode in `ggml_deepseek_v41_graph.cpp` (CPU lane runs per token). `q5_K_kquant_matmul_kernel_lane8_mt` (2 <= S <= 8, bit-identical to the S=1 kernel, used by `launch_q5_K_matmul`, affects any model's small-S Q5_K matmuls), multi-token qkv chain and grouped output projection in `cuda_manager.hpp`. The remove-temporary-toggles rule still applies: delete the batch unit, its env toggles, dumps and timers once the DSpark question is closed (the work stays in git and in the design doc).

**Results.** Exactness: 4-token lookahead vs sequential decode, 126 steps, argmax 126/126, cosine mean 0.99719, min 0.8854 (positions 976 and 988; cause unconfirmed, likely a near-tied route and the CPU-lane rounding). Cost: single step 77 ms; T(2) = 149 ms; T(4) = 256 ms, 243.5 ms after the Q5_K kernel. Per 4-token pass: attention-side custom nodes ~113 ms (compressed context 50, SWA 25, qkv 20, out-projection 18), exposed CPU lane 24 ms (worker 58 ms), route + staging 11 ms, ~95 ms GPU graph and stream syncs. nsys: the RTX 3090 is busy 8% of the window, ~525 stream syncs and ~130 scatter copies per pass. Tried and reverted: batching qkv through the existing S-row kernels (-9% on that node), ratio-0 attention as one n-token call (no gain, argmax 125/126), compressed attention as one S=4 call through the prefill-style path (pass 385 ms, argmax 88/126). Break-even needs the pass at about 2x a single step (~150 ms); the realistic floor with new multi-token indexer-score and head-attention kernels is ~205 ms (~1.1x speedup before draft cost), so DSpark on this memory plan is break-even at best; larger-VRAM or cluster configurations (no CPU lane or staging) are more favourable and the kernel work carries over.

**Open / next, in order of value.**
1. Single-token decode round trips (helps plain decode, no speculation risk). Resolved and measured in the v124 section below: the raw shim output is `build_mtp_results/2026-11-08-lookahead-v116/syncshim-production-decode.out`. The scheduler's 525 NULL-event stream syncs per token cost only 12 us each (6.4 ms/token) and become event waits, so `parallel=true` is a +2.6% request-2 win, not the ~6 ms/token the raw total suggested. The remaining round trips are the per-layer D2H/H2D staging in the custom QKV/attention/out-projection nodes (qkv 6.2 ms, out-projection 5.0 ms, head attention 5.2 ms per token) and the 126/token D2H input sync (9.6 ms/token), not the scheduler.
2. Only if DSpark is pursued further: multi-token indexer-score + head-attention device kernels with the S=1 kernels' arithmetic (the S>1 path of `dsv41_attention_impl` is CPU-only and inexact, step 11), then draft (encoder ring, 3 stages, Markov/confidence heads), rollback state (compressed-KV accumulators, indexer keys, engram history, HC pre-mix) and a confidence-scheduled speculation loop (`models/graph/mtp_speculation.hpp`).
3. Prefill ideas that remain (parked): smaller cold-expert quantization (needs requantized shards over 10 GiB each, permission, quality check), faster IQ1_M kernel (<= 3%), more VRAM.

**Host and process notes.** Run DeepSeek only on a quiet host: check `nvidia-smi`, `pgrep -x zeromoe`, MemAvailable >= ~127 GB, run under `systemd-run --user --scope -p MemorySwapMax=0`, stop servers by recorded PID (never pkill by name), re-run `cmake build_dsv41_retry16` after any commit before building (provenance stamp). The peer session `zeromoe-9b` exited during this work; its "finished" message never arrived and the user authorised the runs. Run scripts (`n4run.sh`, `nsysrun.sh`, `shimrun.sh`) were in the session scratchpad; the reusable pieces are `guarded_start.sh`, `guarded_nsys.sh`, `guarded_prod_shim.sh` in `build_mtp_results/2026-11-08-lookahead-v116/` (gitignored). Commit rules: no Co-Authored-By trailer; detailed messages.

## v124: decode scheduler pipeline parallelism and the CUDA sync audit (commit 0832bcc), 2026-11-08

**Change (committed).** `models/deepseek/ggml_deepseek_v41_graph_decode.cpp`: create the decode scheduler with `parallel=true` (4 copies) instead of `false`, and log `[GGML-DSV41-DECODE] scheduler pipeline_parallel=true copies=4`. Commit `0832bcc8d23b1e38e09b8f8bd13e1915951e2d87`; clean rebuild binary SHA-256 `a0eb17378942a47078c93f8b868cd33b94a03cae8c314593d24115aa645de1fe`; GGML base `8baabd53b77d1c48c6ef8d3b620436292f3f6231`; manifest PASS with `dirty=False`. The follow-up handoff-only commit changes just this document; the measured binary and run remain `0832bcc` plus that hash.

**Shim audit (resolves the open item).** The v116 shim output (126 decode tokens) resolved with `nm` plus PT_LOAD extents (`/tmp/opencode/resolve_syncshim2.py`):

| site | calls/token | ms/token | us/call |
|---|---:|---:|---:|
| `ggml_backend_sched_copy_input`, events==NULL `ggml_backend_synchronize(split_backend)` | 525 | 6.39 | 12.2 |
| `ggml_backend_sched_copy_input`, D2H fallback `ggml_backend_synchronize(input_backend)` | 126 | 9.64 | 76.5 |
| `cpu_quant_matmul` stream sync | 366 | 1.42 | 3.9 |
| another decode-graph stream sync | 366 | 0.18 | 0.5 |
| `dsv41_qkv_chain_host` memcpy | 38 | 6.16 | 162 |
| `grouped_output_proj_ab_host` memcpy | 38 | 5.03 | 132 |
| `dsv41_head_attention_host` stream sync | 38 | 5.16 | 136 |
| `dsv41_indexer_score_host` stream sync | 8 | 2.66 | 333 |

The 525 NULL-event syncs were cheap no-ops (12 us): with `parallel=true` they become CUDA-event waits on the same GPU work, so the wait itself does not disappear. The 126/token D2H sync is the real exposed wait (76 us each) and is inherent to CPU-backend splits: the CUDA async-copy path only supports CUDA-to-CUDA, so a GPU-to-CPU input copy synchronizes the producer stream and memcpys on the host.

**A/B.** Same 959-prompt + 64-token workload, route log on, alternating baseline/candidate, three paired runs each. Baseline binary from `06eb251` (`a5fa9711...`, runtime-identical to HEAD minus this line); candidate from `761a07a` plus the change (`cd42163c...`). Run dir `build_mtp_results/2026-11-08-decode-sched-parallel-v124/` (`baseline/`, `runs/candidate1..3`, `runs/final/`).

| run | request-1 tok/s | request-2 tok/s | request-2 warm ms | gate steady tok/s |
|---|---:|---:|---:|---:|
| baseline 1 | 12.97 | 13.14 | 76.26 | 12.80 |
| candidate 1 | 12.49 | 13.47 | 74.35 | 12.72 |
| baseline 2 | 12.74 | 12.90 | 77.66 | 12.60 |
| candidate 2 | 12.82 | 13.30 | 75.35 | 12.78 |
| baseline 3 | 12.62 | 12.95 | 77.40 | 12.55 |
| candidate 3 | 12.67 | 13.24 | 75.62 | 12.88 |
| **mean baseline** | 12.78 | 13.00 | 77.11 | 12.65 |
| **mean candidate** | 12.66 | **13.34** | **75.11** | **12.79** |
| final clean 0832bcc | 13.18 | 13.38 | 74.86 | 13.03 |

Request-2 steady decode is 2.6% faster in every pair (-1.91, -2.31, -1.78 ms); the all-runs gate is +1.1% because request 1 includes one-time decode-graph setup and is noisy. Decode routes are identical in every compared request (0/2,520 lines differ, all pairs and the final run). `check_full_graph_moe_run.py --full-fit --require-full-graph-prefill` PASS on `runs/final/server.log`. The final run's third request was skipped by the swap gate (swap-out since admission), so it has two requests.

**Where the 76 ms/token still goes (baseline request 2).** attention_host 26.3 ms (GPU head attention + host RoPE + out-projection), native_qkv 6.6, CPU cold-expert merge 11.6 exposed (worker 15.4 ms; 11.7 cold experts in 9.1 layers), route 3.3, upload 1.0, Engram+logits 1.8, unattributed ~26 (GPU resident-expert/dense compute and scheduler copies). GPU utilization during decode is only ~40% on the 3090 and ~8% on the 5060 Ti (`gpu-util-dmon.log`), so the token is host-serialized, not GPU-bound.

**Next levers (in order).**
1. Make the per-layer attention chain device-resident: keep contexts on the device, apply RoPE with a kernel matching `rope_yarn_inplace_inverse`, and feed the existing grouped out-projection from device memory. This removes the contexts D2H+H2D (~5 ms/token) and the host-staging latency; the same treatment for the QKV chain (~6 ms/token of memcpy) is the largest remaining round-trip bucket. Any rounding change needs the teacher-forced llama.cpp check.
2. Hide the CPU cold-expert lane: 11.6 ms/token exposed merge wait against 15.4 ms of worker time; launch earlier or pin more of the hot set (the v99/v101 prefetch designs traded decode pins and lost).
3. The 126/token D2H input sync (9.6 ms/token) needs the CPU-split inputs to be produced on the CPU or copied asynchronously into pinned host memory; it is not a scheduler setting.

**Do not retry.** `parallel=false` for the decode scheduler (this section); batching the prefill staging syncs alone (v110); the v99/v101 prefetch designs (pins/routes regress).

## v125: T(6) measured; the DSpark verifier is a net loss at every block size (2026-11-08)

**Measurement.** Same 959-token prompt, 64 generated teacher-forced tokens, two requests, same TOML and `guarded_start.sh` harness as v116-v120. Binary from HEAD `d0af196` plus a temporary per-pass `[BATCH-LOOKAHEAD]` log line (the only source delta; manifest `dirty=True`, the diff is saved in the run directory). Run dir `build_mtp_results/2026-11-08-lookahead-t6-v125/` with `L4/` and `L6/` (server logs, `logits_B.bin`, `layers_B.bin`, request results, gate and admission files), `drive.sh`, `binary-manifest.json`, `temporary-instrumentation.diff`, `source-commit.txt`.

| tokens per pass | passes | steady median | steady mean | min | marginal per extra token |
|---|---:|---:|---:|---:|---:|
| 4 | 32 | 242.5 ms | 245.3 ms | 223.6 | 55.2 ms |
| 6 | 20 | 336.6 ms | 339.8 ms | 313.6 | 51.9 ms |

The L = 4 point reproduces v120's 243.5 ms, so the harness is stable. The marginal cost is flat at ~52-55 ms per verified token: 68-72% of the 77 ms single step.

**Go/no-go (offline Lucebox acceptance: block 3 = 2.25 tokens/step, block 5 = 2.73; plain decode 13.0-13.4 tok/s).**

| block | tokens/step | pass today | break-even at 13.0 tok/s | draft headroom |
|---|---|---:|---:|---:|
| 1 (L=2) | 1.75 | 149 ms | 134.6 ms | -14 ms |
| 3 (L=4) | 2.25 | 242.5 ms | 173.1 ms | -70 ms |
| 5 (L=6) | 2.73 | 336.6 ms | 210.0 ms | -127 ms |

Every block is slower than plain decode even with a free draft (11.7 / 9.3 / 8.1 tok/s). The pass needs 1.3-1.7x before the draft cost is considered; the realistic floor is 145-205 ms for L = 4, i.e. break-even at best before the draft. **Decision: WP3-WP7 (engine draft, rollback state, speculation loop) stay unbuilt on this cost model.** Details and the reverted experiments are in `docs/design/dsv41-multitoken-verify.md` steps 1-12.

**State of the tree.** The temporary per-pass log line in `models/deepseek/ggml_deepseek_v41_graph_batch.cpp` is uncommitted on purpose (it is the instrument for the next verifier run if the decision is reversed); the rest of the batch unit and its env toggles are the developer-only pieces described in the 2026-11-08 handoff above and remain to be removed once the DSpark question is closed.

**What is left that is worth doing.** The same per-layer host round trips that make the verifier expensive also cap plain decode at 13 tok/s (v124: qkv 6.2 ms, out-projection 5.0, head attention 5.2, D2H input sync 9.6 per token; GPU ~40% busy). Making the S = 1 attention chain device-resident is the highest-value decode lever and is a prerequisite for any future multi-token kernel work.

**Sample size and pin-set caveat.** The 94.9% coverage printed by the preload (and the 3.7% decode miss rate behind the 11.6 ms CPU-lane figure) is in-sample: `preload_decode_usage.txt` was recorded from the same 959-token prompt used in every run here (3 requests, 189 routed decode positions, 45,360 selections, 4,960 distinct experts, top-6). The five-prompt survey (`build_mtp_results/2026-11-03-c0e9963-deepseek41-five-prompt-route-survey/`: 5 prompts, 795 routed positions, 190,800 decode selections, 10,609 distinct experts) gives 84.9% coverage for 3,560 slots and 94.9% for 6,200. The documented 106-prompt survey (`build_mtp_results/2026-11-08-survey106-v126/`: 106 prompts, 13,365 routed decode positions, 3,207,600 selections, 14,856 distinct experts) is the authoritative multi-prompt sample: 3,560 slots cover 69.3% (worst layer 57.3%), 6,200 cover 85.6%, 8,000 cover 92.2%, and 95% needs ~227 experts/layer (~9,079 slots, ~74 GiB of experts). The 2026-10-24 artifact (14,033 experts, 3,536 positions) is superseded by this run. Cross-prompt transfer is weak (a different prompt's top-2,000 covers 33.5% of the five-prompt decode selections), so treat single-prompt coverage and the 13.1 tok/s decode as optimistic for mixed traffic.

## v126: documented 106-prompt routing survey (2026-11-08)

**Run.** `build_mtp_results/2026-11-08-survey106-v126/`, binary from HEAD `ca2b708` (manifest PASS, `dirty=False`, SHA-256 `23132e12...`), the project's `tests/moe_usage_survey/run_survey.py` persistent mode: 106 built-in prompts, 128 generated tokens each, temperature 0.8, top_p 1.0, context 4096, the benchmark placement profile, and `pin_file` seeded with the single-prompt benchmark pin set (placement only; the seed and the prefill histogram are subtracted offline to recover decode-only counts). 106/106 prompts OK; 13,471 generated tokens, 13,365 routed decode positions, 3,207,600 selections, 14,856 distinct experts (96.7% of 15,360). Prefill: 3,385 positions, 812,400 selections. Two `[MEM-GUARD]` allocation blocks early (swap-out) did not fail any prompt.

**Decode-only coverage.**

| slots | % of space | mean | worst layer |
|---:|---:|---:|---:|
| 3,560 | 23.2% | 69.3% | 57.3% |
| 6,200 | 40.4% | 85.6% | 76.9% |
| 8,000 | 52.1% | 92.2% | 85.8% |
| 10,000 | 65.1% | 96.7% | 92.7% |
| 12,400 | 80.7% | 99.3% | 97.9% |

95% needs ~227 experts/layer (max 273) = **9,079 slots**, ~74 GiB of experts plus ~7 GiB dense/overhead. Prefill is more concentrated: 95% at 7,412 slots. The monotone trend across the 5-prompt (95% at ~6,160), Oct-24 artifact (~8,214) and this run (~9,079) says the single-prompt pin set is heavily overfit.

**Performance with the benchmark pin set on mixed traffic.** Decode median 5.89 tok/s (3.77-8.91), prefill median 17.0 tok/s (2.05-40.6), against 13.1 / 94 on the single benchmark prompt with its in-sample preload. This is a direct measurement of the out-of-sample cost of the current hot set, not a new placement result.

**Implication.** For ~95% coverage of diverse decode traffic, plan on ~9,100 expert slots (~81 GB total VRAM including dense/overhead), i.e. an 80 GB card or 2x48 GB; 6,200 slots is ~86%, and 3,566 is ~69%. The 13.1 tok/s decode and the 94.9% preload coverage are single-prompt, in-sample numbers. The full artifacts (config, prompts, responses, engine log, usage histograms, coverage summary) are in the run directory.

## v127: device-resident S=1 attention context, exact and ~6% faster decode (2026-11-08)

**Change.** The compressed-layer attention chain no longer round-trips its context through the host. `models/base/rope.hpp` gained `rope_yarn_table` (the host rotation's cos/sin values, shared by the forward/inverse functions); `kernels/models/dsv41_head_attention.cu` gained `dsv41_rope_apply_kernel`; `CudaManager` gained `dsv41_head_attention_device` (head attention writes the context to `d_ha_out`, the inverse RoPE runs on the device with the host table, no D2H and no stream sync) and `grouped_output_proj_ab_device` (reads that device context, only the final output is copied back). `dsv41_attention_impl` has a device-context mode; the decode graph routes `compressed_context_node` through it and `grouped_outproj_node` through the device projection, gated on the exact out-projection fast-path conditions (Q5_K/Q4_K/Q6_K A, non-BF16 B, resident binding) so an unsupported layer falls back to the host path. A per-call invalidation prevents a stale device context after a skipped/failed layer. The device path is the default; `ZEROMOE_DSV41_DEVICE_CTX=0` restores the host path (A/B switch).

**A/B (same 959-token prompt, 64 greedy tokens, 2 requests per run, 3 pairs, `build_mtp_results/2026-11-08-devctx-ab-v127/`).** Generated tokens 0/64 mismatches in every pair (and the default-on run also matches pair 1's baseline 0/64); all response texts identical; `check_full_graph_moe_run.py --full-fit` PASS for off and on.

| pair | off decode tok/s (req1 / req2) | on decode tok/s (req1 / req2) | req2 gain |
|---|---|---|---|
| 1 | 12.69 / 13.33 | 13.33 / 14.11 | +5.9% |
| 2 | 13.00 / 13.28 | 12.97 / 14.11 | +6.3% |
| 3 (default-on, no env) | 11.40 / 12.87 | 13.42 / 13.99 | +8.7% |

Mean request-2 decode is 13.16 off vs 14.07 on (+6.9%). Request 1 includes one-time decode-graph setup (same noise pattern as v124); request 2 is the steady-state signal. The gain is consistent with removing the context D2H + H2D and one stream sync (~5-6 ms of the 76 ms token). Under host contention the A/B runs used `mem_guard_poll_ms=3000` (a transient PSI spike at 118.6 GB allocation otherwise blocked the load); the production profile keeps 500.

**Provenance.** The A/B binary was the dirty snapshot of `27ffa46` plus this diff (manifest PASS, `dirty=True`, SHA-256 `002a73c2...`); the commit makes the tree clean and a clean rebuild follows. The measured on-path code is unchanged by the commit (only the env default flips).

**Follow-up attempt: device forward RoPE for Q (reverted).** The next round trip is the Q download/upload: the qkv chain leaves Q on the device, so the impl can rotate it there with the same host table and the head attention can read it directly, skipping the Q upload. The code ran but was **not exact**: on a reduced-footprint A/B (the production-footprint load kept tripping the memory guard under another session's build) 57/64 generated tokens differed, first at token 7, with one response different; the low-mem decode rate was 12.05/12.16 vs 11.38/11.28 tok/s off. The cause is the device rotation's FMA grouping differing from the host's last-bit rounding, which is enough to flip a near-tie route over 64 tokens. Reverted; the Q upload stays. A device RoPE can only be accepted with a same-input boundary trace of the rotated Q (host vs device) that is bit-identical, or with the host rotation switched to the same explicit FMA form and re-validated. The context path from the main v127 section remains the validated state (clean tree `bacb5f7`, binary manifest PASS).

**Follow-up attempt 2: device indexer top-k (reverted).** The indexer score's 333 us/call sync was the next target: a bitonic top-k kernel with the host's exact total order (score desc, index asc) keeps the selected indices on the device and feeds them to the device head attention, so the scores are never copied back. The sort itself matches `dsv4_top_k_indices` on 500 random cases offline. The runtime path still diverged: the first version left consumer layers without a selection (the pointer was per-layer; fixed by sharing it in `CudaManager` like `engine.dsv41_candidate_positions`), and after that fix request 1 matched but request 2 changed 57/64 tokens (first at 7) while the host path stayed identical. Reverted. The remaining suspect is the selected-index ordering/stream interaction (the top-k runs on `outproj_stream`, the head attention on the default stream); a per-token boundary trace of the host vs device index vector is needed before retrying. The validated state remains the context path from 8beadf5 (clean tree `8c3fba1`).
