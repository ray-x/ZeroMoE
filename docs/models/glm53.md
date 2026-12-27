# GLM 5.3 (GLM_DSA)

- **Arch / family:** `glm-dsa` → `GLM_DSA`. 78 layers, 75 routed-expert layers, absorbed MLA + DSA,
  routed MoE.
- **Model:** `/path/to/models/GLM-5.3-GGUF-align` (6 shards, UD-IQ2_M).
- **Offload store:** `/data/glm53_offload.gguf` (routed experts, first layer 3); experts also read
  from the model files (split reads across both drives).
- **Placement:** dual GPU — 5060 Ti core (dense/attention/KV/LM head) + 3090 expert vault (22 GiB
  hot set), 64 GiB DDR pool, SSD-offloaded cold experts.

## Update 2026-11-27 (3): `graph_prefill_split = "auto"` is safe but changes nothing on host A; planner decode constant calibrated

Single-host GLM, host A (RTX 3090 + RTX 5060 Ti CoreEngine, 13.01 GiB of dense weights on the 5060 Ti), 985-token prompt, `graph_prefill_chunk = 128`,
8 generated tokens (`zeromoe bench --bench-prompt`), `graph_offload_ddr_gib = 80`, model files dropped from the page cache before each run:

| graph_prefill_split | prefill 985 tokens | decode |
|---|---|---|
| 0.63 (default), 2 runs, master | 25.66, 25.69 tok/s (38.38 s, 38.34 s) | 1.16 tok/s (incl. decode-graph setup) |
| "auto" (= 0.33 here), 2 runs | 25.73, 25.59 tok/s (38.29 s, 38.50 s) | 1.16-1.17 |
| 0.63, build `d6f4b9e` (before the planner) | 25.87 tok/s | 1.31 (8-token wall, one run) |

- No difference: the prefetch ring is OFF for both ("ring + workspace need 5.54 GiB at 0.63 / 3.74 at 0.33, 1.34 GiB free": the 5060 Ti has 13 GiB of
  dense weights), and the graphs are identical (9751 nodes, 601 splits, 0.57 GiB workspace). On this single-host layout the setting has no effect.
  It could matter only where the core GPU has VRAM for the ring; the 0.63 default is right when the core GPU is the x16 card
  (balanced share ~0.66) and about 2x too high when it is the x8 card (balanced 0.34-0.36, `tools/pcie_split_bench.cu`: 0.63 takes 1.75-1.87x the
  optimum copy time). Default left at 0.63.
- Bug found and fixed (`c7f84a7`): the graph build (`ggml_glm5next_graph_build.cpp`) read the raw setting for its own compute split and treated
  anything outside (0, 1) as "no split", so "auto" (a negative sentinel) disabled it there while the ring resolved it to 0.33. The 985-token graph then
  needed 2.1+ GiB on the 5060 Ti and ran out of memory. `resolved_prefill_split()` is now the single resolver for both.
- Host-memory check (pre-existing, flaky): `prefill batch ... (host: 11.9 GiB available, 13.0 needed); declining before any allocation`
  made two default-split runs fail with the 84 GiB pool; 80 GiB plus dropping the model from the page cache avoids it.
- Planner calibration (`de63015`): decode workspace constant 1.5 GiB instead of 2.25 (peak on the 5060 Ti: 14.91 GiB used with 13.01 GiB dense, 0.34 GiB
  decode arena, ~0.29 GiB context). With 2.25 the planner refused this single-host run (15.60 GiB needed, 15.26 free).
- `--prompt` no longer exists (the native engine ignored it; only the removed EXL3 path honoured it): use `zeromoe bench --bench-prompt <file>` for a prompt run.

## Update 2026-11-27 (2): GLM-DSA decode memory planner; `--full-fit` gate passes on both hosts

`GlmDsaGraphModel::plan_decode_memory()` (`glm5next_decode_memory_needs()` in `models/glm/ggml_glm5next_graph_partial.cpp`) now reports
Fits or Insufficient instead of Unknown, and the adapter is `graph_only()` (an Insufficient plan stops startup with its reason; there is
no layered GLM-DSA decode). Floor per GPU, before any optional expert hot set (zero is valid, every expert then streams from DDR):
- core GPU: dense weights of the owned layers (+ LM head) + max(prefill graph 1.75 GiB + 0.85 MiB/token of the chunk, decode graph = 2.25 GiB
  workspace + device decode-state arena: latent KV per owned layer at `context_size` rounded up to 256, F16, plus the sparse-indexer key
  caches as an upper bound). The prompt and decode graphs are not resident together, so they do not add. The hot-set auto budget
  (`core_hot_budget_gib`) does add them, as a generous reserve; that sum is wrong as a requirement: it rejected host B's RTX 2080 Ti
  (10.78 GiB needed, 10.40 free) although the engine runs there with a hot budget of 0 and 3.385 GiB free after the graph build.
- second GPU: 1 GiB assist ring/allocator floor (+ 2.75 GiB when a prefill chunk is >= 64 tokens).

Checked on hardware at `df2a2fc`: host A split-39 config Fits (core 8.87 / 15.26 GiB, second 1.00 / 23.32); `context_size = 131072`
still Fits (14.2 GiB) and the first formula (sum) was Insufficient there at 15.98 > 15.26; the device state arena the engine logs (0.16-0.18
GiB at capacity 4096) matches the planner's 0.17 GiB KV term. Two-host split 39, 96 forced tokens: host B Fits (8.98 / 10.40 GiB),
`check_full_graph_moe_run.py --full-fit` PASS on both nodes (`memory_plan=fits`, `layered_s1_forwards=0`), 109.10 ms/token = 9.17 tok/s
(88.4% drafts). Not checked: the Insufficient path with the final formula (needs a context of ~250K tokens), the sparse-indexer term on a long
prompt (no sparse-decode log exists), a second-GPU shortfall.

**NextN acceptance gap: not established.** llama.cpp's own MTP acceptance varies with the prompt: 90.4% (75/83, compiler prompt, the "~90%"
reference), 84.9% (73/86), 88.1% (74/84), 84.9% (73/86) on three more prompts; pooled 295/339 = 87.0%
(`~/Projects/ZeroMoE-handoff/spec-refactor-2026-11-26/llamacpp-spec-ref/results-*.txt`). Ours on the 22-token cluster prompt: 87.4-89.5%
(83-85 of 95). One standard error at ~90 drafts is about 3 points, so ours sits inside llama.cpp's range. A real comparison needs the same
text on both sides.

## Update 2026-11-27: split 39 is 1.7% faster than split 40 (9.03 tok/s, forced tokens) with a larger host B pool

NextN pipeline, 96 forced tokens (`bench/glm53/cluster/forced-tokens.txt`), master `d6f4b9e` builds on both hosts (host A RTX 3090 +
RTX 5060 Ti, host B RTX 3090 + RTX 2080 Ti, 10 GbE), split k = host A runs layers [0, k). Per-host times from `[NET-NEXTN-PIPE]`
(steps 2+): host A's pass on the speculative token, host B's compute.

| split | host A pass | host B compute | ms/token | tok/s | drafts accepted | disk loads (A / B) |
|---|---|---|---|---|---|---|
| 41 | 102.8 | 86.1 | 113.77 | 8.79 | 89.5% | 0 / 0 |
| 40 (the previous config), 2 runs | 100.6 | 91.9 | 112.74, 112.58 | 8.87, 8.88 | 89.5% | 0 / 0 |
| 39, B pool 84 GiB | 97.4 | 103.1 | 116.18 | 8.61 | 91.6% | 0 / **20** (spilled) |
| **39, B pool 87 GiB**, 3 runs (2 with overrides, 1 from the new config files) | 97.4-97.6 | 92.8 | 110.99, 110.48, 110.51 | **9.01, 9.05, 9.05** | 87.4% | 0 / 0 |

- Run-to-run noise is about +-0.2 ms (split 40 twice: 112.74 / 112.58), so split 39 at 110.5-111.0 ms is a real 1.7% gain.
- Host A is the bottleneck at 40 (its pass 100.6 ms against B's 91.9); each layer moved to host B saves about 3 ms of A's pass and
  costs B about 1 ms. At 39 the hosts are nearly balanced (97.5 vs 92.8). Split 38 is untested; B's compute would rise and the
  DDR pool need with it.
- Every layer adds about 2.7 GiB to a host's DDR pool need. Host B at 39 layers needs about 87 GiB; the 84 GiB of the split-40 config
  spilled 20 experts to disk and cost ~10 ms/token (116.2 ms). Use `configs/cluster/glm53_split39_{a,b}.toml`
  (`CFG_BASE=glm53_split39 bench/glm53/cluster/run-pair.sh`): host B `graph_offload_ddr_gib = 87`, `host_ram_gb = 106`.
- The split-40 run is also the GLM two-host regression gate for the speculation refactor: 8.87 tok/s, no layered calls, predictions
  equal the forced list in 94 of 96 positions. `check_full_graph_moe_run.py --full-fit` still FAILS for GLM because the adapter has no
  decode memory planner (`memory_plan=unknown`); the runs themselves are clean (`layered_s1_forwards=0`).

## Update 2026-11-26: NextN (MTP) pipelined decode, 8.6-8.9 tok/s (forced tokens) on two hosts

Same hosts and split as below (host A RTX 3090 + RTX 5060 Ti, layers 0-39; host B RTX 3090 + RTX 2080 Ti, layers 40-77
+ LM head), GLM-5.3 UD-IQ2_M, 22-token prompt, commit 6cde67d on both hosts.

| run | drafts accepted | ms/token | tok/s steady | decode wall |
|---|---|---|---|---|
| plain, 96 forced tokens | - | 201.0 | 5.0 | - |
| NextN pipeline, 96 forced tokens (older token list) | 75.8% | 129.4 | 7.73 | 7.03 |
| NextN pipeline, 160 free-running tokens (one sample) | 87.4% | 119.1 | 8.40 | 7.90 |
| NextN pipeline, 96 forced tokens `bench/glm53/cluster/forced-tokens.txt`, 0215618 and the shared-loop branch, 4 runs | 87.4-89.5% | 112.8-116.0 | **8.62-8.87** | 7.75-7.98 |
| NextN pipeline, 160 free-running tokens, 6cde67d / 0215618 / shared loop re-runs | 77.4-81.8% | 125.6-130.2 | 7.68-7.96 | 7.27-7.52 |

- **Free-running rates depend on the text** (re-measured 2026-11-26): token 17 of this prompt is a near-tie that
  flips between runs (785 / 40 / 154842 / 565 seen), and each continuation has a different draft acceptance. The 8.40
  sample took the 785 branch; re-running the same 6cde67d binaries gave 7.68. `forced-tokens.txt` is the first 96
  tokens of that 8.40 text, so compare builds with forced tokens. Logs:
  `build_mtp_results/2026-11-26-spec-refactor-glm53-two-host-gate/`.
- **NextN block as a graph** (`models/glm/ggml_glm5next_graph_nextn.cpp`, host B, `spec_type = "draft-mtp"`):
  llama.cpp 8baabd53b `graph_mtp` op for op. Each token at position p is paired with the trunk's hidden state of
  p - 1 *after* `output_norm` (the old layered path fed the pre-norm state to `hnorm`, a likely cause of its 58%), the
  block keeps its own F16 KV cache, the dense weights sit on the CoreEngine GPU (bound to the dense arena where it
  holds them), and the 256 Q2_K/Q3_K experts (3.26 GiB) run on host B's CPU. 4.3 ms per draft (old path 132-185 ms).
  The graph is rebuilt for every call: running one cgraph through the scheduler a second time faulted on the GPU.
  Host B needs a model folder with `token_embd.weight` (`/llm/models/GLM-5.3-UD-IQ2_M`).
- **Pipeline** (`core/cluster_range_net.cpp`, automatic when the worker returns a draft): the draft rides in the
  result's carry (4 bytes). While host B computes position p, host A computes its layers for the draft of p + 1; on a
  hit that boundary goes out at once, on a miss host A rewinds its decode position
  (`glm5next_full_graph_decode_rewind`; the KV rows are overwritten) and recomputes p + 1. Per token = host A's pass
  (~103 ms) + one more host-A pass per miss; the wait for host B is ~2 ms.
- **Output:** host B only ever computes kept tokens; with forced tokens its predictions equal the reference 87/96
  (plain build 88/96, the usual near-tie flips); the free-running text is coherent.
- **Speculator choice: MTP stays** (`docs/experiments/glm53-speculators.md`). Next-token acceptance in llama.cpp over
  four prompts: MTP 87.0%, DSpark Q8_0 86.2%; DFlash2 Q8_0 88.1% on one prompt. DSpark and DFlash2 need 1.4-2.5 GB of
  VRAM against MTP's ~0.3 GB, and in this two-stage pipeline only the next-token guess counts (a block draft pays
  only through batched verification, ~1.8x per extra token here).

## Update 2026-11-25 (2): two hosts at 4.8 tok/s with long prompts; what each overlap attempt gave

Two hosts, split 40 (host A RTX 3090 + RTX 5060 Ti, 6-core W-2235; host B RTX 3090 + RTX 2080 Ti, 10-core W-2255;
10 GbE), GLM-5.3 UD-IQ2_M, 22-token prompt, 96 decode tokens forced from one reference run, `--threads 10` on host B.

| change (cumulative) | A ms | B ms | tok/s |
|---|---|---|---|
| hot set on the 3090 only | 145 | 153 | 3.35 |
| + auto hot sets on all four GPUs | 131 | 148 | 3.6 |
| + CPU / GPU-assist split by measured per-expert cost (eb6b6ef) | 107 | 102 | 4.8 |
| + prefill chunks of 63 and VRAM reserves for them (long prompts work) | 110.5 | 104.7 | 4.6 |
| + phase cache on both CoreEngine GPUs, pilot N+1 prefetch on host A | 105.2 | 103.0 | **4.8** |
| + cluster nodes spin-wait their OpenMP threads (automatic; 43534c7) | 104.6 | 97.9 | **4.9** |

- **CPU kernel.** ggml's IQ2_XXS / IQ3_XXS dot products already have AVX-512 paths (patches 0009, 0017). A standalone
  bench of one expert FFN (gate/up IQ2_XXS 6144x2048, down IQ3_XXS) reads 18-21 GB/s on host A's 6 cores (DRAM 64 GB/s)
  and 30-33 GB/s on host B's 10 cores (DRAM 86 GB/s); it is bound by the 256-entry grid lookups (no VBMI on Cascade Lake).
  In decode the lane costs 0.44-0.67 ms per expert against 0.37-0.58 ms in the bench.
- **GPU assist was the real loss:** the old fixed split gave the first half of the cold experts to the x8 CoreEngine
  link; the lane waited ~50 ms/token. Raw pinned H2D: 12.3 GB/s on each 3090 (0.92 ms per 11.3 MB expert), 6.2-6.9 GB/s
  on the 5060 Ti / 2080 Ti. In the lane an assist expert costs 1.6-2.8 ms, so the balanced split gives it ~8%.
- **Pilot N+1 prefetch** (`graph_pilot_copy`, stage K=2, pinned slots only): pilot precision by rank 84-95% / 65-82% /
  45-66%. It moves 17-18% of routes to the 3090 and lowers the CPU share from ~39% to ~24%. It helps host A (110.5 ->
  ~105 ms) and costs host B (104.7 -> 114.5 ms), whose CPU is faster than the copy round trip. Copying unpinned experts
  through a CPU bounce buffer, or K=3, made both hosts slower (3.3-3.9 tok/s).
- **Removed experiments** (all levers with numbers: `docs/experiments/glm53-two-host-levers.md`; code on branch
  `experiment/glm53-two-host-levers`, tag `archive/glm53-two-host-full-2026-11-26`; all measured slower than plain
  decode and were dropped before the merge):
  - *Expert helper* (both hosts split each layer's cold experts over the 10 GbE link): 4.4-4.7 tok/s at a 0.5 usage
    share; the peer computes ~3 experts per request in 1.6-2.0 ms (0.8 ms/expert vs 0.37 ms in a bench) plus ~0.5 ms
    of link and wake-up, so the owner still blocks ~1.2 ms. With OpenMP spin-waiting it drops to 4.2 tok/s (host A's
    idle lane threads spin on the cores the helper computes on).
  - *RDMA transport for the helper* (RoCE v1 on the ConnectX MT26448 ports, `rdma-core` 66, ibverbs RC queue pairs):
    143.6 us per 24 KB round trip (`ibv_rc_pingpong` 131.6 us, 8 us at 64 B) against 191.5 us for TCP. The helper
    over RDMA ran at 3.6 tok/s: peer compute (2.2-3.2 ms per request) dominates, the link does not.
  - *2-token decode steps* (decode graph, CPU lane and GPU assist at S = 2): 361 ms per step = 1.80x a 1-token step,
    88/96 predictions equal to 1-token decode.
  - *NextN drafting on host B* (layered `glm_mtp_forward` after each step): 58.3% acceptance on forced tokens,
    132-185 ms per draft.
  - *Full MTP verify loop* ([token, draft] as one 2-token step, accept/reject on host B): 67.2% accepted,
    1.67 tokens/step, 3.62 tok/s against 5.0 plain. MTP could only pay with an in-graph NextN block (~5 ms) and a
    2-token step well below 1.8x: best case (361 + 5) / 1.9 = 193 ms/token, ~3.5%.
  - *MTP acceptance (reference):* llama.cpp 8baabd53b (`llama-server --spec-type draft-mtp --spec-draft-n-max 1`),
    held-out compiler prompt, greedy, 160 tokens: 90.4% (75/83), 1.90 tokens per verify step.
- **Usage profile:** `.zeromoe_usage_glm53_ud_iq2m` came from ~59 decode tokens; the VRAM share falls from ~61% at token
  16 to ~53% at token 96. A profile recorded with the (now working) route tap over 6 prompts x 512 greedy tokens lost on a
  held-out prompt (4.2 vs 4.6 tok/s, VRAM share 41% vs 49%): greedy generations loop (54-82 unique tokens in the last
  100), which skews the counts. The configs keep the original profile.
- **Grid gather:** an IQ2_XXS dot that fetches the 8 grid entries of 64 weights with one AVX-512 `vpgatherqq` is
  bit-identical but 2.7x slower than the scalar loads (1.44 vs 3.87 GB/s per core on a W-2235).

## Update 2026-11-25: auto-sized hot sets on both GPUs, decode placement line

Two hosts, split 40 (host A RTX 3090 + RTX 5060 Ti, host B RTX 3090 + RTX 2080 Ti, 10 GbE), GLM-5.3 UD-IQ2_M,
22-token prompt, 96 decode tokens teacher-forced from the previous run (`bench/glm53/cluster/run-pair.sh`).

- The CoreEngine GPU (5060 Ti / 2080 Ti) held no experts: GLM's legacy VRAM pin preload never runs under the graph,
  so its cache slots stayed empty. The graph now owns a hot set there (`graph_core_hot_gib`, default auto = free VRAM
  - dense weights - 2.25 GiB): 6.26 GiB / 539 experts on the 5060 Ti, 1.60 GiB / 138 on the 2080 Ti. The second-GPU
  hot set (`graph_gpu1_hot_gib`) is also auto for GLM when unset (free VRAM - 1 GiB: 21.85 GiB on a 3090); an
  explicit 0 disables either. The cluster configs no longer set sizes.
- Decode 3.35 -> 3.6 tok/s end to end (host A 145 -> 131 ms/token; host B 153 -> 148 ms with `--threads 10`, its
  core count). 88 of 96 teacher-forced predictions match the previous placement (CPU/GPU rounding on near-ties).
  0 disk loads on both hosts; VRAM peaks 14.7/16.7 GB (5060 Ti) and 9.1/11.3 GB (2080 Ti).
- New `[GLM5NEXT-PLACEMENT]` line (every 16 decode tokens, cumulative from token 2): over 96 tokens host A serves
  54.8% of its 296 routed experts per token from VRAM, 24.3% by GPU assist (copied from DDR each token) and 21.0% on
  the CPU lane; host B 49.1% / 25.5% / 25.4% of 304. The VRAM share falls during decode (A 63% at token 16), so the
  usage-profile hot set fits the prompt better than the continuation.
- Single-host GLM now also gets the auto CoreEngine hot set (its config still sets `graph_gpu1_hot_gib = 22`);
  not re-measured.

## Update 2026-11-24: recipe in the config, GPU roles honoured again, two hosts 3.8 tok/s

**The October recipe no longer applied.** Its `ZEROMOE_GLM5NEXT_*` / `ZEROMOE_GLM_DSA_*` variables were removed from
the code when the settings moved to the config file and `--graph-*` arguments, so a run with the old recipe used
defaults (no hot set, no CPU lane, no pilot) and decoded at 0.83 tok/s. Mapping (root keys of the TOML, before
`[[gpus]]`):

| old variable | config key | note |
|---|---|---|
| `ZEROMOE_GLM5NEXT_GPU1_HOT_GIB=22` | `graph_gpu1_hot_gib = 22` | default 0 = no hot set (not sized automatically yet) |
| `ZEROMOE_GLM_DSA_CPU_LANE=1` | `graph_dsa_cpu_lane = true` | default off |
| `ZEROMOE_GLM5NEXT_PILOT_STAGE=3` / `_PILOT_PREFETCH=3` | `graph_pilot_stage = 3` / `graph_pilot_prefetch = 3` | default 0 |
| `ZEROMOE_GLM5NEXT_ASSIST_DEVICE=0` / `ASSIST2_DEVICE=1` | `graph_assist_device` / `graph_assist2_device` | auto (-1) picks the same: 1.48 vs 1.45 tok/s |
| `ZEROMOE_GLM5NEXT_ALLOC_FLOOR_MIB=768` | `graph_alloc_floor_mib = 768` | |
| `ZEROMOE_DENSE_SCRATCH_RESERVE_MB=768` | `graph_dense_scratch_reserve_mb = 768` | |
| `OFFLOAD_DDR_GIB`, `GLM_OFFLOAD_ASYNC`, `GLM_PILOT_COPY`, `GLM_ASSIST2_SLOTS` | `graph_offload_ddr_gib`, `graph_offload_async`, `graph_pilot_copy`, `graph_gpu_assist2_slots` | |
| `ZEROMOE_GLM5NEXT_MODEL_DIRECT=1` | none | retired in 6c5ef51 ("no decode gain measured") |

**GPU roles were ignored** (fixed in `00cd091`): f6afead dropped the loop that maps the TOML's `dense`/`dense+moe`
GPU to the CoreEngine, so the 3090 became the core and the 22 GiB hot set went to the 16 GB 5060 Ti; its upload
failed and the decode graph could not be built (`build_ffn failed at layer=6`).

Single host A (RTX 3090 + RTX 5060 Ti), 22-token prompt, 80 tokens, `Rates:` decode:

| run | tok/s |
|---|---:|
| October recipe as environment variables (ignored) | 0.83 |
| recipe in the TOML + role fix, 64 GiB pool | 1.45 |
| same, 84 GiB pool (92 GiB trips the memory guard) | 1.72 |
| + rebuilt offload store on the second drive (`graph_offload_store`, split reads), 2 runs | **1.86 / 1.86** (first-to-last 1.97 / 1.97, identical tokens) |
| October baseline (64 GiB pool + the old store) | 1.88-1.96 (first-to-last 2.00-2.09) |

The store: `gguf_tool offload <model dir> /data/glm53_offload.gguf --usage-file .zeromoe_usage_glm53_ud_iq2m
--prefill-usage-file .zeromoe_usage_glm53_ud_iq2m_prefill --count 4800 --layers 3-77` writes the 4,800 coldest
experts (64-65 per layer, 0% of the profile's decode hits; 51.08 GiB, compact, `--verify` PASS 4800/4800). The
22 GiB hot set + 84 GiB pool hold about 9,960 experts, nearly every expert the profile has seen, so decode misses
are the never-seen tail: 3,077 of 3,682 loads were served from the store across both drives (6.2 ms per load,
7.7 without). The old `/data/glm53_mirror_mid` was a sparse partial clone (`gguf_tool mirror-subset`: full apparent
size, holes elsewhere, no GGUF headers) of 1,246 mid-ranked experts; it was deleted.

**Two hosts** (`bench/glm53/cluster/run-pair.sh`, `configs/cluster/glm53_split40_{a,b}.toml`): host A layers 0-39 +
embedding, host B (RTX 3090 + RTX 2080 Ti, SATA SSD) layers 40-77 + LM head; host B's folder holds shards 00001,
00004-00006 and a 0.54 GB GGUF with `output.weight`/`output_norm.weight`. Each host: 84 GiB pool + 22 GiB hot set
holds all its experts, so decode reads nothing from disk. Decode **3.7-3.8 tok/s** end to end (A 127-135 ms + B
132-138 ms + link 0.3 ms per token, `bc16942`). Predictions with tokens forced to the single-host hot-set run:
29/32 (the three others have top-2 margins 0.26-0.94; the split changes which experts run on CPU vs GPU, and the
two single-host placements also differ). Logit-level parity across placements is not measured yet.
Evidence: `build_mtp_results/2026-11-24-glm53-two-host/`.

## Started from the model path (2026-12-27)

`zeromoe --model /path/to/GLM-5.3-GGUF-align` sets itself up: dense layers on the faster GPU, the most used experts in the VRAM of both, a RAM pool that
leaves 24 GiB free, and the rest read from the drive one layer ahead. On the same 80 tokens the same placement with a batch of 63 decodes as fast as the recipe
below (1.66 tok/s each, host A). The setup uses batches of 512 instead, which costs some of that (1.3-1.7 tok/s expected, not timed) but reads a
1,430-token prompt in two minutes. Numbers and logs: `configs/bench/perf-baselines.md`, "GLM 5.3 (the full model) from its model path".

- **The recipe reads long prompts one token at a time.** Its batch defaults to 63 and batching starts at 64: add `graph_prefill_chunk = 128` or `-ub 512`.
- **The recipe needs its script.** Without `--graph-offload-usage-file` it starts with no experts in VRAM (1.01 tok/s).
- **Fastest on one machine:** the store of cold experts on a second NVMe drive (`--graph-offload-store`, split reads; 1.86 against 1.72 tok/s on 2026-11-24).
  It is a 51 GiB file, so the automatic setup does not create or look for it.
- `graph_pilot_copy = true` could hang or use a stale expert until the fix of 2026-12-27 (`models/graph/copy_pool.hpp`).

## Canonical recipe

```bash
systemd-run --user --scope -p MemorySwapMax=0 \
  env GLM_MODEL=/path/to/models/GLM-5.3-GGUF-align GLM_MIRROR=/data/glm53_mirror_mid \
  bench/glm53/run_ab.sh baseline
```

The recipe is in `configs/bench/glm53/glm53_dsa_core5060_retarget.toml`; `run_ab.sh <tag> key=value` overrides
one setting as `--graph-<key> <value>`. Two hosts: `bench/glm53/cluster/run-pair.sh` (see the update above).

## Frozen baseline

| Metric | Value |
|---|---|
| Decode (band) | **1.8 – 2.4 tok/s** (measured 2.14–2.17; doc 2.00–2.09) |
| Prefill (22 tokens) | 0.8 tok/s (startup-dominated) |
| Peak RSS | ~90 GiB (64 GiB pool run) |

## Tricks applied (why)

- **Page-reusing eviction (`ZEROMOE_OFFLOAD_RETARGET`, default on)**: `mremap(MREMAP_DONTUNMAP)`
  hands an evicted expert's populated pages to the incoming expert instead of
  `madvise(DONTNEED)` + refault — the single biggest win on this file (+17-19 %,
  `docs/offload-retarget.md`).
- **CPU lane** (`ZEROMOE_GLM_DSA_CPU_LANE=1`) runs cold experts concurrently with GPU work; needs
  the host-node hook.
- **Graph LM head** removes a ~50 ms/token CPU round-trip.

## Gotchas

- Requires the host-node hook; without it the lane is silently disabled and decode drops ~3×.
- `ZEROMOE_GLM5NEXT_GPU1_HOT_GIB=22` is the ceiling (23 GiB does not fit).
- Benign teardown crash (`CUDA error: driver shutting down`) after metrics print — pre-existing.
