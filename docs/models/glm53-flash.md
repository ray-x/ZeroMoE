# GLM 5.3 Flash (GLM5NEXT)

- **Arch / family:** `glm5next` → `GLM5NEXT`. 45 trunk layers (34 KDA + 11 DSA), dense FFN layers
  0-2, MoE layers 3-44 (42) × 288 experts, top-8 + shared expert, `hc_mult=4`.
- **Model:** `/path/to/models/GLM-5.3-Flash/GLM-5.3-Flash-AJ-IQ2_XXS-00001-of-00002.gguf` (+ shard 2).
- **Placement (whole-layer):** attention/HC/router/shared/head on the 3090; routed experts of
  layers 3-10 in VRAM, layers 11-44 on CPU (`cpu_affinity_layers = [11..44]`).

## Starting without a config

`zeromoe --model <file>` is enough (RTX 3090 + RTX 5060 Ti, both PCIe 3.0, 6-core CPU, one run each on 2026-12-26). AJ-IQ2_XXS, prompt of about 1,440 tokens, 128 forced tokens.

| Setup | Prompt tok/s | Decode tok/s | Lowest free VRAM, 3090 / 5060 Ti |
|---|---|---|---|
| model path only | 260-267 | 12.7-13.1 | 1,680 / 2,055 MiB |
| model path + `--spec-type draft-mtp --spec-draft-model GLM-5.3-Flash-MTP-Q4_K.gguf --spec-draft-n-max 2` | 127 (now 271, see below) | 16.5 (own text, not forced) | 1,780 / 2,695 MiB |
| `configs/glm53-flash.toml` | 63 | 13.4-13.5 | 2,762 / 87 MiB |

**Room for the prompt (2026-12-27).** With two GPUs, GLM copies the next layer's experts ahead during a prompt. That needs 4.05 GiB free on the RTX
3090 for a batch of 2,048 tokens; the plan left 3.40 GiB, so every prompt above about 1,590 tokens, and any prompt with a draft model, ran without it.
The plan now keeps 0.8 GB more free (1.0 GB with a draft). One run each, the same tokens within each block:

| Run | Prompt tok/s | First token after | Decode tok/s |
|---|---|---|---|
| 4,503-token prompt, before / now | 156.6 / **261.2** | 29.3 s / **17.8 s** | 13.45 / 13.48 |
| 1,440 tokens, no draft, before / now | 267 / 267 | 5.8 s / 5.8 s | 12.98-13.11 / 12.87 |
| 1,440 tokens, MTP draft (3 tokens), experts on the CPU (automatic), before / now | 127.9 / **271.4** | 17.3 s / **11.3 s** | 15.03 / 15.00 |
| the same, draft experts on the GPU (`--no-spec-draft-cpu-moe`), before / now | did not start / 264.1 | - / 8.4 s | - / 14.50 |
| the same, draft on the RTX 5060 Ti (`--spec-draft-device 1`), before | 126.1 | 18.7 s | 14.82 |

The draft reads the prompt one token at a time, so its experts on the CPU cost 2.9 s for this prompt and pay back after about 1,300 tokens of reply.

`--moe-cache-cpu-share` (100 forced tokens): the automatic split gives 13.0 tok/s, all on the CPU 10.3, as many copies as possible 10.4.

The profile leaves little room on the second GPU because it does not set `prefill_batch_tokens = 2048`, which the automatic setup does.

## Starter config: offload mode (2026-12-26)

`configs/glm53-flash.toml` keeps the most used experts of every layer in VRAM and all others in a RAM pool (about 80 GiB). Set `model_path` and
run it from the repository root. A second visible GPU is used for more hot experts. RTX 3090 alone, AJ-IQ2_XXS, one run each:

| Setup | 29-token prompt: decode | 2,947-token prompt: prefill |
|---|---|---|
| Whole-layer placement (the earlier starter) | 8.97 tok/s | graph declined even at 64 tokens; fell to the layered path, run stopped |
| Offload, automatic expert cache (14.0 GiB) | 14.42 tok/s | about 27 tok/s (304-token batches) |
| Offload, `moe_cache_gb = 13.4` | 14.03 tok/s | 57.6 tok/s (2048-token batches) |
| **The same with `graph_prefill_op_offload = true` (shipped)** | **14.20 tok/s** | **197 tok/s** |

With the RTX 5060 Ti as well: 16.62 tok/s decode on the short prompt (measured before `graph_prefill_op_offload` was set).
`graph_offload_model` is no longer needed: the pool reads the files of the loaded model unless the key is set.

## Whole-layer recipe (regression gate)

```bash
echo "<prompt>" | CUDA_VISIBLE_DEVICES=0 \
  scripts/run_capped.sh -- ./build/zeromoe --threads 6 \
  --config configs/bench/glm53flash_AJ_IQ2XXS_wholelayer8_cpu.toml --temp 0 --predict 150 --force-start
```

The registered GLM5Next graph is the default CUDA path; there is no layered-path environment switch.
Prefill graph batches default to 2048 tokens. Set llama.cpp-compatible `-ub/--ubatch-size N` or TOML
`prefill_batch_tokens = N` to choose a different batch limit.

## Frozen baseline

Current (2026-11-01, dual GPU, graph-native MTP): **14.38 tok/s** decode on the 18 held-out coding prompts with
`configs/bench/glm53flash_mtp_offload_pool.toml`, against 13.37-13.49 tok/s for plain decode on the same prompts; the record and its
config are in `configs/bench/perf-baselines.md`. The older single-3090 band below is kept for reference.

| Metric | Value |
|---|---|
| Decode (band, single 3090, 2026-09-30) | **6.5 – 8.5 tok/s** (measured 7.5–7.6; doc 7.26) |
| Prefill | 0.5 tok/s (29 tokens; dominated by startup) |

## Tricks applied (why)

- **Fused hyper-connection ops** are the default (graph ~6.1k nodes vs ~31k unfused) — this is the
  single biggest decode win on this file (`docs/GLM5.3-Flash-baseline.md` §3.4).
- **LM head inside the graph** removes a ~48 ms/token CPU round-trip.

## Gotchas

- `host_ram_gb=106` needs `106 + 21.5 = 127.5 GiB` of `MemAvailable`; on a 125 GiB box preflight
  refuses, so run under `run_capped.sh` with .
- `moe_cache_gb` on the GPU: `> 0` is that size in GB, `0` (or unset) grows the cache to fill the VRAM left after the
  dense arena, KV/state and graph workspace (the 3090 gets ~15.0 GB at context 4096; the log line
  `[GPU] moe_cache_gb=0 (auto)` shows the arithmetic), `< 0` disables it. 16 GB does not fit: prefill and the decode state
  arena are declined.
- `graph_alloc_floor_mib = 512` (root TOML) is required for the GSQ-RCO profile or the dense arena
  refuses and decode silently falls back to legacy. The old
  `ZEROMOE_GLM5NEXT_ALLOC_FLOOR_MIB` env alias is not wired to the settings resolver on current
  master. The GSQ-RCO dense arena is 9.02 GB, so with the 12.4 GB 3090 cache only ~1.9 GiB is free
  after the prompt graph — just below the 2 GiB default floor.
- A fresh binary's first run spends ~67 s in CUDA JIT (sm_75 PTX on sm_86); warm it once.

## GSQ-RCO 3.0-bit (117 GB, Q2_K/Q3_K/Q4_K experts), offload-pool mode (2026-10-29)

`GLM-5.3-Flash-GSQ-RCO-3.0bit.gguf` does not fit the whole-layer placement (91 GiB of experts), so it runs in offload-pool
mode: experts live in a DDR pool read from the model file, hot ones in VRAM, the CPU lane computes the cold ones.

### Which model file the numbers are for

The GSQ-RCO file is larger and heavier per token than the AJ IQ2_XXS file used by the older baselines on this page:

| | AJ IQ2_XXS (older baselines) | GSQ-RCO 3.0-bit (this section) |
|---|---|---|
| file size | 81.35 GiB (87.35 GB, 2 shards), **2.230 bpw** | 109.41 GiB (117.48 GB, 1 file), **3.000 bpw** |
| routed experts | IQ2_XXS 91.0% of params + IQ2_S 6.2% (8 layers: down IQ2_S), ~6.6 MB/expert | Q2_K 83.3% (layers 9-44, 2.625 bpw), Q3_K 6.9% (layers 6-8), Q4_K 6.9% (layers 3-5) |
| non-expert tensors (attention, shared experts, embedding, head) | Q6_K 8.63 B params; dense arena ~6.8 GiB | Q8_0 8.43 B params; dense arena ~9.0 GiB (8.6 GiB uploaded) |
| expert bytes | 79.7 GB | 107.2 GB (1.345x; the whole file is also 1.345x) |
| fits whole-layer on the 3090 + CPU | yes | no, offload pool needed (cold set ~88 GiB) |
| decode, 3090 + 5060 Ti (this box) | 70.1 ms/token = 14.3 tok/s (2026-10-15, perf-baselines.md) | 70.5-71.1 ms/token = 14.1-14.2 tok/s |

So the larger quant reaches the same speed as the AJ file: the CPU kernels for IQ2_XXS are the AVX-512 ones from the patch series
(0009), while Q2_K runs ggml's stock AVX2 dot, so a Q2_K-specific kernel is the remaining headroom. Output quality of the two
files is not equivalent (teacher-forced top-1 agreement 77%, mean KL 0.35, see the handoff doc): they are different models.

### Performance test: config and procedure

- Config: `configs/bench/glm53flash_gsqrco_offload_pool.toml` (copy of the run config; `graph_offload_first_layer = 3`,
  `graph_offload_ddr_gib = 88`, `host_ram_gb = 16`, one `[[gpus]]` entry for the 3090 with `moe_cache_gb = 12.4` so the dense arena
  fits, `vram_cache_full_layer_prefix = 0`, no GPU assist, `ram_pinned_budget_gb = 16`).
- Launcher: `bench/glm_gsqrco_pool.sh TAG [POOL_GIB] [prompt]` from the repo root. It waits for a quiet box, sets
  `CUDA_VISIBLE_DEVICES`, writes the root TOML keys `graph_gpu1_hot_gib` from `GPU1_HOT_GIB` (14.2 on a 16 GB
  5060 Ti; 9.0 on an 11 GB 2080 Ti; `CVD=0` runs the 3090 alone) and `graph_alloc_floor_mib = 512`, then sets
  the engine thread limit (`--threads`, launcher variable `CPUT`, default 10; or `omp_max_threads` in the config): decode CPU lane = that value, prefill = min(that, 6); runs under `scripts/run_capped.sh --limit-gb 118`, watches MemAvailable at 1 Hz
  (stops the engine below 6 GiB) and prints the steady decode rate and the lane breakdown. `CVD=0` runs the 3090 alone.
  The old `ZEROMOE_GLM5NEXT_GPU1_HOT_GIB` / `ZEROMOE_GLM5NEXT_ALLOC_FLOOR_MIB` env aliases are not wired on
  current master; the generated TOML is authoritative.
- Run: `--temp 0 --predict 100 --force-start`, prompt "Write a Python function that checks whether a string is a palindrome,
  and explain it.", `--graph-offload-usage-file docs/ssd-offload/data/glm53flash_usage_combined_old_plus_survey5.txt`
  (the same file is the pin ranking in the toml; prefill ranking `glm53flash_survey5_usage_prefill.txt`).
- Measurement: steady decode = mean of the engine's `FULL-DECODE-TIME` for tokens 21-99 (the first tokens include graph build);
  the lane's `wait`/`compute` come from the `[GLM5NEXT-LANE] tokens=96` line; `misses=0` confirms the pool holds the cold set.
- Code: master after `662353b` (GLM decode lane 10 threads, prefill threads independent; the dense host copies are kept, see the
  warning below). Built from a clean tree with ggml patches 0001-0017 (+ host-node 0001-0003) on llama.cpp `8baabd53b`.
- Seeding the pool takes ~4 min from the SATA SSD and prefill of 23 tokens ~65 s on the first request (cold experts read
  from the pool through the layered prefill); both are excluded from the decode figures.

Recipe summary:

```toml
graph_offload_first_layer = 3
graph_offload_model = "/path/to/GLM-5.3-Flash-GSQ-RCO-3.0bit.gguf"
graph_offload_ddr_gib = 88      # the cold set is ~88 GiB; 80 leaves ~2 SSD misses/token (190 ms/token)
```

| Config (pool 88 GiB, 0 misses) | ms/token | tok/s |
|---|---|---|
| 3090 only, 6 decode threads | 93.8 | 10.7 |
| 3090 + 5060 Ti (14.2 GiB hot), 6 threads | 76.9 | 13.0 |
| same, 10 decode threads (new default) | 70.5-71.1 | **14.1-14.2** |
| same, K-quant GPU assist (1 slot) | 90.7 | 11.0 (worse: leave assist off with the 3090 + 5060 Ti) |
| 3090 only, pool 80 (2 misses/token, 70 ms of SSD wait) | 190 | 5.3; with K-quant assist 5.8 |

Lane at 14.2 tok/s: wait 21 ms + CPU cold-expert compute 39 ms per token. Measured with the box partly loaded (load 12-14 from
other jobs), so these are slight underestimates.

Changes behind these numbers: decode CPU lane defaults to 10 threads (was 6); the prefill graph's thread count is capped at 6
(10 prefill threads grew host memory by ~16 GiB right after pool seeding and tripped the memory watchdog). Since the environment-surface cleanup of
2026-10-30 both counts come from the shared thread limit (`--threads` or `omp_max_threads`: decode = that value, prefill = min(that, 6)); the `ZEROMOE_GLM5NEXT_CPU_THREADS` and
`ZEROMOE_GLM5NEXT_PREFILL_CPU_THREADS` variables no longer exist; the early-ready lane names
the cause (layer, call, input hidden state, weights) before aborting on a non-finite router weight.

### Is a coding-specific ranking better? (2026-11-01, held out)

54 coding prompts (python, js/ts, c/c++, go, sql, bash, html, css, git, debugging, ...; `tests/moe_usage_survey/prompts`, 96 decode
tokens each, plain decode, `graph_usage_record_file`) train a ranking; 18 other coding prompts (every 4th) test it.
`bench/ranking_coverage.py` reports the share of the test routes outside the hot set (global_topn, floor 1/layer):

| ranking | cold, 3,575 hot experts | cold, 4,300 hot experts |
|---|---|---|
| shipped (base + 100 mixed-prompt decode survey) | 44.1% | 37.7% |
| coding train set only | 43.8% | 37.5% |
| shipped + coding train set | 43.3% | 37.0% |
| prefill survey (prefill routing) | 57.4% | 51.4% |

A task-specific ranking gains under one point: GLM-5.3-Flash routing is flat (256 experts, top 8), so the hot set size is what matters,
about 1.4 points of cold routes per GiB of resident experts (3,575 -> 4,300 experts is ~4.5 GiB).
Do not rank from prefill routing for decode.

### Ranking matched to this model file (2026-10-30, in-sample)

The shipped usage ranking was collected on the AJ IQ2_XXS file; GSQ-RCO routes differently (77% top-1 agreement), so the hot sets
(3090: `pin_file`; 5060 Ti: `--graph-offload-usage-file`) are mismatched. A 6-prompt pilot survey on this file
(`docs/ssd-offload/data/glm53flash_gsqrco_pilot6_usage_decode.txt`, prompts `bench/data_glm_gsqrco_pilot6_prompts.txt`, recorded with
`graph_usage_record_file`) shows the effect on **those same prompts** (3090 + 5060 Ti, 3122 hot experts, pool 88, 550 decode tokens):

| ranking | cold routes (offline) | steady decode (engine) |
|---|---|---|
| shipped (AJ-derived) | 54.1% (engine measured 52%) | 70.8 ms = 14.13 tok/s |
| shipped + pilot counts (`bench/make_mix_ranking.py`) | 41.0% | **63.1 ms = 15.84 tok/s** (+11%) |
| pilot only (offline only, not run) | 37.1% | predicted ~58 ms |

**This is in-sample and must not be quoted as a general gain**: the ranking comes from the prompts it is tested on. Offline,
3090-alone cold routes go 74.2% -> 63.2% the same way. The real gain on unseen prompts needs a held-out survey (the 2026-10-14
AJ refit gave +2-3 tok/s on held-out prompts); `bench/make_survey_sets.py` builds a stratified train/test split of the 100
survey prompts for that. Output text changes slightly with the ranking (different experts run on GPU vs CPU), as with any
placement change. Run: `GLM_RANKING=<file> bench/glm_gsqrco_pool.sh ...`.

**Full-graph prefill is the default for GLM** (like every other family; the opt-in variable `ZEROMOE_GLM5NEXT_FULL_GRAPH_PREFILL` was removed 2026-10-30; MTP is the only opt-out). On this file at pool 88: 20-104 token prompts prefill in
0.7-3.6 s (20-31 tok/s) instead of ~46 s for 20 tokens on the layered path; 6 consecutive prompts in one session all decode on the
graph path (`graph_prefill_runs=6`). Validation of the new default is listed in the handoff (section 3.1b and the status block); long prompts are covered there.

### 3090 + 2080 Ti (11 GB), 2026-11-09

- Decode: **68.1 ms = 14.69 tok/s** steady (STATS 14.77; p50 68.6, p95 73.9; best token 48.9 ms = 20.4 tok/s),
  prefill 22.77 tok/s on 23 tokens, pool 88, 10 threads, `ee7001d` dirty + CUDA `86;75`.
- Placement: 1,126 hot experts / 9.00 GiB on the 2080 Ti; 1,397 slots / 12.4 GB on the 3090; cold routes 54.9%.
- The GPU1-hot overlap lane was broken by a C++20 aggregate-initialization bug:
  `make_unique<EarlyReadyLane>(layer)` wrote the layer number into `magic` (the first member), so the
  scheduler bridge rejected every lane and the marker fallback aborted. Fixed by default-constructing the
  lane (`models/graph/early_ready_graph_builder.hpp`). The lane now runs with no abort, but on this
  placement it is **slower**: 67.0 ms = 14.92 tok/s versus 62.7 ms = 15.96 tok/s with the synchronous
  lane (lane wait 3.8 + compute 6.4 ms/token; the extra fork/handoff/merge outweighs the overlap). This
  profile keeps `graph_lane_with_gpu1 = false`.
- 6-prompt A/B on the same prompts the ranking was built from: shipped ranking **69.1 ms = 14.47 tok/s**;
  pilot6 GSQ ranking **62.7 ms = 15.96 tok/s** (+10.3%, per-request gains on all six). **In-sample**, not a
  held-out gain; the best token was 48.3 ms = 20.7 tok/s, the median 62.2 ms.
- **Held-out 25 prompts** (75-prompt train survey, 25 test prompts): shipped **67.8 ms = 14.74 tok/s**;
  held-out raw `train_routes` **64.0 ms = 15.62 tok/s (+6.0%)**; byte-weighted **64.9 ms = 15.41 tok/s
  (+4.5%)**. The raw ranking generalizes; the cost-weighted ranking is worse than raw.
- **Promotion A/B (2400 vs 1100) is not valid yet**: the 1100 run aborted on the 86-token prompt with a
  CUDA1 OOM (9.0 GiB GPU1 hot set + 2.9 GiB prefill graph buffer on the 11 GB 2080 Ti); the 2400 control
  completed. Leave room for the long-prompt prefill graph (`graph_prefill_gpu1 = 0` or ~8.0 GiB hot) and
  add a per-layer unpinned reserve; the 1100 run still hit 63 tier-2 `no victim` lines.
- **Q3_K/Q4_K AVX/VNNI**: stock Q4_K ~37 GB/s and Q3_K ~23 GB/s at 10 threads; a 512-bit VNNI Q4_K variant
  was 0.975-0.986x (slower) and numerically wrong. No gain; the early-layer cost is bytes/routes.
- Use the root TOML keys `graph_gpu1_hot_gib` (9.0 for an 11 GB card, 14.2 for a 16 GB 5060 Ti) and
  `graph_alloc_floor_mib = 512`. The old `ZEROMOE_GLM5NEXT_*` env aliases are not wired to the settings
  resolver on current master.

Gotchas:
- **Memory figures below were measured with a feature that has since been removed (2026-10-30).** Until then the engine freed its
  8.7 GiB of dense host copies once the first decode graph held them on the device. That broke every later request in a session
  (the layered prefill and the legacy logits path read `attn_k_b`/`attn_v_b`/`output.weight` from host memory: zeroed attention, zero
  logits, output `!`); the benchmarks sent one prompt per session, so it went unnoticed until a 6-prompt session failed on prompt 2.
  With the copies kept, expect about 8.7 GiB lower MemAvailable than the figures below: 3090 + 5060 Ti at pool 88 about 17-21 GiB (above the
  10 GiB guard), 3090 only: **measured 19.6 and 20.7 GiB minimum MemAvailable at pool 84** with the host copies kept (two runs, 2026-10-30), so pool 88 should leave
  about 15 GiB (above the guard); my earlier estimate of 7 GiB was wrong. Pool 88 on the 3090 alone was not run again after the release was removed, and the two
  pool-84 decode figures (9.42 and 8.11 tok/s, about 1 SSD miss per token) were taken under heavy compile load (63 and 711 contaminated samples), so they are not valid speeds. Any change that frees host memory must be validated with a session of at least two prompts.
- Pool 88 peaks at ~104 GiB anonymous memory on the 3090-only run (15.7 GiB available, guard 10 GiB) and ~89-92 GiB with the
  5060 Ti holding 14.2 GiB of experts (29 GiB available). Run it only on a quiet box: another job using ~10 GiB trips the
  watchdog. Skipping the dense host copies at startup does NOT work: the layer-by-layer prefill builds its MLA caches from
  host `attn_k_b`/`attn_v_b` and the dense arena size is derived from the host copies (a try gave zeroed weights and a 0.65 s fake prefill).
- Benchmarks are invalid under CPU load: the same run gave 0.89 tok/s while a neighbour compiled (lane compute 323-2123 ms/token).
- Open: at pool 80 (3090 only) some runs hit a non-finite hidden state at decode start, `invalid argument` on dense-weight
  uploads, or runaway memory during seeding. Seen once at pool 88 (next bullet); cause not found. Ruled out: lane (messenger only), pool
  pinning, deferred host unregisters, registered upload sources, CUDA API errors (driver log). Notes in the handoff doc.
- Intermittent: 1 of 6 launcher runs at pool 88 (3090 + 5060 Ti, neighbour compiling) aborted right after prefill with
  `cudaMemcpyAsync ... invalid argument` in `ggml_backend_cuda_buffer_set_tensor` (same family as the pool-80 failures above).
  Not explained.
- 20 tok/s has no measured path yet: per token 40 ms CPU expert compute + 21 ms graph. A 512-bit Q2_K dot was tried
  (`bench/q2k_dot_bench.cpp`): bit-exact with ggml's stock AVX2 kernel but not faster (1 thread 8.2 vs 8.3 GB/s, 10 threads
  38.1 vs 37.5 GB/s). The raw DRAM read rate is ~60 GB/s and the dot reaches ~63% of it, in both 256- and 512-bit form, so the
  limit is per-block instruction work (scale/min handling, scalar setup, one row at a time), not vector width or DRAM. A
  restructured kernel could gain up to ~1.6x on the CPU part (71 -> ~55 ms/token); untried, and a changed float summation order needs a
  same-input trace.

## Draft modes: graph-native MTP and DFlash2 (branch `codex/glm-draft-support`, 2026-10-31)

Both run the trunk on the full decode graph and verify with it (no layered path); a graph or draft failure fails the request.
Verification is batched when the context fits the dense-attention window (`pos + k + 1 <= indexer_top_k`, `mtp_window`
default on): one S = k+1 decode pass with per-token KDA state snapshots, committing the snapshot of the last accepted token.
Beyond that window it falls back to stepwise verification. Stepwise output is identical to plain decode; window output can
differ at near-tie tokens, because ggml's S > 1 kernels round differently from S = 1.

| | MTP | DFlash2 |
|---|---|---|
| config | `spec_type = "draft-mtp"`, `spec_draft_model = <MTP GGUF>`, `mtp_graph = true` | `spec_type = "dflash2"`, `spec_draft_model = <.safetensors>`, optional a `config.json` in its folder |
| draft | `models/glm/glm5next_mtp_graph.cpp` (NextN block, dense latent attention, own F16 K/V) | `models/glm/glm_dflash2_graph.cpp` (5 layers, grouped convs, injected target features, candidate selector) |
| driver | `core/glm_graph_mtp.cpp` -> `speculate()` | `core/glm_graph_dflash2.cpp` -> `speculate_block()` (`models/graph/block_speculation.hpp`) |
| draft device | `spec_draft_device` (default: trunk device); budget computed from the loaded draft (`glm5next_mtp::draft_budget_bytes`: ~5 GiB, ~0.8 GiB with `spec_draft_cpu_moe`) | same; ~2.7 GiB + LM-head copy |
| identical-text benchmarks | `spec_follow_tokens = <ids file>` (greedy: emit these ids), `spec_follow_dump = <path>` (write a run's ids) | `spec_follow_dump` only |
| acceptance (palindrome prompt, 96-192 greedy tokens, k = 7) | d1 71-77%, d2 63-71%, d3 59-71%; 2.8 tokens per cycle | d1 76%, d2 69%, d3 71%, d4 77%; 3.25 tokens per cycle |

Per-position acceptance is `accepted/judged` (the `[MTP-GRAPH-POS]` log line); deeper drafts are not judged after a
rejection, so `accepted/drafted` understates quality. Rebuilding the draft's K/V rows from true hiddens
made no difference to acceptance, so the draft keeps the rows it computed while drafting (the A/B switch was removed).

The MTP GGUF is a separate file (`glm5-next`, block 45); the architecture alias `glm5next`/`glm5-next` is accepted.
The 3090 whole-layer recipe leaves ~1 GiB free and the graph declines: use the offload-pool profile with
`graph_gpu1_hot_gib` lowered so the draft fits on the 5060 Ti (`build_mtp_results/2026-10-31-glm53flash-graphmtp/`).

### DFlash2 config

The checkpoint ships without config.json; the published one (`incoai/GLM-5.3-Flash-DFlash2`) is `configs/glm53flash-dflash2.json`:
block 8, mask token 154856, selector top-k 16, rms eps 1e-5, rope theta 1e4 (NeoX), feature layers 5,14,24,33,42 taken as the
output of each layer (HC-collapsed by mean). These are the built-in defaults for a 5-feature drafter on the 45-layer trunk.
Guessing them first (mask 154821, eps 1e-6, theta 1e6, layers 1,11,22,32,42) gave 1-6% acceptance; shifting the feature layers
by +1 with the real config is slightly worse (3.1 vs 3.25 tokens per cycle, 192 tokens).

### DFlash2 versus MTP (2026-11-01, measured)

Same box and prompt as below (palindrome, greedy, 160 tokens, 3090 + 5060 Ti, offload pool), draft on the 5060 Ti, results in
`build_mtp_results/2026-10-31-glm53flash-graphmtp/hot_ab/` (`df_k3`, `cpuexp_h12`):

| draft | draft weights in VRAM | hot experts on the 5060 Ti | tokens / cycle | window (verify pass) | steady decode |
|---|---|---|---|---|---|
| DFlash2, block verified k = 3 | **2.70 GiB** (5 dense layers, `weights=2702291968`) | 10 GiB | 2.71 | 242 ms | 11.0 tok/s |
| MTP, draft experts on the GPU, k = 3 | 4.74 GiB | 8 GiB | 2.67 | 257 ms | 10.1-11.2 tok/s |
| MTP, draft experts on the CPU (`spec_draft_cpu_moe`), k = 3 | **0.71 GiB** | 12 GiB | 2.86 | 220 ms | 12.5 tok/s |

* DFlash2 acceptance by position (k = 3): 80 / 72 / 61 %. It drafts the whole block in one pass (59 draft passes for 59
  cycles), so draft time is not what limits it.
* DFlash2 is **dense**: all 2.7 GiB are used by every draft pass. It cannot run from host memory the way the MoE draft can (a
  CPU pass would read ~2.7 GB, ~135 ms at the lane's 20 GB/s), so its VRAM cost is fixed. MTP's NextN layer is a mixture of 288
  experts (96% of its weights) of which 8 run per step (~116 MB), which is why `spec_draft_cpu_moe` costs only +2.3 ms per
  draft step and returns 4.4 GB to hot experts.
* Net: DFlash2 is smaller than the GPU-resident MTP draft but larger than the CPU-expert MTP draft, and verifying a longer
  block costs more CPU lane time (about 40 ms per extra verified token). With the VRAM it frees, MTP with CPU draft experts is
  about 14% faster than DFlash2 on this placement. DFlash2 is not pursued further here.
* DFlash2 with the published block of 8 (`spec_draft_n_max = 7`) failed at startup with "target decode graph could not be built
  before draft admission": an 8-token verify pass needs a 1.2 GiB scheduler buffer on the 3090 and the auto-sized expert cache had
  left less. `moe_cache_gb = 0` now reserves 0.3 GiB per verified token beyond 4. The block of 8 starts, accepts 24% of what it
  drafts (d1 56%, d2 70%, d3 86%, then too few judged to read) and decodes at 5.6 tok/s: the long block costs more CPU lane time
  than the extra accepted tokens return (box not quiet during this run, so read it as a lower bound).

### Graph-native MTP: measured recipe (2026-11-01)

Config: `configs/bench/glm53flash_mtp_offload_pool.toml` (MTP GGUF draft, `spec_draft_n_max = 2`, offload pool, 3090 + 5060 Ti).
Workload: 18 held-out coding prompts (`tests/moe_usage_survey/prompts`, every 4th of the coding categories), 96 greedy tokens
each, aggregate decode speed (graph setup per request included), `--threads 10`. Plain decode is the same prompts with no draft.

| setup | decode |
|---|---|
| plain decode, 13 GiB hot on the 5060 Ti, assist 3/1 | 13.49 tok/s |
| plain decode, same, assist 6/2 | 12.64 tok/s |
| MTP k = 3, draft experts on the CPU, 12 GiB hot, window assist 6/2 | 13.65 tok/s |
| MTP k = 2, same | 14.04 tok/s |
| MTP k = 2, `graph_gpu1_hot_gib = "auto"` (12.17 GiB) | **14.35 tok/s** (+6% over plain) |
| the published config run from the file | 14.38 tok/s |

The same recipe on the GSQ-RCO 3.0-bit file (Q2_K/Q3_K/Q4_K experts, `/data/sda/models/glm53flash`, 18 prompts, `host_ram_gb = 26`):
plain decode 13.59 tok/s (48% of routed experts cold, 3.8 per layer per token), MTP k = 2 with CPU draft experts and
`graph_gpu1_hot_gib = "auto"` **14.42 tok/s** (+6%, same as the AJ file's 14.38). The larger quant is not faster: its experts are
1.5x as big, so fewer are resident and each cold read costs more, which the K-quants' faster CPU dot product only cancels. No
IQ3_XXS GLM-5.3-Flash GGUF exists on this machine; by the same arithmetic it would be slower than IQ2_XXS. K-quant layers do not
use the GPU assist (`gpu_assist_layer_ok`), so the window assist does nothing for this file. The auto hot-set reserve scales
the prefill workspace with the mean expert size (2.4 GiB for this file's 8.5 MiB experts against 1.8 GiB for IQ2_XXS).

GLM settings added by this work (TOML key = `graph_` + name, or `--graph-<name>` on the command line; none has an environment variable):

| setting | default | meaning |
|---|---|---|
| `mtp_cpu_experts` | on for GLM | run the MTP draft layer's routed experts on the CPU from the resident host copy |
| `gpu1_hot_gib` | 0 | hot-expert budget on the second GPU in GiB; `"auto"` fills the card minus draft, prefill workspace and margin |
| `window_assist_slots`, `window_assist2_slots` | 6, 2 | GPU-assist slots (trunk GPU, second GPU) for speculative decode windows (S > 1); single-token decode keeps `gpu_assist_slots` / `gpu_assist2_slots` |
| `promote_budget` | 0 (off) | cold experts promoted into free VRAM cache slots per decode step; needs `pinned_vram_capacity` below the cache's slot count to leave dynamic slots |
| `moe_cache_gb` (per GPU entry) | 0 = auto | `> 0` that many GB, `0` fills the card after dense weights, KV/state and graph workspace, `< 0` no expert cache |

GPU-assisted window rows were checked against a CPU recomputation of the same experts while the code was developed: the median
difference is 2.0% of the largest element and the maximum 3.2%, identical to the existing single-token assist (CUDA rounds
activations in 32-value blocks, the CPU in 256-value blocks). MTP output therefore differs from plain decode after some tokens
(1 of 18 coding prompts identical, 21% of the characters match before the first difference on average); the text stays coherent
and no per-frame logit comparison against llama.cpp was run.

What produced the gain, in the order it was found (palindrome prompt, 160 tokens, steady decode):

1. **Draft experts on the CPU (`spec_draft_cpu_moe`).** 96% of the MTP draft is the NextN layer's 288 routed experts. With them in
   host memory the draft needs 0.71 GB of VRAM instead of 5.09 GB, at +2.3 ms per draft step, and the 5060 Ti holds 12 GiB of hot
   experts instead of 8 (cold routes 46.7% to 36.3%, verify window 258 to 220 ms).
2. **GPU assist for decode windows.** The assist (cold experts copied to a VRAM ring and computed on a GPU while the CPU lane
   works) used to apply only to single-token steps. `EarlyReadyLane` now builds it for S > 1 on MMQ layers. A 4-token window drops
   from 220 to 171 ms with 6 slots on the 3090 and 2 on the 5060 Ti (`graph_window_assist_slots`, `graph_window_assist2_slots`);
   4 slots on the 5060 Ti is worse (195 ms: its x8 link stalls the tail).
3. **Window size.** The window's CPU lane time is linear in the tokens verified (about 0.33 ms per cold row, ~11.6 rows per layer
   call at k = 3), so k = 2 beats k = 3 here (14.04 vs 13.65) although acceptance is lower per cycle at k = 3.
4. **`graph_gpu1_hot_gib = "auto"`.** Free VRAM on the second GPU minus the draft (1.0 GiB with CPU experts, 5.4 GiB with GPU
   experts, 3.2 GiB for DFlash2), the 1.8 GiB prefill workspace and a 0.4 GiB margin, computed once from the empty card.
5. **`moe_cache_gb = 0`** sizes the 3090 cache to fill the card (about 15 GB at context 4096) instead of the former fixed 12.4 GB.

**Why the CPU lane is the limit.** A live counter in the lane (`[GLM5NEXT-LANE] CPU-offloaded routes`) shows 32-43% of routed
experts are cold (2.5-3.4 per layer per token, depending on the hot-set size), and a 4-token window computes about four times as
many as one plain step because consecutive tokens route to nearly disjoint experts. A `perf` profile of the window lane shows 67%
of CPU time in `ggml_vec_dot_iq2_xxs_q8_K` (the AVX-512 kernel of patch 0009) and under 2% in barriers and activation quantization;
the lane is as fast with 6 threads as with 10. Raw sequential DRAM reads reach 51 GB/s with 4-6 threads, the lane about 20 GB/s.
Per output token, MTP (k = 3, 12 GiB hot) costs ~82 ms against ~62 ms for plain decode before window assist: the GPU side amortizes
(20 vs 30 ms) but the CPU side does not (57 vs 32 ms), because 29% of the verified rows belong to rejected drafts.

**Promotion (`graph_promote_budget`, off by default).** After each decode pass, experts the CPU lane just computed are copied from
their pinned DDR copy into free slots of the 3090's aliased VRAM cache by a paced worker (512 KiB chunks, so the lane's own layer
outputs never queue behind a whole expert), then moved from the cold to the hot route map between passes. The free slots come
from lowering `pinned_vram_capacity` (900 leaves 909), are filled at start-up from the usage ranking, evicted least recently used
(ties: lowest ranking count, nothing touched in the last 4 steps), and keep their contents across requests. The first
promotions are compared with the DDR copy while the code was developed (all matched), and the slots saved from one request are spot-checked against it before the next request reuses them. Result: it removes 2-3 points of cold routes on the coding
set but not decode time (14.35 tok/s with and without; 14.04 with 1400 pins), because the freed pins cost what the pool wins on
short generations. It helped one long single prompt (62.0 to 54.6 ms/token) and is chaotic across budgets, so it stays off.
With a whole-card hot set of the same size, a ranking built from coding prompts only is no better than the shipped one
(held-out cold routes 43.8% against 44.1%, `bench/ranking_coverage.py`).

**Not worth pursuing here.** DFlash2 (section above), more than 2 slots of second-GPU window assist, more than 6 threads for the
lane, a coding-specific ranking, a CPU version of DFlash2 (dense, 2.7 GB read per draft pass).

