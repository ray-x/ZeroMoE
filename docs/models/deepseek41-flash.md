# DeepSeek V4.1 Flash (DeepSeek_V41)

## Starting without a config

```
zeromoe --model <first .gguf file> [--engram-model <file>] [--ram <GB>] [--main-gpu <n>]
```

ZeroMoE measures the GPUs, the CPU and the free RAM, and prints what it chose in `[PLAN]` lines; `--plan` stops after them. The Engram file is
found by itself when it is in the model's folder or the one above. Design: docs/design/automatic-setup.md.

RTX 3090 + RTX 5060 Ti (host A, PCIe gen 3), 1214 files, 16K context, 105-token prompt, the same 600 forced tokens, one run per cell,
2026-12-26, branch `feat/automatic-setup` on `31606044`, every expert byte checked at the end:

| Model | hand-written config (110 lines) | model and Engram path only, no survey |
|---|---|---|
| GSQ-RCO IQ1_S | 25.71 tok/s, 29.30 misses per token | 25.52 tok/s, 29.85 |
| UD-IQ1_M | 19.04 tok/s, 38.13 | 18.81 tok/s, 37.93 |

UD-IQ1_M with `--ram 95` (2,446 of 15,360 experts stay on storage): 10.57 tok/s over 150 tokens.

Two bugs found on the way: without a survey all pins landed in a few layers, because equal counts were ranked in hash order (17.2 tok/s on
UD-IQ1_M); and `Q1_0` experts got no extra prefill rounds, so IQ1_S stopped with "could not hold uploaded expert" as soon as a prompt used more
experts of a layer than fit. `Q1_0` with masked experts matches float64 on both GPUs (`iq1m_mmq_numerics_test q1_0`).

Checked again on 2026-12-27 after more settings became automatic (IQ1_S, the same 600 tokens): 25.48, 25.48 and 24.53 tok/s, every expert byte correct.

Long replies, started the same way (2026-12-27, `868cb68f`, 107-token prompt, free greedy text, one run each): 30.22 tok/s over 6,122 tokens with GSQ-RCO IQ1_S
(17.0 experts per token from RAM) and 20.56 over 11,711 with UD-IQ1_M (30.0). Strata `464a7bde8` on the same machine and prompt: 26.82 and 17.94. Conditions and
the pages both wrote: `configs/bench/perf-baselines.md`, "ZeroMoE vs Strata on DeepSeek V4.1 Flash 1214, long replies".

One RTX 3090 (`--main-gpu 0`, 2026-12-27, GSQ-RCO IQ1_S): 23.01 tok/s on the 600 tokens above and 23.03 on 1,024 tokens of a document, with
the CPU computing about 16 of 49 missed experts per token (20.67 and 19.83 when every miss is copied). ZeroMoE turns this on by itself when
the CPU would finish the second miss of a layer before the link does; docs/design/automatic-setup.md, section 4.

Two faults fixed for this: on one GPU the expert cache took the space of the dense layers, which load after it, so the start failed; and an
expert format without a CPU kernel (`Q1_0`, `IQ1_S` as the down projection) was computed as zeros or slowly. Every format ggml knows now has
a CPU path, and an unknown one stops the request. Hand-written configs that had the CPU lane on with GSQ-RCO IQ1_S computed those
experts wrongly before; no such run is in the recorded results.

Long prompts: 11,045 tokens at 544 tok/s on both GPUs and 528 on the RTX 3090 alone (IQ1_S), 467 with UD-IQ1_M on both;
docs/design/automatic-setup.md, "Prompt batches".

Not tested: prompts above 11,045 tokens, contexts above 16K, UD-IQ1_M on one GPU, other GPU pairs.

## Experimental per-layer prefill closure

`deepseek_prompt_skip_closure = true` is a root-level TOML setting, off by
default. It includes the prompt-end transmission but
uses a single graph instead of the uniform head/tail split. It requires
GPU prefill, graph cache MoE, a known prompt end, a ratio-1 final KV owner shared by all
later layers, and no Engram layers at or above that owner.

This first stage crops each upper layer's FFN input to the rows required by
subsequent raw attention windows and DSpark taps. Attention still runs over
the layer's incoming rows. Shared-expert projections keep the original batch
shape with zero-padded unused rows: switching Q5_K projections from MMQ to
MMVQ changed retained values in a same-input local trace. Routed projections
preserve the original batch shape with inactive `-1` route IDs for unused
rows, requiring the GGML inactive-route patches. Only retained rows are routed,
staged and combined. Source compressed KV and index keys are retained
for every prompt position. Two output rows per chunk are kept for the
existing cluster protocol; pruned prefix rows are zero-padded only at the
output boundary, not supplied to subsequent layer computation.

The closure covers single-host generation and the layer-20 cluster split
without changing the wire format. Both cluster nodes must enable the setting;
their handshake rejects mixed settings. Other splits are rejected because
tap requirements have not been synchronized between hosts. It records a conservative resume
floor at the prompt end; decoding, verification, or rewind inside the
pruned prompt is rejected. DeepSeek prompt-cache reuse remains unsupported.
Graph reuse includes the prompt end and requested tap layers/window.

**Not accepted or performance-validated.** Causal dependency tests cover
1,338, 2,048, 4,096, 8,192 and 16,384 positions with 1,024/3,072-token
chunks. With diagnostic reference-order MoE settings and synthetic tokens,
local closure-on/off logits were bitwise identical for eight forced decode
frames at prompt lengths 129, 2,048, 4,096 and 8,192. Earlier controls without
those settings were nondeterministic.

A 129-token llama.cpp comparison (64/65-token prefill chunks, eight forced
frames, closure off) was traced against two llama.cpp builds. CPU llama.cpp and
CUDA llama.cpp (dense on one RTX 3090, routed experts on CPU) disagree on the
top-1 token in four of eight frames; ZeroMoE differs from each in three or
four. Contested frames have top-two margins of 0.03-0.27. Against CUDA
llama.cpp, layer 0's attention stages and shared expert are bitwise identical,
and all 40 layers select the same expert set for the last prompt row. Layer 0's
routed-expert output differs by relative RMS 0.0109; against float64, ZeroMoE's
GPU expert path is 0.0096 and CUDA llama.cpp's CPU expert path is 0.0137. The
measured drift is therefore attributed to activation rounding by backend and
expert placement, not to a ZeroMoE operation mismatch. This covers one 129-token
synthetic prompt. Artifacts are under
`build_mtp_results/2026-12-18-dsv41-closure-local/`, including
`llama-reference-cuda/`, `llama-reference-cuda-ffn/` and
`chunk129-reference-attn0/`.

Two-host split 20 (commit `34b4f4ef`, UD-IQ2_XXS longprompt configs,
2,406-token prompt, single prefill step, 16 forced decode tokens): prefill
123.0 tok/s closure off, 139.0 tok/s closure on, one run each. Closure computes
24,143 of 48,120 FFN rows on layers 20-39. The worker's argmax after prefill is
the same; per-frame two-host logits were not compared. Before that commit the
master never sent the prompt end for an unchunked prefill, so the worker
silently ran the full graph. Results:
`build_mtp_results/2026-12-18-dsv41-closure-cluster/fix-closure-{off,on}/`.

Before reporting a gain, compare compressed/index state, final logits, and
teacher-forced hidden states and routes against closure-off and llama.cpp,
then measure repeated end-to-end prefill with binary/GGML provenance. The
1,000 tok/s objective also requires addressing host A's repeated expert
transfers; this change alone does not establish that target (the single-host recipe in the next section reaches it without the closure).

- **Arch / family:** `deepseek41` -> `DeepSeek_V41`. 40 layers, 384 experts, top-6, ratio-1/2
  compressed MLA, hyper-connections, conditional-memory Engram layers.
- **Status: performance baseline only, NOT accepted as supported.** Four rounding-changing
  optimizations below have not been compared with llama.cpp (teacher-forced), and the 90%-of-llama.cpp
  and `check_full_graph_moe_perf.py` gates have not been run. See "Open acceptance gaps".

## Update 2026-12-26 (2): re-pinning works on one host and picks its RAM mode from `host_ram_gb`

`expert_repin` swaps a busy evictable expert with the coldest pin of its layer after each token. Two things kept it from helping:

- Startup pins were never marked as also held in DDR. Eviction takes DDR-backed experts first, so pins that re-pinning released were
  never evicted and blocked their slots (IQ1_S: misses rose from 39.5 to 50.5 per token). `GpuTopology::mark_ddr_backed()` fixes this.
- It required a DDR copy of every expert, which UD-IQ1_M (132 GB) does not have room for. It now also runs with a partial DDR copy: an
  evicted expert without a copy is written back first, and an expert that becomes a pin gives its copy up.

DeepSeek V4.1 configs that set `require_full_moe_residency = true` now re-pin by default (`expert_repin = false` turns it off). At startup
`EngineRunner::choose_repin_mode()` keeps a full DDR copy if it fits under `host_ram_gb`, otherwise as many DDR copies of the dynamic
experts as fit. If the exact plan still does not fit, it lowers the copies and finally turns re-pinning off. Settings written in the config
are never overridden. Not changed: strategy test isolation, `expert_pin_release_prewarm`, `full_moe_vram_decode_dynamic_slots`, and the
default preload for configs without residency keys.

RTX 3090 + RTX 5060 Ti (host A), 1214 files, 16K context, FP4 keys, forced tokens of one long HTML answer, one run per row, every expert
compared with the model file after each re-pinning run:

| File | Setting | Misses per token | Decode tok/s |
|---|---|---|---|
| GSQ-RCO-IQ1_S, 5,136 tokens | no re-pinning (free-running server run) | 39.5 | 23.0 |
| | re-pinning, full DDR copy | 20.6 | 29.7 |
| | and the RTX 3090 filled (`moe_cache_reserve_gb = 3.2`) | 16.7 | 31.3 |
| UD-IQ1_M, 8,340 tokens | no re-pinning (free-running server run) | 51.4 | 17.35 |
| | re-pinning, 735 DDR copies, RTX 3090 filled | 30.3 | 21.4 |

UD-IQ1_M writes 13.6 experts per token back to DDR instead of 4.6; the rate includes it. The gain grows with the length of the answer: the first
600 tokens run at 25.8 (IQ1_S) and 19.0 tok/s (UD-IQ1_M). Not measured: long prompts with the RTX 3090 filled, and the two-host configs.

## Update 2026-12-26: attention keys in the model's own formats (no memory saved yet)

One root-level TOML key (three until 2026-12-27). The defaults are the formats V4.1 was trained with; `native` keeps F16 window and compressed keys and F32
index keys:

```
# window: last 128 tokens of every layer / compressed: pooled keys of the whole context, 512 values per row /
# index: search keys of those rows, 128 values per row, and the index queries. One format alone is used for all three.
kv_cache_type = "f8_e4m3/fp4_e4m3/mxfp4"   # the same as "auto"
```

**Why FP4**, although `turboquant5` and `iq4_nl` have a lower error on random data: the V4.1 report (arXiv 2609.19969, section 2.4.4)
trained the compressed keys in FP4 (E2M1, one E4M3 scale per 16 values), takes over V4's FP4-trained indexer queries and keys (MXFP4), and
keeps the window in FP8 "due to its sensitivity to quantization". Rounding follows DeepSeek's `inference/kernel.py` exactly. Packed, the
two growing caches take the report's 890 bytes per token: 222.5 MiB at 256K against 960 MiB native. This is specific to V4.1; other
models need their own evidence. The reference also rounds the attention output to FP8 before `wo_a`; ZeroMoE does not.

UD-IQ1_M 1214 with the 1017 Engram, RTX 3090 + RTX 5060 Ti, 4,096 context: next-token loss on 1,024 forced tokens of one real document
(2,500-token prompt), one run each, full-fit gate PASS:

| key formats | loss | decode tok/s |
|---|---:|---:|
| native | 1.7539 | 18.23 |
| defaults (FP8 / FP4 / MXFP4) | 1.7409 (-0.0130 +- 0.0053) | 17.72 (-2.8%) |

Each key takes any of:

| format | bits per value | relative RMS error, Gaussian data | reference |
|---|---:|---:|---|
| `f8_e4m3` | 8.25 | 2.7% | DeepSeek `act_quant`, one power-of-two scale per 32 values |
| `fp4_e4m3` | 4.5 | 9.5% | DeepSeek `fp4_act_quant`, E4M3 scale per 16 values |
| `mxfp4` | 4.25 | 11.6% | DeepSeek `fp4_act_quant`, power-of-two scale per 32 values |
| `turboquant6` / `turboquant5` / `turboquant4` | 6.125 / 5.125 / 4.125 | 2.5% / 4.9% / 9.6% | llama-cpp-turboquant `TURBO6_0` / `TURBO5_0` / `TURBO4_0` |
| `iq4_nl` | 4.5 | 7.6% | ggml `quantize_iq4_nl` |

Keys are encoded and decoded where they are produced (`models/deepseek/dsv41_kv_codec.hpp`); **the buffers stay F16/F32, so nothing is
saved until the cache is packed**. Host attention keeps F32 keys and logs a warning. The codecs equal their references bit for bit on
random rows, and the GPU kernel equals the host codec (`dsv41_kv_codec_gpu_test`). Tried and dropped: `q4_0` (8.6%) and `q4_1` (7.8%).

### Comparison of the other formats against F16 keys

UD-IQ1_M 1214 with the 1017 Engram, RTX 3090 + RTX 5060 Ti, 4,096 context, one prompt, the same 128 tokens forced in every run, logits
against the first native run, one run per row. Sizes are calculated for packed compressed and index keys at 256K tokens; the window and
per-layer copies add about 29 MiB (native) at any context.

| window | compressed | index | packed at 256K | same top token | mean KL | decode tok/s |
|---|---|---|---:|---:|---:|---:|
| native | native | native | 960 MiB | reference | 0 | 16.95 |
| native | native | native (repeat) | 960 MiB | 126/128 | 0.0012 | 17.01 |
| `f8_e4m3` | native | native | 960 MiB | 124/128 | 0.0087 | 16.70 |
| native | `turboquant4` | native | 485 MiB | 125/128 | 0.0116 | 16.90 |
| native | `turboquant5` | native | 525 MiB | 125/128 | 0.0068 | 16.87 |
| native | `turboquant6` | native | 565 MiB | 124/128 | 0.0068 | 16.86 |
| native | `iq4_nl` | native | 500 MiB | 122/128 | 0.0085 | 16.41 |
| native | native | `turboquant4` | 681 MiB | 125/128 | 0.0038 | 16.83 |
| native | native | `turboquant5` | 691 MiB | 126/128 | 0.0039 | 16.88 |
| native | native | `turboquant6` | 701 MiB | 122/128 | 0.0046 | 16.86 |
| native | native | `iq4_nl` | 685 MiB | 124/128 | 0.0041 | 16.38 |
| `f8_e4m3` | `turboquant5` | `iq4_nl` | 250 MiB | 124/128 | 0.0088 | 15.99 |
| `f8_e4m3` | `turboquant6` | `iq4_nl` | 290 MiB | 124/128 | 0.0094 | 15.85 |
| `f8_e4m3` | `turboquant5` | `turboquant4` | 246 MiB | 122/128 | 0.0100 | 16.49 |
| native | `turboquant4` | `turboquant4` | 206 MiB | 124/128 | 0.0102 | 16.81 |
| native | `turboquant5` | `turboquant4` | 246 MiB | 125/128 | 0.0067 | 16.70 |
| native | `turboquant5` | `turboquant5` | 250 MiB | 124/128 | 0.0058 | 16.82 |
| native | `turboquant6` | `turboquant4` | 286 MiB | 123/128 | 0.0065 | 16.77 |
| `f8_e4m3` | `turboquant4` | `turboquant4` | 206 MiB | 122/128 | 0.0138 | 16.46 |

- This table scores closeness to F16 keys on text the F16 run wrote, so it does not say which format suits the model best.
- `turboquant5` for both growing caches (native window) drifts least of the quantized pairs: the candidate for later use.
- Small differences between rows are noise at this sample size, and nothing here tests long contexts.
- **Open, above 16,384 positions:** the indexer's candidate-block selection (`attention.indexer.candidate_*`, llama.cpp
  `src/models/deepseek41.cpp`) is not implemented, so later index layers search all rows. Up to 16,384 it makes no difference.
- **Open:** the host reserve for this state (`memory/ram_manager.hpp`) counts 30.7 KB per context token; the allocation is about 6.4 KB.
  With the UD-IQ1_M full-residency profile, contexts above about 6.4K then need fewer `full_moe_vram_dynamic_slots`.

## Update 2026-12-24: single host UD-IQ1_M session decode 18.68 tok/s (bounded hybrid + EFT)

RTX 3090 + RTX 5060 Ti, PCIe gen3, 124.5 GiB host RAM, `DeepSeek-V4.1-Flash-1214-UD-IQ1_M`
with the 1017 Engram IQ4_NL sidecar. Eight-turn session (prompts 1,680-2,287 tokens,
640 generated tokens per turn, 4,766 total): **decode 18.68 tok/s, prefill 200.9 tok/s**,
46.78 decode misses/token and 11.04 decode D2H/token. Settings at the time (the second to fourth were removed since; the automatic setup
replaces them):
`full_moe_vram_dynamic_slots = 1662`, `full_moe_ddr_backup_slots = 735`,
`expert_hit_decay_interval = 8192`, `expert_evict_freq_bonus = 4096`, and
`deepseek_decode_upload_eft = true` (default off; each decode miss uploads to the GPU
whose H2D queue finishes first). The broad9 pins are surveyed from the same session
document, so the workload is partly in-sample. For comparison on the same session:
740-slot all-COPY 16.63 tok/s decode, hybrid with 1-in-5 placement 17.50 tok/s.
Full-fit gate PASS and `ZEROMOE_DSV41_VERIFY_EXPERTS=1` PASS (all DDR/VRAM experts
byte-identical to the model file). This is a performance baseline only: no
teacher-forced llama.cpp logit parity has been measured for this configuration.
Details in `configs/bench/perf-baselines.md`, "Single-host decode session,
UD-IQ1_M 1214, bounded hybrid + EFT (2026-12-24)".

## Update 2026-12-22: single host, UD-IQ1_M 16K prefill about 1,050 tok/s

RTX 3090 + RTX 5060 Ti, PCIe gen3, 125 GiB host. **1045-1052 tok/s** on the 16,384-token Basalt fixture (`e952c931`, three clean runs),
up from 802 at the start of 2026-12-21. Full measurements: [`perf-baselines.md`](../../configs/bench/perf-baselines.md). This is a prefill
result only; the decode and support status of this file are unchanged.

```
build_dsv41/zeromoe bench --config configs/bench/deepseek_v41_ud_iq1m_prefill_hosta.toml --bench-prompt <prompt.txt> ...
```

Needs ggml rebuilt with the current `patches/ggml` (patch 0050 planner, [`build-ggml.md`](../build-ggml.md)). Keys specific to this path:

- Attention and expert FFN slices of 2,048 rows, automatic for batches above 2,048 (keys until 2026-12-27). Without them
  the 8K graph does not fit the 5060 Ti and prefill falls back to 4K chunks.
- `deepseek_prefill_graph_staging_slots` (288): overflow experts copied to the 3090 while the first pass runs. 320 or more do not fit.

**Logits depend on where experts run.** Experts are summed in groups by placement, so the staging slots, the cache size or anything else
that moves an expert changes the last bits, and later layers amplify it (lowest decode-step cosine 0.915 with the staging slots on vs off,
0.952 when only `moe_cache_gb` changes by 0.5 GB; top-1 8/8). Keep placement fixed to reproduce logits. Details and the rejected
fixed-order prototype are in `perf-baselines.md`.

## Update 2026-12-13: single host, GSQ-RCO on unseen prompts 12.9 -> 18.0 tok/s (now the defaults)

RTX 3090 (PCIe 3 x16) + RTX 5060 Ti, `DeepSeek-V4.1-Flash-1017-GSQ-RCO` IQ2_XXS + Engram IQ4_NL (every expert in DDR or
VRAM at 110 GiB host RAM), profile `configs/bench/deepseek_v41_iq2xxs_fullres_dual_gpu.toml` at `a73d9a03`. Three held-out
prompts (867-1,060 tokens) with 128 forced tokens each, identical in every run:

| profile | decode tok/s | prefill tok/s |
|---|---|---|
| frozen 2026-11-20 profile (h2d, no CPU lane, 160 dynamic slots) | 12.9 | 95 |
| current profile and defaults | **17.97** | 88-96 |

The 32.05 tok/s below is in-sample: the pin file was surveyed from that same 959-token request (reproduced on 2026-12-13
at 32.5). Defaults changed in `a73d9a03`: `deepseek_v41_decode_moe_strategy = "auto"` (split when
`graph_cache_moe_cpu_cold_decode` is on), `deepseek_prefill_expert_rounds = 7`, `deepseek_prefill_helper_slots = 18`.
With few free cache slots a layer can need more rounds than that; the engine then uses them, up to 32, and logs a warning.
Pin count and survey pins have no effect under full residency; the dynamic slot count does. Steps and per-token numbers:
`configs/bench/perf-baselines.md`, "GSQ-RCO single host".

## Update 2026-11-24 (3): single host on the cluster branch, prefill 267.6 tok/s at 3,316 tokens, decode 32.05 tok/s

Host A alone (RTX 3090 + RTX 5060 Ti), `3825913`, profiles `configs/bench/deepseek_v41_iq2xxs_fullres_dual_gpu.toml`
(decode) and `..._batch_prefill_dual_gpu.toml` (prefill), local shard paths and `direct_io = true`:

| single host | 95b2d71 (before the cluster branch) | 3825913 |
|---|---:|---:|
| decode, 959-token prompt, 64 forced tokens, median of 3 | 31.10 tok/s | **32.05** (30.17-32.12) |
| batch prefill, 3,316 tokens, 3 reps | 207.3 / 214.7 / 215.1 tok/s | **267.6** |
| batch prefill, 2,406 tokens (cluster prompt IDs) | - | **245.3** |
| plain decode, 1,338-token document + 1,536 forced tokens | - | 11.8 |

Full-fit and provenance PASS on every run. Long decode is slow on one host because DDR holds 101 of the 132 GB of
experts and long text keeps reading the rest from NVMe (the cluster holds each half entirely in DDR: 29.0 tok/s).
Cross-GPU re-pin (config `expert_repin`) needed every expert in DDR and stopped at startup on one host (132 GB + 5 GB headroom); since 2026-12-26 it also runs with a partial DDR copy.

Regression found and fixed (`3825913`): the mapped route payload (`60397fd`) built its marker from two leaf tensors
of the whole payload row. With the prefill CPU lane (the single-host decode profile) the row also holds the
[D, S] FFN input, so ~1.2 GB stayed allocated on the 3090 and the 944-token prefill graph no longer fit (2.04 GiB
compute buffer, was 0.57). Bisected at `2bcdebf` with the A/B toggles: the mapped payload alone fails, the
send/recv markers fit. The marker now carries only the route columns (workspace 0.58 GiB). Evidence:
`build_mtp_results/2026-11-24-dsv41-single-host/`.

## Update 2026-11-24 (2): decode cache review, cross-GPU re-pin, long-document plain decode 26.7 -> 28.9 tok/s

Two-host cluster, 10 GbE, commit 4583996, `EFB=4096 REPIN=1 RPS=4 RPH=2`. All decode numbers below replay the same
1,536 forced tokens (`FORCED=1`, a non-repeating long-document continuation), so misses compare exactly.

Replay of the logged decode routes against cache policies (misses/token, host A / host B):

| policy | A | B |
|---|---:|---:|
| measured: fixed pins + shared LRFU pool + same-GPU re-pin | 7.47 | 8.83 |
| fixed pins + dynamic LRU (no re-pin) | 10.21 | 12.59 |
| per-layer pins replaceable, last use + 96 x frequency | 5.09 | 5.91 |
| same + 50% more dynamic slots (exact-size packing) | 3.34 | 4.39 |
| Belady (optimal), same memory | 2.05 | 2.85 |
| admission control (bypass first-time misses) | worse than LRU | worse than LRU |

The pins come from a benchmark-prompt usage file; on the long document ~10-45% of them are never used, and pins were
only ever replaced by same-GPU re-pin. Pins tuned to this exact text (oracle) reach only 28.2 tok/s.

| A/B (forced tokens) | decode tok/s | misses A / B | kept |
|---|---:|---:|---|
| baseline | 26.7 | 6.09 / 7.43 | |
| re-pin may replace a pin on the other GPU (async upload from DDR between passes), 4 / 16 swaps | **28.9 / 29.0** | 4.26 / 5.54 | yes (part of `expert_repin`) |
| same, promote after 1 hit | 26.6 | 5.88 / 7.88 | no |
| hottest pins on the second GPU (pin_core_gpu_top_n to device 1) + cross-GPU re-pin | 29.0 | 4.29 / 5.54 | no (removed) |
| soft pins (pins evictable by their layer's misses), every GPU / with second-GPU penalty | 24.5 / 24.6 | 4.75 / 6.01 | no (removed): half the uploads went over the x8 second GPU (0.84 ms/miss, host B floor +3 ms) |
| soft pins, 3090 only | 26.4 | 5.58 / 7.03 | no (removed) |
| bigger caches into free VRAM (+0.8 GB A, +1.7 GB B) | no change in misses | | no |
| host B on its 3090 only | 23.6 | B 15.0 | no |

Not tried: dense weights on the 5060 Ti (every token reads ~3.2 GB of dense weights at half the bandwidth, ~+3 ms,
for ~400 more expert slots, ~-1 ms). Also removed: device routing (rejected 2026-11-23, 18.3 vs 28.4 tok/s).
Open: exact-size packing of the shared dynamic pool (the replay's next gain).

## Update 2026-11-24: cluster prefill 104 -> 218.8 tok/s (2,406 tokens), 10 GbE link

Two-host cluster as below, now over a 10 GbE link (10.0.1.x). Commit 60397fd (branch feature/dsv41-rdma-overlap),
ggml patch 0021 built into a worktree-local ggml (`scripts/build_ggml.sh`, CUDA 86;120a on host A, 75;86 on host B).

| 2,406-token prompt (longprompt configs) | prefill tok/s |
|---|---:|
| CPU-lane configs (graph_cache_moe_cpu_cold=true) | 104 |
| no prefill CPU lane (GPU router, async uploads, pilot prefetch) + pilot min votes 8 | 151 (1 GbE) |
| + ggml patch 0021: IQ1_M MMQ (was dequantize + cuBLAS with a host sync per MUL_MAT_ID) | 167 (1 GbE), 179 (10 GbE) |
| + async any-GPU retry for prefill misses (81dae27; half the misses were synchronous uploads) | 184.5 |
| + attention masks/padding/block positions shared across layers (ab59476) | 196.2 |
| + pilot top-12 votes >= 6, mapped-memory route payload, send/recv markers for the other GPU (60397fd) | **218.8** |

1,338-token prefill (best_* configs): 93.5 -> 164.6 tok/s. Teacher-forced 256 tokens against the old build: 255/256
argmax agree (one flip at margin 0.20). The first 16 tokens of the 2,406-token prompt are identical across every
prefill change from 81dae27 on.

Why: on host A the 3090's uploads (~130 ms/layer) and compute (~100 ms/layer) did not overlap. Every layer re-copied its
attention mask (35 MB) and other host inputs into the 3090 synchronously, queued behind the next layer's expert
prefetch on the copy engine; the route payload and the 5060 Ti's output went the same way. With those off the copy
engine, a wider prefetch (pilot top-12, recall 97-98% of the needed experts vs 49-59%) pays off.

Rejected (all measured, all reverted): prefill feeder thread (small prefetch batches, 103-120 vs 127.5); decode pilot
prefetch (repeat of 2026-11-21/22); stream-ordered async CPU input copies (ggml 0022, no change); deferred prefetch
issue (no change); faster decode re-pinning RPS 16/32 (misses unchanged, 25.7/26.7 vs 26.5).

Decode unchanged: long document plain 26.5-26.7 tok/s on real text (A 12.5 ms + 0.67/miss, B 15.5 ms + 0.70/miss,
~6/7 misses per token). Host B is ~0.14 ms/layer slower than host A at every position (0.69 vs 0.55 ms).
Results: `build_mtp_results/2026-11-23-dsv41-rdma-overlap/summary.md`.

## Update 2026-11-22: two-host cluster, lossless pipelined DSpark decode 39-40 tok/s

Host A RTX 3090 + RTX 5060 Ti (layers [0,20), DSpark draft on the 5060 Ti), host B RTX 3090 + RTX 2080 Ti (layers
[20,40)), 1 GbE. Recipe, configs and driver: `bench/deepseek41/cluster/README.md`, `configs/cluster/deepseek41_split20_best_*`.
- Deterministic decode: the indexer's multi-row radix `top_k` wrote indices through atomics; `ggml_argsort_top_k`
  (bitonic) gives a fixed order (6353826).
- Pipelined speculative decode (`spec_draft_model` in host A's config, nothing on host B; until 2026-12-27 this took six
  `dspark_*` settings on two hosts): host A computes its range for the draft's guess while host B
  computes the current token; a miss restores the Engram history and rewinds. Same tokens as plain decode. The draft
  chain (default, confidence gate 0.5) reuses the draft block's next slot instead of a new draft pass.
- Long sessions: eviction frequency bonus 4,096 (config `expert_evict_freq_bonus`) stops host B's LRU
  thrash; gradual re-pinning (config `expert_repin = true`, N=4 swaps/pass, min 2 hits, DDR keeps every expert) moves hot dynamic
  experts into cold pins' slots. Long document plain 19.2 -> 27.0 tok/s.
- CPU expert lane: one persistent worker thread (was a std::async thread per layer), the decode lane keeps the GPU
  router. CPU-only and CPU-first-use hybrid strategies stay slower than async uploads on PCIe 3.0 (best 25.2 vs 26.1).
- Rejected: pilot top-K prefetch, dynamic slots on the second GPU, soft pins, prompt re-pinning (+1%), layer split
  other than 20/20 (impossible: layer 20 is the ratio-1 compressed-KV source of layers 20-39).
- Plain decode floor ~30.5 ms/token at zero misses (A ~13 + B ~16.5 + link ~1); long-session plain stays ~26-27 tok/s
  with 6-7 misses/token/host. Prompts above ~2,000 tokens need smaller expert caches (prefill workspace grows with S,
  the memory plan does not count it); chunked prefill (continuation at pos > 0) is not implemented.

## Update 2026-11-21: batch prefill > 200 tok/s

Prefill of the 944-token prompt is PCIe-bound (~63 GB of staged expert uploads, 5.2 s of 10.7 s; GPU kernels ~2.4 s), so
it cannot pass ~180 tok/s; longer prompts amortize the uploads (a 2k-token batch already routes to 80-95% of each layer's
experts). What blocked them, and the fixes (profile `configs/bench/deepseek_v41_iq2xxs_batch_prefill_dual_gpu.toml`):
- 160 shared dynamic slots < one layer's misses (273 at layer 0 for 2,053 tokens): the overflow ran on the CPU lane
  (killed after 15 min). The batch profile has 400 slots and no prefill CPU lane.
- The GPU router now also serves prefill when no CPU lane is configured (routing 1.9 s -> 0.01 s per 2k prefill).
- The cache step prefetches the next layer's experts predicted by a GPU pilot (next layer's router on this layer's
  FFN input) into the dynamic slots left free, asynchronously.
- The compressed-attention indexer score tensor is quadratic in the prompt; it is now built per 256-token query chunk
  (workspace at 2,053 tokens 2.44 -> 1.33 GiB).
Result: 3,316 tokens 207.3 / 214.7 / 215.1 tok/s; 2,053 tokens 171 tok/s. Decode in the batch profile: 26.7 tok/s
(fewer pinned experts; the decode profile keeps 31.1), and its 944-token prefill 110.9 tok/s. Prefetching every non-resident expert (560
slots) was slower (141 tok/s: 30% more upload volume). Chunked prefill (`-ub 1024`) drops to 12 tok/s (not the graph path).

## Update 2026-11-20 (4): stock ggml ops for projections, attention and router, 18.8 -> 31.1 tok/s

Same profile and workload as update (2). Single-host decode, median of 3 reps, decode tokens forced to the
38d56f7 baseline output (`ZEROMOE_TEACHER_FORCE_TOKEN_FILE`):

| Commit | Change | Decode tok/s median (min-max) | p50 ms/token |
|---|---|---|---|
| `0eef5f1` | ggml `MUL_MAT` (MMVQ) for every compressed-layer projection and the output head; replaces the update (3) device ops and the engine Q5_K/Q8_0 kernels | 19.68 (18.73-19.79) | 50.4 |
| `d045c89` | raw-SWA attention as graph ops (rope, `set_rows` F16 ring, `flash_attn_ext` + sinks, `rope_ext_back`) | 19.48 (19.03-19.59) | 50.1 |
| `4d07dd3` | compressed-layer attention as graph ops: compressor commit, indexer top-512, window + selected keys, flash attention | 24.68 (23.78-24.86) | 39.9 |
| `d572a6a` | MoE router on the GPU (rms_norm, gate, sqrt(softplus), bias, `argsort_top_k`, norm, x1.5); the cache node only does holds/uploads | 26.20 (25.32-26.34) | 37.2 |
| `b3ec117` | attention write-back rows copied into two staging buffers in the graph; 2 host reads per token instead of ~50 (bit-identical, 3210 rows checked) | 26.40 (26.34-26.65); repeat 26.51 | 36.7-36.8 |
| `b288cec` | Engram on the GPU: hashed rows filled before compute, projection (ggml `MUL_MAT`, was the engine Q5_K kernel) and fused gate as the prefill graph's ops; 2 CPU nodes and 4 splits fewer | 26.92 (26.86-26.93); repeat 26.80 | 35.9-36.1 |
| `a5b7bc0` | misses retry the async upload on any GPU before the synchronous fallback (host stops blocking on the DMA) | 27.01 (26.87-27.09) | 35.7 |
| `903db66` | the 5060 Ti's expert branch reaches the 3090 through two device-op markers (D2H + event on the 5060 Ti, event wait + H2D on the 3090) instead of a scheduler input, and each pool's route ops are pinned to its GPU; the 3090's own experts and shared expert now run while the 5060 Ti computes (nsys: the GPUs overlapped 0.10 of 5.65 ms/token before) | **31.10** (31.09-31.16); repeat 31.15 (31.06-31.41) | 30.8-31.2 |

Every run: 0/64 next-token disagreements with the forced tokens, full-fit PASS, provenance PASS, prefill
90.8-91.4 tok/s. GPU-only projection timing (`tests/dsv41_proj_kernel_bench.cu`): ggml 1.6-2x faster than
the engine kernels on every shape. nsys (last 59 tokens, under the profiler): union GPU idle 25.2 (step 1)
-> 17.1 (`4d07dd3`) -> 14.2 ms/token (`d572a6a`); flash attention 0.79 ms/token.

Pitfall: ggml-cuda flash attention with head size 512 needs a KV length that is a multiple of 256, or the
scheduler silently runs it on the CPU (6.6 tok/s). The KV buffers are padded to 256 rows with -inf masks.

Remaining idle is the per-layer route round trip (cache holds, miss uploads, slot ids on the host; ~0.33
ms/layer including the restart). Removing it needs a device expert->slot table and a policy for misses
(24% of layer-steps miss at least one expert). Not measured on two hosts.
Evidence: `build_mtp_results/2026-11-19-dsv41-single-host-decode/` (`step*`, `nsys-step*`).

## Update 2026-11-20 (3): attention device ops and kernels, 16.8 -> 18.8 tok/s

Same profile and workload as update (2). Single-host decode, median of 3 reps:
- `5ddd160` raw-SWA window attention on the GPU: 16.95 tok/s.
- `138a84a`/`418fd16` the compressed layers' QKV chain and grouped out-projection run as device ops inside
  the ggml graph (`models/graph/cuda_device_op.hpp`, dispatched through the existing host-node hook, no
  GGML rebuild): 17.30 tok/s, p50 56.6 ms.
- `b0f70b7` query RoPE from one cos/sin table per position (explicit `std::fma` form matching the
  compiler's contraction of `rope_yarn_inplace`; 0 differences over 196.6M values in a production
  self-check) and `5f4ac00` head attention that loads each key once per 4 heads (111 -> 51 us/layer):
  18.14 tok/s, p50 54.1 ms.
- `38d56f7` indexer block scores tiled over heads x blocks, same per-(block, head) chains and serial
  head sum (581 -> 21 us per call on the 3090): **18.82 tok/s** (18.57-18.92), p50 52.8 ms.

Tokens byte-identical to master in every run, full-fit PASS, prefill 90-91 tok/s. Bitwise kernel checks:
`tests/dsv41_head_attention_check.cu`, `tests/dsv41_indexer_score_check.cu`. Not measured on two hosts.
Evidence: `build_mtp_results/2026-11-19-dsv41-single-host-decode/` (`phase*`).

## Update 2026-11-20 (2): decode misses staged to VRAM, 14.1 -> 16.7 tok/s

With `graph_cache_moe_cpu_cold_decode = false` and `deepseek_v41_decode_moe_strategy = "h2d"` (now in
`configs/bench/deepseek_v41_iq2xxs_fullres_dual_gpu.toml`; prefill keeps `graph_cache_moe_cpu_cold = true`),
the ~5% of routed experts that miss VRAM are uploaded from pinned DDR into the 160 dynamic slots instead of
running on the CPU lane, and the CPU merge node leaves the decode graph. Same binary (`fb6a6a7`) and workload:
CPU lane 13.80 / 14.16 / 14.10 tok/s; h2d without the CPU node **16.48 / 16.82 / 16.78**, repeat
16.47 / 16.87 / 16.65 (warm 59.4-61.2 ms/token); h2d with the CPU node still in the graph 16.10 / 16.56 / 16.39;
`split` 14.01 / 14.19 / 14.42. Prefill unchanged (90-92 tok/s). Tokens byte-identical to master in every run;
full-fit gate PASS. Evidence: `build_mtp_results/2026-11-19-dsv41-single-host-decode/` (`miss-*`).

## Update 2026-11-20: raw-SWA layers on the device (+8.9% decode)

Same hardware, model, workload and config as v104 (NVMe paths, `direct_io = true`), measured with
`zeromoe bench` (3 reps in one process). Master `e1bf72b`: decode 12.38 / 13.01 / 12.94 tok/s
(warm 77.1-77.5 ms/token). Branch `perf/deepseek-decode-fast-path` (`fb6a6a7`): **13.80 / 14.16 / 14.10**
and repeat 13.87 / 14.27 / 14.09 tok/s (warm 70.3-71.3 ms/token); prefill unchanged at 90-92 tok/s.
The two `ratio == 0` layers now run their S=1 Q/KV projections through `dsv41_qkv_chain_host` and their
grouped out-projection A+B through `grouped_output_proj_ab_host` on the resident Q5_K weights (no extra
VRAM); their attention cost fell from 7.8 to 2.1-2.5 ms/token. Generated tokens byte-identical to master
on this workload; full-fit gate PASS. The out-projection change alters reduction order (no llama.cpp
comparison). `dsv4_outproj_gpu=true` is rejected on one host: its F32 mirror leaves GPU 0 below the
1 GiB graph-reserve floor and the next request's prefill graph fails.
Evidence: `build_mtp_results/2026-11-19-dsv41-single-host-decode/` (`summary.md`).

## Current baseline (2026-11-08, v104)

Hardware: RTX 3090 24 GB (PCIe Gen3 x16) + RTX 5060 Ti 16 GB (Gen3 x8), Xeon W-2235 (6C/12T), 131.6 GB DDR.
Model: `DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-0000{1..5}-of-00006.gguf` (IQ2_XXS mix with IQ1_M/IQ2_XS
experts) + `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` sidecar, on the local NVMe (`direct_io = true`).
Workload: `bench/deepseek41/workload_959tok_prompt.txt` (959 prompt tokens, 64 generated, temp 0, ctx 4096).
Source: `782d998`, clean tree; no route log or tensor tracing enabled; `ram_pinned_budget_gb = 110` (whole DDR slab page-registered); GGML `8baabd53`; CUDA 13.3.73; Release.

| Request | Prefill tok/s | Decode tok/s (steady, first-to-last output) |
|---|---:|---:|
| 1 | 91.56 | 13.05 |
| 2 | 94.24 | 13.22 |
| 3 | 94.30 | 13.19 |

Decode p50 about 74 ms/token; start to ready about 76 s (was about 91 ms at v74). `tools/check_full_graph_moe_run.py --full-fit --require-full-graph-prefill` passes.
Raw evidence and history: `~/Projects/ZeroMoE-handoff/deepseek-v41-flash-current.md` (v70-v104).

## How to run

Memory: the startup gate wants about 127.9 GB free on a 131.6 GB host (`host_ram_gb = 118.6`; strict full
residency needs >= ~118). Stop other large processes first; no swap is allowed in the guarded run.

```bash
# 1. Build (Release, provenance-stamped; re-run cmake after any source edit or the stamp is rejected)
cmake -S . -B build_dsv41 -DCMAKE_BUILD_TYPE=Release && cmake --build build_dsv41 -j
# 2. Serve (config uses model paths under /mnt/usb-ssd/DeepSeek-V4.1-Flash-1017-GSQ-RCO/; edit if different.
#    A local NVMe copy of the six GGUFs cuts start-to-/health from ~324 s to ~62 s; throughput within 2-3%)
CUDA_VISIBLE_DEVICES=0,1 NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=10 \
  ./build_dsv41/zeromoe --serve --config configs/bench/deepseek_v41_iq2xxs_fullres_dual_gpu.toml \
  --host 127.0.0.1 --port 18081 --alias deepseek-v41-flash
# 3. Send the workload (chat completion, temp 0, max_tokens 64) with the prompt in
#    bench/deepseek41/workload_959tok_prompt.txt as the user message; repeat 3 times.
# 4. Read [REQUEST-DECODE-OUTPUT] (decode) and "Prefill (whole pass)" / Rates (prefill) from the log, then
python3 tools/check_full_graph_moe_run.py <server.log> --full-fit --require-full-graph-prefill
```

Startup takes minutes (preloads ~12.8k experts into DDR, pins the rest in VRAM). Prefer the guarded harness
(`systemd-run` scope with `MemorySwapMax=0`, memory gate, host-pressure watchdog `tools/host_pressure_watchdog.py`).
Key config values then (`attn_score_threads` now follows `-t`): `full_moe_vram_dynamic_slots = 160`, `graph_engram_cache_mb = 128`, `attn_score_threads = 8`,
`full_moe_host_headroom_gb = 5.0`, `host_ram_startup_margin_gib = 4.0`, `prefill_pin_file = ""`, and the
decode pin file `configs/bench/deepseek_v41_iq2xxs_decode_pins.txt` (observed decode routes of this workload;
regenerate for other workloads). Rejected settings: `OMP_WAIT_POLICY=active`, global `OMP_NUM_THREADS=6`,
96 dynamic slots, `attn_score_threads` 6/12.

## What changed to get 3.7 -> 10.8 decode and 31/66 -> 71 prefill

1. **Grouped single-expert CPU kernel** (`core/cpu_expert_executor.cpp`): decode misses with one expert use the
   grouped IQ2 path (+11%). Added an IQ2_XS grouped dot (`backends/cpu/kernels_cpu.cpp`).
2. **Q5_K/Q4_K/Q6_K `attn_output_a` on GPU** (`grouped_output_proj_dense_host`): decode 4.2 -> 6.7.
3. **Parallel Engram row reads**: OpenMP `pread` of distinct missing rows, for prefill (cold 31 -> 66) and for
   single-token decode (removed ~12 ms/token of serial USB reads).
4. **Per-phase CPU threads**: decode runs half the hardware threads, prefill the full set.
5. **GPU per-head attention for decode** (`kernels/models/dsv41_head_attention.cu`, per-layer device mirrors of the
   window/compressed KV, inverse RoPE on host): decode -> ~10.8.
6. **Memory plan**: 160 shared dynamic VRAM slots + `host_ram_gb = 118.6` (prefill >= 70); VRAM pool fix so startup
   pins do not consume the shared dynamic slots (`core/gpu_topology.hpp`, fixes layer-0 dummy preflight failure).

## Open acceptance gaps (do not mark supported)

- Items 1, 2 and 5 and the IQ2_XS dot change rounding; each flips 2.5-7% of decode route lines against the
  previous build. No teacher-forced comparison against llama.cpp (`scripts/validate_vs_llama.sh`) has been run.
- No matched llama.cpp performance run (90% bar) and no `check_full_graph_moe_perf.py --minimum-tps`.
- One machine, one workload, three requests; memory margin is tight (~127.9 GB gate on 131.6 GB).
- Compressed-layer RoPE magnitude: ZeroMoE scales the rotated dims by `1/(1+0.1 ln 16)` = 0.783 (prefill
  and decode; the device path reproduces it), pinned llama.cpp deepseek4 and the Betelgeuse V4.1 port use
  1.0. Needs a teacher-forced comparison against a reference.

## Older recipe (superseded; cache-backed graph, 2026-10-21)

### Old recipe

```bash
echo "Explain what DNS is and how a domain name gets resolved to an IP address." \
  | CUDA_VISIBLE_DEVICES=0,1 \
    scripts/run_capped.sh -- ./build/zeromoe \
    --config configs/bench/deepseek_v41_100gib_ddr_17gib_vram_dual_gpu.toml --temp 0 --predict 64 --force-start
```

Metric: `[REQUEST-DECODE-OUTPUT]` (or `[REQUEST-DECODE-WALL]`).

### Old baseline (historic, 1.8-3.2 tok/s decode)

| Metric | Value |
|---|---|
| Decode (band) | **1.8 – 3.2 tok/s** (measured 2.18–2.22 cold; doc 2.90 cold / 4.0–4.5 steady) |
| Prefill (20 tokens) | 0.9 tok/s (startup-dominated) |
| Peak RSS | ~92 GiB |

## Tricks applied (why)

- **Cache-backed graph** (one host callback per layer) reuses the native RAM/VRAM cache; graph
  owns **zero** MoE weight bytes (`docs/deepseek_v41_changelog_2026-10-21.md`).
- Whole-prompt prefill remains the default. Use `prefill_batch_tokens` or llama.cpp-compatible
  `-ub/--ubatch-size` only when an explicit graph-batch limit is needed.
- `pin_ram_fraction=1.0` + `ram_pinned_budget_gb=40` + `pin_global_tiers` (default off) cut SSD
  reads and lift decode 5-11%.

## Numerical trace

Use `--trace-dir DIR` to capture float32 boundary tensors as `.f32` files. Optional
`--trace-layer N` and `--trace-pos N` select one layer and position. The
profiling runner exposes the same selectors and passes them to the binary as
CLI options. These are developer diagnostics; no environment aliases remain.

## Gotchas

- Decode is SSD-read + H2D-upload bound (cold misses ~55-70 ms + upload ~75 ms/token). The "steady
  state" number is higher than a cold run; the band is set for the cold 64-token recipe.
- The cold-run number varies with prompt (different routing → different cold-miss rate); to confirm
  a regression, re-run with the exact reference prompt.
- Benign teardown crash (`CUDA error: driver shutting down`) after metrics print — pre-existing.
