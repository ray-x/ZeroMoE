# Performance baselines and update rule

Rule (set by the owner, 2026-10-16): update this file every time a measured number improves, and record the config that
produced it. Any measurement more than 5% below its baseline is reported to the owner at once, with the suspected cause or
"not investigated".

Hardware: RTX 3090 (24 GB, PCIe Gen3 x16) + RTX 5060 Ti (16 GB, PCIe Gen3 x8), Xeon W-2235, 125 GB RAM, zram swap only.
Tokens are the engine's own tokenizer counts; prefill figures are the engine's `[PREFILL-DONE]` line.

## Current baseline per model

This file is a log: newer measurements were added over time, and older sections stay for comparison. These are the ones to compare with (index of
2026-12-27). A section that is not listed here is history, even if its text says "current" or "best". A readable summary is in
[supported models](../../docs/supported-models.md).

| Model | Case | Result | Date | Section |
|---|---|---|---|---|
| DeepSeek V4.1 Flash | one PC, decode | 18.0 tok/s, GSQ-RCO IQ2_XXS | 2026-12-13 | [open](#gsq-rco-single-host-cpu-lane-prefill-rounds-dynamic-slots-2026-12-13-now-the-profile-and-defaults-a73d9a03) |
| DeepSeek V4.1 Flash | one PC, 16K prompt | about 1,050 tok/s, UD-IQ1_M | 2026-12-22 | [open](#cleaned-recipe-current-baseline-2026-12-22) |
| DeepSeek V4.1 Flash | two PCs | 169 prefill, 32.8 decode, 40.8 with DSpark, GSQ-RCO IQ2_XXS | 2026-12-16 | [open](#committed-binary-results-source-efdb52b6-binary-c1e10146) |
| GLM 5.3 Flash | decode | 16.7 tok/s, 18.0 with MTP, AJ-IQ2_XXS | 2026-12-13 | [open](#glm-53-flash-and-qwen-38-flash-speculation-and-greedy-device-argmax-2026-12-13-rtx-3090--rtx-5060-ti) |
| GLM 5.3 Flash, Ling 3.1 Flash | prompt | 302 and 74 tok/s | 2026-12-25 | [open](#shared-batched-prefill-glm-53-flash-ling-31-flash-and-deepseek-v41-flash-2026-12-25-rtx-3090--rtx-5060-ti-perfshared-prefill) |
| GLM 5.3 | one PC, decode | 1.9-2.1 tok/s | 2026-10 | [open](#trial-47-page-reusing-eviction-zeromoe_offload_retarget1----peak-205-toks-long-output-191-toks) |
| GLM 5.3 | two PCs, decode | 9.0 tok/s with NextN | 2026-11-27 | [open](#glm-53-ud-iq2_m-two-hosts-split-39-nextn-pipelined-decode-2026-11-27-master-d6f4b9e-builds----current-best-glm-53-decode-performance-only-not-parity-validated) |
| Qwen 3.8 Flash | 16K prompt | 2,016-2,047 prefill, 59-60 decode, 75-78 with MTP, Q2_0 experts | 2026-11-26 | [open](#qwen-38-flash-next-q2_0-expert-artefact-single-rtx-3090-16k-prompt-plain-and-mtp-2026-11-26----current-baseline-pre-gpu_unlock-gpu_unlock-version-section-above-within-noise) |
| Qwen 3.8 Flash | 2K prompt, long reply, host B | 97-100 tok/s with MTP, Q2_0 experts | 2026-12-25 | [open](#qwen-38-flash-next-q2_0-expert-artefact-host-b-rtx-3090-alone-2k-prompt-1500-token-reply-mtp-2026-12-25----host-b-long-reply-baseline) |
| Qwen 3.8 Flash | 3090 + 5060 Ti | 45 tok/s with MTP, UD-IQ3_XXS | 2026-11-29 | [open](#qwen-38-flash-ud-iq3_xxs-rtx-3090--rtx-5060-ti-midtxt-mtp-n1-2026-11-29----current-baseline-two-gpu-whole-layer-decode) |
| Qwen4-35B-A3B | decode | 130 tok/s, 162 with MTP, UD-IQ4_NL | 2026-12-27 | [open](#speed-review-of-every-model-after-the-automatic-setup-2026-12-27) |
| Qwen4-35B-A3B | prompt | 4,195-4,210 tok/s, UD-IQ4_NL | 2026-12-06 | [open](#qwen4-35b-a3b-ud-iq4_nl-prefill-at-146k-tokens-rtx-3090-2026-12-06) |
| Inkling 2 Mini | decode with DSpark | 88-92 tok/s, UD-IQ3_XXS, RTX 5060 Ti | 2026-12-13 | [open](#inkling-2-dspark-our-own-draft-vocabulary-now-the-default-2026-12-13-rtx-5060-ti) |
| MiniCPM5 15B | both | 204 decode, 6,662 prefill, IQ2_M | 2026-12-25 | [open](#minicpm5-15b-a25b-iq2_m-all-on-one-gpu-2026-12-25) |
| NemoChonk Flash 422B | both | first baseline, GSQ-RCO IQ2_XXS; newer numbers on the model page | 2026-12-25 | [open](#nemochonk-flash-422b-a24b-preview-host-b-rtx-3090--rtx-2080-ti-2026-12-25----first-baseline) |
| MiMo V2.6 Flash | prompt, host B | 325 tok/s with 15,634 tokens, GSQ-RCO 3-bit | 2026-12-27 | [open](#speed-review-of-every-model-after-the-automatic-setup-2026-12-27) |
| MiMo V2.6 Flash | both | 13.4-15.7 decode, GSQ-RCO 3-bit; prefill on the model page | 2026-10-23 | [open](#mimo-v26-flash-and-the-ling-gate-2026-10-23-rtx-3090--rtx-5060-ti-ggml-027-patched-build) |
| Ten models | started with `--model` only | see the tables | 2026-12-27 | [open](#other-models-from-the-model-path-alone-2026-12-27) |

## Model files behind the numbers

Rule: every performance record names its model file (name, quant, size, bits per weight) and the code it ran on. Size, bpw and the
quant mix are computed from the GGUF headers (`file bytes * 8 / parameters`, parameters from the tensor shapes), not from file names.

### GLM-5.3-Flash: AJ IQ2_XXS vs GSQ-RCO 3.0-bit (verified 2026-10-30)

Both files hold the same model: 313.327 B parameters, 1383 tensors, 45 layers (34 KDA + 11 DSA), 288 experts per MoE layer.

| | AJ IQ2_XXS | GSQ-RCO 3.0-bit |
|---|---|---|
| file | `/home/ray/vllm-workspace/GLM-5.3-Flash/GLM-5.3-Flash-AJ-IQ2_XXS-0000{1,2}-of-00002.gguf` (NVMe) | `/data/sda/models/glm53flash/GLM-5.3-Flash-GSQ-RCO-3.0bit.gguf` (SATA SSD) |
| size | **87.35 GB (81.35 GiB)**, 2 shards | **117.48 GB (109.41 GiB)**, 1 file |
| average bits per weight | **2.230** | **3.000** |
| parameters / tensors | 313.327 B / 1383 | 313.327 B / 1383 |
| experts | IQ2_XXS 91.0%, IQ2_S 6.2% | Q2_K 83.3%, Q3_K 6.9%, Q4_K 6.9% |
| non-expert tensors | Q6_K 8.63 B params, Q8_0 0.20 B | Q8_0 8.43 B params, BF16 0.32 B |
| expert bytes | 79.7 GB | 107.2 GB (1.345x) |
| placement | whole-layer (3090 + CPU), no offload pool | offload pool 88 GiB, 14.2 GiB hot on the 5060 Ti |
| CPU expert kernel | AVX-512 IQ2_XXS dot (patch 0009) | ggml stock AVX2 Q2_K dot |
| decode, 3090 + 5060 Ti | **70.1 ms = 14.3 tok/s** | **70.8 ms = 14.1 tok/s** |
| decode, 3090 only | 6.5-8.5 tok/s (whole-layer) | 10.7 tok/s (2026-10-29, with the since-removed release; **not re-measured cleanly**: pool 84 runs of 2026-10-30 were contaminated by compile load, 9.42 and 8.11 tok/s, invalid) |
| code the decode number was measured on | 2026-10-15/16: record commit `e247325` (the 70.1 ms row is dated 10-15, just before it; the exact binary commit was not recorded), `build_native`, ggml fork `~/work/ggml-iq2xxs` + patches 0006-0008, 15.0 GiB hot on the 5060 Ti, `GPU1_MIN_LAYER=31`, AJ-fitted ranking | 2026-10-30: master `483d087c5f9a` (binary stamped clean, source snapshot `f3ef9739`), ggml llama.cpp `8baabd53b` + patches 0001-0017 + host-node 0001-0003 (manifest `bc15a892`), 14.2 GiB hot, shipped ranking |
| **same-binary decode, 3090 + 5060 Ti** (master `483d087c5f9a`, same flags, same 6 prompts, 550 decode tokens, 14.2 GiB hot on the 5060 Ti, offload pool 88 GiB, shipped ranking, 2026-10-30) | **75.4 ms = 13.26 tok/s** (mean load 4.8, min 56.2 GiB available) | **70.8 ms = 14.13 tok/s** (mean load 13.1, min 30.8 GiB available) |
| prefill | 243-272 tok/s (800-5100 token prompts, batched graph prefill) | 20-31 tok/s (20-104 token prompts; not comparable) |

**The "decode, 3090 + 5060 Ti" row was measured on different code for the two files**, so 70.1 vs 70.8 ms is not a controlled comparison (code, ggml,
hot-set size, placement, prompt and ranking all differ). The controlled row is the "same-binary decode" row: on identical code, flags and prompts AJ
is **4.6 ms slower** (75.4 vs 70.8 ms, one run each, within about 3 ms run-to-run noise of a tie) although it reads 26% fewer expert bytes; the 70.1 ms
record is not reproduced on the current code with these prompts (it used one prompt, tokens 16-32, whole-layer placement, a ranking fitted to that
prompt). The AJ run used the offload pool too (pool 88 holds all of AJ's experts), not the whole-layer placement of the old record. The files are also different models (teacher-forced top-1
agreement 77%, mean KL 0.35). The GSQ-RCO file reads 34.5% more expert bytes per token; its CPU kernel is a different, less optimised one.

## NemoChonk-Flash-422B-A24B Preview, host B (RTX 3090 + RTX 2080 Ti) (2026-12-25) -- first baseline

**Model file:** `NemoChonk-Flash-422B-A24B-Preview-GSQ-RCO-IQ2_XXS-0000{1,2,3}-of-00003.gguf`, 124.71 GB (116.1 GiB), experts mostly
IQ2_XXS (104.9 GiB); shard hashes in `docs/models/nemochonk-flash.md`. **Host:** Xeon W-2255 (10 cores), 125 GiB RAM, PCIe 3.0, governor
`performance`. **ggml:** `a48159cd9` + patches up to 0050. All experts are in DDR or VRAM, no disk reads during decode.

| Workload | Code | Prefill tok/s | Decode tok/s |
|---|---|---:|---:|
| 3090 only, 1 + 255 tokens, context 256, 10 threads | `ea737389` | - | **15.60** (llama.cpp `-ncmoe 46`: 9.87) |
| Both GPUs, `configs/nemochonk-flash.toml`, 263 + 118 forced tokens, context 8192, 9 threads, 2 launches | `99cca131` | 43.1, 44.0 | **16.40, 16.39** |
| Same without prefill op-offload and phase cache | `ea737389` | 35 | 17.28 |
| Same config, 3090 alone | `c22866e0` | 43.3 | **16.30** |
| Same config, both GPUs, 2,663-token prompt + 64 free-running tokens | `c22866e0` | **145.5** | 18.62 |

**Expert swapping and direct loading (2026-12-26, `67fece40`, on by default), current numbers:** `bench/prompts/mtp_suite`, free-running, context 2048,
`--verbosity 3`, harmonic mean over the prompts, one value per launch. Host A: Xeon W-2235, local model files, 10 threads, governor `performance`. Host B: 9
threads, governor **`powersave`** (the other host B rows in this section used `performance`).

| Host and test | Fixed list | Swapping | Swapping + MTP |
|---|---|---|---|
| A, 3090 + 5060 Ti, 6 prompts x 200 | 16.14, 16.17 | **19.49, 19.48** | 19.14 |
| A, 3090 + 5060 Ti, 2 prompts x 1,000 | 15.56 | **19.13** | - |
| A, 3090 + 5060 Ti, session of short and 2,862-token prompts, context 4096, `67bdc0b0` (long prompts read at 168 tok/s) | 15.29 | **18.71** | - |
| B, the same session, `67bdc0b0` (long prompts read at 154 tok/s) | - | **19.03** | 17.20 |
| A, 3090 alone, 2 prompts x 200 | 14.41 | **18.45** | - |
| B, 3090 + 2080 Ti, 6 prompts x 200 | 16.82, 16.81 | **19.91, 19.91** | 20.43; `e933578e`: 20.23, 20.30, 20.24 |

MiMo V2.6 Flash 3-bit uses the same phase cache (2,048 MiB, 64 tokens, host B): 14.53, 14.65 at `67bdc0b0` (`powersave`), 14.67 on master before
the NemoChonk work.

**Long replies, and MTP after its policy and VRAM fixes (2026-12-26, plain from `67bdc0b0`, MTP from `88e3d484` to `c9d964ac`):** context 4096, same hosts and governors, one value per launch.
Long replies are 4 prompts x 1,000 tokens; the mixed session is the one in the table above.

| Host | Test | Swapping | Swapping + MTP |
|---|---|---|---|
| A, 3090 + 5060 Ti | long replies | **19.68, 19.69** | 18.70 |
| A | mixed session | **18.68** | 17.44 |
| B, 3090 + 2080 Ti | long replies | 19.84, 19.95 | 20.24, 19.57, 20.23 |
| B | mixed session | **19.04** | 18.59, 18.77, 18.74 |

GLM-5.3 Flash AJ-IQ2_XXS with MTP shares this code (`configs/bench/glm53flash_mtp_offload_pool.toml`, 3090 + 5060 Ti, 32 + 200 tokens): 17.40 tok/s on master
`d226e98c`, 17.47 at `9f8ef84a`, identical text and accepted drafts (115 of 168).

**36-prompt expert ranking (2026-12-26):** six held-out prompts x 300 tokens, both GPUs: 15.29, 15.32 with the 10-prompt ranking, **16.49, 15.96**
with the 36-prompt ranking (about +6%).

**MTP before swapping (2026-12-26, `59e46c49`, off by default):** draft `mtp-NemoChonk-Flash-422B-A24B-Preview-MXFP4.gguf` (9.44 GB), one draft token, six
prompts of `bench/prompts/mtp_suite` x 200 tokens, context 2048, one value per launch:

| Host | Plain | Draft on the second GPU | Draft experts on the CPU |
|---|---|---|---|
| B (3090 + 2080 Ti) | 16.31, 16.11, 16.68 | 17.68, 16.52 | 17.17 |
| A (3090 + 5060 Ti, model over NFS) | 15.54, 16.01 | 15.51 | 13.92 |

Plain decoding is unchanged by the MTP code: logits bitwise identical, 16.20 and 16.46 tok/s against 15.41 and 16.53 before it (alternating launches,
263 + 118 forced tokens, 10-prompt ranking).

## Shared-code regression check for the NemoChonk branch (2026-12-25/26)

Clean master `8e7d15e2` against `feat/nemochonk`, same ggml, one run per build, `--verbosity 3`, `[REQUEST-DECODE-WALL]` unless noted.
Generated text or tokens are identical in every pair.

| Model | GPUs | Master | Branch |
|---|---|---:|---:|
| Qwen 3.8 Flash UD-Q2_0, hybrid K 11,923, 28 + 200 tokens | 3090 | 58.5 | 57.5 |
| GLM-5.3 Flash AJ-IQ2_XXS, whole-layer | 3090 | 9.02 | 8.97 |
| GLM-5.3 Flash AJ-IQ2_XXS, offload pool, no MTP | 3090 + 5060 Ti | 16.63 | 16.67 |
| Ling 3.1 Flash AD-IQ1_S, 32-token check (`[REQUEST-DECODE-OUTPUT]`) | 3090 + 5060 Ti | 6.52 | 6.68 |
| DeepSeek V4.1 Flash UD-IQ1_M, prefill config | 3090 + 5060 Ti | 13.60 | 13.64 |
| GLM-5.3 UD-IQ2_M, SSD offload | 3090 + 5060 Ti | 1.59 | 1.60 |
| MiMo V2.6 Flash 3-bit, 90 GiB DDR (`[REQUEST-DECODE-OUTPUT]`) | host B | 15.23 | 15.02 |

- **Ling is below its 10.07 tok/s baseline of 2026-10-23 on master too** (676 expert loads from the model file in 32 tokens; cause not
  investigated).
- **Never measure speed with `--verbosity 5`.** DEBUG attaches a per-node timer to the graph: Qwen drops from 58 to 19 tok/s, GLM-5.3 Flash
  by about 5%, and Ling aborted until the timer was disabled for graphs with the early CPU lane.

## GLM-5.3-Flash (AJ IQ2_XXS), graph-native MTP, 3090 + 5060 Ti (2026-11-01)
**Model files:** target `GLM-5.3-Flash-AJ-IQ2_XXS-0000{1,2}-of-00002.gguf` (87.35 GB, 2.230 bpw), draft `GLM-5.3-Flash-MTP-Q4_K.gguf` (4.27 GiB, one NextN layer, 288 routed experts). **Code:** branch `codex/glm-draft-support` merged with master `4aab666`; ggml `8baabd53b` + patches 0001-0017 + host-node 0001-0003; see `git log -- configs/bench/perf-baselines.md` for the commit that records this row.

Config: `configs/bench/glm53flash_mtp_offload_pool.toml` (`spec_draft_n_max = 2`, `spec_draft_cpu_moe`, `graph_gpu1_hot_gib = "auto"`, window assist 6/2), `--threads 10`,
`--graph-offload-usage-file docs/ssd-offload/data/glm53flash_usage_base_plus_decode100.txt --graph-alloc-floor-mib 512`, run under `scripts/run_capped.sh --limit-gb 112`.
Workload: the 18 held-out coding prompts of `tests/moe_usage_survey/prompts` (every 4th of the coding categories; `bench/make_survey_sets.py`-style split), 96 greedy tokens each,
one engine session, aggregate `Rates: decode=` figure (per-request graph setup included). Plain decode uses the same prompts, `pool_base` config, 13 GiB hot on the 5060 Ti, default assist (3/1).

| Metric | Baseline | Config / note |
|---|---|---|
| decode, MTP k = 2 | **14.38 tok/s** (1,728 tokens / 120.2 s) | clean tree 2026-11-01; first MTP number above plain decode on this placement |
| decode, plain, same prompts | 13.37-13.49 tok/s | 13.49 earlier build, 13.37 clean tree; 35% of routed experts cold (2.8 per layer per token) |
| decode, MTP k = 2, GSQ-RCO 3.0-bit file | 14.42 tok/s (plain 13.59) | host_ram_gb = 26 (the 16 GB host budget refuses the window graph's lane scratch for this file) |
| decode, palindrome prompt, steady (pos >= 30) | MTP 16.5 tok/s (window 136 ms), plain 16.1 tok/s (62 ms) | single prompt, 160 tokens, 14.2 GiB hot for plain, auto (12.2 GiB) for MTP |
| verify window, 4 tokens, palindrome | 171 ms with window assist 6/2 (220 ms without) | `[GGML-GLM5NEXT-WINDOW-TIME]`, median |
| draft | 5.1 ms per step with the draft's experts on the CPU (2.8 ms on the GPU); 0.71 GB VRAM instead of 5.09 GB | `spec_draft_cpu_moe` |

Not baselines: promotion (`graph_promote_budget`) is break-even (14.35 tok/s with, 14.35 without); DFlash2 is slower (11.0 tok/s at k = 3, 5.6 at the published block of 8). Details and the full sweep: `docs/models/glm53-flash.md`.

## GLM-5.3-Flash (AJ IQ2_XXS), 3090 + 5060 Ti
**Model file:** `GLM-5.3-Flash-AJ-IQ2_XXS-0000{1,2}-of-00002.gguf`, IQ2_XXS/IQ2_S experts, 87.35 GB (81.35 GiB), 2.230 bpw. **Code:** record commit `e247325` (2026-10-16), older ggml fork; see the table above.


Config: `configs/testing/glm53flash_AJ_IQ2XXS_spread_offload.toml` (`moe_cache_gb = 15.0`, `context_size = 8192`), recipe env
`bench/glm_recipe_env.sh` (`CUDA_VISIBLE_DEVICES=0,1`, `GPU1_HOT_GIB=15.0`, `GPU1_MIN_LAYER=31`, `CPU_THREADS=10`, ranking
`docs/ssd-offload/data/glm53flash_usage_base_plus_decode100.txt`, `FULL_GRAPH_PREFILL=1`, `PREFILL_OP_OFFLOAD=1`).
Prefetch ring on (2 sets, drain, chunk 2), DDR pool 60-76 GiB, batch default 2048.

| metric | baseline | date | notes |
|---|---|---|---|
| prefill, 805 tokens | **251 tok/s** (3.20 s) | 2026-10-15 | `OFFLOAD_PINNED=1.0` |
| prefill, 814 tokens | 243 tok/s (3.35 s) | 2026-10-16 | recipe default `OFFLOAD_PINNED=0.5` (-3%) |
| prefill, 1689 tokens | 264 tok/s | 2026-10-16 | one graph |
| prefill, 3867 tokens | 263 tok/s | 2026-10-16 | 2048 + 1819 |
| prefill, 5117 tokens | 232 tok/s | 2026-10-16 | 2048 + 2048 + 1021 |
| prefill, 4090 tokens (peak) | **272.7 tok/s** | 2026-10-16 | full record: `docs/perf-record-2026-10-16.md` |
| prefill, 2083 tokens | 191 tok/s (was 146: tail stepped) | 2026-10-16 | fixed: first batch shortened so the tail >= 64 |
| decode, tokens 16-32 | 70.1 ms/token | 2026-10-15 | `moe_cache_gb` 15.8 -> 15.0: 70.7 (+0.9%) |
| prefill, before this work | 159 tok/s (5.05 s) | 2026-10-14 | for the record |

## GLM-5.3-Flash (GSQ-RCO 3.0-bit, Q2_K/Q3_K/Q4_K), offload pool 88 GiB, 0 SSD misses
**Model file:** `GLM-5.3-Flash-GSQ-RCO-3.0bit.gguf`, Q2_K/Q3_K/Q4_K experts, 117.48 GB (109.41 GiB), 3.000 bpw. **Code (version hash):** master `483d087c5f9a` (clean stamp) for the 2026-10-30 rows; the 2026-10-29 rows ran on branch builds `ce4c313` / `4b94bb8` (`glm-lane-diag`, same GLM code plus the since-removed dense host-copy release), ggml `8baabd53b` + patches 0001-0017 + host-node 0001-0003 throughout.


Config and recipe: `docs/models/glm53-flash.md` (GSQ-RCO section). 100 tokens, `--temp 0`, palindrome prompt; steady decode =
tokens 21-99 `FULL-DECODE-TIME`. Box load 12-14 from other jobs during the runs (slight underestimate). Branch commit `4b94bb8`.

| metric | baseline | date | notes |
|---|---|---|---|
| decode, 3090 + 5060 Ti (14.2 GiB hot), 10 decode threads | **70.5-71.1 ms/token = 14.1-14.2 tok/s** | 2026-10-29 | lane wait 21 + compute 39 ms; 3 runs |
| decode, same, via `bench/glm_gsqrco_pool.sh` (6 attempts) | **70.8 ms = 14.12-14.13 tok/s** (2 runs); 72.3 / 76.4 ms = 13.8 / 13.1 (neighbour compile + python at the same time); 85.7 ms = 11.7 (heavy compile); 1 crash | 2026-10-29 | the shared host makes single runs noisy: quote the best clean run and the spread. Crash: `cudaMemcpyAsync ... invalid argument` in `ggml_backend_cuda_buffer_set_tensor` right after prefill (open, see docs/models/glm53-flash.md) |
| decode, same, 6 threads | 76.9 ms = 13.0 tok/s | 2026-10-29 | |
| decode, same + K-quant GPU assist | 90.7 ms = 11.0 tok/s | 2026-10-29 | worse, assist off |
| decode, 3090 only, 6 threads | 93.8 ms = 10.7 tok/s | 2026-10-29 | 15.7 GiB MemAvailable minimum |
| decode, **3090 + 2080 Ti (9.0 GiB hot)**, pool 88, 10 threads | **68.1 ms = 14.69 tok/s** (STATS 14.77; p50 68.6, p95 73.9; best token 48.9 ms = 20.4 tok/s) | 2026-11-09 | `ee7001d` dirty, CUDA `86;75`; early-ready lane disabled for this run (`graph_early_ready=false`) after the GPU1-hot marker split hit the scheduler-bridge assert; that assert was the `EarlyReadyLane` `magic` bug, fixed in `d3a1942`, and the lane then measured slower (see the lane row); 1,126 hot experts (9.00 GiB) on the 2080 Ti, 1,397 slots (12.4 GB) on the 3090, cold routes 54.9%; prefill 22.77 tok/s (23 tokens). Config keys: `graph_gpu1_hot_gib=9.0`, `graph_alloc_floor_mib=512` |
| decode, same box, **6 pilot prompts x 100 tokens**, shipped ranking, synchronous CPU lane | **69.1 ms = 14.47 tok/s** (per request 14.51/13.72/14.22/14.76/14.33/14.86) | 2026-11-09 | matched control for the ranking A/B; `graph_lane_with_gpu1=false`; 1,126 hot experts |
| decode, same prompts and box, **pilot6 GSQ ranking** | **62.7 ms = 15.96 tok/s** (+10.3%; per request 16.42/15.73/15.93/16.43/15.82/15.05; p50 62.2, min 48.3 ms = 20.7 tok/s) | 2026-11-09 | **IN-SAMPLE**: the ranking was built from these same six prompts; not a held-out gain. 1,144 hot experts, 594 graph decode runs, 0 legacy dispatches |
| decode, same prompts/ranking, **overlap lane enabled** | 67.0 ms = **14.92 tok/s** (per request 15.31/14.76/14.84/15.33/14.77/13.97) | 2026-11-09 | The lane now works after fixing the `make_unique<EarlyReadyLane>(layer)` C++20 aggregate-init `magic` corruption (42 bridge runs/token, 0 fallbacks), but it is slower than the synchronous 15.96: wait 3.8 + compute 6.4 ms/token, and the extra fork/handoff/merge outweighs the overlap. Keep `graph_lane_with_gpu1 = false` for this profile |
| decode, 3090 + 5060 Ti, 6 pilot prompts, current ranking (A) | 70.8 ms = 14.13 tok/s (550 tokens) | 2026-10-30 | fixed binary (master `483d087`), full-graph prefill on, box otherwise quiet (`python` only) |
| decode, same prompts, ranking = base + the GSQ-RCO pilot counts (B) | **63.1 ms = 15.84 tok/s** (+11%) | 2026-10-30 | **IN-SAMPLE**: the ranking was built from these same 6 prompts, so this is an upper bound for unseen prompts, not a general result. Cold routes 54% -> ~41% (offline model predicted ~61 ms). `GLM_RANKING=<mix file>` in the launcher; file built by `bench/make_mix_ranking.py` from `docs/ssd-offload/data/glm53flash_gsqrco_pilot6_usage_decode.txt` |
| decode, 3090 + 5060 Ti, 6 pilot prompts, resident-expert headroom (550 tokens, shipped ranking, 3 clean runs, 0 contaminated samples each; master `483d087c5f9a`) | baseline 14.2 GiB hot on the 5060 Ti + 12.4 GB 3090 cache: **69.7 ms = 14.35 tok/s**; 15.0 GiB hot: 70.1 ms = 14.26 tok/s; 15.0 GiB hot + 13.4 GB 3090 cache: 68.9 ms = 14.51 tok/s | 2026-10-30 | **no measurable gain** (best case -0.8 ms, inside run-to-run noise): about +3% resident experts do not move decode. An earlier attempt at the same three configurations was discarded: a neighbour's CUDA compile overlapped every run and moved the baseline itself from 70.8 to 75.1 ms |
| decode, 3090 + 5060 Ti, 6 pilot prompts, Q2_K dot **stock AVX2 vs AVX512-VNNI two-blocks-in-flight** (550 tokens, same binary master `483d087c5f9a`, private libggml-cpu built twice from one source tree with identical flags, 4 clean runs, 0 contaminated samples) | stock 69.0 / 69.4 ms (14.48 / 14.41 tok/s); patched 70.9 / 71.2 ms (14.10 / 14.04 tok/s) | 2026-10-30 | **no gain, 1.9 ms slower** (alternating stock, patched, stock, patched; stopped after two rounds). The kernel is bit-exact and 1.11x faster in the standalone microbenchmark (`bench/q2k_dot_bench.cpp`), but not in the engine, consistent with the lane being bound by memory access and thread sync rather than the dot's instruction count; other agents saw no gain from AVX/VNNI Q2_K either. Not adopted |
| prefill, 2,313-token prompt, GLM full-graph default (planner margin 1 GiB; `a4c3572`, 3090 + 5060 Ti, pool 88, default 12.4 GB cache) | completes in 408 s = **5.7 tok/s** (408-token chunks, cold experts on the CPU) | 2026-10-30 | previously crashed with GPU out of memory (0.15 GiB margin); `graph_prefill_op_offload = true` runs out of memory again (3090 peak 24,112 of 24,576 MiB); short prompts (13-104 tokens) prefill at 20-31 tok/s |
| decode, 3090 + 5060 Ti, 6 pilot prompts, **5060 Ti hot branch before the CPU lane marker** (550 tokens; A = master `7373073`, B = A + `12c6499`; same binary setup, A/B/B/A order) | clean runs: **A 70.5 ms (14.19 tok/s), B 69.8 ms (14.32 tok/s)**; A 72.4 (clangd load, marginal); a second B run 619.7 ms invalid (compile storm, 2,337 `cc1plus` samples) | 2026-10-30 | logits **bitwise identical** to A on all 8 teacher-forced steps (full-graph prefill), but **no measurable gain** (-0.7 ms, inside noise; predicted ~7 ms); not merged (branch `glm-gpu1-concurrent`); cause of the missing gain not yet diagnosed, see `~/Projects/ZeroMoE-handoff/glm-handoff-2026-10-30.md` |
| Q2_K x Q8_K CPU dot, stock AVX2 vs 512-bit (`bench/q2k_dot_bench.cpp`) | 8.3 vs 8.2 GB/s (1 thread), 30.0 vs 29.9 (6), 37.5 vs 38.1 (10); bit-exact | 2026-10-29 | no gain from a wider kernel; DRAM read limit on this box is ~60 GB/s (6-12 threads), the dot reaches ~63% of it |
| decode, 3090 only, pool 80 | 190 ms = 5.3 tok/s (5.8 with assist) | 2026-10-29 | ~2 SSD misses/token |

## gpu_unlock version (2026-11-27): Qwen 3.8 and DeepSeek-V4.1 re-measured with the GPU unlock -- differences within noise
**Version label: `gpu_unlock 2.0.0`** (DKMS kernel module, "Ampere pre-driver hardware unlock", kernel command line `gpu_unlock.targets=all`), NVIDIA open driver
`620.70.06` (unchanged string), kernel `6.18.60-2-cachyos-lts`. The unlock is documented as up to 2x FP16/BF16/TF32 tensor throughput, +25-55% LLM prefill. Rows
labelled "pre-gpu_unlock" are the 2026-11-26 baselines below (stock GPUs); this section is the gpu_unlock version. Measured in two states: after the first reboot
(~10:10 AEDT; the module was not yet effective, `tools/gpu_bench.cu` read stock) and after the second reboot (module effective on the 3090s, see below). Same binaries (master `a30ba27`, provenance clean), configs, prompts and
commands as the 2026-11-26 sections; host A `performance` governor, host B `powersave` as before. Raw logs: `build_mtp_results/2026-11-27-after-unlock/`
(host A), `~/qwen-after-unlock-2026-11-27/` (host B), not tracked.

| workload | pre-gpu_unlock (2026-11-26) | first reboot, module not effective (2026-11-27) |
|---|---|---|
| Qwen 3.8, host A, plain 64 tok | 58.63, 59.87 | 60.35, 61.19 tok/s |
| Qwen 3.8, host A, MTP 64 tok | 65.93 | 65.51 |
| Qwen 3.8, host A, MTP 400, reference text | 75.0-77.9 | 76.51 (75.83-76.76) |
| Qwen 3.8, host A, 16K prefill | 2,047 / 2,016 | 2,060 / 2,045 / 2,020 tok/s |
| Qwen 3.8, host B, plain 64 tok | 58.88 | 61.90 |
| Qwen 3.8, host B, MTP 64 tok | 79.03 | 74.78 |
| Qwen 3.8, host B, MTP 400, reference text | 83.01 | **82.99** |
| Qwen 3.8, host B, 16K prefill | 2,026 / 1,989 | 2,044 / 2,001 tok/s |
| DeepSeek-V4.1 single host A, decode (959-token prompt, 64 forced tokens) | 31.76, 31.73 | 32.08 (30.35-32.09); 32.13 earlier the same day before the reboot |
| DeepSeek-V4.1 single host A, prefill | - | 98.0 tok/s (97.75 before the reboot) |
| DeepSeek-V4.1 two-host DSpark pipe, 512 tokens | 39.79, 41.23 | 40.41 (40.40 and 42.08 before the reboot) |

Free-running MTP numbers (host A 74.5 -> 77.5, host B 79.2 -> 90.6 at 400 tokens) follow the generated text and are not comparable; use the
reference-text rows. Plain and MTP-64 moves of +-5% are inside the rep-to-rep ranges. Tokens of the DeepSeek single-host gate are identical.

`tools/gpu_bench.cu` (FP32 FMA/add/mul, cuBLAS tensor GEMMs, copy bandwidth; `nvcc -O2 -o gpu_bench tools/gpu_bench.cu -lcublas`), after the reboot:

| GPU | FP32 FMA TFLOPS | tensor F16, F32 acc | tensor BF16, F32 acc | tensor F16, F16 acc | TF32 | INT8 Tops | copy GB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3090 (host A) | 33.4 | 78.0 | 78.2 | 126.5 | 39.9 | 62.9 | 843 |
| RTX 3090 (host B) | 33.3 | 78.4 | 78.2 | 128.4 | 40.1 | 63.5 | 843 |
| RTX 5060 Ti (host A) | 23.6 | 50.7 | 50.7 | 100.2 | 25.0 | 194.9 | 382 |
| RTX 2080 Ti (host B) | 11.1 | 63.5 | 8.6 (no BF16 tensor path) | 110.5 | 15.9 | 45.2 | 485 |

The F32-accumulate tensor rate is still 0.5-0.6x the F16-accumulate rate on every card, the GeForce stock ratio; an active 2x unlock would show them
equal. No before-the-reboot run of this tool exists, so this is compared with the stock ratio, not with a measured earlier value.

### gpu_unlock 2.0.0 effective (second reboot, `gpu_unlock.targets=all`), host A only
After the bootloader change `tools/gpu_bench.cu` shows the unlock on both 3090s: tensor F16 with F32 accumulate 78 -> 120.7 (host A) / 118.7 (host B) TFLOPS,
BF16 78 -> 122.4 / 124.3, TF32 40 -> 71.4 / 71.1; F16 accumulate (126-128), INT8 (63-65) and copy bandwidth (843) unchanged; FP32 FMA 33.4 -> 29.4 TFLOPS (-12%, both
cards, cause not investigated); the RTX 5060 Ti is unchanged (not an Ampere card, 51.0 F32-accumulate). Host B's RTX 2080 Ti did not come up on this boot: with
`targets=all` the Ampere-only module also claimed the Turing card's registers (`NVRM: request_mem_region failed for 16M @ 0xfa000000`, probe error -1); `targets=0000:17:00.0`
(the 3090) is the fix. So host B and the two-host runs are not re-measured in this state. Host A, master `a30ba27`, same commands:

| workload (host A, 3090) | pre-gpu_unlock (2026-11-26) | first reboot, module not effective | **gpu_unlock 2.0.0 effective** |
|---|---|---|---|
| Qwen 3.8 plain 64 tok, decode | 58.63, 59.87 | 60.35, 61.19 | 61.40 |
| Qwen 3.8 MTP 64 tok, decode | 65.93 | 65.51 | 65.89 |
| Qwen 3.8 MTP 400, reference text, decode | 75.0-77.9 | 76.51 | 77.23 |
| Qwen 3.8 16K prefill | 2,047 / 2,016 | 2,060 / 2,045 / 2,020 | 2,118 / 2,078 / 2,074 |
| DeepSeek-V4.1 single host, decode | 31.76, 31.73 | 32.08 | 32.19 (tokens identical) |
| DeepSeek-V4.1 single host, prefill | - | 98.0 | 98.9 |

Note on the ggml used: these 2026-11-27 host A runs linked the 2026-11-14 prebuilt ggml (`build_master_ggml`), which lacks patch 0021 (MMQ rework); host B's
prebuilt has it. Host A was not re-measured on a ggml with the full series (only the DeepSeek two-host DSpark token stream was: it then matches the 2026-11-26
recording exactly, see `docs/build-ggml.md`).

**Verdict: the differences are within noise** (prefill +2-3%, decode flat; rep-to-rep ranges are 5-15%), so no further gpu_unlock tests were run. Host B and the two-host
runs were not re-measured with the module (its RTX 2080 Ti needs to be left out of `targets`, see above); their 2026-11-26 numbers remain the reference.
A rise in 3090 tensor-core throughput with F32 accumulation moved ZeroMoE's prefill by +2-3% and decode by nothing outside the noise; the
workloads are bound by memory bandwidth, the CPU expert lane and integer (quantized) kernels, not by FP16/BF16/TF32 tensor math with F32 accumulation.

## Qwen 3.8 Flash UD-IQ3_XXS, RTX 3090 + RTX 5060 Ti, mid.txt, MTP n=1 (2026-11-29) -- CURRENT BASELINE: two-GPU whole-layer decode
Config `configs/bench/qwen38-flash-iq3xxs-two-gpu-wholelayer.toml`
(`graph_gpu1_layers = "12"`, `graph_gpu1_hot_gib = 0`): decode runs layers
36-47 wholly on the 5060 Ti, one handoff in and out. mid.txt 743-token prompt,
128 generated tokens, 2 reps, interleaved, same binary. `decode_tok_s` is the
steady loop-step rate; `steady` is `[MOE-GRAPH-GATE]` runs/ms.

| metric | 1x 3090 | 2x GPU whole-layer |
|---|---:|---:|
| steady graph decode | 24.74 / 27.43 | **28.56-29.38** |
| bench decode_tok_s | 39.24 / 42.66 | **45.12-45.70** |
| p50 / p95 step ms | 34.1/58.8, 31.5/55.3 | 31.2-31.7 / 47.9-51.7 |
| decode setup | 1.70 s | 3.96 s |
| **decode wall tok/s (128 tok)** | **23.41 / 24.62** | **17.52 / 17.33** |
| decode only (wall - setup) | 33.9 / 36.6 | 38.2 / 37.4 |
| TTFT | 6.87 s | 9.58 s |

The steady win is real (+4-19%, stable 2-GPU arm vs a 24.7-27.4 one-3090
spread); the end-to-end 128-token wall is worse because of the +2.26 s
per-prompt `expert1`+`dense1` upload. Break-even ~700-3,900 generated tokens.
Gates: `--full-fit` PASS, step-0 logits bit-identical to one 3090, top-1 8/8,
MTP output text identical at 32 tokens. `n_max=1` beats `n_max=2`
(46.05/45.78 vs 42.22/43.29; acceptance 85.3% vs 65.1%).

The measurement history behind this row (ml36 split control, per-arm p95,
setup/wall breakdown, the retention attempt) is kept below.

## Qwen 3.8 Flash UD-IQ3_XXS, RTX 3090 + RTX 5060 Ti, mid.txt 743-token prompt, MTP n=1 (2026-11-29) -- history (measurements behind the current baseline)
Different artefact and workload from the Q2_0/16K baseline below; do not mix
the rows. Config `configs/bench/qwen38-flash-iq3xxs-two-gpu-wholelayer.toml`
(the last 12 layers, 36-47, run entirely on GPU 1) vs
`qwen38-flash-iq3xxs-two-gpu-mtp.toml` (ml36 per-expert split). Same binary,
same prompt, 128 generated tokens, 2 reps, interleaved. `decode_tok_s` is the
bench's steady loop-step rate (steps >= 3); with MTP n=1 a step emits ~1-1.8
tokens, so it is not generated-tokens/s. Steady graph decode is
`[MOE-GRAPH-GATE] graph_runs*1000/graph_run_ms`.

| arm (interleaved) | steady graph decode | bench decode_tok_s | p95 ms | TTFT ms |
|---|---:|---:|---:|---:|
| 1x 3090, same MTP config | 24.74 / 27.43 | 39.24 / 42.66 | 55-59 | 6,870 |
| 2x GPU, ml36 per-expert split | 26.65 / 26.73 / 26.24 | 39.61 / 42.44 / 41.83 | 54-58 | 8,400 |
| 2x GPU, whole-layer 36-47 | **28.56 / 28.63 / 28.79 / 28.80 / 29.08 / 29.38** | **45.12 / 45.29 / 45.36 / 45.41 / 45.60 / 45.70** | 48-53 | 9,580 |

Matched one-3090 vs whole-layer pairs (o3/w8, o4/w9): steady +18.8% and +4.4%,
bench +16.2% and +6.2%; the 2-GPU arm is stable (28.6-29.4) while one 3090
ranges 24.7-27.4. The 2-GPU ml36 split's +1.5-3 tok/s over one 3090 is inside
that arm's spread, so the split alone is not a reliable win; whole-layer is.
`--full-fit` passes on every arm; step-0 logits are bit-identical on all three
arms (one 3090 vs whole-layer: top-1 8/8, min cosine 0.99920). Partial blocks
are worse: 6 layers 33.55, 4 layers 31.64 at 32 tokens.

End-to-end at this 128-token length the 2-GPU arm is *slower*, because the
per-request setup dominates: decode setup 3.96 s vs 1.70 s on one 3090 (+2.26 s,
the 12.29 GiB expert1 + 0.83 GiB dense1 upload), so `decode_wall_tok_s` is
17.52/17.33 vs 23.41/24.62. Excluding setup, the decode steps themselves are
faster: (wall - setup) = 38.2/37.4 vs 33.9/36.6 tok/s. Break-even is roughly
700-3,900 generated tokens depending on the one-3090 run, so the steady win is
real but the short-run wall is not. Do not quote the bench `decode_tok_s` as
end-to-end throughput.

TTFT cost, accepted for now: 9.58 s vs 6.87 s on one 3090 (+2.7 s) and 8.4 s on
the split. Cause: the whole-layer config builds fresh `dense1` (0.83 GiB) and
`expert1` (12.29 GiB) per prompt because prefill-to-decode arena borrowing is
disabled (the prefill graph has no device-1 arenas). A retention attempt was a
no-op (the borrow branch was never taken) and its slow readings were a
neighbouring CUDA build; a correct fix needs GPU1-only retention (keep
dense1/expert1 across prefill, rebuild GPU0 arenas). Evidence:
`build_mtp_results/2026-11-29-wholelayer/` (o3/w8/o4/w9 and w1/w2/w6/w7 vs
c1/c2/c4; c3 and w3/w5 were stalls from a neighbouring CUDA build and are
excluded).

MTP under whole-layer placement (same interleaved method): `spec_draft_n_max = 1`
is the right setting -- n=1 measured 46.05 / 45.78 tok/s (steady 28.5-29) vs
n=2 at 42.22 / 43.29 (steady 20.8), because two drafts drop acceptance from
85.3% to 65.1% (56 cycles). Output identity: with MTP on, a 32-token REPL run
produced byte-identical generated text on one 3090 and on whole-layer 2-GPU
(`build_mtp_results/2026-11-29-wholelayer/ogen.log`, `wgen.log`); the only
difference in the captured stream was the `[EXPERT-PROMOTION] promoting: N
layers` log line (48 vs 36). The MTP draft head itself stays on GPU 0 in both
arms (own 2.1 GB graph, ~267 ms build); only the target verify graph
(6126 nodes, 1374 CUDA1) gets the block on GPU 1.

## Qwen 3.8 Flash Next, Q2_0-expert artefact, host B (RTX 3090 alone), 2K prompt, 1,500-token reply, MTP (2026-12-25) -- HOST B LONG-REPLY BASELINE

Model: the Q2_0-expert artefact below (62.56 GiB, 3 shards) with the Q4_K_M MTP draft, n = 2, expert promotion on, context 16,384.
2,084-token prompt, 1,500 generated tokens, the same forced tokens in every run, one request per process, `--telemetry` on.

**Environment (host B):** kernel `6.18.66-2-cachyos-lts`, NVIDIA open driver `620.85.02`, Xeon W-2255 (10 cores / 20 threads, governor
`powersave`), 125 GiB DDR, swappiness 100, RTX 3090 alone (`CUDA_VISIBLE_DEVICES=0`). **Config:**
`configs/bench/qwen38-flash-q2_0exps-mtp.toml` with only the three file paths changed. **Prompt:** the first 6,000 bytes of
`docs/models/glm53.md`. **Command:** `build/zeromoe bench --config <cfg> --bench-prompt <prompt> --bench-ngen 1500 --bench-reps 1
--bench-warmup 0 --telemetry`. The forced tokens (`spec_follow_tokens`) came from a free-running run of the old rule and were not
kept, nor were the raw logs: record new ones for the next comparison and run both arms on them. Step times were read from the
telemetry channel; tok/s leaves out the first four tokens.

| Reserved decode KV | Commit | tok/s, tokens 5-1,500 | cycle median, tokens 0-400 | cycle median, 1,260-1,500 | longest cycle |
|---|---|---|---|---|---|
| 3,328, rebuilt at 4,608 in mid-reply (old rule) | `e6607ec6` | 85.6, 85.6, 85.3 | 25.2 ms | 29.3 ms | 2,131-2,151 ms |
| 4,608 (`graph_decode_kv_capacity`) | `e6607ec6` | 96.0, 100.0 | 25.6 ms | 25.2 ms | 55-90 ms |
| 8,192 | `e6607ec6` | 94.4 | 26.4 ms | 25.1 ms | 61 ms |
| 16,384 | `e6607ec6` | 88.8 | 27.9 ms | 26.3 ms | 63 ms |
| **3,840, the request's own end (new rule)** | `8bdc39ee` | **96.9, 99.6** | 25.5 ms | 24.6 ms | 55-60 ms |

The old rule reserved 1,024 tokens past the prompt. A longer reply rebuilt the decode graph: 2.1 s, promotions lost (misses 7% ->
30%), and 10,255 instead of 11,851 hot experts from then on. The new rule reserves prompt + `max_new_tokens`, at most 4,096 tokens
ahead of the current position, because attention reads every reserved cell. Replies within 1,024 tokens of the prompt that ask for
a much larger limit pay up to about 3% per cycle; the 16K baselines (64 and 400 tokens) reserve the same as before, so they were not re-measured. Plain decode, new rule: 64.9
tok/s, no rebuild (no old-rule run of that case).

## Qwen 3.8 Flash Next, Q2_0-expert artefact, single RTX 3090, 16K prompt, plain and MTP (2026-11-26) -- CURRENT BASELINE (pre-gpu_unlock; gpu_unlock version: section above, within noise)
Same model, draft, prompt, configs and command as the 2026-11-14 section below; re-baselined after the OS update of
2026-11-15 and the decode CPU-headroom fix (`c588186`, `d121d66`). Investigation: `docs/experiments/qwen38-perf-drift-2026-11-26.md`.

**Environment (host A):** CachyOS (rolling), kernel `6.18.60-2-cachyos-lts` (PREEMPT_DYNAMIC, HZ=1000), NVIDIA open
driver `620.70.06`, CUDA `13.4.3`, GCC 16.2.1, glibc 2.44. Xeon W-2235 (6 cores / 12 threads, governor `performance`),
125 GiB DDR, swappiness 10, THP `always`. GPU 0 RTX 3090 24 GiB (PCIe gen3 x16) used alone (`CUDA_VISIBLE_DEVICES=0`);
GPU 1 RTX 5060 Ti idle. Native code `75;86;120a`.
**Source:** master `bf12dca` (provenance PASS `dirty=False`); ggml `8baabd53b` + `patches/ggml` 0001-0021 +
`patches/ggml-host-node` 0001-0004, built in-tree by CMake. Decode CPU pool 10 workers (logical CPUs - 2, the new default).
**Configs:** unmodified `configs/bench/qwen38-flash-q2_0exps-{plain,mtp}.toml` (MTP: K requested 14,000, admitted 12,059,
14.04 GiB resident). **Prompt:** `bench/prompts/long_context/p16k_s1.txt` (15,639 tokens).
**Command:** `CUDA_VISIBLE_DEVICES=0 scripts/run_capped.sh -- build/zeromoe bench --config <cfg> --bench-prompt <prompt>
--bench-ngen <64|400> --bench-reps 5 --bench-warmup 1`. `--full-fit` gate PASS. Raw logs:
`build_mtp_results/2026-11-26-qwen38-mtp-regression/` and `build_mtp_results/2026-11-26-qwen38-mtp-exact/` (not tracked).

| mode | generated | reps | decode tok/s, median (range) | prefill tok/s |
|---|---|---|---|---|
| plain | 64 | 2 x 5 | **58.63, 59.87** (54.72-60.89) | 2,047 |
| MTP, free-running | 64 | 5 | **65.93** (60.29-66.27), 28 cycles, 35 / 55 accepted | 2,016 |
| MTP, free-running | 400 | 3 | **74.54** (64.06-75.05), 164 cycles, 235 / 326 accepted (72.1%) | - |
| MTP, reference text `bench/qwen38/reference/p16k_s1-mtp-400.tokens` | 400 | 6 x 3 | **75.0-77.9**, 31.3-32.6 ms/cycle, 164 cycles, 72.1% | - |
| MTP, free-running, hot set at the Nov 14 size (K = 12,082, `graph_decode_reserve_trim_mib = 900`) | 400 | 2 x 3 | 85.72, 87.42, 145 cycles, 87.6% | - |
| MTP, same setting | 64 | 5 | 68.76, 29 cycles, 34 / 57 accepted | - |

**Use the reference text for MTP comparisons** (`ZEROMOE_MTP_FOLLOW_FILE=bench/qwen38/reference/p16k_s1-mtp-400.tokens`,
metric ms per cycle = 400 / tok/s / cycles). Free-running tok/s follows the generated text: the same build gives 74.5 or
87.4 tok/s at 400 tokens depending on 23 hot experts, at the same 31.6-32.2 ms/cycle.

Per-round breakdown on the reference text (nsys `--cuda-graph-trace=node`, 163 rounds; profiled wall is inflated, use
proportions; baseline column from handoff `qwen-baseline-2026-11-12.md` §27.23/§27.25, 64-token requests):

| term | 2026-11-26 | 2026-11-13 |
|---|---:|---:|
| GPU busy per verify window | 18.2 ms, 3,264 kernels | 18.0 ms, 3,264 kernels |
| dense mat-vec / window attention / hot experts | 8.69 / 3.51 / 2.92 ms | 8.63 / 3.47 / 2.81 ms |
| elementwise / hyper-connection + norm / GDN | 1.19 / 1.02 / 0.89 ms | 1.19 / 1.01 / 0.89 ms |
| CPU lane per round (48 layers): run / wait for GPU | 22.2 / 12.0 ms (251 us per layer) | - / 312 us per layer |
| cold-expert CPU op per round | 8.82 ms | 10.31 ms |
| distinct cold experts per layer per round | 3.19 | 3.69 (64 tok), 3.1 (400 tok) |
| draft (2.61 steps x 1.27 ms) / draft GPU busy | 3.31 / 1.48 ms | 3.12 ms |
| promotion / commit (incl. promotion) | 1.59 / 1.83 ms | 1.71 / 2.12 ms |
| routed-expert miss rate | 13.1% | - |

## Qwen 3.8 Flash Next, Q2_0-expert artefact, host B (RTX 3090 alone), 16K prompt, plain and MTP (2026-11-26) -- HOST B BASELINE (pre-gpu_unlock; not re-measured with gpu_unlock)
Same model, draft, prompt, configs and command as the host A 2026-11-26 section above, measured on the second machine (more cores).
Thread tuning below; handoff `spec-refactor-2026-11-26.md` section 9.

**Environment (host B):** CachyOS kernel `6.18.60-2-cachyos-lts`, NVIDIA open driver `620.70.06`, CUDA `13.4`, GCC 16.2.1,
glibc 2.44. Xeon W-2255 (10 cores / 20 threads, **governor `powersave`** -- host A's baseline used `performance`; not yet
re-measured with `performance`), 125 GiB DDR, swappiness 100, THP `always`. GPU 0 RTX 3090 24 GiB (PCIe x16) used alone
(`CUDA_VISIBLE_DEVICES=0`); GPU 1 RTX 2080 Ti idle. Native code `75;86;120a`.
**Source:** master `d6f4b9e` (provenance PASS `dirty=False`, binary sha256 `b21b1491...`); ggml `8baabd53b` + patches as host A.
Decode CPU pool 18 workers (logical CPUs - 2, the default), `omp_max_threads = 10`, `expert_fetch_threads = 10`,
`prefetch_worker_threads = 4` (the config's values). **Configs:** the repo's `qwen38-flash-q2_0exps-{plain,mtp}.toml` with only the
three paths changed (`/llm/models/qwen38-q2_0exps`, the draft and `draft_vocab.bin` under `/llm/models/`). MTP hot set: K = 12,053
experts admitted (15.52 GiB expert budget; host A 12,059). **Prompt:** `bench/prompts/long_context/p16k_s1.txt` (15,639 tokens).
**Command:** `CUDA_VISIBLE_DEVICES=0 scripts/run_capped.sh -- build/zeromoe bench --config <cfg> --bench-prompt <prompt>
--bench-ngen <64|400> --bench-reps <5|3> --bench-warmup 1`. `check_full_graph_moe_run.py --full-fit` PASS on every run
(`layered_s1_forwards=0`). Raw logs: `~/qwen-hostb-2026-11-26/` on host B (not tracked).

| mode | generated | reps | decode tok/s, median (range) | prefill tok/s |
|---|---|---|---|---|
| plain | 64 | 5 | **58.88** (55.65-59.17) | 2,026 |
| MTP, free-running | 64 | 5 | **79.03** (62.80-79.21), 26-27 cycles, 36-37 / 51-53 accepted | 1,989 |
| MTP, free-running | 400 | 3 | **79.19** (66.52-79.45), 170 cycles, 229 / 338 accepted (67.8%) | 1,987 |
| MTP, reference text `bench/qwen38/reference/p16k_s1-mtp-400.tokens` | 400 | 3 | **83.01** (67.41-83.17), 29.7 ms/cycle, 162 cycles, 73.6% | 2,004 |

Against host A (same text, per cycle): 29.7 ms vs 31.3-32.6 ms, 5-9% faster; plain decode equal (58.9 vs 58.6-59.9); prefill
equal (~2,000). Free-running tok/s follows the generated text (host A and B accepted different drafts), so compare MTP on the
reference text. The first measured rep of a fresh process is often 15-20% slower than the next ones (seen at 10-18 decode threads);
compare on reps 2+.

**Thread tuning on host B** (MTP, reference text, 3 reps, identical 162 cycles / 73.6% in every run, median tok/s and ms per cycle
on reps 2-3):

| `qwen4exp_decode_cpu_threads` | median | ms/cycle |
|---|---|---|
| default (18 = logical - 2) | **83.0** | **29.7** |
| 10 | 65.6 (unstable) | 33.8 |
| 12 / 14 / 16 | 80.1 / 82.0 / 81.3 | 30.8 / 30.2 / 30.4 |

| `omp_max_threads` (decode pool default) | prefill tok/s | MTP median tok/s |
|---|---|---|
| **10 (config)** | ~2,000 | 83.0 |
| 14 | ~1,990 | 83.1 |
| 18 | ~1,990 | 81.6 |

Keep the defaults: decode pool = logical CPUs - 2 (a fixed 10, right for host A's 12 logical CPUs, costs host B about 20%) and
`omp_max_threads = 10` (= physical cores). Prefill is GPU-bound (flat across thread counts). `expert_fetch_threads` and
`prefetch_worker_threads` were not swept.

## Qwen 3.8 Flash Next, Q2_0-expert artefact, single RTX 3090, 16K prompt, plain and MTP (2026-11-14)
**Model file:** `/data/sdb/qwen38-q2_0exps/qwen38-q2_0exps-0000{1,2,3}-of-00003.gguf` (62.56 GiB): UD-Q2_0 with every routed
expert requantised to Q2_0 (recipe `docs/models/qwen38-flash-q2_0-expert-requant.md`). MTP draft
`mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf` (1.9 GB), k = 2, scoring Speedy's 106,299-id `draft_vocab.bin`.
**GPU:** one RTX 3090 (`CUDA_VISIBLE_DEVICES=0`); Xeon W-2235, 10 OpenMP threads. **Source:** `qwen-launch-hiding` `0111db7`
(provenance PASS `dirty=False`), ggml `8baabd53b` + `patches/ggml` 0001-0020 + `patches/ggml-host-node` 0001-0004 built by
`scripts/build_ggml.sh`, CUDA 13.4, driver 615.78.08. **Configs:** `configs/bench/qwen38-flash-q2_0exps-{plain,mtp}.toml`.
**Prompt:** `bench/prompts/long_context/p16k_s1.txt` (15,639 tokens). `zeromoe bench`, 1 warmup rep. `--full-fit` gate PASS.
Raw logs: `build_mtp_results/2026-11-14-merge-check/` (not tracked).

| mode | generated | reps | decode tok/s, median (range) | prefill tok/s |
|---|---|---|---|---|
| plain | 64 | 2 x 3 | **60.69, 60.82** (59.22-61.01) | 2,046, 2,047 |
| MTP, free-running | 64 | 5 | **72.99** (71.71-74.26), 25 cycles, 38 accepted | 2,013 |
| MTP, free-running | 400 | 3 | **81.76** (73.36-81.91), 157 cycles, 242 accepted | 2,013 |
| MTP, same text as the pre-cleanup binary | 64 | 2 x 3 | 70.22, 67.97 (old binary 69.64, 70.09) | 2,017, 2,019 |
| 2026-11-26, 0111db7 / master before the fix (host A, linux 6.18.60 LTS, driver 620.70.06): plain | 64 | 5-6 | 25-42 | 2,032-2,036 |
| 2026-11-26, master before the fix: MTP | 64 | 6 | 47.66 (17.81-52.86), 27 cycles | 1,996 |

Superseded by the 2026-11-26 section above (the fix rows moved there).

Free-running MTP tok/s moves about +-5% with the generated text; compare configurations on identical text
(`ZEROMOE_MTP_FOLLOW_DUMP/FILE`, `docs/experiments/qwen38-mtp-decode-experiments.md`). Teacher-forced plain decode is
bit-identical to the pre-cleanup binary (64/64 logits hashes). Prefill is about 1.5% below the pre-cleanup binary
(2,075): that binary's ggml was a hand-patched tree without master's MMQ inactive-slot initialisation; cause not
verified. Speedy on the same box and prompt: 95.8 tok/s MTP with its default output-changing CPU-row deferral,
74.2 with `STRATA_VERIFY_DEFER_CPU=0`.

## Qwen 3.8 Flash Next (GSQ-RCO Q2_0), single 3090, plain decode and MTP (v0.0.1 baseline)
**Model file:** `Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-0000{1,2}-of-00002.gguf` (`/home/ray/vllm-workspace/qwen3.8-flash-next/Q2_0/`), Q2_0 experts (68.3% of 176.944 B params), IQ4_NL non-expert (28.9%), 66.42 GB (61.86 GiB), 3.003 bpw. MTP draft: `mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf` (1.9 GB).


Config: `configs/bench/qwen38-flash-q2_0-mtp.toml` (global Option-B hot set of 13,000 experts, `expert_promotion = "on"`, context 1536; the plain rows set `spec_type = "none"`
and drop the MTP keys), `CUDA_VISIBLE_DEVICES=0`, 6-thread graph CPU team (the default), 10 OpenMP threads, MTP draft Q4_K_M checkpoint with 3 draft tokens. Source `1f264ff` (tag `v0.0.1` = `06b243e`)
(master `f6afead` + `swap-b`, plus two compile fixes to master), ggml `8baabd53b` + `patches/ggml` 0001-0017 + `patches/ggml-host-node`, CUDA 13.3, driver 610.57.04, sm_86, GCC 16.2. Measured 2026-10-28, tok/s.
Artifacts (exact TOML, prompts, command, stdout, engine logs, manifest): `build_mtp_results/2026-10-28-ea2b200-mtp-suite/ (MTP), 2026-10-28-ea2b200-plain-suite/ (plain); the same suites on the previous build are in 2026-10-28-1950bee-*-suite/, and 2026-10-28-1950bee-mtp-suite-promotion-off/ is an invalid first attempt kept for the record`.

| prompt | prompt tok | generated tok | plain decode | MTP decode | speed-up | draft acceptance | MTP end-to-end* | prefill (MTP run) |
|---|---|---|---|---|---|---|---|---|
| palindrome (code, low miss) | 29 | 463 | 48.3 (47.7-48.6) | **83.0** (83.0-83.3) | 1.72x | 79.3% | 72.8 | 0.73 s |
| code review | 115 | 500 | 49.3 (49.1-50.3) | **78.3** (77.9-79.3) | 1.59x | 70.9% | 52.0 | 3.18 s |
| B-tree | 47 | 500 | 50.0 (49.8-50.6) | **79.9** (79.6-80.1) | 1.60x | 68.1% | 53.3 | 3.05 s |
| math | 89 | 500 | 47.1 (46.8-47.3) | **80.7** (80.6-81.9) | 1.71x | 84.0% | 53.3 | 3.12 s |
| leetcode | 128 | 246 | 45.0 (44.8-45.8) | **74.3** (73.7-74.3) | 1.65x | 86.8% | 37.4 | 3.20 s |
| story (high entropy) | 43 | 500 | 48.6 (48.4-49.5) | **64.1** (63.4-64.5) | 1.32x | 52.4% | 45.8 | 3.07 s |

* End-to-end is the engine's `Rates: overall=` figure: generated plus prompt tokens over prefill plus decode wall time, model load excluded. Decode is `[REQUEST-DECODE-WALL]`
  (it includes the one-time decode-graph setup, and for MTP the draft-graph setup of about 0.23 s). A separate steady-state decode rate is not logged by this build.
* Prefill is 0.74 s for the 29-token prompt but about 3.1 s for the 43-128-token prompts. That looks like a one-time prefill-graph build for longer prompts; not investigated.
* Greedy decoding (temperature 0), 500-token cap (leetcode stops at EOS after 246), 3 passes per cell, each a fresh process; ranges are min-max over the passes.

Before this baseline: the first merged MTP window gave 53.5 tok/s wall (57.7 steady) on the palindrome prompt (2026-10-27 handoff); the `swap-b` fused cold-expert op raised it to 59-68 tok/s on five of the six prompts and 49 on story. The Q2_0 dot, the draft-row change and the vectorised selector took it to the table above.
Without promotion (the old default, `qwen4exp_expert_promotion = "off"`; pass 1 of the first attempt), MTP decode is 77.2 / 66.2 / 56.9 / 50.3 / 69.8 / 31.6 for palindrome / review / B-tree / math / leetcode / story, so promotion is worth
+4% (leetcode) to +104% (story): +7% palindrome, +19% review, +39% B-tree, +61% math. The key is now `expert_promotion` and defaults to `auto`: on when MTP is on, off otherwise (plain decode needs `"on"` to reproduce the plain rows above).

## Qwen 3.8 Flash (UD-IQ1_M), single 3090
**Model file:** `Qwen3.8-Flash-Next-UD-IQ1_M-0000{1,2,3}-of-00003.gguf` (`/home/ray/vllm-workspace/qwen3.8-flash-next/UD-IQ1_M/`), experts IQ4_NL/IQ1_M/IQ2_XXS (22.8% of 176.944 B params each), IQ4_NL non-expert (28.9%), 74.54 GB (69.42 GiB), **3.370 bpw** by the header count (older notes say 1.75 bpw, which is not the file average).


Config: `configs/testing/qwen4exp_3090_only.toml` (`moe_cache_gb = 11.5`, `context_size = 8192`), env as in the Qwen decode
harness: `ZEROMOE_QWEN4EXP_FULL_GRAPH=1 ..._FULL_GRAPH_DECODE=1 ..._GRAPH_PRELOAD_LAYERS=0 ..._GRAPH_PRELOAD_TRAILING=1
ZEROMOE_QWEN_CPU_THREADS=10 ZEROMOE_QWEN_EARLY_READY_ALL_SPLIT=1`. Since 2026-10-16 the prefill scheduler runs the
host-resident experts on the GPU (`ZEROMOE_QWEN4EXP_PREFILL_OP_OFFLOAD`, default 1; one pipeline copy; ggml patch 0007).

| metric | baseline | date | notes |
|---|---|---|---|
| prefill, 333 tokens | **102 tok/s** (3.27 s) | 2026-10-16 | GPU experts |
| prefill, 1611 tokens | **312 tok/s** (5.17 s) | 2026-10-16 | was 61-63 with CPU experts |
| prefill, 2033 tokens | **355 tok/s** (5.72 s) | 2026-10-16 | |
| prefill, 3989 tokens | **507 tok/s** (7.87 s) | 2026-10-16 | one graph, no batching needed |
| prefill, 5895 tokens (peak) | **548 tok/s** | 2026-10-16 | full record: `docs/perf-record-2026-10-16.md` |
| decode, short context | 19.5 tok/s (51 ms/token) | 2026-10-16 | 16.5 tok/s at 4-6k context |
| prefill, 1611 tokens, CPU experts (`OP_OFFLOAD=0`) | 61-63 tok/s | 2026-10-16 | previous behaviour |
| prefill, 2824 tokens (recorded) | 138 tok/s | 2026-09 | older "ggml MUL_MAT_ID prefill" path |

### Qwen decode baselines by placement (measured 2026-10-16, `build_native`, 3090 only, 10 CPU threads)

Env for all rows: `CUDA_VISIBLE_DEVICES=0 ZEROMOE_QWEN4EXP_FULL_GRAPH=1 ..._FULL_GRAPH_DECODE=1 ..._GRAPH_PRELOAD_TRAILING=1`
(`GRAPH_PRELOAD_LAYERS=40` for the split, `0` for the hybrid), `ZEROMOE_BENCH_SILENT=1 ZEROMOE_BENCH_IGNORE_STOP=1`.

| placement | config | metric | baseline | notes |
|---|---|---|---|---|
| split: 22 layers fully on GPU, 26 fully on CPU (UD-IQ1_M) | `configs/bench/qwen4exp_tg400_iq1m_22_26.toml` with `omp_max_threads = 10` | `[REQUEST-DECODE-WALL]`, 16-token prompt "Tell a story.", 400 tokens | **28.66 tok/s** (24.6 / 26.0 with an indexer using ~1.5 cores) | reference 26.2-26.9 (2026-10-02); how it was achieved: `docs/qwen-decode-baselines-2026-10-16.md`, run with `bench/qwen_decode_baselines.sh split 10 400` |
| hybrid: usage-ranked hot experts in VRAM, K = 14,554 of 24,576 (Q2_0) | `configs/testing/qwen4exp_q2_0_option_b_global_topk48.toml`, `omp_max_threads = 10`, K via `bench/option_b_vram_probe.sh 14554` | mean `iter_total`, steps >= 3, 200 tokens | **43.12 tok/s** (41.3 in the first run) | run with `bench/qwen_decode_baselines.sh hybrid 14554 200 10`; arena 18.74 GiB, steady free VRAM 1.62 GiB, coherent text, no fallback; reference 39-42 (2026-10-05) |
| partial residency + RAM tier (UD-IQ1_M) | `configs/testing/qwen4exp_3090_only.toml` | decode | 19.5 tok/s | the config the 19.5 row above was measured on; not the fast path |

Thread count matters as much as any code change here. The CPU part of the graph is OpenMP-barrier-bound, so one thread that
shares a core with another process stalls all of them: the same split config measured **3.05 tok/s with 12 threads** while a
background `clangd --background-index` and a niced ggml compile were running, and 24.6-26.0 tok/s with 10 threads. Run with
`omp_max_threads` at (cores - 2) unless the box is known quiet, and check `/proc/loadavg` before a decode measurement.

BeeLlama (`~/Projects/beellama.cpp/build-qwen38-rtx3090/bin/llama-bench`), same model file, same card,
`CUDA_VISIBLE_DEVICES=0 -ngl 99 -fa 1 -t 10 -r 2`:

| `-ncmoe` | `-ub` | pp512 | pp2048 |
|---|---|---|---|
| 25 | 512 | 199.6 | 204.4 |
| 25 | 2048 | 205.4 | - |
| 48 | 512 | 209.6 | 214.9 |
| 48 | 2048 | 207.4 | 257.4 |
| 48, `-nopo 1` (no op-offload) | 512 | 30.6 | 30.3 (pp1536) |

The Qwen graph's prefill had been ~3x below BeeLlama because the scheduler was created with `op_offload=false` (cold experts
on the CPU, the AVX2-width IQ1_M kernel; BeeLlama's CPU-only number is 30.6). With op-offload on and one pipeline copy the
reserve is 0.6 GiB + ~2.6 MiB/token (4.7 GiB at 1611 tokens; 44 GiB with the four pipeline copies decode uses).
Last-row hidden is within relL2 0.19 of the CPU-expert run, same tokens.

## Qwen 3.8 Flash (Q2_0), hybrid recipe, single RTX 3090 (measured 2026-10-26)

The default Qwen recipe: usage-ranked hot experts of all 48 layers in VRAM (`qwen4exp_option_b_global_top_k = 14000` of
24,576), the rest in pinned host RAM computed by the CPU. `configs/qwen38-flash.toml` plus the four full-graph variables
in `docs/env-vars.md`, 10 CPU threads (`omp_max_threads=10`, the config default is 12), `context_size=2048`. The 22/26
layer split (`configs/bench/qwen4exp_tg400_iq1m_22_26.toml`) is only the CPU/GPU comparison recipe against llama.cpp.

The full record, with the hardware, build, model files, config and environment it was taken with, is
`bench/results/qwen38-flash.json`. How it is measured and how to reproduce it: `docs/performance-measurement.md`
(`bench/perf_report.py run ...`, `bench/perf_report.py render ...`). The figures are medians of 3 accepted requests per
prompt from one `zeromoe bench` process (a request counts only if it produced all its tokens and nothing else used the CPU
while it ran; 1 of 18 were rejected and rerun), 200 generated tokens, fixed prompts in `bench/prompts/`. Decode is
1000 / mean(step ms) over steps >= 3; peak is the best 32-step window.

**Real text**

| Prompt | Prefill tok/s (range) | Decode tok/s (range) | Decode peak tok/s | Time to first token | Second-request setup | Decode incl. setup tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 28 tokens | 27.3 (27.2-27.4) | 46.0 (45.8-46.1) | 48.7 | 1.20 s | 0.10 s | 44.9 |
| 743 tokens | 218.2 (218.2-219.1) | 44.1 (42.9-44.2) | 50.6 | 3.88 s | 0.38 s | 40.4 |
| 1,707 tokens | 438.9 (438.6-439.2) | 44.7 (42.7-45.1) | 50.2 | 4.72 s | 0.67 s | 38.7 |

Prefill average over the three lengths: 228.1 tok/s (compare models by the per-length numbers; the 28-token prompt takes
the decode-style path, not the batched prefill).

**Long decode** (28-token prompt, 1500 generated tokens, 2 runs): average 40.4 tok/s. Per ~249 tokens: 44.0 / 38.6 / 46.0 / 42.6 / 38.3 / 35.0. The last part
is 20% slower than the first. Greedy output is the same on every run, so the spread comes from what is generated (which experts
it routes to) as well as from the growing context. Read it as a spread of 35-46 tok/s, not as a steady trend.

**Random tokens** (llama-bench style: `llama-bench -p 512 -n 128` equivalent, seed 1; `zeromoe bench --bench-random-pp 512 --bench-random-tg 128`)

| Test | Tokens/s (range) | Peak tok/s |
| --- | ---: | ---: |
| pp512 (prompt of 512 random ids) | 159.3 (157.7-159.6) | - |
| tg128 (one random token, then 128 steps each fed a random token) | 27.1 (27.1-27.8) | 28.6 |

Random ids route to random experts, which the hot-expert placement (tuned on real text, about 93% of routing in VRAM)
does not favour, so decode is about 41% below the real-text figure above. Report both when comparing with llama.cpp.

Setup: Xeon W-2235 (6 cores / 12 threads, AVX-512 with VNNI, no VBMI), 125 GiB DDR4, RTX 3090 24 GiB on PCIe Gen3 x16 (350 W),
CachyOS, CUDA 13.3, ggml `8baabd53b` with the patch series, binary from commit `a28d0da`. The RTX 5060 Ti was hidden
(`CUDA_VISIBLE_DEVICES=0`).

*Method change:* the first version of this record (taken before `zeromoe bench` existed) started a new process per request
and scraped log lines. It measured prefill 23.8 / 211.5 / 425.4 tok/s and decode 45.3 / 42.1 / 43.8 tok/s. The engine's own
records, from a warm process, give higher prefill (+3 to +15%, the first request of a fresh process pays one-off costs) and decode within
1 to 5%; second-request setup is unchanged (0.11 / 0.39 / 0.69 s before, 0.10 / 0.38 / 0.67 s now).

### Soft expert tier and pinned arenas (measured 2026-10-25, 18 accepted runs, 3 per cell, medians)

Per-request cost after a prefill that needs VRAM: the decode graph's expert arena is released and re-uploaded. Pinning the
host arenas (`ZEROMOE_QWEN_GRAPH_REGISTER`, default on for Qwen) doubles the copy rate (about 10.6 against 4.9 GB/s on this
PCIe Gen3 box) and the soft tier (`ZEROMOE_QWEN_SOFT_PIN_GIB`, default 6) lets the prefill free only the segments it needs.

| Prompt | Soft tier | Steady decode tok/s (range) | Second decode setup | Decode incl. setup tok/s | Released |
| --- | --- | ---: | ---: | ---: | ---: |
| 28 tokens | on | 45.7 (42.2-45.9) | 0.10 s | 44.2 | none, arena kept |
| 28 tokens | off | 45.5 (42.6-46.0) | 0.10 s | 43.9 | none |
| 743 tokens | on | 44.3 (40.7-44.5) | **0.39 s** | **37.3** | 2.49 GiB |
| 743 tokens | off | 44.1 (41.4-44.3) | 2.00 s | 23.2 | whole arena |
| 1,707 tokens | on | 41.7 (39.7-41.9) | **0.69 s** | **31.9** | 4.86 GiB |
| 1,707 tokens | off | 41.7 (41.6-41.8) | 2.06 s | 22.2 | whole arena |

Steady decode is a tie within noise and the generated text is byte-identical with the tier on and off, for all three prompts.
The gain is in the request: 61% (743 tokens) and 44% (1,707 tokens) higher decode rate including setup. The first run of each
prompt block was 2-4 tok/s slower in both arms (possibly a cold page cache); the medians absorb it.
Pinned against pageable arenas, short prompt, 3 alternating pairs: steady decode 46.3-46.6 against 46.2-46.6 tok/s; first
decode setup 1.9 s against 3.8 s.

### Qwen hot-set size and prefill chunking (measured 2026-10-24, before the repository loss; the raw logs were lost and these were not re-run)

- Hot-set size K, steady decode against K=14,554 (28-token prompt, quiet machine): 14,000 -1.8%; 13,500 -5%; 13,000 -7%;
  12,000 -11%. K=14,554 with pinned arenas leaves 0.98 GiB free after a long prompt, below the decode graph's 1.00 GiB
  floor, so the benchmark default is K=14,000.
- Capping the prefill batch to keep the arena resident is not viable: a 1,693-token prompt prefilled at 428 tok/s in one
  batch and at 125 / 75 / 40 tok/s with chunks of 512 / 256 / 128 tokens, because every batch re-streams the experts.

## Accepted scope for long-prompt prefill (owner decision, 2026-10-16)

Every chunk of a long prompt runs through the graph for GLM (1152-5117 tokens tested, `context_size = 8192`) and Qwen
(333-3989 tokens tested, `context_size = 8192`; one graph up to ~7k tokens with GPU op-offload). Accepted bounds:
prompts past `context_size` are refused with the value to raise; Qwen has no non-graph prefill under the graph-only expert
placement; GLM's selection beyond top-k has consistency evidence only (no independent reference in the engine).

## GLM-5.3 (UD-IQ2_M, glm-dsa), layered path, 3090 + dense on 5060 Ti (2026-10-18)

426-token prompt, 48 new tokens, temperature 0, `ZEROMOE_DENSE_SCRATCH_RESERVE_MB=768`. Single samples.

| Setup | Decode tok/s | Prefill tok/s | Disk GB/s | Hit |
|---|---|---|---|---|
| one NVMe | 0.88 | 1.82 | 2.60 | 85.8% |
| + sparse second-drive mirror (`gguf_tool mirror-subset`, 47.7 GiB, 19.6% of reads from drive 2) | 0.96 | 1.84 | 2.93 | 86.7% |

The mirror gives about +9% decode and +1% prefill (single sample, identical output). Prefill still reads ~150 GB per 426-token prompt on
this path; only a batched graph prefill, where each cold expert is read once per batch, can approach 10 tok/s.

GLM_DSA full graph (opt-in: `ZEROMOE_GLM_DSA_FULL_GRAPH=1`, `..._PREFILL=1`; branch `glm53-layered-speed`), same 426-token prompt,
3090 only as the dense+moe device (`obsolete/glm53-logs-scripts/glm53_dsa_graph.toml`, 4 GiB VRAM expert cache), SSD offload store of the 12,480 coldest experts
(`gguf_tool offload`, 132.7 GiB on /data, byte-verified) and a 45 GiB DDR pool (`ZEROMOE_GLM5NEXT_OFFLOAD_*`, see `obsolete/glm53-logs-scripts/run_dsa_graph_426.sh`):

| Phase | tok/s | Note |
|---|---|---|
| Prefill (graph, one batch of 426) | 4.99 | 2.7x the layered 1.82; 85.4 s; disk-bound (~1.9 GB/s of cold reads) |
| Decode (graph) | 0.69 overall, ~0.7-0.75 steady (1.3-1.5 s/token) | BELOW the layered 0.88-0.96: 32% of routes miss the 45 GiB pool |

Output is coherent and the 17-token sky prompt reproduces the layered answer ("Rayleigh scattering"); a token-for-token comparison against the layered
path is still to do. A 64 GiB pool exhausts host RAM (MemAvailable < 20 GB, decode graph declines); ~45-50 GiB is the ceiling with 14 GiB of live host data.
The graph needs the dense weights on the same GPU as its workspace: with the 5060 Ti as the core device it had 0.14 GiB free and declined.

GLM_DSA full graph on BOTH GPUs (3090 = dense + graph device with a 4 GiB expert cache, 5060 Ti = 11 GiB of hot experts via `ZEROMOE_GLM5NEXT_GPU1_HOT_GIB=11`,
45 GiB DDR pool; `obsolete/glm53-logs-scripts/glm53_dsa_graph2gpu.toml`, `obsolete/glm53-logs-scripts/run_dsa_graph2gpu_426.sh`), same 426-token prompt:

| Phase | tok/s | Note |
|---|---|---|
| Prefill (graph) | 5.12 | 83.2 s; same as single GPU (4.99): disk-bound, the 5060 Ti hot set does not help |
| Decode (graph) | 0.68 overall; 0.86 steady (mean 1160 ms/step) | the first token carries ~20 s of graph build + state seeding |

Setup notes: the graph device is the one holding the dense weights (13 GiB), so with the 5060 Ti as the core device the workspace has 0.02-0.14 GiB free and every prefill batch
declines; roles must be 3090 = dense+moe, 5060 Ti = moe. After a two-GPU build the current CUDA device is the second GPU; `decode_prepare` must `cudaSetDevice(g->device)` before it seeds
the KV state, otherwise the seed fails and the decode graph is declined.

### GLM_DSA graph: what limits it (2026-10-19, same 426-token prompt, both GPUs, 45 GiB pool)

| Variant | Prefill tok/s | Decode mean step | Note |
|---|---|---|---|
| baseline (2 GPU, 6 CPU threads) | 5.12 | 1160 ms | |
| + sparse mid-tier mirror on KIOXIA (1,246 experts, 13.3 GiB) | 5.00 | 1377 ms | WORSE: KIOXIA already served ~78% of reads (store 17.9k + mirror 2.0k vs Samsung ~5.6k) |
| + split reads (historical env `ZEROMOE_GLM5NEXT_OFFLOAD_SPLIT=1`; canonical CLI is `--graph-offload-split-reads 1`: store experts read gate/up-down across both drives, 3.5 ms vs 7.5 ms per read in isolation, bytes identical) | 4.89 | 1164 ms | no change: the SSDs are NOT the bottleneck |
| + 14 CPU threads (`ZEROMOE_GLM5NEXT_CPU_THREADS=14`) | 6.18 | 1311 ms | prefill +21%, decode worse: cold-expert MUL_MAT_ID (225 nodes) runs on the CPU |
| + `PREFILL_OP_OFFLOAD=1` | crash | | `CUDA error: invalid argument` in ggml_backend_cuda_set_tensor_async during prefill |

Conclusion: drive bandwidth is not what limits the graph (halving read time changed nothing). Prefill is limited by the CPU matmuls of experts outside VRAM,
decode by the per-token miss handling. The earlier "disk-bound" statement in this file was wrong. Levers left: a separate (higher) CPU thread count for
prefill only, getting op-offload to work with the offload arena, and a larger VRAM-resident expert set.

### GLM_DSA graph prefill: 12.2 tok/s with GPU op-offload (2026-10-19)

Per-op profile of the 6.2 tok/s prefill: 61 of 69 s were `MUL_MAT_ID` on the CPU (iq2_xxs 41.2 s, iq3_xxs 18.8 s); everything on the GPUs was under 1 s. Letting the
scheduler run the host-resident expert matmuls on the GPU (historical env `ZEROMOE_GLM5NEXT_PREFILL_OP_OFFLOAD=1`; canonical CLI is `--graph-prefill-op-offload 1`) removes that:

| Prefill, 426 tokens, both GPUs, 45 GiB pool | tok/s | Wall |
|---|---|---|
| CPU expert matmuls, 6 threads | 5.12 | 82 s |
| CPU expert matmuls, 10-14 threads | 6.2 | 69 s |
| GPU op-offload (this) | **12.16** | **35 s** |

Output text identical to the CPU-matmul run (181 chars compared). Decode is unchanged (0.66 tok/s overall, mean step 1131 ms, 6 threads).

It needs a ggml that has (a) `patches/ggml/0006` (batched MMQ treats negative ids as inactive; the prebuilt `moestream-build-upstream-master` ggml-cuda dates from Oct 4, before it, and
crashes with `illegal memory access`) and (b) `patches/ggml/0007` (arena-safe expert copy; without it: `CUDA error: invalid argument`, or `GGML_ASSERT(id >= 0 ...)` on the -1 route ids). The in-tree build
did not apply 0007 by itself; it was applied by hand to a private copy of the committed integration source (`~/work/ggml-0006-src`), built as `build_g6`
(`cmake -S . -B build_g6 -DZEROMOE_GGML_ROOT=<that ggml> -DCMAKE_CUDA_ARCHITECTURES="86;120" ...` with no PREBUILT dir). Run with `obsolete/glm53-logs-scripts/run_dsa_graph2gpu_426.sh`.

### GLM_DSA graph decode: pilot prefetch (2026-10-19, 426-token prompt, 48 new tokens, both GPUs, 45 GiB pool, single runs)

Decode profile before prefetch (per token): SSD-miss callback 649 ms (169 misses/token, 1.9 GB read at ~3.4 GB/s = both drives' bandwidth), CPU expert matmuls ~350 ms
(`iq2_xxs` 190 + `iq3_xxs` 152), everything on the GPUs ~75 ms. Decode is miss-bandwidth-bound; the earlier "disk is not the bottleneck" holds for prefill only.

| Decode config | Mean step | Misses/token | Decode tok/s (48 tok, incl. ~20 s first-token graph build) |
|---|---|---|---|
| baseline | 1131 ms | 169 | 0.66 |
| `OFFLOAD_ASYNC=1 PILOT_PREFETCH=8 PILOT_COPY=0 PILOT_LOOKAHEAD=2` only (pilot stage NOT active: needs `PILOT_STAGE`>0) | 1059 ms | 168 | 0.71 |
| + `PILOT_STAGE=8` (**best**) | **934 ms** | **67** | **0.75** (steady ~1.07 tok/s) |
| same, `PILOT_LOOKAHEAD=3` | 1019 ms | | 0.69 |
| same, lookahead 2, 8 CPU threads, `OFFLOAD_THP=1` | 1049 ms | | 0.66 |

Best config: `obsolete/glm53-logs-scripts/ab_pilot.sh` env minus the swept knobs. Target 1.7 tok/s decode is not reached; 590 ms/token would be needed. Remaining per-token cost at the best config: ~417 ms miss
callback, ~350 ms CPU expert matmuls, ~75 ms GPU. Known issue: `CUDA error: driver shutting down` at process exit after the pilot stage runs (output complete; teardown order).

### GLM_DSA graph: DDR pool size and GPU1 hot set (2026-10-19, best pilot config, 426-token prompt, single runs)

| Pool GiB | GPU1 hot GiB | Mean decode step | Decode tok/s (overall) | Prefill tok/s | MEM-GUARD blocks |
|---|---|---|---|---|---|
| 45 | 11 | 934 ms | 0.75 | 12.2 | 0 |
| 54 | 11 | 888 ms | 0.75 | 12.5 | 0 |
| 45 | 14 | 964 ms | 0.68 | 12.1 | 0 |
| 60 | 11 | 848 ms | 0.77 | 12.8 | 4 |
| 64 | 11 | 824 ms | 0.76 | 9.4 | 5 |

A bigger pool buys ~10% on the decode step up to 60 GiB; at 64 GiB host memory hits the 20 GB stop threshold and prefill drops 26%. More GPU1 hot experts do not help. 54 GiB is the safe setting
(no guard events); 60 GiB is the edge. Steady-state decode at 848 ms is ~1.18 tok/s; the 1.7 tok/s target (590 ms/token) is not reached by pool size alone.

### GLM_DSA graph: correctness check against layered, corrected numbers, GPU utilisation (2026-10-19)

**Correctness.** Greedy (temp 0) comparison with the layered path (`obsolete/glm53-logs-scripts/check/`): "What is the capital of France?" -> `Paris`; a 399-token prompt with a planted code -> `7391`
(recalled from the middle of the context). The graph with 11 GiB of hot experts on the 5060 Ti prepends an extra `</think>` token on both prompts and in every earlier 2-GPU run; the graph
with `GPU1_HOT_GIB=0`, or with `ZEROMOE_GLM5NEXT_PREFILL_GPU1=0` (hot experts computed through the cold branch during prefill), matches layered exactly. So the in-place GPU1 hot-expert
compute in the batched prefill graph is wrong for this model (cause not yet found; decode with GPU1 hot experts is fine). **All earlier 2-GPU numbers in this file that did not set
`PREFILL_GPU1=0` ran with that defect** (prefill 12.2-12.8 tok/s; they are speed-only, the text diverged from layered).

**Correct configuration** (`PREFILL_GPU1=0 GPU1_HOT_GIB=11 PILOT_STAGE=8 OFFLOAD_ASYNC=1 PILOT_PREFETCH=8 PILOT_COPY=0 PILOT_LOOKAHEAD=2`, 54 GiB pool, 426-token prompt):

| Run | Prefill tok/s | Decode mean step | Decode tok/s overall |
|---|---|---|---|
| final1 | 12.02 | 973 ms | 0.69 |
| util | 11.85 | n/a | 0.71 |
| GPU1 hot = 0 | 11.93 | 1025 ms | 0.85 |

(the hot=0 run's higher overall decode figure is a shorter first-token build, not a faster steady state.) Steady decode is ~1.0 tok/s; layered is 0.88-0.96.

**GPU utilisation** (`nvidia-smi dmon`, 1 s samples, correct config): prefill 3090 46% avg (max 68%), 5060 Ti 0%; first-token graph build 14% / 10%; **decode 3% (max 6%) on the 3090 and 1% (max 2%) on the 5060 Ti**.
Decode is >95% waiting on CPU expert matmuls and the SSD-miss callback, which is why GPU count, hot-set size and thread tuning barely moved it.

## GLM-5.3 DSA full graph: decode vs layered profile (2026-10-19)

Config: 3090 dense+moe, 5060 Ti moe, PREFILL_GPU1=0, GPU1_HOT_GIB=11, pilot stage 8 / prefetch 8 / lookahead 2, DDR pool 54 GiB, 426-token prompt.

- Decode graph build (first token only): layer loop 17.0 s = attn 1 ms + pilot 128 ms + FFN incl. expert/hot uploads 14.8 s; sched alloc 11 ms. Prefill graph build: 2.7 s.
- Steady decode step: 875-1270 ms (mean about 970 ms, about 1.0 tok/s), the same as the layered path (0.88-0.96 tok/s over 48 tokens).
- The lower "overall" decode figure (0.69-0.71 tok/s) is this one-time 17 s hot-expert upload amortised over a short run, not a slower steady state.
- GPU utilisation 3%/1% is expected: per step about 400 ms is the SSD-miss callback, about 350 ms CPU expert matmuls, about 75 ms GPU compute.

### GLM-5.3 DSA full graph: pilot depth sweep and I/O budget (2026-10-19)

| pilot stage/prefetch K | mean decode step (35 steps) | tok/s |
|---|---|---|
| 4 | 998 ms | 1.00 |
| 6 | 1009 ms | 0.99 |
| 8 | about 970 ms | about 1.0 |

- Pilot precision by rank (K=8): r1 96%, r2 87%, r3 76%, r4 64%, r5 52%, r6 41%, r7 32%, r8 26%.
- Per decoded token: about 250 pilot-prefetch loads (prefetch_loads/jobs, about 30 tokens) plus about 90 demand loads (rough, from cumulative counters), about 340 loads. At 10.9 MB per expert (store size / expert count) that is roughly 3.7 GB per token over about 1 s, i.e. about 3-4 GB/s, which is the SSD ceiling measured earlier (2.7-4.8 GB/s).
- Conclusion: decode is SSD-bandwidth-bound. Prefetch depth only moves loads around. Reaching 590 ms per step needs about 40% fewer bytes read per token, i.e. a lower cold miss rate (about 50% now), from a bigger DDR pool or a better eviction policy, not deeper prefetch.

### GLM-5.3 DSA full graph: segmented LRU vs LRU (2026-10-19)

Same config as above (K=8, 54 GiB pool, 426-token prompt, 35 steady steps), run alone on the box.

| policy | mean decode step | tok/s | demand misses at the last progress line |
|---|---|---|---|
| lru (default) | about 970 ms | about 1.0 | 3892 (different run length, not directly comparable) |
| seg, probation 0.25 | 1055 ms | 0.95 | 3200 |
| seg, probation 0.10 | 1069 ms | 0.94 | 3207 |

- Segmented LRU is about 8-10% slower even though it records fewer demand misses, so the demand-miss count alone does not predict step time. Likely it displaces prefetched experts, which are inserted as Prefetch kind. Not diagnosed further.
- The first attempt at this A/B was invalid: another session's engine (ling-3.1-flash worktree) was running on the GPU and the script read a stale log. Those numbers were discarded.
- Keep the default LRU.

## GLM-5.3 (glm-dsa) decode route survey: ranking refit does not help (2026-10-19)

Hypothesis: the DSA usage file (`.zeromoe_usage_glm53_ud_iq2m`, 35,400 counts) is thin, so a decode-only route survey
(historical `ZEROMOE_GLM5NEXT_ROUTE_TRACE` capture; the maintained survey now filters `[MOE-ROUTE-TRACE]` DEBUG records, 4 prompts x 47 decode tokens x 75 MoE layers, `obsolete/glm53-logs-scripts/survey_dsa_all.sh`) could raise the
resident-set hit rate and cut SSD bytes/token (needed: ~-40% for 1.7 tok/s).

Leave-one-prompt-out, fraction of routed experts inside the top-N ranked set (base = existing file; refit = base + 3 training prompts):

| N resident | base | refit (w=1) |
|-----------:|-----:|------------:|
| 2000 | 28.6% | 30.2% |
| 4000 | 41.3% | 43.7% |
| 5300 | 47.6% | 50.8% |
| 7000 | 56.2% | 59.4% |

Gain is ~+3 points (~6% fewer misses at best), far from -40%. Each prompt touches 8-9k of 19.2k experts; routing is prompt-specific.
Not A/B'd end to end (the DDR pool is LRU-managed; seeding only affects the initial fill). Closed negative.
Decode stays ~1.0 tok/s (~970 ms/step, SSD-bound); 1.7 tok/s is not reached.

### GLM-5.3 (glm-dsa) decode: O_DIRECT model-side reads do not help (2026-10-19)

Standalone random reads of 3.6 MB on the two drives (concurrent): O_DIRECT 3.3 GB/s (model drive, ~0.15 cores) + 2.85 GB/s (store drive);
buffered+fadvise reaches the same 3.35 GB/s but burns ~1.44 cores. The engine only achieves ~3-3.7 GB/s combined, so `ModelReader` was made to
read aligned planes with O_DIRECT (`ZEROMOE_GLM5NEXT_MODEL_DIRECT=1`; counter `model planes: direct=54533 buffered=0` confirms it is taken).

Same config (54 GiB pool, pilot stage 8, UD-IQ2_M, 426-token prompt, 48 new tokens, preflight-gated, cold cache):

| run | model reads | steady decode step |
|---|---|---|
| A | buffered | 887 ms |
| B/D/E | direct | 924 / 925 / 862 ms (D and E each showed one 57 s / 37 s stall mid-run; cause not established, buffered runs' full logs were overwritten so not comparable) |
| C | buffered | 940 ms (first 13 steps) |

Differences are inside run-to-run noise; the 1.4 cores freed from buffered reads are not what limits decode. Left opt-in (default off). Decode stays ~0.9-1.0 tok/s;
1.7 tok/s (590 ms/step) is not reached. Note a pre-existing exit-time CUDA abort in `~StageRuntime` after the run (harmless to results).

### Provenance of the "1.7 tok/s last recorded peak" (2026-10-19)

Searching every log in `logs/` for decode >= 1.6 tok/s finds exactly one line: `logs/check/short_layered.log`, "decode=1.74 tok/s (2 tokens / 1.15s)", the old layered
path with an 18-token prompt (the answer "Paris" plus end-of-generation). That is a 2-token sample, not a steady rate. The same layered path on the 399-token prompt
measured 0.98 tok/s (4 tokens / 4.07 s), and every multi-token run on any path is 0.77-1.18 tok/s. The full-graph path's best steady decode (848 ms/step, 1.18 tok/s)
is therefore at or above the layered path's real rate; 1.7 tok/s has never been measured over a meaningful number of tokens.

### GLM-5.3 (glm-dsa) decode: posting the next-layer pilot job before the demand load does not help (2026-10-19)

Tried moving `stage_post_job()` for the next layer ahead of the blocking `ensure(Demand)` in `stage_miss_cb`, so the prefetch worker's reads overlap the demand reads
(drives are at ~3-3.7 of ~6.4 GB/s). ABAB, same config (54 GiB pool, pilot stage 8, 426-token prompt, 48 new tokens, preflight-gated), steady step:
off 913 ms, on 907 ms, off 910 ms, on 910 ms. No effect; change reverted. Decode stays ~1.1 tok/s (~910 ms/step); 1.7 tok/s (590 ms/step) not reached.
Prefetch is already issued one layer ahead (lookahead 2); the demand misses that remain are experts the pilot did not predict, so there is nothing earlier to overlap them with.

### GLM-5.3 (glm-dsa) full graph: dense weights on the 5060 Ti (core = device 1), hot experts on the 3090 (2026-10-19)

Config `logs/glm53_dsa_core5060.toml` (5060 Ti `dense+moe`, 3090 `moe`, MLA qabsorb/score GPU caches off, 5060 `moe_cache_gb = 0`), 45 GiB DDR pool, 426-token prompt, `PREFILL_GPU1=0`, `GPU1_HOT_GIB=19`.

**OOM cause and fix.** Dense arena (~13 GiB) + CUDA context + the legacy MLA qabsorb/WUV/mirror GPU caches (~2.4 GB) left 0.02-0.13 GiB free on the 5060 Ti, so every prefill batch declined; later the 2 GiB graph-allocator floor (`graph_alloc_vram_headroom_ok`) refused the build at 1.33 GiB free. Fixed by turning the legacy MLA GPU caches off in the config and running with `ZEROMOE_GLM5NEXT_ALLOC_FLOOR_MIB=768` (0.40 GiB left on the 5060 Ti after the build, so there is no margin for a bigger batch or longer KV).
The graph's hardcoded "second GPU = device 1" is now `second_gpu_device(core)` (backend, hot-expert buffers, offload ring, assist device). Hot experts are now preloaded onto the non-core GPU at boot (`ZEROMOE_GLM5NEXT_GPU1_HOT_PRELOAD=0` turns it off): 19 GiB in 17.5 s, previously uploaded during the first decode graph build.

| Layout | Prefill tok/s | Steady decode | Decode tok/s (40 tok, incl. build) |
|---|---|---|---|
| dense 3090, hot 11 GiB on 5060 (control, 45 GiB pool) | 11.82 | ~1124 ms | 0.65 (48 tok) |
| dense 5060 Ti, hot 19 GiB on 3090 | 11.71 | ~1157 ms | 0.78 |

No gain from the swap (+3% on step time is within noise). Output text repeats the prompt question rather than the control's outline: a different hot set changes numerics slightly; not verified with teacher forcing.

**GPU utilisation during decode (`nvidia-smi -l 1`, 44 s window): 3090 1% (max 2%, 117 W), 5060 Ti 4% (max 7%, 33 W).** Decode is waiting on the SSD-miss callback and CPU cold-expert matmuls, as in the earlier utilisation note. The user remembers 20-30% on both GPUs during the 1.4 tok/s run, so that run computed far more expert work on the GPUs than this graph path does (no log of it survives).

#### Trials 5-9: pilot prefetch, CPU lane and GPU-assist ring with dense on the 5060 Ti (2026-10-19)

Same config (`glm53_dsa_core5060.toml`, 426-token prompt, NGEN 40, `PREFILL_GPU1=0`). Steady = mean of the last 30 decode steps.

| Trial | Build / settings | Prefill tok/s | Steady ms/step | Decode tok/s |
|---|---|---|---|---|
| 5 | no pilot, hot 11 GiB, 45 GiB pool | 11.40 | 1095 | 0.82 |
| 6 | pilot stage 8 / prefetch 8 / copy 0 / lookahead 2, hot 16, 54 GiB | 11.76 | 1083 | 0.78 |
| 7 | + `ZEROMOE_GLM_DSA_CPU_LANE=1`, build_g6 (ggml without the early-CPU hook, lane could not build), hot 11 | 11.39 | 927 | 0.88 |
| 8 | same as 7 on build_g7 (ggml-0006 + early-CPU hook): lane enabled, GPU assist engaged | 8.44 | 872 | 0.93 |
| 9 | build_g7, lane off (CPU_LANE unset) | 11.64 | 900 | 0.91 |

Findings:
- `GlmDsaGraphModel::supports_cpu_lane()` was missing (the lane never existed for GLM_DSA); it is now gated by `ZEROMOE_GLM_DSA_CPU_LANE=1`. The lane also needs a ggml with the `zeromoe_ggml_sched_early_cpu` scheduler hook (`/path/to/ggml-0006-early`, `build_g7`).
- With the lane on, the GPU-assist ring runs only ~1.6 experts/token (14 layer-runs per 16 tokens), so the gain over lane-off is ~3% (872 vs 900 ms), within noise. Trial 8's prefill (8.44) is 27% below trials 7/9 (11.4-11.6); not diagnosed (lane on only in 8; variance or a lane side effect). Lane stays off by default.
- Prediction (pilot l+1 precision by rank): r1 96-97%, r2 89-90%, r3 81-82%, r4 66-69%, r5 56-57%, r6 41-45%, r7 33-34%, r8 25-27%. Misses are already under 1 per layer (~62 SSD loads/token at ~5.2 ms, ~306 ms/token of reads); the rest of the ~900 ms step is CPU cold-expert MUL_MAT_ID plus ~75 ms GPU. GPU utilisation 1-6%. Better prediction is not the lever at this point.
- The 3090 holds only the 11 GiB hot set (preloaded at boot, 11-12 s); `[VRAM-SLOTS] 0 / 349` in graph mode, i.e. the old usage-ranked pinned/LRU VRAM fill at boot is not replicated.
- `perf-tuning.md` in the repo root is a DeepSeek-V4 log (1.0-1.2 tok/s), not a GLM-5.3 1.4+ tok/s run, so it does not identify the earlier configuration.
- Decode target (1.7 tok/s) is NOT met: best 0.93 tok/s (872 ms/step, 590 ms/step needed). No lossy lever was used.

### Trials 10-11: CPU lane across all layers, with and without pilot prefetch (2026-10-19)

Same setup as trials 5-9 (dense on the 5060 Ti, `build_g7`, 426-token prompt, 40 tokens, no expert is dropped).

| trial | config | prefill tok/s | decode tok/s | notes |
|---|---|---|---|---|
| 10 | lane + GPU assist on 75 layers, no pilot | 11.58 | 0.93 | ~157 misses/token, lane wait 628 ms/token, compute 299 ms/token, read 516 ms/token |
| 11 | lane + assist + pilot prefetch-only (l+2) | 11.61 | 0.97 | ~63 misses/token, lane wait 71 ms/token, CPU compute 714 ms/token, split stall 301 ms/token, ~92 experts/token on GPU assist |

Finding: with `PILOT_STAGE>0` the old `!stage` condition built the lane for only one layer, so the pilot and the CPU lane/assist ring were mutually exclusive. With `PILOT_COPY=0` the lane now coexists with the prefetch pilot (`stage_post_node` posts the l+2 prefetch job). Pilot precision by rank: r1 97%, r2 92%, r3 83%, r4 71%, r5 59%, r6 48%, r7 35%, r8 27%.
After the change SSD waiting is no longer dominant; CPU expert compute is. Decode target (1.7 tok/s) is still NOT met.

Trial 12 (trial 11 + `GPU_ASSIST=6` on the 3090, `ASSIST2_DEVICE=1 ASSIST2_SLOTS=2` on the 5060 Ti): prefill 11.52, decode 0.94 tok/s. About 105 experts/token went to GPU assist (92 in trial 11), yet lane compute stayed at ~720 ms/token and split stall rose to ~341 ms/token. A larger assist ring does not help; the bottleneck is not the number of experts the GPUs take.

### Trials 13-14 (GLM-5.3 glm-dsa, dense on 5060 Ti, lane + pilot coexisting, PILOT_COPY=0, LOOKAHEAD=2)

| Trial | PILOT_PREFETCH/STAGE | Prefill tok/s | Decode tok/s | Lane wait / compute / split stall (ms/token) | Misses | Read ms/token |
|---|---|---|---|---|---|---|
| 11 | 8 / 8 | 11.61 | 0.97 | 71 / ~715 / ~300 | ~63/token | ~365 |
| 13 | 5 / 5 | 11.62 | 1.04 | 89 / 614 / 267 | 2789 (32 tok) | 436 |
| 14 | 3 / 3 | 11.20 | 0.57 | 94 / 630 / 287 | 3632 (32 tok) | 486 |

Prefetch 5 is the best setting so far (+7% over 8). Prefetch 3 loses too many predicted experts (misses +30%) and decode drops 45%. Decode is still bound by CPU cold-expert compute (~610 ms/token) plus split stall (~270 ms/token); target is 1.7 tok/s (~590 ms/step).

Trial 15 (PREFETCH=5, GPU1_HOT_GIB 11 -> 15): prefill 11.75, decode 0.86 tok/s (-17% vs trial 13). Lane compute 700 ms/token, split stall 341, SSD read 522 ms/token (misses 106/token). Boot preload took 122 s (vs 12.5 s), so host memory was under pressure; a larger hot set did not pay. Keep GPU1_HOT_GIB=11. Best config remains trial 13 (1.04 decode / 11.62 prefill).

Trial 16 (trial 13 config, ZEROMOE_GLM5NEXT_CPU_THREADS 6 -> 10): prefill 11.35, decode 0.92 tok/s (-12% vs trial 13). Lane compute rose 614 -> 742 ms/token and SSD read per load 5.2 -> 6.0 ms: extra decode threads contend with the prefetch/IO workers rather than speeding the expert kernels. Keep CPU_THREADS=6.

Summary of lossless levers tried on the dense-on-5060 Ti config (426-token prompt, NGEN=40): best is trial 13 (PILOT_PREFETCH=PILOT_STAGE=5, LOOKAHEAD=2, PILOT_COPY=0, lane on, GPU1_HOT_GIB=11, CPU_THREADS=6) = 1.04 decode / 11.62 prefill. Target 1.7 decode (~590 ms/step) is not reached; remaining cost is CPU cold-expert compute (~610 ms/token) + split stall (~270 ms/token) + SSD reads (~436 ms/token, overlapped).

Trial 17 (trial 13 config, CPU_THREADS=4): prefill 11.59, decode 0.96 tok/s (-8% vs trial 13). Lane compute 660 ms/token, split stall 225-243. Threads 4/6/10 = 0.96/1.04/0.92, so 6 is the optimum and the thread count is not the lever.

Trial 18 (trial 13 config + second GPU assist on the 5060 Ti, ASSIST2_DEVICE=1, 3 slots): prefill 11.56, decode 1.07 tok/s (+3% vs trial 13, inside run-to-run noise). Assisted experts rose 3004 -> 3455 per 32 tokens (~94 -> 108/token) and lane compute fell 614 -> 602 ms/token, split stall 267 -> 253, but the SSD read (427 ms/token, 5.1 ms per load) and the CPU compute that remains still set the step. Best decode so far 1.04-1.07 tok/s; target 1.7 not reached.

Trial 19 (trial 18 config, same shape as the old layered 1.18 run: 22-token prompt, NGEN=80): decode 1.11 tok/s by the Rates line (80 tokens / 71.9 s), 1.15 tok/s first-to-last output, prefill 1.76 tok/s (22 tokens). Old layered engine (ZeroMoE_v18/v19 `CLAUDE.v4.md`, `perf-tuning-prefetch.md`): 1.10-1.12 on the same 80-token shape, 1.16-1.18 on the shorter 40-token A/B. So on an identical shape the full graph is at parity with the layered engine, not better. Lane compute 570-620 ms/token, split stall ~300, and the cold-start SSD read falls from 770 to 534 ms/token over the run (10.9 -> 6.4 ms per load as the pool warms), so short runs under-state steady state.

Trial 19 follow-up (SSD split A/B, 22-token prompt, NGEN=80, run under `systemd-run --user --scope -p MemorySwapMax=0`, swap 0 B at the end; opt-in knobs in `memory/offload_store.hpp`, default off): default plane alternation decode 1.08-1.09 tok/s (clean control: compute 633, split stall 311, read 543 ms/token, 6.57 ms per load). `SPLIT_MODE=balanced` byte-share split at 0.55: 1.05 (clean) / 1.01 (earlier); at 0.40: 1.02. Both are -3% to -7% vs the default: read rises to 603-630 ms/token and lane compute to ~690 ms/token (more IO contention on the CPU lane). `MODEL_CHUNK_KB=512` parallel chunked model-side preads: 0.90 (measured with swap in use, suspect, but not promising). The mirrored two-NVMe read (store drive + model drive per missed expert) is already what `SplitSource` does; the per-miss latency (~6.5 ms) rather than drive bandwidth (~1.7 of ~6.7 GB/s used) limits it, so re-balancing bytes does not help. Regression >5% for balanced@0.55 noted for the owner; defaults unchanged. Runs with swap in use drifted slower arm over arm (compute 615 -> 785 ms/token), so swap must stay off for benchmarks.

Trial 20 (hot-set size on the non-core GPU, 22-token prompt, NGEN=80, swap-free scope, preflight-gated, trial-19 config otherwise; `logs/run_split_queue4..7.sh`). The 3090 (`moe` role) held only the 11 GiB hot set plus a 4 GB legacy expert cache the graph never uses (`[VRAM-SLOTS] 0`), so `logs/glm53_dsa_core5060_c05.toml` cuts `moe_cache_gb` 4.0 -> 0.5 and the hot set grows into the freed VRAM:

| Hot set (`GPU1_HOT_GIB`) | Decode tok/s (Rates) | First-to-last | Lane compute ms/tok | Split stall | SSD read ms/tok |
|---|---|---|---|---|---|
| 11 (control, 4 GB cache) | 1.13 | 1.16 | 616 | 306 | 522 |
| 18 (4 GB cache) | 1.21 / 1.20 | 1.25 / 1.25 | 570 | 269-278 | 468-471 |
| 21 (0.5 GB cache) | 1.25 / 1.23 | 1.30 / 1.27 | 532-543 | 260-265 | 413-420 |
| 22 (0.5 GB cache) | 1.29 | 1.34 | 518 | 249 | 393 |
| 23, 24 | graph build declined (strict mode fails the request): no VRAM headroom for the decode graph | | | | |

So the hot set is the lever: 11 -> 22 GiB is +14% decode (1.13 -> 1.29), and 22 GiB is the ceiling with the 3090 VRAM left. Boot preload is 17-21 s. Output text is coherent. This earlier-negative result (trial 15, 15 GiB, 0.86) was taken with swap in use and a 122 s preload, so it was a memory-pressure artefact, not a hot-set effect. Best decode so far 1.29 Rates / 1.34 first-to-last; 1.7 not reached. Note: the zram swap was re-activated at 20:32 (systemd), swappiness is 150 again; runs stay swap-free through `MemorySwapMax=0`.

Trial 21 (22 GiB hot set, `glm53_dsa_core5060_c05.toml`, swap-free scope; 22-token prompt, NGEN=80). GPU assist slots do not matter: 2 slots 1.27, 3 slots 1.29, 5 slots 1.26 tok/s (compute 518-530, read 392-401 ms/token). DDR pool size does: `OFFLOAD_DDR_GIB` 54 -> 64 gives decode 1.41 tok/s (Rates; 1.47 first-to-last), a +9% step over 1.29: lane compute 452 ms/token, split stall 191, SSD read 327 ms/token (3169 loads vs 3790). Seeding 6014 experts took 29.5 s; no swap was used by the run (MemorySwapMax=0), `free` after the run shows 107 GiB available. Best decode so far 1.41 Rates / 1.47 first-to-last; 1.7 not yet reached. A larger pool (74, 84 GiB) is the next test; it needs host-RAM headroom (125 GB box, ~10 GiB reserve is enforced by the host admission check).

### Trial 21b: why the 3090 hot set stops at 22 GiB
hot23/24 fail at the boot preload (`boot preload failed`), then the layer-76 build_ffn failure is the consequence. The 3090 has 24.48 GB (~22.8 GiB) free after setup; a 22 GiB hot set plus the 768 MiB allocation floor consumes it. This is a physical VRAM cap, not a software bug. Remaining headroom: dropping the 0.5 GB legacy cache is worth <=~2%. The only lever left of size is the DDR pool (74/84 GiB; 54->64 GiB gave +9%), which still needs a permitted launch of `logs/run_split_queue11.sh`.

### Trial 21c: DDR pool 74 GiB does not fit
`OFFLOAD_DDR_GIB=74` (hot 22 GiB, c05 toml, swap-free) seeds fine (6954 experts, 31 s) but RSS reaches 94 GB, MemAvailable drops below the 20480 MB MEM-GUARD stop threshold, and the request is refused by the 82 GB host envelope (reserved 16.9 GB + 74 GiB pool). 0 tokens generated, no decode number. The usable pool ceiling on this 125 GB box is therefore roughly 64-68 GiB; 64 GiB (1.41 tok/s) is the best verified point. A 54->64 GiB gain of +9% extrapolates to only ~+3-5% for the extra 4 GiB that might fit, i.e. about 1.45-1.5, still short of 1.7.

### Trial 22: refit usage ranking (survey counts, weight 3) did not improve decode
A/B on one config (22 GiB hot set, 64 GiB pool, c05 toml, swap-free scope, 22-token prompt, NGEN=80, refit arm first). Refit file: `docs/ssd-offload/data/glm53_usage_refit_w3.txt` (base usage + 18-prompt route-survey decode counts x3).

| arm | decode tok/s (Rates) | first-to-last | compute ms/tok | split stall ms/tok | read ms/tok | misses | loads |
|---|---|---|---|---|---|---|---|
| refit_w3 | 1.39 | 1.45 | 457.8 | 219.1 | 368.5 | 5324 | 3250 |
| current ranking | 1.43 | 1.50 | 440.8 | 188.5 | 320.6 | 5056 | 3207 |

The offline held-out cold-route fraction dropped (resident set 42.1% -> 32.0%), but the real decode did not follow: -3% tok/s, within run-to-run noise but certainly not a gain. The 22-token benchmark prompt is not in the survey set, and the survey is 18 topical prompts, so the weight-3 counts may over-fit survey topics. Not adopted; the current usage file stays the default. The base arm text is coherent (the refit arm's text was overwritten: both runs share `logs/glm53_dsa_graph2gpu_tke.stdout`).

### Trial 23: IQ3_XXS AVX-512VL dot (microbench only, not applied) and split-stall analysis
`bench/iq3k/iq3_dot_bench.c` (standalone, `gcc -O3 -march=native`) compares the stock AVX2 `ggml_vec_dot_iq3_xxs_q8_K` with the same mask-expanded restructuring already used for IQ2_XXS (block sign words and scales expanded once, masked subtract instead of per-group sign vectors). Result on 4096 rows x 4096 K: 0 mismatching rows (bit-identical), 1.26-1.33x faster pinned to one core (about 1.9 ms -> 1.5 ms per matrix). IQ3_XXS cold-expert dots are about 152 of the roughly 340 ms/token of CPU MUL_MAT_ID, so the expected decode gain is +5-7% (about 1.5 tok/s). Not yet applied to the ggml tree (`/path/to/ggml-0006-early`) or measured end to end.

Split stall (about 190 ms/token) is the time `finish_load()` still blocks after phase 1 (`models/graph/early_ready_lane.hpp:662`). Reads run 6.4 ms per load, about 50 loads/token, on two drives; phase 1 only overlaps the resident experts of the same layer. Earlier trials already cover the obvious levers: lookahead 3 and prefetch 3/8 lose, CPU threads 4/10 lose, balanced/chunk split lost, pool above 64 GiB does not fit. What remains is fewer loads (better prediction or more resident experts) rather than more overlap.

### Trial 24: 426-token prompt, full graph, prefill met, decode 0.98
Config: 22 GiB hot set, `glm53_dsa_core5060_c05.toml`, swap-free scope (swap stayed 14 GiB, unchanged), NGEN=48, `logs/run_split_queue15.sh`. Logs: `logs/split_ab_p426_hot22_ddr56.{log,out}`.

| DDR pool | prefill tok/s | decode tok/s (Rates) | first-to-last | result |
|---|---|---|---|---|
| 64 GiB | 12.95 (426 tok / 32.9 s) | none | none | decode graph refused: MemAvailable 20.4 GB < 20.48 GB MEM-GUARD stop, 192 MiB host graph context declined, strict mode failed the request |
| 56 GiB | 12.42 (426 tok / 34.3 s) | 0.98 | 1.02 | completes; 32-token lane stats: compute 638 ms/tok, split stall 307 ms/tok, read 452 ms/tok, 2926 misses / 2881 loads (about 90 loads/token) |

Prefill meets the 10 tok/s target on the 426-token prompt. Decode does not meet 1.7. The 64 GiB pool that gives 1.43 on the 22-token prompt does not fit after a 426-token prefill, and the 56 GiB pool roughly doubles loads per token. The prompt also differs, so this is not a clean pool A/B. Output text echoes the repeated prompt sentence (weak coherence evidence).

Exit: after "Generation Complete" the process aborts with `CUDA error: driver shutting down` from `ggml_backend_cuda_buffer_free_buffer` in the static `StageRuntime` destructor at `exit()`. Not diagnosed; does not affect measurements. Same class as the earlier Phase 2 shutdown crash (CUDA globals need early reset).

### Trial 25: IQ3_XXS AVX-512VL dot applied, no measurable end-to-end gain
Kernel: `patches/experimental/0011-ggml-cpu-iq3_xxs-avx512vl-dot.patch` (applied to `/path/to/ggml-0006-early`, Release rebuild of `build_g7`; compiled kernel contains the masked `vpsubb`). Config: 22 GiB hot set, 64 GiB pool, c05 toml, swap-free scope, 22-token prompt, NGEN=80, `logs/run_split_queue16.sh`.

| run | decode tok/s (Rates) | first-to-last | compute ms/tok | split stall ms/tok | read ms/tok | loads |
|---|---|---|---|---|---|---|
| stock kernel (trial 22 base) | 1.43 | 1.50 | 440.8 | 188.5 | 320.6 | 3207 |
| IQ3 AVX-512VL, run b | 1.44 | 1.51 | 435.6 | 200.0 | 323.4 | 3212 |
| IQ3 AVX-512VL, run a | invalid | | | | | decode graph refused: MemAvailable 20338 MB < 20480 MB MEM-GUARD stop; request failed in strict mode |

Compute fell 1.2% (440.8 -> 435.6), against about 6% predicted from the 1.23x microbenchmark. One valid run, so the difference is inside run-to-run noise. Output text is coherent (the answer starts "How a Transformer Language Model Generates Text ... Let me walk through the complete process"). Correction of the first explanation: I guessed decode was bound by memory traffic. `bench/iq3k/iq3_cold_bench.c` (2 GB of weights, 6 or 12 threads, each row read once) shows the dot product, not DRAM, is the limit on this CPU: stock 18.5 GB/s at 6 threads and 19.9 at 12 against a 58-64 GB/s raw read, and the AVX-512VL kernel is 1.15x (6 threads) to 1.25x (12 threads) faster, so the kernel gain survives cold memory. So the 1.2% end-to-end compute change is not explained by memory traffic. Cause unknown: the IQ3_XXS share of the lane compute may be smaller than the 152 ms I attributed, the 6 lane threads may not be running the new branch (verified afterwards: the loaded libggml-cpu.so contains the masked vpsubb, so the branch is in the binary), or the run was within noise. The 64 GiB pool is marginal against the MEM-GUARD stop threshold: it failed 1 of 2 runs here and 1 of 1 at 426 tokens.

### Trial 26: decode CPU profile and lane thread count

Config as trial 25: 22-token prompt, NGEN=80, 22 GiB 3090 hot set, 64 GiB pool, swap-free, new IQ3_XXS kernel. `perf record -F 199` over the whole run, `logs/perf/perf1.data` (decode run 1.45 tok/s).

| Component | Share of samples |
|---|---|
| libgomp | 43.1% |
| IQ2_XXS dot | 22.6% |
| IQ3_XXS dot | 15.8% |
| dequantize_row_q4_K | 7.5% |
| dot_f32_avx512 | 3.2% |
| libcuda | 2.9% |

Five worker threads each carry about 7.5% libgomp, 6.3% ggml-cpu and 0.7% ggml-base. The main thread has 6.0% ggml-cpu and 3.6% libcuda. The libgomp samples are one `pause` / counter / compare loop at 0x2c7b0 (27.5% of all samples, objdump of the system libgomp), which is OpenMP barrier spin-wait. IQ3_XXS is 15.8% of samples, so a 1.23x kernel saves at most about 3% of CPU time; that matches the 1.2% observed in trial 25.

Lane thread count (`ZEROMOE_GLM5NEXT_CPU_THREADS`), one run each:

| Threads | Decode tok/s | compute ms/token | split stall | read ms/token |
|---|---|---|---|---|
| 5 | 1.43 | 438.6 | 188.4 | 318.2 |
| 6 (baseline) | 1.44 | 435.6 | 200.0 | 323.4 |
| 8 | 1.45 | 432.7 | 214.2 | 324.8 |
| 12 | 1.10 | 653.1 | 136.0 | 382.8 |

Thread count is not a lever: 5 to 8 threads is flat, and 12 threads (more than the 6 physical cores) is 24% slower. Barrier spin is therefore not fixed by thread count. Not yet tested: `OMP_WAIT_POLICY`, `GOMP_SPINCOUNT` and `OMP_PROC_BIND`. The spin may also be time spent waiting for split loads, not imbalance. Regression note: 12 threads is a >5% drop against 6.

### Trial 27: OpenMP binding and wait policy

Same config as trial 26 (6 lane threads, 64 GiB pool, 22-token prompt, NGEN=80, swap-free), one run each, new IQ3_XXS kernel.

| Setting | Decode tok/s | compute ms/token | split stall | read ms/token |
|---|---|---|---|---|
| baseline (trial 25 run b) | 1.44 | 435.6 | 200.0 | 323.4 |
| OMP_PROC_BIND=close OMP_PLACES=cores | 1.15 | 584.4 | 326.8 | 459.7 |
| OMP_WAIT_POLICY=passive | 1.38 | 458.1 | 177.5 | 323.8 |
| GOMP_SPINCOUNT=1000000 | 1.45 | 431.0 | 202.5 | 321.1 |

None of these is a lever. Binding to cores is 20% slower (a >5% regression; prefill also fell 2.24 -> 1.81 tok/s), probably because it pins lane threads onto cores that the CUDA, prefetch and I/O threads also use. Passive wait costs 4% (wake-up latency). A longer spin count is flat, so the default already spins as long as it needs to. Together with trial 26 this closes the OpenMP and thread-count levers: the barrier spin is waiting for the slowest thread's work, not a scheduling defect.

Correction to trials 25-27 (code read, `models/graph/early_ready_lane.hpp:643-720`): the logged `compute` is `done - copied`, and that span contains the `finish_load()` wait that is logged separately as `split stall`. So `compute` is not pure CPU work. At 64 GiB: compute 436 ms/token = about 236 ms of real expert math + about 200 ms blocked waiting for the SSD loads of the experts that had to be read (phase 2 of the split). The libgomp barrier spin (43% of samples) is the lane threads idle during that stall (200/436 = 46%), not load imbalance and not a scheduling defect. Per-token time: about 694 ms = compute 436 (236 math + 200 stall) + lane wait 62 + about 196 outside the lane. The stall is the single largest recoverable item: removing it entirely would give about 494 ms/token (2.0 tok/s); halving it gives about 594 ms (1.68 tok/s). A faster IQ2_XXS or IQ3_XXS kernel only shrinks the 236 ms of math.

### Trial 28: pilot depth sweep (corrected runner) and raw drive throughput

`/tmp/abrun.sh` applied per-run overrides BEFORE its own pilot defaults, so queue20 (lookahead 3 / prefetch 8 / both) silently ran the default config three times. Fixed (overrides now apply after defaults) and rerun as queue21, 22-token prompt, NGEN=80, 64 GiB pool, swap-free:

| Setting | Decode tok/s | compute ms/token | split stall | loads/64 tok |
|---|---|---|---|---|
| default (stage 5 / prefetch 5 / lookahead 2) | 1.44 | 435.6 | 200.0 | 3212 |
| PILOT_LOOKAHEAD=3 | 1.42 | 441.7 | 206.0 | 3590 |
| PILOT_PREFETCH=8 PILOT_STAGE=8 | 1.20 | 573.0 | 314.8 | 3473 |
| lookahead 3 + prefetch/stage 8 | 1.20 | 577.9 | 320.1 | 3884 |

Deeper prediction adds loads and does not remove stall; prefetch/stage 8 is a >5% regression (-17%). Prefetch depth is closed as a lever.

Raw drive throughput (`bench/iobench/qd_bench.c`, O_DIRECT random reads, nothing else running): 

| Chunk | Store drive (KIOXIA, /data) qd1 / qd2 / qd4 | Model drive (Samsung 980 PRO) qd1 / qd2 / qd4 |
|---|---|---|
| 4 MB | 2.48 / 2.85 / 2.89 GB/s | 2.67 / 3.22 / 3.52 |
| 6.5 MB | 2.67 / 2.97 / 2.86 | 2.85 / 3.35 / 3.57 |
| 10 MB | 2.83 / 3.06 / 3.07 | 2.90 / 3.46 / 3.57 |

Both drives together (qd2 each): about 3.05 + 3.47 = 6.5 GB/s. The Samsung's PCIe link trained at Gen3 x4 (max Gen4); Gen3 x4 tops out near 3.9 GB/s and the drive delivers 3.5, so the Gen3 link costs little here.

Correction: earlier in this session I estimated 1.7 GB/s per load using 10.9 MB per expert, a figure from an older note. The `[GGML-GLM5NEXT-STAGE] ring ready` log line gives plane sizes 4030464/4030464/6684672 bytes (14.7 MB per expert, assuming those are one expert's gate/up/down). At 14.7 MB and 6.2-6.5 ms per load that is about 2.3-2.4 GB/s per load, the same as one drive at queue depth 1. About 56 loads per token is about 825 MB per token.

### Trial 29: MADV_FREE eviction (ZEROMOE_OFFLOAD_EVICT=free), interleaved A/B x2

Standalone, reading 6.5 MB O_DIRECT into freshly faulted pages is 25-40% slower than into warm pages (store drive 1.87-1.92 vs 2.64-2.66 GB/s; model drive 1.63-2.24 vs 2.75), which suggested the engine's MADV_DONTNEED eviction costs read bandwidth. End to end it does not: 22-token prompt, NGEN=80, 64 GiB pool, swap-free.

| Arm | Decode tok/s | compute ms/token | split stall | ms per load |
|---|---|---|---|---|
| evict=free, run a | 1.40 | 456.5 | 206.9 | 6.66 |
| baseline, run a | 1.46 | 427.9 | 196.4 | 6.51 |
| evict=free, run b | 1.40 | 452.1 | 203.5 | 6.62 |
| baseline, run b | 1.43 | 435.5 | 199.8 | 6.39 |

evict=free is 2-4% slower (below the 5% regression threshold), with no gain in ms per load. Not a lever; left off. The page-fault cost seen standalone is not what limits an engine load.

### Trial 30: decode-window drive utilisation (`/proc/diskstats`, 1 s samples, run `dstat`, 1.43 tok/s)

- Decode window (80 tokens, 55.9 s): nvme0n1 (store) mean 1.32 GB/s, 49% busy; nvme1n1 (model dir) mean 1.48 GB/s, 47% busy; combined 2.79 GB/s, 148 GB read in the window. Peak per drive about 1.9 GB/s. Standalone qd2 ceiling is about 6.5 GB/s combined.
- Reconciliation: 148 GB / 80 tokens = 1.85 GB/token, not the 0.83 GB/token implied by demand loads alone (about 51-56 demand loads/token x 14.7 MB). The remainder is speculative pilot prefetch: `prefetch_loads` is about 100/token (6560 over 64 tokens) and pilot precision falls from 91% at rank 1 to 37% at rank 5, so roughly 40-60% of prefetch reads are never used.
- Meaning: the drives are not idle. About half the bytes they serve are speculative, and the demand read that `finish_load()` blocks on (about 200 ms/token) queues behind them on the same two devices. Total throughput is about 2.8 GB/s on both drives together, which is below the 6.5 GB/s standalone figure, so the stall is a mix of queueing behind prefetch and per-read latency (6.4-7 ms per 14.7 MB load = 2.1-2.3 GB/s per read).
- Not yet tested: demand-priority issue (prefetch only ranks 1-2, or pause prefetch while a demand load is in flight). The earlier pilot sweep varied stage/prefetch depth but kept all depths at or above 5 reads/layer, so it did not isolate this.

### Trial 31: shallow pilot prefetch (queue23), 22-token prompt, NGEN=80, 64 GiB pool, swap-free

| Setting (prefetch=stage) | Decode tok/s | compute ms/token | split stall | loads/64 tok | ms per load |
|---|---|---|---|---|---|
| default (5/5, lookahead 2), Trials 28/30 | 1.43-1.44 | 435 | 200 | 3212 | 6.4 |
| 3 / 3 | 1.50 | 404 | 183 | 3923 | 5.6 |
| 2 / 2 | 1.46 | 420 | 199 | 4674 | 5.1 |
| 1 / 1, lookahead 1 | 1.42 | 439 | 220 | 5424 | 4.6 |

Cutting speculative reads shortens each demand read (6.4 -> 4.6 ms) but converts misses into more demand loads (3212 -> 5424), so the stall does not fall. The best point (3/3, +4%) is within run-to-run spread (1.43-1.46 for the same config), so it is not a confirmed win. Prefetch depth in either direction is closed as a lever; the remaining stall is serialised demand-read latency, not prefetch interference. Next lever: overlap the demand reads with phase-1 compute / compute each loaded expert as its read lands.

### Trial 32: prefetch 3/3 repeat and O_DIRECT model-drive reads (queue24)

| Arm | Decode tok/s | compute ms/token | split stall | ms per load |
|---|---|---|---|---|
| prefetch/stage 3 (Trial 31) | 1.50 | 404 | 183 | 5.6 |
| prefetch/stage 3 repeat | 1.50 | 404 | 183 | 5.6 |
| prefetch/stage 3 + ZEROMOE_GLM5NEXT_MODEL_DIRECT=1 | 1.53 | 390 | 168 | 5.4 |

The 3/3 result reproduces exactly (1.50 twice vs 1.43-1.44 for the default 5/5 in three runs), so about +4% is probably real, not noise. O_DIRECT on the model drive adds about +2% on top (single run). Both are small; together about 1.53 tok/s, still 10% short of 1.7. Neither is made default yet.

Coherence check (last run's stdout, prefetch 3/3): the 22-token prompt continues as a coherent, well-formed transformer-generation explanation ("# How a Transformer Language Model Generates Text ..."). Prefetch depth and O_DIRECT only change when bytes are read, not which experts are computed, so the other arms are lossless by construction; only the final arm's text was inspected because the shared stdout file is overwritten each run.

### Trial 33: per-side split read timing (ZEROMOE_SPLIT_TIMING=1, default off), prefetch 3/3, decode 1.49 tok/s

Cumulative mean over the first 11000 split reads (includes prefill and prefetch reads, so it is a contention-inflated figure, not the demand-only latency): store drive side 6.0 ms, model drive side 7.5 ms, whole read (join of both) 8.3 ms. The model side is the slower one (buffered reads by default; O_DIRECT was +2% in Trial 32), and the join pays for the slower side on every read.

Why pipelining per-expert compute is not the next lever: most layers have 0-1 pending experts (about 0.65 on average), so there is nothing to overlap; the stall is the latency of one miss, about 2.7 ms/layer. An ideal 14.7 MB read split across two drives at about 3 GB/s each would take about 2.5 ms, but a demand load measures 5.4-5.6 ms. Cutting that per-miss latency in half would save about 90 ms/token (1.50 -> about 1.75 tok/s), so per-read latency, not bandwidth or overlap, is the lever.

### Trial 34: per-miss latency knobs on top of prefetch 3/3 + MODEL_DIRECT=1 (queue26), 22-token prompt, NGEN=80, 64 GiB pool, swap-free

| Arm | Decode tok/s | compute ms/token | split stall | ms per load |
|---|---|---|---|---|
| 3/3 + direct (Trial 32) | 1.53 | 390 | 168 | 5.4 |
| + MODEL_CHUNK_KB=2048 | 1.53 | 389 | 166 | 5.3 |
| + SPLIT_MODE=balanced | 1.34 | 478 | 249 | 6.9 |
| + OFFLOAD_EVICT=free | 1.54 | 387 | 155 | 5.2 |

Chunking and MADV_FREE are within run-to-run spread (about +-0.03). Balanced split is a -12% regression (>5%): it puts more bytes on the slower model drive. All three knobs are closed; the best recipe is prefetch/stage 3 + MODEL_DIRECT=1, about 1.53 tok/s (+7% over the 1.43-1.44 default).

Note (queue27): `ZEROMOE_GLM5NEXT_GRAPH_LAYER_TIMING=1` aborts this graph at `early_ready_lane.hpp:728` ("early-ready marker requires the scheduler bridge"), so it cannot be used to profile the full-graph lane path. Known out-of-lane cost: LM head about 50 ms/token (3.98 s / 80 tokens).

### Trial 35: recipe (prefetch/stage 3 + MODEL_DIRECT=1) vs default, 56 GiB pool, NGEN=48, swap-free

| Prompt | Arm | Decode tok/s | Prefill tok/s | split stall ms/token | loads/32 tok |
|---|---|---|---|---|---|
| 426 tokens (queue29) | default | 0.98 | 12.11 | 325 | 2889 |
| 426 tokens (queue29) | recipe | 1.02 (+4%) | 12.46 | 287 | 3661 |
| 22 tokens (queue28, prompt left at abrun default by mistake) | default | 1.24 | 2.09 | 259 | 1794 |
| 22 tokens (queue28) | recipe | 1.17 (-6%) | 1.99 | 254 | 2118 |

The recipe is not a consistent win: +4% on the long prompt, -6% on the short prompt at 56 GiB / NGEN=48 (where the 64 GiB / NGEN=80 runs showed +4-7%). The 22-token 56 GiB pair is a >5% drop for the recipe, so it is NOT made default. Run-to-run spread is about +-0.03 tok/s, and the NGEN=48 windows are short, so these pairs are single runs each. Treat the recipe as at most a few percent. The 426-token prompt still decodes at about 1.0 tok/s, well under 1.7.

### Trial 36: I/O floor check, and why an io_uring batched read is not built

Recipe run (prefetch/stage 3, 22-token prompt, 64 tokens): 43.2 split calls/token, 61.3 demand loads/token, so 1.42 loads (about 21 MB) per split call; stall 183 ms/token = 4.25 ms per split call. Two drives at 2.9-3.3 GB/s each move that 21 MB in 3.2-3.6 ms, so the floor is 137-155 ms/token of stall. The measured stall is within 15-30% of that floor.

This corrects Trial 33, which compared one 14.7 MB load against an ideal 2.5 ms and concluded halving per-miss latency would give about 1.75 tok/s. A split call carries 1.42 loads, so the ideal is 3.2-3.6 ms, not 2.5 ms. Perfect batching of the reads would save at most about 30-45 ms/token: 1.53 -> about 1.6 tok/s, still below 1.7. An io_uring batch path is therefore not built.

What is left is bytes per token (about 0.9 GB demand-loaded per token) and the 236 ms/token of expert math plus 50 ms/token LM head. Fewer bytes requires a larger resident hot set or fewer experts routed; the former is bounded by VRAM/DDR, the latter is ruled out (no pruning).

### Trial 37 (2026-10-20): larger 3090 hot set is not available

Recipe (PREFETCH=3, STAGE=3, MODEL_DIRECT=1), 22-token prompt, NGEN=80, 64 GiB pool, swap-free, `logs/run_split_queue30.sh`.

| GPU1_HOT_GIB | result |
|---|---|
| 22 (reference) | decode 1.53 tok/s (80 tok / 52.25 s), prefill 2.27 tok/s (22-token prompt); coherent |
| 23 | decode graph build fails: `build_ffn failed at layer=76`; request failed under GRAPH_STRICT |
| 23.5 | same failure at layer=75 |

22 GiB is the VRAM ceiling on the 3090 for the full graph, so the hot-set lever is exhausted. Earlier `hot23c05` and `hot24c05` logs show the same failure.

Target status: prefill >= 10 tok/s is met (12.42 tok/s on the 426-token prompt, `logs/split_ab_p426_hot22_ddr56.log`; 12.1-12.5 repeatable). Decode >= 1.7 tok/s is not met: 1.50-1.54 on the 22-token prompt, 0.98-1.02 on the 426-token prompt. The "1.7 peak" is the 2-token layered-path sample `logs/check/short_layered.log` (1.74 tok/s), not a sustained rate.

### Trial 38: long-prompt decode gap is mostly topic, not length (and not pool size)

Config: recipe (prefetch 3, stage 3, direct model reads), 22 GiB 3090 hot set, c05 toml, swap-free, NGEN=80. Logs: `logs/split_ab_p426_ddr60_recipe`, `p426_ddr62_recipe`, `p426_transformer_topic`, `s_computing_topic`.

| Prompt | Pool GiB | Rates decode tok/s | loads per 64 tok | mean step ms |
|---|---|---|---|---|
| 22-token transformer topic (queue32) | 64 | 1.64 | 3908 | 533 |
| 25-token computing-history topic | 60 | 1.32 | 6239 | - |
| 413-token transformer topic | 60 | 1.24 | 6418 | - |
| 426-token computing-history topic | 56 / 60 / 62 | 1.08 / 1.11 / 1.12 | 8143 (60) | 828 |

Pool size 56 -> 62 GiB changes nothing measurable (+3-4%, within noise); 60 and 62 GiB both fit on the 426-token prompt, so the MEM-GUARD miss at 64 GiB is only a 64 GiB problem. Topic costs about 20% on short prompts and length about 10%. Loads per token roughly double off-topic, so the usage ranking (and every short-prompt benchmark) is tuned to the transformer-explanation prompt. The 1.64 headline is an in-distribution number; off-topic decode is 1.1-1.3.

Trial 38b: refit usage ranking (`glm53_usage_refit_w3.txt`, 18-prompt survey) on the off-topic computing-history prompts, recipe, 60 GiB pool, 22 GiB hot set. 25-token: 1.35 vs 1.32 baseline; 426-token: 1.04 vs 1.11 baseline. Both inside run-to-run spread (about +-0.03-0.07), so the ranking is not the off-topic lever. Loads per 64 tokens stay 5.3k (short) and 8.2k (long). Not adopted. Logs: `logs/split_ab_s_computing_refit`, `p426_computing_refit`.

Correction to Trials 30-37: the Samsung 980 PRO training at Gen3 is the platform limit (Skylake-E C422 root ports are Gen3 only; /sys/class/nvme/nvme1/device max_link_speed reports 16 GT/s but the CPU cannot train it), not a BIOS/slot issue. Both NVMe drives and both GPUs are at the platform maximum.

### Trial 39: demand-priority gate for SSD reads (negative)

Prefetch reads waited (bounded 30 ms) while a demand read was pending (opt-in env, since removed). 22-token prompt, recipe, 64 GiB pool, 22 GiB hot set, swap-free, interleaved off/on/on/off. Decode (Rates): off 1.71 (and 1.62 in an earlier clean run), on 1.68 and 1.64. Ms per load unchanged (5.21 off, 5.07 / 5.21 on), stall 161 vs 159 / 169 ms/token. Prefetch queueing is not what makes a demand load take 5.2 ms: a 14.7 MB O_DIRECT read is already at the single-drive ceiling (2.8 GB/s). Same-config spread is 1.62-1.71, so differences under about 0.07 are noise.

### Trial 40: DDR pool 66 / 68 GiB (host_ram_gb 92, pinned budget 70, c06 toml)

Short prompt, recipe: 66 GiB 1.64, 68 GiB 1.73 (loads/64 tok 3880 / 3747 vs 3904 at 64 GiB). The load reduction is about 4% and the throughput change is inside the noise band. Both fit the 20 GiB MEM-GUARD on the short prompt. The 20 GiB floor is `MemoryGuard::kMinimumHostReserveMiB` (unit-tested); not lowered. Pool size beyond 64 GiB is worth at most about +2-3%.

Note: `/tmp/abrun.sh` is the A/B wrapper; a copy is at `logs/abrun.sh`, but run it from /tmp because `bench/glm53/preflight.sh` matches "zeromoe" in process command lines and flags a wrapper under `zeromoe-glm53/`.

### Trial 41: bigger DDR pool on the 426-token prompt, MemoryGuard floor 16 GiB (ZEROMOE_MEM_GUARD_FLOOR_MB=16384, experiment-only env)

Recipe, 22 GiB hot set, c06/c07 toml (host_ram_gb 92/100, pinned budget 70/80), swap-free, NGEN=80, computing-history 426-token prompt. Default floor stays 20 GiB.

| Pool GiB | Decode tok/s (Rates) | loads / 64 tok | split stall ms/tok | MemAvailable low-water |
|---|---|---|---|---|
| 56 (20 GiB floor) | 1.08 | 8143 | 307 | - |
| 64 | 1.15 | 7752 | 305 | 31.6 GB at graph source |
| 68 | 1.22 | 7246 | 266 | 27.4 GB |
| 74 | 1.31 | 6503 | 235 | 22.5 GB |
| 78 | 1.36 (1.41 first-to-last) | - | - | 15.0 GB (9 guard block events, 0 refusals) |

About +0.012 tok/s per GiB on long prompts (+26% from 56 to 78). 78 GiB touches the 16 GiB floor, so 74 GiB is the practical edge on this 125 GB box. Short prompts gain nothing measurable beyond 64 GiB (Trial 40).

### Trial 42: file-backed (mmap) dense host weights to free anonymous memory (no gain, reverted)

At decode with a 64 GiB pool the process held 84.5 GiB anonymous memory plus a 34 GB page cache (the "unused" memory seen in monitors is that reclaimable cache, plus the 16-20 GiB guard reserve). About 14 GiB of the anonymous memory is host copies of dense tensors (`resident_layers`, read once and re-read by every graph build, including KV-capacity rebuilds, so they cannot just be freed). Mapping them `MAP_PRIVATE|MAP_POPULATE` from the GGUF (offset 4096-aligned; env-gated) cut anonymous memory 84.5 -> 74.6 GiB and short-prompt decode was unchanged (1.72 first-to-last, 1.63 Rates). But on the 426-token prompt at a 78 GiB pool the MemAvailable low-water was the same (15.7 vs 15.0 GB) and decode was the same (1.37 Rates / 1.43 first-to-last vs 1.36 / 1.41); 82 and 90 GiB were still blocked by the 16 GiB floor. The kernel keeps roughly that much reclaimable-but-not-counted memory regardless, so the usable pool ceiling on this 125 GB box is about 74-78 GiB. Change reverted (core/engine.hpp), not adopted.

### Trial 43: prompt-adaptive resident set, oracle upper bound (negative)

25-token computing-history prompt, recipe, 64 GiB pool, 22 GiB hot set, swap-free, NGEN=80. Historical baseline run with `ZEROMOE_GLM5NEXT_ROUTE_TRACE` (now tagged `[MOE-ROUTE-TRACE]` DEBUG records; 80 tokens x 75 layers; 9270 distinct (layer, expert) pairs routed, more than the ~7900 resident): 1.44 tok/s (Rates), 1.50 first-to-last, loads 5752/64 tok, split stall 206 ms/tok. Then a usage file built from that same trace (base counts + 3x trace counts, in-sample = best case for any adaptive scheme): 1.55 (Rates), 1.63 first-to-last, loads 4206 (-27%), but split stall 216 ms/tok (unchanged). Result: a 27% cut in SSD loads is worth +7.6% decode; split stall tracks the number of layers with a pending miss times single-miss latency, not the load count. A real prompt-adaptive scheme would gain less than +7.6%, so with the 78 GiB pool (1.37 long) it cannot reach 1.5. Dynamic VRAM promotion not built.

### Trial 44: confidence-based pilot prefetch width (negative, removed)

Added a relative-score filter (keep candidate j if score >= top - delta) over a 6-wide pilot, 22-token prompt, recipe otherwise, 64 GiB pool, swap-free. Router scores of the top 6 candidates are clustered within ~0.3 (e.g. 16.28 16.05 16.05 15.96), so delta 0.5 / 2.0 kept all 6/6. Results (Rates / first-to-last): 6-wide d=0.5 1.62 / 1.71 (loads 3145, stall 182 ms/tok); 6-wide d=2.0 1.52 / 1.59 (loads 3100, stall 213); 3/3 baseline rerun 1.69 / 1.78 (loads 3916, stall 161). 20% fewer demand loads but a slower decode: extra speculative reads contend with demand reads. Consistent with Trial 43 (fewer loads != lower stall). Code removed.

### Trial 45: nsys decode profile (GPU idle structure)

nsys 12 s window of steady decode (22 tokens), `--cuda-graph-trace=node`, 22-token prompt, recipe, 64 GiB pool, c07 toml (1.60 tok/s under the profiler). 5060 Ti (core/dense): 107,548 kernels = 4,889 per token, busy 48.8 ms/token. 3090 (hot experts): 12,553 kernels, busy 12 ms/token (2%). Inter-kernel gaps on the 5060 Ti per token: <10 us 1.0 ms, 10-50 us 1.1 ms, 50-200 us 6.3 ms, 0.2-1 ms 23.2 ms (about one per layer, a per-layer sync), 1-5 ms 138.7 ms (46/token), >5 ms 328.7 ms (37/token, avg 9 ms). So launch overhead is ~8 ms/token (<2%) and ~470 ms/token (85%) is the GPU waiting for the CPU expert lane, which in turn waits on SSD loads and CPU expert math. CUDA graph / launch / kernel tuning has nothing material to give; the lane (236 ms math + ~165 ms split stall per token) is the critical path. The GPU-assist ring (about 106 experts/token) is already PCIe-Gen3-bandwidth balanced against the CPU (slot sweeps flat, Trial 21).

### Trial 46: lane breakdown, and page-freeing eviction is the largest remaining cost

New per-token lane breakdown (22-token prompt, recipe, 64 GiB pool, 1.68-1.72 tok/s): begin_load 50 ms, phase-1 graph 87, phase-2 graph 51, unsplit graph 64, assist wait 15, split stall 157-163. begin_load is host bookkeeping, but 65 ms/token of `madvise(MADV_DONTNEED)` eviction runs (142 evictions/token across lane and prefetch worker) and 15 ms/token of arena-lock wait. Async eviction (victims marked loading, freed by a background task after the read is published; env-gated, removed) was a wash: begin_load 50 -> 17 ms but phase-2 and unsplit graph time rose by about the same (madvise now runs beside the math; TLB-shootdown IPIs hit the compute threads): 1.66 / 1.68 vs 1.68 off.

Upper bound via an experiment-only `ZEROMOE_OFFLOAD_EVICT=none` (never return pages; memory grows, so short runs and small pools only): pool 40 GiB, NGEN=32: 1.32 / 1.28 (default) vs 1.67 / 1.67 (none), +28%; pool 50 GiB, NGEN=24: 1.42 vs 1.91, +34%; begin_load 68 -> 4 ms/token, lane wait 106 -> 29. Process kernel CPU time over 10 s of decode at 50 GiB: 14.4 CPU-s (default) vs 7.5 (none); user time 47 vs 28. At 64 GiB `none` cannot run because prefill's frees are skipped too and the memory guard trips. Evictions per token fall from ~295 (50 GiB) to ~142 (64 GiB), so the gain at 64 GiB should be smaller than +34% but is likely still >10%.

Why it is not simply fixable: the arena is expert-indexed (address = layer base + expert x stride) and eviction bounds RSS by returning pages; the prefill graph also needs that layout. Recycling slots instead of freeing pages needs an expert->slot indirection (lane remap tables, GPU assist, stage worker, pin hooks, hot-set copy, prefill read-in-place), a multi-hour refactor. THP is already disabled for the arena (MADV_NOHUGEPAGE), MADV_FREE was slower (Trial 29), async eviction is a wash. No change adopted; diagnostics (lane breakdown, evict timing) and the `EVICT=none` knob stay (experiment only).

### Trial 47: page-reusing eviction (`ZEROMOE_OFFLOAD_RETARGET=1`) -- peak 2.05 tok/s, long output 1.91 tok/s

Change (`VirtualArena::retarget`, used by `ExpertResidency::begin`): when a miss inserts an expert and the cache evicts a victim, the victim's already-populated pages are moved to the new expert's address with `mremap(MREMAP_MAYMOVE|MREMAP_FIXED|MREMAP_DONTUNMAP)` instead of `madvise(MADV_DONTNEED)` + fresh page faults and zeroing. The vacated range stays an empty anonymous mapping with the same VMA flags (NOHUGEPAGE). Planes of different size move their common prefix and free the tail; any mremap failure falls back to freeing the victim's remaining planes. Prefill (transient path) is untouched. Opt-in via env; 0 failed plane moves in all runs.

Interleaved A/B (22-token prompt, recipe: prefetch 3 / stage 3 / direct model reads, 64 GiB pool, 22 GiB hot set, c07 toml, swap-free, NGEN=80), first-to-last / Rates:
| run | retarget | first-to-last | Rates |
|---|---|---|---|
| rt64 | on / off | 2.03 / 1.75 | 1.91 / 1.66 |
| c_on_a | on | 2.05 | 1.93 |
| c_off_a | off | 1.74 | 1.65 |
| c_on_b | on | 2.06 | 1.92 |
| c_off_b | off | 1.77 | 1.68 |
Lane breakdown (ms/token) on vs off: begin_load 14 vs 48, lane wait 26 vs 62, split stall 139 vs 173, compute 351 vs 394; read 4.7 vs 5.4 ms/load (reads land in warm pages). Gain +16-18%.

Coherence: c_on_a is character-identical to c_off_b (420 chars); other pairs diverge only late (chars 318-410 of ~420), the same near-tie divergence that two retarget-off runs show against each other. 300-token output reads coherently, no repetition.

Long prompt (426-token computing-history prompt, 16 GiB guard floor override, ZEROMOE_MEM_GUARD_FLOOR_MB=16384, host_ram_gb 100): 74 GiB pool: 1.45 and 1.52 Rates (1.52 and 1.59 first-to-last) vs 1.31 without retarget (Trial 41). 78 GiB is refused by the 16 GiB floor, as before.

Long generation (22-token prompt, NGEN=300, 64 GiB pool, retarget on): 1.91 Rates, 1.94 first-to-last (1.80 overall), lane stall flat at ~178 ms/token to the end, 35k mappings at token 80 (bounded by one mapping per (layer, expert, plane), about 115k worst case vs vm.max_map_count 1,048,576).

Recipe for the best numbers: `ZEROMOE_GLM5NEXT_PILOT_PREFETCH=3 ZEROMOE_GLM5NEXT_PILOT_STAGE=3 ZEROMOE_GLM5NEXT_MODEL_DIRECT=1 ZEROMOE_OFFLOAD_RETARGET=1` (long prompts additionally need the guard-floor override and a 74 GiB pool).

Cleanup note: after Trial 47 the measurement-only code was removed (evict/lock timers, retarget counters, `EVICT=none`, balanced split mode, split timing, read chunking, async-eviction); the per-token lane breakdown log line stays. Re-verified on the cleaned build: retarget on 2.09 first-to-last (Rates 1.96) vs off 1.78 (1.68). Memory at peak and the config/scripts are in `docs/GLM5.3-baseline.md` and `bench/glm53/`.

Update (2026-10-20): `ZEROMOE_OFFLOAD_RETARGET` is now on by default whenever SSD offload is active; `=0` disables. See `docs/offload-retarget.md`.

## GLM-5.3 UD-IQ2_M two hosts, split 39, NextN pipelined decode (2026-11-27, master d6f4b9e builds) -- CURRENT BEST GLM-5.3 DECODE (performance only; not parity-validated)
Same hosts, model, driver and 96 forced tokens as the split-40 section below; split 39 (host A layers 0-38, host B 39-77 + LM head + NextN) with host B's
DDR pool raised to 87 GiB (`configs/cluster/glm53_split39_{a,b}.toml`, `CFG_BASE=glm53_split39`). 3 runs: **110.99, 110.48, 110.51 ms/token = 9.01 / 9.05 /
9.05 tok/s**, 87.4% drafts accepted, zero expert disk loads on both hosts (split 40 in the same session: 112.74, 112.58 ms = 8.87 / 8.88; split 41: 113.77 =
8.79). At the default 84 GiB pool, split 39 spills 20 experts to disk on host B (116.2 ms). Per-host breakdown and the sweep: `docs/models/glm53.md`
(2026-11-27). Logs: `logs/glm53-cluster/split{39,40,41}-*` in the build tree (not tracked).

## GLM-5.3 UD-IQ2_M two hosts, split 40, NextN pipelined decode (2026-11-26, 6cde67d) -- previous best (split 39 is 1.7% faster)
Host A RTX 3090 + RTX 5060 Ti (layers 0-39, master), host B RTX 3090 + RTX 2080 Ti (layers 40-77 + LM head + NextN
block 78), 10 GbE; GLM-5.3-UD-IQ2_M (aligned repack; host B reads `/llm/models/GLM-5.3-UD-IQ2_M`, which has
`token_embd.weight`). Host B `spec_type = "draft-mtp"`; host A runs its layers for the NextN draft of the next token
while host B computes the current one. 22-token prompt, `--threads 10` on host B. Driver `bench/glm53/cluster/run-pair.sh`.
| run | drafts accepted | per token (from step 2) | tok/s steady | tok/s decode wall |
|---|---|---|---|---|
| plain decode, 96 forced tokens (same build, no spec_type) | - | 201.0 ms | 5.0 | - |
| NextN pipeline, 96 forced tokens | 75.8% (72/95) | 129.4 ms | **7.73** | 7.03 |
| NextN pipeline, 160 free-running tokens (one sample) | 87.4% (139/159) | 119.1 ms | 8.40 | 7.90 |
| NextN pipeline, 96 forced tokens (`forced-tokens.txt`), 0215618 x2 / shared-loop branch x2 (re-measured 2026-11-26) | 88.4, 88.4 / 87.4, 89.5% | 115.3, 116.0 / 115.3, 112.8 ms | **8.67, 8.62 / 8.67, 8.87** | 7.81, 7.75 / 7.83, 7.98 |
| NextN pipeline, 160 free-running tokens, re-runs 6cde67d / 0215618 / shared loop | 77.4 / 81.8 / 79.2% | 130.2 / 125.6 / 129.5 ms | 7.68 / 7.96 / 7.72 | 7.27 / 7.52 / 7.31 |
Free-running rates vary with the text (a near-tie at token 17 flips between runs); compare builds on forced tokens.
The 75.8% / 7.73 forced row used an older token list. Logs: `build_mtp_results/2026-11-26-spec-refactor-glm53-two-host-gate/`.
NextN draft 4.3 ms per token on host B. Forced-token predictions equal the reference tokens 87/96 (plain 88/96).

## GLM-5.3 UD-IQ2_M two hosts, split 40 (2026-11-24, bc16942) -- superseded (plain decode now 5.0 tok/s, see above)
Host A RTX 3090 + RTX 5060 Ti (layers 0-39), host B RTX 3090 + RTX 2080 Ti (layers 40-77 + LM head), 10 GbE;
GLM-5.3-UD-IQ2_M (aligned repack). Decode 3.7-3.8 tok/s end to end, 32 tokens, 22-token prompt, 0 expert disk loads.
Single host A on the same build: 1.86 tok/s Rates / 1.97 first-to-last (84 GiB pool + rebuilt 51 GiB offload store on
the second drive; October baseline 1.88-1.96 / 2.00-2.09). Configs `configs/cluster/glm53_split40_{a,b}.toml`; logs `build_mtp_results/2026-11-24-glm53-two-host/`.

## DeepSeek V4.1 Flash single host (2026-11-24, 3825913) -- superseded (performance only; not parity-validated)
Host A RTX 3090 + RTX 5060 Ti alone; DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS (5 shards) + Engram IQ4_NL; ggml 8baabd53b +
patches incl. 0021. Batch prefill profile: 3,316 tokens 267.6 tok/s (was 207-215 on 95b2d71), 2,406 tokens 245.3.
Decode profile: 959-token prompt, 64 forced tokens, 32.05 tok/s median (was 31.10); long document plain decode (1,536
forced tokens) 11.8 tok/s (NVMe-bound: DDR holds 101 of 132 GB). Raw logs: `build_mtp_results/2026-11-24-dsv41-single-host/`.

### DeepSeek V4.1 Flash UD-IQ2_XXS target variant (checked 2026-12-02; no accepted performance baseline)

Keep the measured GSQ-RCO results above as a separate, established baseline. The UD target lives on Cachy at `/home/ray/models/DeepSeek-V4.1-Flash-1017-UD/`, with shards `DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00001-of-00006.gguf` through `00005-of-00006.gguf`. Its Engram sidecar is `/home/ray/models/DeepSeek-V4.1-Flash-1017-UD/DeepSeek-V4.1-Flash-1017-engram-IQ4_NL.gguf`.

The five target shards total 165,303,443,003 bytes. The Engram sidecar is 110,595,290,592 bytes, for 275,898,733,595 bytes combined. Host A currently has neither file set. It has 217 GB free on `/home` and 130 GB on `/mnt/usb-ssd`, so the complete UD set does not fit there. No model files were copied.

Loader support for the architecture-less sidecar and its single `per_layer_token_embd.weight` tensor is implemented in commit `7747c9bb` on `feature/dspark-general-optimization`. The 2026-12-02 Cachy run accepted the actual UD headers and completed a 64-token end-to-end request. The sidecar tensor is `[256, 768022850]` IQ4_NL; target PLE metadata partitions it into 384,006,168 rows for layer 1 and 384,016,682 for layer 14. The full-fit gate passed (`memory_plan=fits`, 63 decode graph runs, zero layered single-token forwards and zero legacy per-expert dispatches).

The first 64-token functional run used a memory-bounded CPU-cold profile (`host_ram_gb=50`, `ram_pinned_budget_gb=35`) and measured 0.32 prefill, 0.33 decode, and 0.29 overall tok/s. It completed the request and passed the full-fit graph gate.

The allocator validation used H2D decode, the same 9-token prompt and 64-token output, and the actual UD target plus Engram sidecar. Its uncommitted source diff is saved in `build_mtp_results/2026-12-02-dsv41-ud-allocator-run-d664fbc6/source-final.patch` (SHA-256 `434b648e5247eab250ae0aaeb2896c620b7525a074b6505dd1fbab1602cd76ba`). Per-layer row-aligned slots use a maximum stride of 13,018,320 bytes. Four pinned bounce buffers are 13.0183 MB each, and at least six evictable slots are kept per routed layer. The model-wide row LCM still computes to 22,076,901,000 bytes, but it no longer sizes UD cache slots or bounce buffers. The run uploaded 61.11 GB to the GPUs, logged zero no-victim errors, generated 64 tokens, and passed the full-fit graph gate. It measured 0.33 prefill, 0.69 decode, and 0.54 overall tok/s with a 14 GB 3090 cache and 9.5 GB 2080 Ti cache.

These are functional allocator runs, not accepted performance baselines. The allocator run also changed H2D strategy and effective GPU cache relative to the CPU-cold run, so the rate difference is directional rather than a matched allocator-only comparison. No matched llama.cpp UD comparison or teacher-forced parity run was done. Do not compare these rates to the established GSQ-RCO results. The replay experiment pairing a UD head with GSQ-RCO feature rows remains discarded and contributes no UD result.

### UD on host A (RTX 3090 + RTX 5060 Ti), plain decode (2026-12-02; `d664fbc6-dirty`, ggml 8baabd53b + the branch's patch series; performance only, not parity-validated)

Same model files, 958-token prompt, 64 tokens, temperature 0, `drop_pages=false`, host 118.6 GB / DDR pin 110 GB, run under `scripts/run_capped.sh`. The comparison to the 6.30 tok/s Cachy run is the same settings on different hardware. Full-graph gate (`check_full_graph_moe_run.py --full-fit --require-full-graph-prefill`) PASS on runs 3 and 4.

| Run | 3090 / second GPU expert pools | VRAM pins | Decode first-to-last | Warm mean | Disk read | H2D |
|---|---|---|---:|---:|---:|---:|
| Cachy: 3090 + RTX 2080 Ti (model on a SATA SSD) | 15.5 + 9.75 GB | 2,130 | 6.30 tok/s | 142.5 ms | 74.7 ms/token, 1.95 GB | 20.2 GB |
| Host A, same settings, 5060 Ti | 15.5 + 9.75 GB | 2,130 | **13.00** | 71.7 ms | 12.5 ms/token, 1.92 GB | 19.7 GB |
| Host A, 5060 Ti pool 14.0 GB | 15.5 + 14.0 GB | 2,530 | **15.02** | 61.4 ms | 9.6 ms/token, 1.45 GB | 15.0 GB |
| Host A, 5060 Ti pool 15.29 GB (`configs/bench/deepseek_v41_ud_iq2xxs_fullres_dual_gpu.toml`) | 15.5 + 15.29 GB | 2,650 | **15.79**, repeat 15.51 | 58.2 / 58.9 ms | 8.6 ms/token, 1.28 GB | 13.4 GB |

RAM-tier retention (2026-12-02, same hardware and settings as the last row; `preload_ram_slot` now stamps usage-file experts above unlisted ones, hotter first, so prefill churn evicts unlisted experts first):

| Survey | Decode first-to-last | Warm mean | Disk read | H2D | Host RAM-tier evictions |
|---|---:|---:|---:|---:|---:|
| exact decode-only survey of this request, before the change | 15.79 / 15.51 | 58.2 / 58.9 ms | 1.28 GB, 128 misses | 13.4 GB | 2,517 |
| exact survey, flat retention bonus | **18.18** | 50.0 ms | 0.067 GB, 7 misses | 13.4 GB | 2,072 |
| exact survey, count-ordered retention (kept) | **18.09** | about 50 ms | 0.067 GB, 7 misses | 13.4 GB | - |
| 3-prompt UD seed survey (11,438 experts, not this request), count-ordered | **10.04** (flat bonus 9.99) | 94 ms | 1.34 GB | 35.8 GB | 201 |

The exact survey is a decode histogram of the benchmark request itself, so 18.1 is an upper bound. The generic seed gives 10.0 tok/s: its VRAM pins match the request poorly (H2D 2.7x) and its disk misses are experts it does not list. No old-binary run on the seed survey exists on this host, so the retention change cannot be credited with any of the seed result. Full-graph gate PASS on every run above.

Prefill 10.9-12.3 tok/s. Maximum DDR+VRAM coverage 12,575 (84.5%) -> 13,096 of 15,360 experts (85.3%). The 5060 Ti has 1.24 GB free at 15.29 GB.

Correction (2026-12-13): the recorded 32.05 tok/s of the GSQ-RCO section above is plain decode, not DSpark. Its profile (`deepseek_v41_iq2xxs_fullres_dual_gpu.toml`) has no DSpark keys, and DeepSeek DSpark exists only in the cluster worker (`core/cluster_range_net.cpp`). It is a best case: one 959-token prompt, 64 forced tokens, pins surveyed from that same request, and before the 2026-12-04 DDR pin-leak fix. Remeasured plain on this host, same binary and request set as the UD rows (GSQ-RCO shards on the USB drive, loaded once at startup, 0 disk reads in decode/prefill; repo config with 2,539 pins and `h2d`, `free_dense_host_copies`, `host_ram_gb` 121): bench prompt (the survey's own) 20.2 tok/s, unseen btree / math / review 13.3 / 9.0 / 9.4 tok/s, prefill 98 tok/s at 958 tokens. Surveys: GSQ-RCO `configs/bench/deepseek_v41_iq2xxs_decode_pins.txt` (4,960 rows, unchanged); UD `configs/bench/deepseek_v41_1017_ud_iq2xxs_decode_pins.txt` (3,901 rows, decode-only histogram of this request; do not use the prefill histogram as `prefill_pin_file`). Analysis: `docs/experiments/dsv41-ud-single-host-decode-2026-12-02.md`.

Unseen prompts (2026-12-02, host A, same binary; survey = the benchmark request's, so every request below except the first is a prompt the survey has not seen; temperature 0, natural stop, context 20,480; one session per row, requests in order, decode first-to-last):

| Settings | bench (128 tok) | btree (256) | math (256) | review (256) | disk read per request (btree / math / review) | uploads to GPU (btree / math / review) |
|---|---:|---:|---:|---:|---|---|
| `move_on_promotion = true`, `vram_evict_demote_to_ram = false`, 2,650 pins (the config above) | 12.9 | 5.8 | 3.0 | 3.3 tok/s | 68 / 203 / 187 GB | 201 / 261 / 237 GB |
| `move_on_promotion = false`, `vram_evict_demote_to_ram = true`, 2,650 pins | 14.1 | 8.4 | 7.1 | 6.7 | 5.5 / 5.1 / 9.9 GB | 200 / 267 / 276 GB |
| same, `pinned_vram_capacity = 1500` | 13.5 | 10.9 | 10.5 | 10.0 | 9.7 / 13.4 / 17.5 GB | 125 / 139 / 145 GB |
| same, `pinned_vram_capacity = 1000` | 12.1 | **11.0** | **11.3** | **10.1** | 12.5 / 15.3 / 21.0 GB | 116 / 116 / 127 GB |

Flag separation and pin count (same session shape, 1,000 pins unless stated, decode tok/s bench / btree / math / review; SSD GB per request for btree / math / review):

| Settings | tok/s | SSD GB |
|---|---|---|
| `move_on_promotion = false` only | 12.3 / 11.0 / 10.9 / 10.05 | 12.5 / 16.9 / 22.6 |
| `vram_evict_demote_to_ram = true` only | 11.8 / 9.7 / 7.6 / 5.8 | 23.7 / 45.8 / 68.1 |
| both, 750 pins | 11.5 / 10.9 / 11.1 / 9.7 | 15.1 / 16.9 / 22.1 |
| both, 500 pins | 11.2 / 11.1 / 11.3 / 10.1 | 14.6 / 17.6 / 21.7 |

`move_on_promotion = false` carries the gain; demotion alone is not enough and adds nothing on top of it. Speed is flat from 500 to 1,500 pins (single sessions; differences under about 0.5 tok/s are inside run-to-run noise).

CPU lane for decode misses (`deepseek_v41_decode_moe_strategy`, 1,000 pins, copy kept; tok/s bench / btree / math / review; back-to-back runs on one binary with grouped IQ2_S / IQ1_S CPU kernels added):

| Strategy | tok/s | warm ms/token |
|---|---|---|
| `h2d` | 12.3 / 11.1 / 11.0 / 10.1 | 77 / 88 / 88 / 97 |
| `split` (every other miss on the CPU) | **13.1 / 11.9 / 12.0 / 10.4** (final cleaned build, repeat: 13.1 / 11.6 / 11.8 / 11.1) | 72 / 81 / 81 / 94 |
| `cpu` | 11.8 / 10.5 / 11.0 / 8.7 | 80 / 92 / 88 / 112 |

The CPU lane costs about 1.25 ms per call (1.2 experts: gate+up 0.79 ms, down 0.44 ms), compute-bound on the table-lookup IQ dots. `configs/bench/deepseek_v41_ud_iq2xxs_generic_dual_gpu.toml` now uses `split`.
Best unseen-prompt settings so far: 12-13 tok/s on the survey-matched prompt, 10.4-12 on unseen ones (was 3-6 before the 2026-12-02 work). GSQ-RCO plain, same host and requests: 20.2 tok/s on the survey-matched prompt and 9-13 on unseen ones with its own untuned settings (the 32 tok/s on record is a DSpark figure).

A 1,419-token natural-length decode under the first row's settings ran at 2.44 tok/s and read 1,329 GB from the SSD (about 88 experts per token), with no improvement over the decode. Full-graph gate PASS on every row. Free-running text differs between any two runs, including identical settings, so rates and traffic are the comparison here, not output text. Each row is one session; the two flags were changed together, so their separate effects are not measured. `configs/bench/deepseek_v41_ud_iq2xxs_generic_dual_gpu.toml` has the 1,000-pin variant.

### UD residency follow-up (2026-12-02; exploratory, no accepted UD baseline)

On Cachy (RTX 3090 + RTX 2080 Ti), the historical 958-token prompt / 64-token output measured 2.34 tok/s first-to-last decode with the old three-prompt UD seed, then 4.49 tok/s with the exact request's decode-only UD route histogram, and 6.30 tok/s with fit-safe 15.5 + 9.75 GB VRAM pools (2,130 pinned experts). The best run read 1.951 GB from storage and uploaded 20.187 GB to the GPUs during decode. It passed `check_full_graph_moe_run.py --full-fit --require-full-graph-prefill`.

This is warm-file-cache evidence (`drop_pages=false`), not a direct GSQ-RCO comparison. The full-GPU HC prefetch experiment did not execute the new pilot: `graph_decode_gpu_hc` remained on, with zero pilot candidates/VRAM prefetch requests. The route/cache work improved decode substantially, but 6.30 tok/s remains below the ~30 tok/s target. Full run details and next steps: `build_mtp_results/2026-12-02-dsv41-ud-expert-residency/HANDOFF.md`. Keep this out of the accepted baseline until matched llama.cpp performance and parity checks exist.

## DeepSeek V4.1 Flash two-host cluster (2026-11-24, 60397fd / 4583996) -- superseded (performance only; not parity-validated)
Host A RTX 3090 + RTX 5060 Ti (layers 0-19), host B RTX 3090 + RTX 2080 Ti (layers 20-39), 10 GbE; DeepSeek-V4.1-Flash-1017-
GSQ-RCO-IQ2_XXS + Engram IQ4_NL; ggml 8baabd53b + patches incl. 0021 (IQ1_M MMQ). Driver `bench/deepseek41/cluster/run-pair.sh`.
| Workload | tok/s |
|---|---|
| prefill 2,406 tokens (longprompt configs) | **218.8** (was 104) |
| prefill 1,338 tokens (best_* configs) | 164.6 (was 93.5) |
| plain decode, 1,338-token document, 1,536 forced non-repeating tokens | **28.9-29.0** (4583996, cross-GPU re-pin; was 26.7) |

## DeepSeek V4.1 Flash two-host cluster (2026-11-22, c74b884) -- superseded (performance only; not parity-validated)
Host A RTX 3090 + RTX 5060 Ti (layers 0-19, master, DSpark draft Lucebox Q2K/Q4K on the 5060 Ti), host B RTX 3090 + RTX
2080 Ti (layers 20-39), 1 GbE; DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS + Engram IQ4_NL. Configs
`configs/cluster/deepseek41_split20_best_*`, driver and prompts `bench/deepseek41/cluster/` (EFB=4096 REPIN=1 RPS=4 RPH=2).
| Workload | tok/s |
|---|---|
| pipelined DSpark (lossless), 959-token prompt, 512 tokens | 39.28 / 40.33 |
| pipelined DSpark, 1,338-token document, 1,536 tokens | 39.00 / 39.73 (real-text windows ~35) |
| plain, 959-token prompt, 512 tokens | 26.4-27.7 |
| plain, 1,338-token document, 1,536 tokens | 27.0 |
| prefill 1,338 / 2,406 tokens (2,406 needs the longprompt configs) | 88 / 104 |
Details: `docs/models/deepseek41-flash.md`, `bench/deepseek41/cluster/README.md`.

## DeepSeek V4.1 Flash batch prefill (2026-11-21, 95b2d71) -- superseded (performance only; not parity-validated)
Profile `configs/bench/deepseek_v41_iq2xxs_batch_prefill_dual_gpu.toml` (400 dynamic slots, no prefill CPU lane, 3090/5060 Ti
caches 15.5/14.3 GB, host_ram_gb 121.5); same hardware/model as below. One full-graph prefill pass, 3 reps per process.
| Prompt | Prefill tok/s (rep 1/2/3) |
|---|---|
| 944 tokens (shipped decode profile, for reference) | 92.5 |
| 2,053 tokens | 164.2 / 171.2 / - |
| 3,316 tokens | 207.3 / 214.7 / 215.1 |
Changes: GPU router for prefill (no CPU lane), next-layer GPU-pilot prefetch into free dynamic slots, indexer scores built per
256-token query chunk (workspace at 2,053 tokens 2.44 -> 1.33 GiB; 3,316 tokens fit at 2.24 GiB). Full-fit PASS; 2k output
token-identical to the unchunked and host-router runs. Decode in this profile has fewer pinned experts (2,874 vs 3,566).
Shipped decode profile re-checked on 95b2d71: decode 31.10 tok/s, 0/64 disagreements, prefill 92.5.
Decode in the batch profile (944-token prompt, 64 forced tokens, step11-batchprofile-decode-tf): 26.70 (26.14-27.47) tok/s,
p50 36.8 ms, 0/64 disagreements, full-fit PASS; its 944-token prefill is 110.9 tok/s.

## DeepSeek V4.1 Flash (2026-11-20, 903db66) -- superseded (performance only; not parity-validated)
Same hardware/model/workload/config as the 38d56f7 entry (h2d-nocpu profile, RTX 3090 + RTX 5060 Ti,
DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS + Engram IQ4_NL, 959-token prompt, 64 tokens); 3 reps per process,
decode tokens forced to the 38d56f7 output. GGML 8baabd53.
| Commit | Change | Decode tok/s median (min-max) | p50 ms/token |
|---|---|---|---|
| 0eef5f1 | ggml MUL_MAT for compressed-layer projections + output head | 19.68 (18.73-19.79) | 50.4 |
| d045c89 | raw-SWA attention as graph ops | 19.48 (19.03-19.59) | 50.1 |
| 4d07dd3 | compressed-layer attention as graph ops | 24.68 (23.78-24.86) | 39.9 |
| d572a6a | MoE router on the GPU | 26.20 (25.32-26.34) | 37.2 |
| b3ec117 | attention write-back staged in the graph, 2 reads/token | 26.40 (26.34-26.65); repeat 26.51 | 36.7-36.8 |
| b288cec | Engram projection + gate as graph ops (splits 125 -> 121) | 26.92 (26.86-26.93); repeat 26.80 | 35.9-36.1 |
| a5b7bc0 | decode misses retry the async upload on any GPU before the synchronous fallback | 27.01 (26.87-27.09) | 35.7 |
| 903db66 | 5060 Ti expert branch handed to the 3090 by device-op markers; route ops pinned per pool: the 3090's experts + shared expert now overlap the 5060 Ti (overlap 0.10 ms/token before) | 31.10 (31.09-31.16); repeat 31.15 (31.06-31.41) | 30.8-31.2 |
Prefill 90.8-91.4 tok/s. 0/64 next-token disagreements with the forced tokens; full-fit PASS; provenance PASS.

## DeepSeek V4.1 Flash (2026-11-20, 38d56f7) (performance only; not parity-validated)
Same hardware/model/workload/config as the h2d entry below (h2d-nocpu profile); 3 reps per process.
| Commit | Change | Decode tok/s median (min-max) | p50 ms/token |
|---|---|---|---|
| 5ddd160 | raw-SWA window attention on GPU | 16.95 (16.62-16.97) | - |
| 418fd16 | in-graph QKV chain + out-projection, 38 layers | 17.30 (17.02-17.32) | 56.6 |
| 5f4ac00 | Q RoPE table + head attention grouped by 4 heads | 18.14 (17.14-18.16) | 54.1 |
| 38d56f7 | tiled indexer block scores | 18.82 (18.57-18.92) | 52.8 |
Prefill 90-91 tok/s. Tokens byte-identical to master e1bf72b in every run; full-fit PASS.

## DeepSeek V4.1 Flash (2026-11-20, fb6a6a7 + h2d decode misses) (performance only; not parity-validated)
Same hardware/model/workload as below; config adds `graph_cache_moe_cpu_cold_decode = false`, `deepseek_v41_decode_moe_strategy = "h2d"`.
| Metric | CPU miss lane | h2d, no CPU node |
|---|---|---|
| Decode tok/s (req 1/2/3) | 13.80 / 14.16 / 14.10 | 16.48 / 16.82 / 16.78; repeat 16.47 / 16.87 / 16.65 |
| Warm decode ms/token | 70.3-71.3 | 59.4-61.2 |
| Prefill tok/s | 90-92 | 90-92 |
Rejected: `split` (14.0-14.4), h2d keeping the CPU merge node (16.1-16.6).

## DeepSeek V4.1 Flash (2026-11-20, fb6a6a7) -- raw-SWA layers on the device (performance only; not parity-validated)
Same hardware/model/workload/config as v104 below; `zeromoe bench`, 3 reps per process, two processes.
| Metric | master e1bf72b | fb6a6a7 |
|---|---|---|
| Decode tok/s (req 1/2/3) | 12.38 / 13.01 / 12.94 | 13.80 / 14.16 / 14.10; repeat 13.87 / 14.27 / 14.09 |
| Warm decode ms/token | 77.1 / 77.5 | 70.3-71.3 |
| Prefill tok/s | 90.0 / 92.5 / 92.2 | 90.1 / 92.3 / 92.0 |
Details: `docs/models/deepseek41-flash.md`, `build_mtp_results/2026-11-19-dsv41-single-host-decode/`.

## DeepSeek V4.1 Flash (2026-11-08, v104) -- superseded (performance only; not parity-validated)
RTX 3090 (PCIe Gen3 x16) + RTX 5060 Ti (Gen3 x8), Xeon W-2235, 131.6 GB DDR, Release, CUDA 13.3.73, GGML 8baabd53, source `782d998` (clean tree).
Model: DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS (5 shards, IQ2_XXS mix) + Engram IQ4_NL sidecar, on the local NVMe (`direct_io = true`; server start to /health about 62 s; the USB SSD gives the same throughput within 2-3% but about 324 s). Config `configs/bench/deepseek_v41_iq2xxs_fullres_dual_gpu.toml` (host_ram_startup_margin_gib 3.0 for this run); workload `bench/deepseek41/workload_959tok_prompt.txt` (959 prompt, 64 generated, temp 0), three requests.

| Metric | Value (3 requests) | Previous baseline (v74) |
|---|---|---|
| Prefill | 91.56 / 94.24 / 94.30 tok/s (3 requests; no route log or tracing) | 70.37 / 71.81 / 71.66 |
| Decode (first-to-last output) | 13.05 / 13.22 / 13.19 tok/s (p50 ~74 ms) | 10.73 / 10.81 / 10.81 (p50 ~91 ms) |

Changes since v74: Q5_K lane8 kernel for 4-7 blocks/row (attn_q_b), fused Q/KV device chain, batched grouped out-projection fused with attn_output_b, GPU Lightning-indexer scores, and a fix for GPU mirrors going stale across requests. Rounding-changing items (Q5_K lane8 for attn_q_b and the earlier GPU kernels) are not compared with llama.cpp; no matched llama.cpp run. Recipe and gaps: `docs/models/deepseek41-flash.md`; evidence: `~/Projects/ZeroMoE-handoff/deepseek-v41-flash-current.md`.

## DeepSeek V4.1 Flash (2026-10-21, superseded)
3090 + 5060 Ti, Release, coherent chat-template text at temp 0.8, `configs/bench/deepseek_v41_100gib_ddr_17gib_vram_dual_gpu.toml`:
decode about 4.0-4.5 tok/s (about 230 ms/token), up from 0.88 -> 1.30 -> 3.5 over earlier sessions. 10 tok/s target not met.
Prefill about 29 tok/s on 817 tokens (older measurement). Details, switches and verification:
`docs/deepseek_v41_changelog_2026-10-21.md`.

## MiMo V2.6 Flash and the Ling gate (2026-10-23, RTX 3090 + RTX 5060 Ti, ggml 0.27 patched build)

| Metric | Baseline | Notes |
|---|---|---|
| MiMo decode, 64 tokens, 4 prompts | 13.4–15.7 tok/s | dual-GPU config, 3090 cache 15 GiB + 5060 Ti 14.5 GiB, DDR 100 GiB, 0 SSD reads in decode; `docs/models/mimo26-flash.md` |
| MiMo prefill, 21 / 146 / 516 / 1022 tokens | 24.6 / 43.8 / 77.0 / 80.4 tok/s | 512-token chunks, op-offload from 256 tokens |
| Ling short decode (`[REQUEST-DECODE-OUTPUT]`, 32 tokens) | 10.07 tok/s (10.1–10.4 measured) | gate: `bench/ling/reference-audit/run.sh`, tokens compared within the same tree |

Numbers are warm: the first run after a fresh ggml build JIT-compiles for the sm_120 GPU (Ling 4.5 tok/s,
MiMo's first prefill 45 s). Build and patch recipe: `docs/build-ggml.md`.

Ling long-prompt prefill (1,771 tokens, 64 GiB DDR pool, 2026-10-23): 22.2 tok/s as one graph, 21.4 tok/s in 512-token
chunks, 21.6 tok/s with chunks and `PREFILL_OP_OFFLOAD=1` (no effect: the Ling graph does not engage op-offload).

## DeepSeek-V4.1 Flash UD-IQ2_XXS, two hosts, DSpark (2026-12-02, b57d9b47, one run)

Host A RTX 3090 + RTX 5060 Ti (layers 0-19, draft on the 5060 Ti), host B RTX 3090 + RTX 2080 Ti (layers 20-39), 10 GbE, 959-token prompt, 512 free-running tokens, pins on each host's second card.
Plain 17.0 tok/s (16.5 with the previous pin settings), pipelined DSpark (Lucebox Q2K/Q4K, threshold 0.55) 24.1 tok/s, 77% of guesses accepted. Free-running text differs between runs, so this is not a matched A/B.
Details: `docs/experiments/dsv41-ud-single-host-decode-2026-12-02.md`.

DeepSeek-V4.1 Flash UD-IQ2_XXS prefill, RTX 3090 + RTX 5060 Ti (2026-12-03, b57d9b47 plus uncommitted change, two runs per arm, forced decode tokens): `deepseek_prefill_expert_rounds = 12` takes the 958-token prompt
from 60.1 s (15.9 tok/s) to 22.1 s (43.3 tok/s); four-request prefill 14.4 -> 33.7 tok/s; decode 13.30 -> 13.13 tok/s (-1.3%). Off by default. Same experiment doc.

DeepSeek-V4.1 Flash UD-IQ2_XXS, two hosts (A: RTX 3090 + RTX 5060 Ti, B: RTX 3090 + RTX 2080 Ti, both governors `performance`), 2026-12-03, b57d9b47 plus uncommitted change, rounds = 12, host B `host_ram_gb = 110`
and `ram_pinned_budget_gb = 100`, 959-token prompt, 512 free-running tokens, one run: prefill 67.6 tok/s, plain decode 21.0 tok/s, pipelined DSpark 29.1 tok/s (74% accepted). Same experiment doc, 2026-12-03 follow-up.

Same setup, 2026-12-03, `deepseek_v41_decode_moe_strategy` = `h2d` on host A and `split` on host B: plain decode with fixed tokens 22.2 / 22.0 tok/s (split on both: 20.7 / 20.7), pipelined DSpark 30.12 tok/s free-running (split on both: 28.98), one DSpark run each.

**Current best, 2026-12-14** (same GPUs and model file `DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-0000{1..6}-of-00006.gguf`, both governors `performance`, one run each;
`b71b47c2` = `ccf3a9cc` + slot-stride fix + adjustable split, which gave 100% identical predictions to `ccf3a9cc` at split 20):

| setup (split 20) | plain decode, 1,338-token document, 1,536 forced tokens | prefill | DSpark, 959-token prompt, 512 free-running tokens |
|---|---|---:|---|
| committed UD configs before (h2d on both) | 17.5 tok/s (A 24.22 + B 32.50 ms) | 87.5 | - |
| + layout D (`deepseek_miss_upload_device = 0`, `deepseek_pin_device = 1`) | 20.4 (A 20.46 + B 27.98) | 98.8 | - |
| + host B split lane (now `deepseek41_ud_split20_*.toml`) | **22.4** (A 20.54 + B 23.63) | 98.2 | **33.47** (71.2% hits; redo 5.12 + spec 22.20 + wait 1.30 ms) |
| roles swapped (B master layers 0-19, split lane on both) | 23.0 (B 20.84 + A 22.12) | 96.9 | 33.48 (72.4%; draft on the 2080 Ti) |

Pipelined DSpark costs about the slower half plus the redo of missed guesses, so the two layouts tie. Adjustable split
(`cluster_layer_hi` 24/28/32/36; the later range mirrors layer 20's compressed KV): split 24 is correct (99.48% equal
predictions vs split 20; same-split noise floor 99.41%) but slower here, 21.3 tok/s (A 28.77 + B 17.62 ms; host A's
cache swap-ins 2.7k -> 35.7k), so split 20 stays for this pair. It is meant for a weaker second host.

Host A decode profile at split 20 (`nsys`, 2026-12-14, `b71b47c2`, committed `deepseek41_ud_split20_*` configs, 253 steady
tokens; A 23.8 ms/token traced, 20.5 untraced):

| per token | ms |
|---|---:|
| RTX 3090 kernels | 9.7 |
| expert uploads to the 3090 (102 MB, ~13 misses, 12.2 GB/s from pinned DDR); zero overlap with 3090 kernels | 8.4 |
| RTX 5060 Ti kernels (1.5 of it overlapping 3090 work) | 2.6 |
| GPUs idle, not counting the wait for host B: many gaps of 5-60 us | 2.9 |

The 3090 <-> 5060 Ti handoffs already use async copies and events (about 1 ms of idle gaps, 0.05 ms in stream syncs), so
replacing host syncs there is not worth doing. Overlapping uploads with the same layer's resident experts is not worth
building either: there are 8.5 upload bursts per token of about 1 ms each, but the block waiting behind one holds only about
63 us of routed-expert and 43 us of shared-expert matmuls on the 3090 (grouped by launch dimensions), so at most about
0.9 ms/token on host A could be hidden. The next layer's attention needs this layer's output, so it cannot move ahead.
Splitting each layer's dense Q8_0 matmuls between a host's two GPUs is not worth building either: on host A they total
about 230 us per layer (largest 63 us, the query projection), so moving a third to the 5060 Ti saves about 75 us, while
each 3090 <-> 5060 Ti handoff costs about 10-40 us and a per-matmul split needs about ten per layer. One handoff per layer
would need a tensor-parallel attention block for at most ~1 ms/token per host (estimate, not built).

One host against two, same input (2026-12-14, `77f3d316`, one run each): UD-IQ2_XXS, 959-token prompt, 512 forced decode
tokens (`bench/deepseek41/cluster/forced-tokens.txt`, which continues the long document, not this prompt: same input for every
arm, but predictions cannot be cross-checked, and a teacher-forced generated-token file only echoes the forced ids).
Host A CPU `performance`, host B `powersave`. Decode rate from the whole decode wall time.

| setup | decode tok/s | prefill tok/s |
|---|---:|---:|
| host A alone (`deepseek_v41_ud_iq2xxs_generic_dual_gpu.toml`, `host_ram_gb = 118`, emptied caches), two requests | 15.4 / 15.4 | 82 / 89.6 |
| two hosts, `deepseek41_ud_split20_*_plain.toml` | 20.0 | 87.9 |
| two hosts, host B `deepseek_v41_decode_split_gpu_first = 1` | 22.0 | 90.2 |

`deepseek_v41_decode_split_gpu_first` (host B; how many of a layer's missed experts upload to the GPU before the CPU lane
takes every other one; default 0). Host B `powersave`, long document, 1,536 forced tokens: 0 = 32.19 ms/token on host B
(18.5 tok/s), 1 = 28.64 (20.1), 2 = 29.21 (19.9); predictions 1537/1537, 1536, 1536 against the split-20 control. Pipelined
DSpark, free-running 512 tokens, ABAB: 0 = 28.06 / 29.42 tok/s (71.2% hits), 1 = 32.12 / 32.72 (75.1%). Not yet measured
with host B on `performance`, so the default is unchanged.

With host B on `performance` (2026-12-14, 20:15-20:40, ABAB, same workloads) the gain is gone: plain decode 0 = 22.3 / 22.4
tok/s (host B 23.72 / 23.60 ms), 1 = 21.0 / 21.0 (26.61 / 26.60 ms); DSpark 0 = 32.91 / 33.86, 1 = 32.79 / 33.47. The faster
CPU computes the first miss sooner than the upload; the powersave gain came from the slow CPU. The setting was removed.

Two-host UD prefill against prompt length (2026-12-14, committed `deepseek41_ud_split20_*_plain.toml`, both `performance`,
one run each): 959 tokens A 4.61 s + B 5.79 s; 1,338 tokens A 6.07 s + B 7.15 s; 2,406 tokens stops with a CUDA
allocation failure on host A's 3090 (`cublas_handle`, ~2 GB free after the 18.6 GB cache; as for GSQ, 2,406 tokens needs
a longprompt config, which UD does not have yet). A straight line through the two points: A 0.9 s + 3.85 ms/token, B 2.4 s
+ 3.6 ms/token. Chunked prefill pipelined across the hosts would then save about 1.5% at 1,338 tokens (two chunks; three
lose) and about 16% at 4,000 tokens. Not built.
With the longprompt configs' two points (1,338 tokens A 6.16 s, B 7.26 s; 2,406 tokens A 9.21 s, B 10.46 s) the line
is A 2.3 s + 2.86 ms/token, B 3.3 s + 3.0 ms/token: per-token cost falls as long prompts touch nearly every expert
anyway, and each chunk pays the per-pass cost (mostly expert uploads) again. Two pipelined chunks then save about 1%
at 2,406 tokens and about 8% at 4,000 (not 16%). Chunked prefill would also need the DeepSeek prefill graph to start
at pos > 0 (it accepts only pos 0: ggml_deepseek_v41_graph.cpp prepare/run and the adapter's accepts()).

Chunked, pipelined two-host prefill (2026-12-14, built on 56c755f0 + this change, binary 837298a7; `graph_prefill_chunk`
on host A's config, default 0 = whole prompt; both CPUs `performance`; host A 3090 + 5060 Ti, host B 3090 + 2080 Ti; UD-IQ2_XXS):
the prefill graph now continues a prompt at pos > 0 from the host attention state (earlier window rows, compressed and
indexer keys as inputs), and the master computes chunk k + 1 while host B computes chunk k.

| prompt, configs | whole prompt | chunked, pipelined |
|---|---|---|
| 1,338 tokens, regular, 512-token chunks | 13.5-13.8 s | 14.4 s (A 8.3 s + B 10.6 s compute; each chunk re-uploads experts) |
| 2,406 tokens | regular: CUDA OOM; longprompt: 20.2 s (118.9 tok/s), decode 20.7 tok/s | regular, 2 x 1,208: **18.7 s (128.5 tok/s)**, decode **22.7 tok/s** |
| 959 tokens + pipelined DSpark, 512-token chunks | prefill 10.8 s, DSpark 33.71 / 34.07 tok/s (71.2% hits) | prefill 10.9 s, DSpark 34.26 / 35.33 (77.5% hits) |

Default (no chunking) is unchanged: 1,537/1,537 predictions equal to the split-20 control (long document, 1,536 forced
tokens). With 512-token chunks 1,526/1,537 equal (first difference at decode step 22; the prompt's prediction is the
same). Use chunks of about half the prompt for prompts over ~1,500 tokens on the regular configs; the longprompt
configs are then not needed.

Host A decode-miss placement (same day, forced tokens, host B unchanged): `deepseek_pin_device = 0` fills the 3090
with the pinned experts, so every decode miss uploads to the 5060 Ti (19,955 of 21,972 uploads): host A 27.9 vs
20.5 ms/token (+0.57 ms per miss). A 2:1 / 1:1 3090:5060 upload pattern could not be tested with this layout (no free
3090 slots; the patterns fell back to the 5060 Ti and measured the same). `pin_threshold` 4 or 16 changes nothing: the
2,844 pins are capped by the per-layer compact slot regions, not by the threshold.
3090:5060 Ti split, 2026-12-15 (binary 58318962e28d = `50f528da` + temporary options since removed; both governors
`performance`). An earlier version kept 15 slots per layer free on the 5060 Ti (300 slots, which prefill filled) and is
superseded. Here the 5060 Ti reserves 10 shared slots per group of layers with the same expert types (4 groups, 40
slots, 0.35 GB), filled only by decode misses and reused from layer to layer. Host A ms/token: control 20.50 (uploads
198 GB to the 3090, 14 GB to the 5060 Ti); 40 shared slots, misses to the 3090 21.00 (186 / 22 GB); every third miss
of a layer to the 5060 Ti 20.80 (183 / 24 GB); every second 20.60 (173 / 35 GB). Predictions 1526-1529 of 1537 equal.
Host A averages 0.65 misses per layer, so few layers have a second miss to move, and the extra expert pool on the
5060 Ti costs about what the second copy path saves. No gain; misses stay on the 3090.

Split 24 with host A's DDR raised (2026-12-15, binary debd9e3585f3 = `f9d31627`, governors `performance`; host A
`host_ram_gb` 108, `ram_pinned_budget_gb` 92, 3090 `moe_cache_gb` 17.4 because layers 20-23's dense weights left 0.79 GB,
under the 1 GB prefill floor, at 18.6): all 84.7 GB of layers 0-23 stay in DDR, yet host A 28.74 + B 17.57 ms = 21.4 tok/s
(split 20: 20.50 + 23.49 = 22.5), 1527/1537 predictions equal, host A uploads 314 GB vs 198 GB. Each layer moved costs
host A 2.06 ms and saves host B 1.48 ms (host B's CPU lane handles its misses more cheaply), so the 29% larger expert
bytes of layers 20-39 (88.5 vs 68.4 GB) are still best left on host B. DSpark 26.68 tok/s (74.2%) vs 33.87 at split 20.
Splits 21-23 are not possible: layers 21-23 reuse layer 20's indexer selection (index sources 20, 24, 28, 32, 36). Sending
that selection (512 ints per token) would allow them; by the per-layer costs above it would gain at most ~4% DSpark at
split 21 and nothing plain, so it is not built.

UD-IQ1_M on the same pair (a different quant, recorded separately; `DeepSeek-V4.1-Flash-1017-UD-IQ1_M-0000{1..4}-of-00005.gguf`,
57.3 GB experts in layers 0-19 and 74.9 GB in 20-39; host A reads it from host B over NFS 4.2; 2026-12-15, binary debd9e3585f3,
governors `performance`; the UD split-20 configs with only `model_path` changed; DSpark `dspark_target` = shard 2, which holds
`output`/`token_embd`): host A's caches hold 4,468 expert slots (UD-IQ2_XXS 3,644). Plain decode, 959-token prompt, 512
tokens: 29.1 (first read over NFS) / 30.6 tok/s (A 14.21 + B 17.97 ms); 1,338-token document with 1,536 forced tokens
27.3 tok/s (A 15.85 + B 20.23 ms; UD-IQ2_XXS 22.5); prefill 97-103 tok/s. Pipelined DSpark (threshold 0.55, 959-token
prompt, 512 tokens): 40.14 / 41.76 tok/s (74.4% hits; UD-IQ2_XXS 33.87, 71.2%).
With the committed UD configs of be2f5192 (host B hot pins on its 3090, decode releasing startup pins at 2,800 / 1,600
slots; only `model_path` changed; 2026-12-15, governors `performance`): 1,338-token document, 1,536 forced tokens,
**32.2 tok/s** plain (A 13.27 + B 17.28 ms; 1527/1537 predictions equal to the old-config run), prefill **107.7 tok/s**.
Larger decode pools (3,600 / 2,000) 32.5 tok/s but prefill 103.7, so not kept. Pipelined DSpark, same 959-token prompt,
matched back-to-back: old configs 41.64 tok/s (74.4% hits, redo 3.63 + draft/spec 17.40 + wait 1.71 ms), new configs
**47.84** tok/s (84.5% hits, 2.05 + 15.23 + 2.31 ms; 45.64 in a first run). The two outputs differ from token 7, so part of
the gain is the text: at the old hit rate the new configs would give about 22.2 ms/token (~45 tok/s, about +8%).
CUDA graphs off (`GGML_CUDA_DISABLE_GRAPHS=1`, UD-IQ2_XXS, same forced run): 23.5 vs 25.9 tok/s (A 19.28 vs 17.09, B 22.67
vs 21.00 ms), so the per-segment graph launches (~41 per token on host B, ~116 us each) stay.
Per-layer hand-off (UD-IQ2_XXS, same forced run, `[DSV41-DECODE-ROUTE-NODE]`, binary da66ad57613e): the routing node's
own CPU time is 0.37 ms/token on host A and 0.49 on host B over 20 layers (~20-25 us per layer; nearly all of it the miss
uploads' issue), so the idle gaps at layer boundaries are the scheduler's hand-off (sync, route D2H, payload H2D + sync,
graph launch). From host B's trace, kernels 11.1 + uploads 5.75 ms of a 20.3 ms step leave at most ~1.8 ms for all gaps.
Rejected: the prefill mapped payload (copy kernel from pinned memory) used in decode too, 26.4 -> 24.3 tok/s (A 17.03 ->
19.12, B 20.31 -> 21.59 ms; 1537/1537 predictions equal; reverted, diff kept out of tree). Two guesses per DSpark step
(top-2 in the pipe) not built: it saves at most ~2 of the ~4.5 ms/token redo cost, but host A's guess pass would route
two tokens (~1.6x the experts) against ~1 ms of slack to host B, an estimated net -3 to -4 ms/token.

GSQ-RCO-IQ2_XXS retest with the UD changes (2026-12-15, binary dfb6553778aa = 7b2cc927, host A RTX 3090 + 5060 Ti, host B
RTX 3090 + 2080 Ti, both `performance`; long document, 1,536 forced tokens; DSpark 512 tokens, 959-token prompt).
Old = the committed `deepseek41_split20_best_*` configs (shared pool 800 + re-pin). New = per-layer slots, hot pins,
decode release 2,800 / 1,600 (DSpark 2,000), which also needs the prefill CPU lane, 7 expert rounds and UD's dense/cache
budgets (scratch configs, not committed):

| | plain tok/s (A + B ms) | prefill tok/s | DSpark tok/s (hits) |
|---|---|---|---|
| old | 31.4 (13.99 + 17.41) | 166.6 | 37.0 (74.2%) |
| new | 32.0 (13.80 + 16.98), 1525/1537 predictions equal | **110.4** | 41.6 (78.9%) |

Not adopted: decode is level and prefill loses a third. The DSpark pair is not conclusive (hit rates differ; the old
configs gave 37.3 and 41.6 in two identical runs on 2026-12-14). With host B on `powersave` the old configs read 28.4
plain and 124 prefill, so check both governors. Per-layer slots without the rounds (they need
`graph_cache_moe_cpu_cold = true`; `deepseek_prefill_expert_rounds` is otherwise ignored) fail in prefill with "evict_lru
found NO victim", and the engine then runs into the 100 GB memory cap instead of failing the request (open).

UD-IQ2_XXS, decode releasing every startup pin (`full_moe_vram_decode_dynamic_slots = 100000`) against 2,800 / 1,600,
same binary, back to back: 26.3 (17.04 + 20.50 ms) vs 25.6 (17.77 + 20.88 ms), prefill 98.6 vs 94.9, 1532/1537 equal.
The partial setting read 25.9-26.6 in earlier runs today, so this is no measurable difference.
`expert_repin` does nothing with per-layer slots (it only promotes experts out of shared-pool slots), yet it still keeps
every expert in DDR.

GSQ-RCO with decode release on top of its shared pool (prefill layout unchanged; needed a small preload change, reverted;
binary a08a0f2df07b, same hosts and runs as above): long document plain 31.4 -> 31.2 tok/s (A 13.93 -> 14.13, B 17.45 ->
17.42 ms; 1528/1537 predictions equal), prefill 166.6 both, misses/token 4.27 -> 4.28 (A) and 5.48 -> 5.88 (B); DSpark
41.6 (74.2% hits) -> 38.4 (77.9%). No gain: not adopted. The current-config DSpark run read 37.0 and 41.6 in two
identical runs today, so single DSpark pairs cannot show differences under ~10%.

Host B decode profile at split 20 (`nsys` on host B, 2026-12-15, binary debd9e3585f3, 959-token prompt, 256 forced tokens,
B 23.7 ms traced): 3090 kernels 11.1 ms/token (1.4 of it the lane-merge wait for CPU experts), expert uploads to the 3090
5.75 ms (70 MB, ~4.4 misses, almost no overlap), 2080 Ti kernels 5.1 ms of which only 2.1 overlap the 3090, GPUs idle ~4.2 ms.
Per layer the 2080 Ti's three expert matmuls took ~240 us against ~120 us for the 3090's share, because layout D pinned each
layer's hottest experts on the 2080 Ti first. `deepseek_pin_device` = `deepseek_miss_upload_device` = 0 now puts the hottest
pins of each layer on the 3090 while keeping that layer's evictable slots there, and the cooler pins fill the 2080 Ti
(binary d587be045997, forced tokens on the long document): host B 23.61 -> 22.93 ms, 22.4 -> 22.8 tok/s, 1535/1537
predictions equal; DSpark 33.87 -> 34.98 tok/s (75.3% hits; free-running). Traced again: 2080 Ti kernels 2.52 ms (35 us
per matmul, was 79), 0.9 ms overlapping. The same on host A (pins on its 3090, 5060 Ti cooler) is slower (A 20.45 -> 20.70),
so host A keeps layout D. Host B's uploads (5.8 ms) are now its largest serial cost.

`full_moe_vram_dynamic_slots` per host (2026-12-15, binary e81c7c8f1969 = `b5099831`, governors `performance`, UD split 20 with
host B's hot-pin config, long document with 1,536 forced tokens; one run each, host B varies ~0.9 ms between identical runs):

| dynamic slots A / B | host A ms | host B ms | plain decode | prefill 1,338 tokens |
|---|---:|---:|---:|---:|
| 500 / 500 | 22.41 | 25.83 | 20.5 tok/s | 98.0 tok/s |
| 800 / 800 (configs) | 20.49 | 23.17 | 22.6 | 98.9 |
| 1,200 / 1,200 | 18.98 | 21.48 | 24.4 | 92.2 |
| 1,600 / 1,600 | 17.89 | 20.87 | 25.5 | 86.9 |
| 2,000 / 2,000 | 17.33 | 21.11 (dynamic slots spill onto the 2080 Ti: 23 GB uploaded there) | 25.7 | 81.5 |
| 2,000 / 1,600 | 17.31 | 21.68 | 25.3 | 85.3 |
| 2,800 / 1,600 | 16.92 | 20.77 | 26.2 | 79.6 |

Predictions 1526-1535 of 1537 equal to the control. More evictable slots and fewer pins cut decode uploads (host B
210 -> 155 GB) but prefill uploads more. Pipelined DSpark barely moves (host A's DSpark config, 959-token prompt, 512
tokens): 800 slots 35.15 tok/s (75.3%), A 1,600 / B 1,600 35.66 (75.7%), A 2,000 / B 1,600 35.39 (78.3%): per token the
master's draft + speculative pass (~20 ms) and host B's step (~21 ms) are now about equal, so both must get faster.

DSpark draft precision (same day, same binary): the BF16/MXFP4 draft `dspark-DeepSeek-V4.1-Flash-1017-BF16.gguf` (8.5 GB;
host A's 5060 Ti cache 10 -> 6.4 GB to fit it) against the Q2_K/Q4_K draft (4.9 GB). Pipelined: 75.9% vs 75.3% hits,
30.77 vs 35.15 tok/s. Batched verify, up to 5 drafts (host B's 3090 cache 19.2 GB: at 19.6 the verify graph found 0.98 GB
free, under the 1 GB floor): threshold 0.55 2.20 vs 2.15 tokens per pass, 25.43 vs 28.84 tok/s; threshold 0 2.73 vs 2.63,
19.07 vs 19.92 tok/s. BF16 keeps 2-4% more tokens per pass but costs more per pass; batched verify loses to the pipeline
with either draft on two hosts. The Q2_K draft stays.

Decode-phase pin release (`full_moe_vram_decode_dynamic_slots`, 2026-12-15, binary 1f1a7c5162b3): prefill keeps the
800-slot pin layout; the first decode step unpins each layer's coldest startup pins, those on the decode-miss GPU first,
until the decode count is reached (nothing is copied; the experts stay resident until evicted), and the next prefill
re-pins the released experts still resident. A 800 -> 2,800, B 800 -> 1,600, long document with 1,536 forced tokens:
prefill 98.9 tok/s, host A 17.01 + B 20.44 ms = **26.3 tok/s** (static 800/800: 98.9 and 22.6; static 2,800/1,600: 79.6
and 26.2), 1529/1537 predictions equal. Releasing the coldest pins regardless of GPU freed host B's 2080 Ti slots (52 GB
of misses uploaded there; B 22.24 ms). DSpark (A 800 -> 2,000, B 800 -> 1,600) 35.12 / 34.20 tok/s (75.1% / 69.9%
hits), unchanged. The re-pin on a second prefill in one session is not yet measured.

UD longprompt configs (`deepseek41_ud_split20_longprompt_{a,b}.toml`: expert caches 1.5 GB smaller on each 3090, 1 GB on
host A's 5060 Ti, 1.4 GB on host B's 2080 Ti; same day, one run each): 2,406 tokens prefill 20.2 s (**118.9 tok/s**, A 9.21 s
+ B 10.46 s), then 512 free-running tokens at 20.7 tok/s. On the 1,338-token document with 1,536 forced tokens: prefill
97.4 tok/s, decode 21.5 tok/s (A 21.28 + B 24.61 ms) against 22.3-22.4 with the regular configs (-4%); predictions
1524/1537 equal to the split-20 control. With 10.0 GB on the 2080 Ti host B's prefill graph failed to allocate (1.19 GB free).

Bits per weight of the files compared (551.9 B parameters, Engram excluded; read from the GGUF headers):

| file | size | whole | experts | non-expert |
|---|---:|---:|---:|---:|
| GSQ-RCO IQ2_XXS | 138.2 GB | 2.00 | 1.94 | 5.94 |
| UD-IQ1_M (shards 1-4 of 5; 5 is the shared Engram) | 139.8 GB | 2.03 | 1.95 | 7.31 |
| UD-IQ2_XXS | 165.3 GB | 2.40 | 2.31 | 8.11 |

DeepSeek-V4.1 Flash UD-IQ2_XXS prefill, RTX 3090 + RTX 5060 Ti, 2026-12-04, b57d9b47 plus uncommitted changes, `generic-buf118` config, two runs per arm, three unseen prompts (1,040 / 867 / 1,060 tokens),
forced decode tokens: `deepseek_prefill_expert_rounds = 7` + `deepseek_prefill_helper_slots = 18` (rounds also on the 5060 Ti) gives 60.3 / 77.6 / 87.5 tok/s against 54.0 / 66.9 / 75.8 with 12 rounds and
no helper (+11% / +16% / +15%); decode 10.37 against 10.56 (-2%, within noise). Off by default. Same experiment doc.

## DeepSeek-V4.1 Flash UD-IQ2_XXS, single host: pack files + IQ2_S AVX-512 (2026-12-05)

**Peak, single host, since the 2026-12-04 wrong-expert-weights fix** (older UD rates are not comparable):

| | peak | how it was measured |
|---|---:|---|
| plain decode, held-out prompt | **14.48 tok/s** | 867-token prompt, 128 forced tokens, the settings below, one request |
| plain decode, long request | **20.5 tok/s** | 12,317 tokens, free-running long-form text, 2026-12-04, earlier settings (GGUF + down mirror, direct reads, `host_ram_gb = 118`), one run |
| prefill | **81.3 tok/s** | 1,060-token prompt, the settings below (2026-12-06, `f8965d34`) |

The long-request figure is not a matched rate: free-running text revisits the same experts and its output differs between
runs. Use the held-out table for comparisons.

Host: RTX 3090 (CUDA 0, x16) + RTX 5060 Ti (CUDA 1, x8), Xeon W-2235 (governor `performance`), 125 GiB, `vm.swappiness = 150`,
driver 620.70.06, kernel 6.18.60. Model: `DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS`, 5 shards, 165.30 GB, 2.396 bits/weight
(551.9 B parameters; gate/up IQ1_S 10 layers, IQ2_XXS 15, IQ2_S 15; down IQ2_S 15, IQ3_XXS 15, IQ2_XS 6, IQ2_XXS 3,
Q2_K 1), plus Engram IQ4_NL (110.60 GB, 4.5 bits/weight). Config:
`configs/bench/deepseek_v41_ud_iq2xxs_generic_dual_gpu.toml`; ggml with `patches/ggml` through 0037.
Three held-out prompts (1,040 / 867 / 1,060 tokens), 128 forced decode tokens each, 384/384 tokens equal in every
completed run. Decode is per request (`REQUEST-DECODE-WALL`); "all three" is 384 tokens over the three walls.

| code | decode per prompt | all three | prefill |
|---|---|---:|---|
| before: GGUF + down mirror, AVX2 IQ2_S, d3f0b4fd + pack code (mean of 2) | 12.92 / 13.33 / 11.34 | 12.47 | 63.7 / 71.5 / 79.3 |
| pack + IQ2_S AVX-512, d3f0b4fd + pack code (mean of 2) | 13.79 / 14.47 / 12.42 | **13.50** | 65.2 / 72.7 / 81.0 |
| b9ad15bf (after cleanup), repo config (mean of 2) | 13.68 / 14.38 / 12.31 | 13.40 | 63.5 / 72.6 / 80.5 |

Details: `docs/experiments/dsv41-ud-single-host-decode-2026-12-02.md`.

**Memory margin: this config can fail on this host.** With `host_ram_gb = 119`, completed runs left 7.8-8.1 GB of
MemAvailable at the lowest sample. Four runs failed on 2026-12-05/06: three memory-guard blocks (swap-out above
128 MiB/s) and one system-wide kernel OOM kill of the engine. Other model files were in the file cache before the three
guard blocks but had been dropped before the OOM run, so a clean cache does not make it safe. Startup MemAvailable was
130.1-130.4 GB in completed runs and 128.7-130.0 GB in failed ones. One check of the merged build at
`host_ram_gb = 114` (pinned 113) completed with 11.9 GB spare, at 12.94 tok/s decode (13.40 at 119) and 57.9 / 68.4 /
74.9 prefill; this is a single run, not a matched comparison. The repo config is unchanged.

### Baseline 2026-12-06: `f8965d34`, `host_ram_gb = 119`, from emptied caches

**Compare against this row.** 119 stays the benchmark setting. Empty the caches first (`sudo sh -c 'sync; echo 3 >
/proc/sys/vm/drop_caches'`), and avoid snapper's hourly timer.

| run (2026-12-06) | decode per prompt | all three | prefill | tokens | lowest MemAvailable |
|---|---|---:|---|---|---:|
| **baseline, 01:46** | **13.63 / 14.32 / 12.27** | **13.35** | **64.9 / 72.7 / 81.3** | 384/384 | 8.4 GiB |
| second run, 01:56 | 13.70 / 12.70 / 12.27 | 12.86 | 64.8 / 72.5 / 80.8 | 384/384 | 8.0 GiB |

Same host, model, prompts and forced tokens as the table above; binary SHA256 `f3fa049d7150`, ggml `8baabd53b` with the
35-patch series (0022 dropped; manifest `b2df3ce90f72`), 118 GB pinned. Per decode token: 4.71 SSD expert reads, 381 MB
uploaded, 46.5 CPU experts. The second run's prompt 2 is disturbed: its CPU lane took 1.289 ms per expert against 0.983
on the same work while snapper's cleanup and a btrfs qgroup scan ran. A run on a quiet box without emptying the caches
was OOM-killed (about 4 GiB of reclaimable kernel cache and 4.8 GiB of inactive file pages were not freed).

### ggml 1.2.0 + device argmax vs master, `host_ram_gb = 114` (2026-12-13)

Same host, model, config (`deepseek_v41_ud_iq2xxs_generic_dual_gpu.toml` with `host_ram_gb = 114`, pinned 113), packs,
held-out prompts and forced tokens; run back to back from emptied caches. master = `build_master` (source `3f56b17e`,
ggml `8baabd53b` 0.27 + 35 patches); branch = `refactor/spec-shared` `045759c4` (ggml 1.2.0 `a48159cd`, device argmax).

| build | decode per prompt | all three | prefill | per decode token |
|---|---|---:|---|---|
| master | 13.25 / 13.87 / 12.04 | 13.01 | 57.6 / 68.5 / 74.8 | 5.72 SSD reads, 388 MB uploads, 46.1 CPU experts |
| branch | 13.27 / 14.02 / 12.05 | 13.06 | 58.6 / 70.2 / 77.2 | 5.70 SSD reads, 385 MB uploads, 46.2 CPU experts |
| 2026-12-06 single run at 114 | 13.20 / 13.73 / 12.01 | 12.94 | 57.9 / 68.4 / 74.9 | 5.72 SSD reads |

384/384 forced tokens match in both runs; no guard block. ggml 1.2.0 and the device argmax leave DeepSeek decode
unchanged (+0.4%, noise) and prefill +1-3%. The per-token profile is the same, so the 2026-12-06 analysis of what
remains (uploads, CPU lane, SSD misses; DSpark single-host ceiling +3%) still holds.

At the user's 110 GiB setting (`host_ram_gb = 118`, pinned 117; 2026-12-13), branch `aefad365`, two runs:
13.62 / 14.38 / 12.30 and 13.61 / 14.35 / 12.32 tok/s, **all three 13.38 / 13.37**, prefill 62.2-62.6 / 73.1 / 81.1-81.3,
4.85 SSD reads, 383 MB uploads, 46.5 CPU experts per token, 384/384 tokens, lowest MemAvailable ~16 GB. Same as the
119 baseline (13.35). A third run (`ab-b118`) gave 12.80 with prompt 1 disturbed (1.21 ms per CPU expert instead of
0.90). Splitting DDR misses in lane-read layers too lost 5% (experiment doc, 2026-12-13).

## Qwen 3.8 Flash UD-IQ3_XXS, prefill: gate/up pair on by default (2026-12-06)

RTX 3090 only, governor `performance`. Model `Qwen3.8-Flash-Next-UD-IQ3_XXS`, 4 shards, 83.63 GB, 176.9 B parameters,
3.781 bits/weight. Prompt `bench/prompts/long_context/p16k_s2.txt` (15,641 tokens), 64 generated tokens, context 16,384,
config as `build_mtp_results/2026-11-29-ggml-packed-pair-isolated/config.toml`, ggml `8baabd53b` with the 35-patch
series. Prefill and decode are the bench tool's rates; one request per run, run alone.

| code | pair | prefill tok/s | decode tok/s |
|---|---|---|---|
| `f8965d34` | off | 1,933.7 / 1,929.0 | 34.30 / 34.45 |
| `f8965d34` | on (experiment variable) | 2,184.8 / 2,187.7 | 34.52 / 34.65 |
| `b930974a` | on by default | **2,193.8** | 34.58 |

All five runs: identical 64 tokens (SHA-256 `edc0d4de969e...`), full-graph gate passed. Pair on gives +13% prefill; the
pair kernel ran 47 times per run (never with it off). IQ2_S, the other eligible type, was not measured on a model.

## Qwen3.5/Qwen4 tokenizer change: text-prompt rows are not comparable across it (2026-12-06)

The tokenizer now splits pre types `qwen35` and `qwen4` like llama.cpp; before, it produced more tokens than the model
was trained with. `bench` drops newlines from a prompt file, and on that text `p16k_s1`/`p16k_s2` now encode to
llama.cpp's 14,525/14,527 tokens (plus the chat template) instead of 15,627/15,629. Qwen 3.8 Flash UD-IQ3_XXS on
`p16k_s2` is now 14,539 tokens, not 15,641, and generates different text.

RTX 3090, governor `performance`, identical token IDs and 64 forced decode tokens, 1,450-token prompt: decode
33.9 / 33.4 tok/s before and 34.3 / 34.4 after (the "after" build also has the always-on Q2_0 VNNI dot).

Known, present before this change: on the same config a second 16K request in one process fails (CUDA illegal memory
access, or the memory cap kills it on an older build).

## Qwen full-graph decode: KV capacity padded to 256 cells (2026-12-06)

Past 2,048 cells the decode KV capacity was prompt + 1,024, so the F16 mask rows were usually unaligned and ggml ran
flash attention without sharing a K/V read across a group's query heads. Between the tokenizer change above and this fix
the workload of the 34.58 row measured 30.7 tok/s (11% below it): its prompt had been long enough to clamp the capacity to
the 16,384 context, an aligned length, and no longer was.

Qwen 3.8 Flash UD-IQ3_XXS, RTX 3090, governor `performance`, `bench/prompts/long_context/p16k_s2.txt` (14,539 tokens),
64 generated tokens, config `build_mtp_results/2026-12-06-qwen38-fix-check/config.toml`, one request per run.

| code | prefill tok/s | decode tok/s |
|---|---|---|
| `68569781`, unpadded | 2,147.3 / 2,150.2 | 30.68 / 30.72 |
| padded | 2,151.4 / 2,153.7 / 2,132.5 / 2,129.1 | 36.31 / 34.67 / 36.65 / **36.46** |

Qwen4-35B-A3B UD-IQ4_NL (branch `feat/qwen4-35b`), same card, dense attention, 128 generated tokens: at 5,873 / 14,527 /
29,693 prompt tokens, decode 104.98 / 88.66 / 71.60 tok/s before and 119.83 / 115.93 / 111.02 after.

## Inkling 2 Mini UD-IQ3_XXS, RTX 3090, plain and DSpark (2026-12-06)

Model `Inkling-2-Mini-UD-IQ3_XXS.gguf`; draft `dspark-Inkling-2-Mini-Q8_0.gguf` (504 MB). RTX 3090 only, greedy,
context 4096, 512 generated tokens, 3 repetitions, quiet box, CPU governor `performance`. Code: branch
`feat/inkling2-dspark` (base f2dba8d4 plus the DSpark draft), binary sha256 29525680... Reference: llama.cpp
a105b192 `llama-speculative-simple`, same files and prompts, `--spec-draft-n-max 7`.

| prompt | ZeroMoE plain | ZeroMoE DSpark (accepted) | llama.cpp DSpark (accepted) |
|---|---|---|---|
| code, 92 tokens | 87.18 tok/s | 122.15 tok/s (46.0%) | 138.1 tok/s (61.0%) |
| prose, 32 tokens | 85.73 tok/s | 55.75 tok/s (13.8%) | 83.1 tok/s (29.7%) |
| code, 2342 tokens | 80.85 tok/s | 106.40 tok/s (42.7%) | 121.4 tok/s (54.0%), one run, `-b 4096 -ub 512` |

The two engines generate different continuations after the first rounds (llama.cpp's fall into repetition loops, which
draft easily), so the DSpark columns are not a like-for-like speed comparison; see docs/models/inkling2-loop.md. Cost
per round matches: about 35 ms here (draft 4.0, verify 30.5, state 0.6) and 36-38 ms for llama.cpp. DSpark is below
plain on the prose prompt. The 200 tok/s goal is not reached.

## Inkling 2 Mini with its chat template, RTX 3090 (2026-12-06)

The rows above sent prompts without the model's chat template. With it (prompt ids identical to the reference
tokenizer's on two checked prompts), same model, draft and card, one request per cell, 400 generated tokens, greedy,
decode rate from `[REQUEST-DECODE-WALL]` (includes the one-time graph setup). Binary: `feat/inkling2-dspark` 227fb9c6
plus the template change.

| prompt | thinking | plain tok/s | DSpark tok/s (accepted) | llama.cpp a105b192 DSpark accepted |
|---|---|---|---|---|
| B-tree question | off | 85.97 | 78.24 (24.1%) | 19.4% |
| B-tree question | on | 85.46 | 68.41 (19.7%) | - |
| essay request | off | 85.35 | 55.95 (12.9%) | 13.0% |
| essay request | on | 85.04 | 57.55 (13.8%) | - |
| write an LRU cache | off | 84.64 | 96.85 (34.1%) | 34.1% |
| write an LRU cache | on | 84.59 | 98.48 (35.5%) | - |
| rewrite code from a 2K-token source | off | 80.25 | 123.18 (52.0%) | - |
| rewrite code from a 2K-token source | on | 80.10 | 149.31 (68.4%) | - |

Verify cost, from `nsys --cuda-graph-trace=node` kernel durations (code prompt, thinking off):

| per graph | routed experts | other matmuls | everything else | total |
|---|---|---|---|---|
| plain decode step (1 position) | 2.15 ms | 3.59 | 4.91 | 10.65 |
| DSpark verify (8 positions) | 13.36 ms | 5.62 | 9.06 | 28.04 |
| DSpark draft | - | 3.35 | 0.51 | 3.86 |


### Inkling 2 Mini DSpark, adaptive verify window (2026-12-06, RTX 5060 Ti 16 GB, GPU-8a6130f2)

Model `UD-IQ3_XXS` GGUF + DSpark Q8_0 draft, context 4096, thinking off, temperature 0, one run each, CPU governor
`performance`, quiet box. Binary: `feat/inkling2-dspark` 227fb9c6 plus uncommitted `models/base/inkling2_window.hpp` and
the generate-loop change. The policy picks the verify rows (1, 2, 3, 4, 6 or 8) per round from the draft head's own
token confidence (learned acceptance by confidence bucket) and measured cost per row count, skips the draft while it
does not pay, and probes with exponential backoff (6 up to 96 rounds). A one-row round uses the plain decode graph.

| prompt | plain tok/s | fixed 8-row DSpark | adaptive | rows used | accepted |
|---|---:|---:|---:|---|---:|
| conversation | 71.3 | 59.3 | 72.7 | 3 rows in 545 of 562 rounds | 54.4% |
| prose | 71.6 | 40.2 | 70.0 | plain in 717 of 726 rounds, draft skipped 699 | 59.4% |
| structured JSON (Basalt's `struct` fixture text, 1200 tokens) | 70.9 | not run | 107.1 | plain 148, 8 rows 195 of 345 rounds | 62.7% |

The first two rows ran with a probe backoff cap of 96 rounds; the final code caps it at 24, which moved structured
output from 103.0 to 107.1 and conversation/prose to 70.8/69.1 (run-to-run noise). Basalt on its struct fixture: 65.8
plain, 139.8 drafting (93.6% accepted, 7.42 tokens per draft); our drafter is accepted 63% of the time.

Same prompts as the Basalt comparison (`build_mtp_results/2026-12-06-basalt-compare/5060ti-matched/`, runs
`zm-adaptive2-*`). Basalt on this card: conversation 80.7 (+17% over its plain 68.7), prose 70.5. Per round on
conversation: draft 6.4 ms, 3-row verify 22.3 ms, state 0.7 ms against a plain step of about 14 ms, so the verify
pass still costs 1.6 plain steps for 3 rows (expert offload on a 16 GB card). Greedy text diverges from the plain run
at the same position as the fixed-window run (conversation char 249): batched rows round differently from a one-row
step. The structured-output prompt and the RTX 3090 were not rerun.

### Inkling 2 Mini DSpark after verify-graph reuse on the RTX 5060 Ti (2026-12-13)

`Inkling-2-Mini-UD-IQ3_XXS.gguf` + `dspark-Inkling-2-Mini-Q8_0.gguf`, RTX 5060 Ti only (`CUDA_VISIBLE_DEVICES=1`; the
3090 was held by another process), context 4096, thinking off, greedy, 1200 tokens, `--threads 10`, same conv/prose
prompts and configs as the 2026-12-06 Basalt comparison. Rate from `[REQUEST-DECODE-WALL]`. Branch
`refactor/spec-shared` 899735e8 (ggml 1.2.0 series, build_master_ggml12).

| | plain | DSpark adaptive before (b6553a5b + NVFP4 fix) | + verify-graph reuse (f30b5b6a) | + measured-gain stop (899735e8) |
|---|---:|---:|---:|---:|
| conversation | 72.6 / 72.4 | 67.1 / 67.0 | 75.4 / 75.2 | 78.6 / 76.7 |
| prose | 72.5 / 72.4 | 66.9 | 69.6 / 69.6 | 70.7 / 70.1 |

- Every verify pass rebuilt its graph (~21 ms) because the cache keyed multi-row graphs on position; only prefill
  graphs bake the position in. Fixed 8-row window: verify 60.1 -> 36.6 ms, 38.6 -> 59.5 tok/s, identical text.
- Before 2fd5b1b3, every Inkling request aborted at graph build under ggml 1.2.0 (NVFP4 `ffn_down_exps` need
  `ggml_mul_mat_id_ext`); this also affects master.
- Prose still loses ~3% to plain (probes at 41% acceptance). A probe gate on measured gain cost conversation more
  than it won on prose and was dropped.

### Inkling 2 Mini: greedy device argmax and the DSpark draft vocabulary (2026-12-13, RTX 5060 Ti only)

Inkling-2-Mini-UD-IQ3_XXS.gguf (10.86 GiB) + dspark-Inkling-2-Mini-Q8_0.gguf, `CUDA_VISIBLE_DEVICES=1` (RTX 5060 Ti 16 GB;
the 3090 was held by another session), context 4096, 1200 new tokens, thinking off, temperature 0, `--threads 10`,
prompts and configs of the 2026-12-06 Basalt comparison. Rate from `[REQUEST-DECODE-WALL]`. Branch `refactor/spec-shared`.

| change | commit | conversation tok/s | prose tok/s |
|---|---|---:|---:|
| plain, logits copied to the host | 4d1cf06b | 72.58 | 72.45 |
| plain, device argmax read back | bfb0a059 | 74.73 / 74.82 | 74.65 / 74.68 |
| adaptive DSpark, full-vocabulary draft head | bfb0a059 | 79.15 (59.6% accepted) | 70.70 (35.0%, 976 tokens, 4d1cf06b) |
| adaptive DSpark, `dspark_draft_vocab` 32,768 ids | 3427a413 | 89.09 / 88.72 (59.3%) | 74.45 / 75.00 (42.2%, 807 / 857 tokens) |

- Device argmax: plain text identical to the logits path on both prompts.
- Draft vocabulary: Basalt's `data/draft-vocab/inkling2-dflash2.txt` (control tokens, then by frequency). The draft step
  drops from 2.02 to 0.99 ms per round, so the policy drafts more often (conversation: 4-row verify in 291 of 664 rounds,
  was 3 rows in 53 of 780). Lossless: DSpark text leaves the plain text at byte 725 (conversation) with and without the
  list; that divergence is the verify-row numerics recorded on 2026-12-06. Prose reaches EOS early, so its rates cover
  different lengths.
- Basalt on this card (2026-12-06): conversation 80.7, prose 70.5.

### GLM-5.3 Flash and Qwen 3.8 Flash speculation and greedy device argmax (2026-12-13, RTX 3090 + RTX 5060 Ti)

Branch `refactor/spec-shared`, quiet box (both GPUs free; the user stopped `llama-nanbeige.service`), `--threads 10`,
greedy unless noted. Rates from `[STATS]` decode wall (sum of tokens / sum of decode wall).

GLM-5.3 Flash (configs of the glm53flash-spec verification, CPU-placed experts, 6 prompts x 96 tokens,
`--graph-alloc-floor-mib 512`, usage file `glm53flash_usage_base_plus_decode100.txt`):

| mode | commit | decode tok/s | note |
|---|---|---:|---|
| plain, device argmax | ba5e5b4d | 16.05 | |
| MTP, fixed 3-row window | ba5e5b4d | 13.75 | 69.6% accepted |
| MTP, adaptive (removed in 819e9feb) | ba5e5b4d | 12.51 | plain rounds 73-82 ms, 3-row verify 170-208 ms, switch ~160 ms |
| MTP, fixed window | 819e9feb | 13.27 | final build |
| MTP, 1 draft token (2-row verify) | 819e9feb | 14.12 | 84-98% accepted; still below plain |

GLM after the prefill LM head (4d040884) and the kept draft (102540ea), 6 prompts x 96 tokens:

| mode | commit | decode tok/s | note |
|---|---|---:|---|
| plain | 4d040884 | 16.81 | was 15.85: the host LM head after prefill cost ~283 ms per request |
| MTP, 1 draft token | 4d040884 | 14.59 | |
| MTP, 1 draft token, draft kept between requests | 102540ea | 14.77 | draft setup 107 -> 0.03 ms |

DeepSeek and Qwen already published prompt logits from prefill (4 ms gap), so only GLM gained.

GLM with fixed GPU-assist costs (577c39f5, setting `graph_assist_cost_us`, default 417,600,980): the learned costs
followed timing noise (non-repeatable output) and MTP verify passes skewed them. Same box and prompts:

| mode | decode tok/s | repeat runs |
|---|---:|---|
| plain | 16.64 / 16.68 / 16.66 | identical text (was: 3-4 of 6 prompts diverged) |
| MTP, 1 draft token | 18.03 / 18.06 | identical text |
| MTP, 2 draft tokens | 18.06 | 69-82% accepted |

MTP is now ~8.5% faster than plain on GLM-5.3 Flash. MTP text equals plain on 1 of 6 prompts (the 2-row verify graph
rounds differently from the 1-row decode graph); both are deterministic.

GLM CPU-cost sweep (2026-12-13, `5800a634`, plain, same box and prompts, 96 tokens, requests 2-6; assist costs fixed at
600 / 980): CPU 300 -> 15.27, 350 -> 16.56, **417 (default) -> 16.68 / 16.63**, 600 -> 15.99, 800 -> 15.31 tok/s. Higher
CPU costs send more experts to the GPU assist (3,639 -> 4,807) and its tail wait grows (0.6 -> 1.8 ms/token); lower ones
overload the CPU lane. The default is at the optimum.

Ling 3.1 Flash shares the GPU-assist lane and the same default (577c39f5, 2026-12-13). Ling-3.1-flash-AD-IQ1_S,
RTX 3090 + RTX 5060 Ti, `bench/ling/reference-audit` config and offload args, `pinned_vram_capacity` 3700, ctx 512,
6 prompts x 128 tokens, greedy, plain decode, requests 2-6:

| assist costs | decode tok/s (run 1 / run 2) | repeat runs |
|---|---:|---|
| fixed 417,600,980 (default) | 5.75 / 5.67 | identical text on 6 of 6 |
| `learn` | 5.43 / 5.38 | 5 of 6 diverge, after 0-323 characters |

Fixed is ~5.6% faster on Ling too; the learned costs settled at CPU 274 / assist0 3878 / assist1 3066 us, which sends
too much work to the CPU lane. (This config is not the 32-token gate above; compare only within this table.)

Same setup with a larger DDR expert pool (2026-12-13, `045759c4`, fixed costs, one run each):

| `--graph-offload-ddr-gib` / `host_ram_gb` | expert coverage (VRAM 14.4 GiB + DDR) | misses / token | load wait ms / token | decode tok/s, requests 2-6 |
|---|---:|---:|---:|---:|
| 64 / 99 (canonical recipe) | 74.4% (DDR 71.2 GiB) | 32 | 64 | 5.71 |
| 86 / 118 | 89.7% (DDR 88.7 GiB) | 9.7 | 23 | **7.04** (+23%) |

Routed experts total 114.9 GiB. Lowest MemAvailable at 86 was ~14 GiB after seeding (the run_capped limit was 118 GB).
The remaining gap is the engine's 17.5 GiB of dense host copies, kept after the graph uploads them to the 3090's dense
arena (16.5 GiB). Text differs from the 64 GiB run on 5 of 6 prompts, as expected when experts move between CPU and GPU
(see "Per-model gates" in CLAUDE.md). `bench/ling/reference-audit/run.sh` refuses `host_ram_gb = 118` (it wants
MemAvailable >= host_ram_gb + 21.5 GiB); this run launched the binary through `scripts/run_capped.sh` directly.

One dense copy (`free_dense_host_copies`, now on by default; `050a5fd3`, same setup, 2026-12-13): at boot
the GLM/Ling graph uploads its dense weights into the shared device owner and frees 14.41 GiB of host copies (603 tensors);
2.10 GiB stays for host readers (LM head, routers, norms, MLA projections), 0.64 GiB is host-only (token embedding).

| run | DDR pool | requests 2-6 tok/s | misses / token | load wait ms / token | MemAvailable after seeding |
|---|---|---:|---:|---:|---:|
| release off | 86 GiB | 7.03 | 9.7 | 23 | 14 GB |
| release on | 86 GiB | 7.04 | 9.7 | 23 | 27 GB |
| release on | **100 GiB** | **7.73** | 1.0 | 6.4 | 13 GB |

Release on vs off at 86 GiB: identical text on 6 of 6 prompts (deterministic fixed assist costs), so no host path read a
freed copy, including on requests 2-6. Ling is at 7.73 tok/s on this 6 x 128 set, against 5.71 with the canonical 64 GiB
pool (+35%).

GLM-5.3 Flash (AJ-IQ2_XXS, same box, 6 prompts x 96 tokens): the release frees 5.27 GiB (350 tensors; 1.36 GiB kept for
host readers). Plain 16.24-17.38 off vs 16.25-17.33 on, MTP (2 draft tokens) 16.91-19.21 off vs 16.95-19.16 on;
identical text on 6 of 6 prompts in both modes. GLM already fit in memory, so the freed RAM changes nothing for its
speed. Other families log what they keep (`[DENSE-HOST] ... not released`): DeepSeek-V4.1 releases through its engine
pool as before (now the default), Qwen/Inkling/GLM-5.3 (DSA) are not audited yet.

GLM device-argmax A/B (819e9feb, plain, interleaved, requests 2-6): device 15.91 / 15.91, host logits
(`ZEROMOE_LOG_DECODE_LOGITS=1`) 15.49 / 15.46 tok/s, +2.8%. Text: 3 of 6 prompts identical between paths; the others
diverge after 89-532 characters, the same spread as two runs of one path (dev vs dev: 3 of 6 differ after 199-338).

- Before ba5e5b4d every GLM MTP request started from all-zero prompt logits (the prefill graph has no LM head): greedy
  output began with token 0 ('!'), sampled with a random token, in this branch and in 29178fdf.
- GLM free-running text is not bit-reproducible on this config: two plain runs differ after 123-256 characters on 3 of 6
  prompts. MTP greedy matched plain exactly on 2 of 6 prompts.
- MTP loses to plain here: a 3-row verify costs ~2.3-2.7 plain steps, and the draft reserve leaves fewer hot experts.

DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS (`configs/bench/deepseek_v41_ud_iq2xxs_fullres_dual_gpu.toml` with
`host_ram_gb = 98`), 819e9feb, 2 prompts x 64 tokens, greedy: device argmax 4.31 / 6.09 tok/s, host logits
(`ZEROMOE_LOG_DECODE_LOGITS=1`) 4.26 / 6.02 tok/s, identical text on both requests. The rate includes one-time graph
setup; the gain is ~1%. The first host launch stopped at the memory guard during preload (swap-out); it passed after the
shards were dropped from the page cache.

Qwen 3.8 Flash (Qwen3.8-Flash-Next-UD-IQ3_XXS, `configs/bench/qwen38-flash-iq3xxs-two-gpu-mtp.toml` without
`draft_vocab`, 6 prompts x 128 tokens):

| mode | commit | per-request decode tok/s |
|---|---|---|
| MTP n_max 1 | f00b3fc0 | 43.7 45.7 33.5 45.5 45.9 44.8 |
| MTP n_max 3 | f00b3fc0 | 47.0 53.0 51.5 51.5 49.1 47.4 |
| MTP n_max 3 adaptive (removed) | ba5e5b4d + fallback | 42.4 44.6 50.9 29.8 44.9 43.4 (4-row verify in 77 of 79 rounds) |
| plain, device argmax | f00b3fc0 | 46.8, 42.0 (steady requests) |
| plain, host argmax (`ZEROMOE_LOG_DECODE_LOGITS=1`) | f00b3fc0 | 44.1, 40.7 |

- Device vs host argmax: identical text on all 8 completed requests; the host run also pays for the logits hash.
- Plain decode with this MTP-tuned config ran out of VRAM after a few prompts (plan 22.99 of 23.30 GiB). Cause: the
  decode budget did not reserve the next prefill's workspace (~1.7 GiB); fixed in the planner (9ca988f0). With the
  fix, plain (8703 hot experts, all requests complete, no soft-tier evictions): 42.9 / 43.8 tok/s for requests 2-6,
  against MTP n_max 3 at 50.4-51.1: MTP is ~17% faster than plain on Qwen 3.8 Flash.
- Draft head bound to the trunk's device `output.weight` (b159b017; no second 0.5 GB upload per request), n_max 3,
  mean of requests 2-6: 50.9 / 51.1 tok/s against 50.5 / 48.9 before; draft setup 245 -> 190 ms; text identical on all
  6 prompts. The planner still reserves the head's size (as admission headroom: handing it to hot experts made the
  draft miss admission on request 2).
- Draft vocabulary on Qwen (819e9feb, Basalt's `qwen4-mtp.txt`, 106,056 of 248,320 ids, through the shared reader,
  `graph_mtp_target_head_subset = false`), interleaved n_max 3 runs, mean of requests 2-6: without 50.5 / 48.9, with
  49.0 / 49.1 tok/s. No gain here: verify and the cold expert lane dominate, not the draft head. GLM's draft is likewise
  only ~9% of speculation time (4.5-5.4 ms per draft step against ~160 ms per 3-row verify).

### Inkling 2 Mini prefill depth on the RTX 5060 Ti (2026-12-06, GPU-8a6130f2)

`UD-IQ3_XXS` GGUF, no draft, the first 33,000 characters of Basalt's `prefill` fixture text (an `/etc/services` file) as
one user message, 32 new tokens, `context_size = 12800`: **11,769 prompt tokens in 7.30 s = 1,612 tok/s** (second run
1,609). Basalt on this card (NVFP4-MX8 pack, 15,806 tokens): 2,757 tok/s with `--spec 1`, 2,247 with drafting. Not matched
in depth: the full 14,230-token prompt needs `context_size` 14336 or more, and every size from 14336 up fails the memory plan
("device weights, state and workspace exceed available device memory") on 16 GB; 12,288 loads. Basalt runs
`--max-context 20000` on the same card. Raw: `build_mtp_results/2026-12-06-basalt-compare/5060ti-matched/zm-prefill12k-*`.

Prefill kernel profile (nsys, RTX 5060 Ti, `UD-IQ3_XXS`, 3,279-token prompt, 2.13 s wall at 1,540 tok/s under the tracer,
1,753 ms of GPU kernel time; binary has native `sm_120a`): quantised matmuls (`mul_mat_q`, expert and dense) about 46%
(IQ-type 15% + 12% + 5%, NVFP4 8%, others), flash attention 9%, `inkling_rel_mask_kernel` 6%, elementwise broadcast
multiply/add 5%, `depth_mix` 3%, `situ` 2.5%, copies and concats about 6%. The small non-matmul ops add up to about 20%
and are fusion candidates. Correction (same day): the weight format does not explain the 1.7x gap. The file is 10.8 GiB;
routed `gate_up` is IQ3_XXS 3.15 + IQ2_S 1.82 + IQ2_XS/IQ2_XXS 0.34 GiB, `down` is NVFP4 3.56 + IQ4_NL 0.71 GiB. From the
profile, NVFP4 `mul_mat_q` costs about 2.2% of kernel time per GiB (9.9 per bit-per-weight-normalised element), IQ3_XXS
4.8% per GiB (14.7) and IQ2_S 6.8% per GiB (17), so NVFP4 is only about 1.5-1.7x faster per element and moving all of
`gate_up` to NVFP4 would save about 9% of prefill kernel time. Even a free matmul leaves 1/(1-0.46) = 1.85x, so closing the
gap needs faster matmuls and fewer non-matmul and attention kernels together; weight format alone cannot do it.

### Inkling 2 Mini prefill mask-input reduction and 16K fixture run (2026-12-06)

RTX 5060 Ti, `UD-IQ3_XXS`, CUDA graph, branch `feat/inkling2-dspark` at `227fb9c6` plus uncommitted changes. On the same
11,137-token `/etc/services` bench input at context 12,800, the prior build measured 1,718.44 tok/s median; compacting
the prefill inputs (derive relative positions and causal/window mask in the graph) measured 1,807.31 tok/s (+5.2%).
Decode and DSpark verify keep the materialized mask path because the derived mask produced raw-logit hash differences there.
The compact prefill path matches the baseline's 1,200 greedy tokens and logit hashes. Raw files are in
`build_mtp_results/2026-12-06-inkling-relmask/` (`baseline-*`, `candidate-final-*`, `greedy*-*`).

To reduce the prefill workspace further, patch 0040 supplies a per-head mask descriptor that Flash Attention evaluates
while loading K/V. At the same 11,137-token depth this fused path measured 1,745.16 tok/s, 3.4% below compact-input-only
but 1.6% above the old path. It enables the exact Basalt token fixture at context 16,384: 15,810 ZeroMoE tokens, three
repetitions, median 1,620.95 tok/s. The planner reports required 15,991,975,168 bytes and available 16,387,538,944;
largest recorded graph workspace is 317,896,704 bytes. The full-graph gate passes with 64 prefill and 124 decode graph
runs, zero one-token layered forwards, and zero legacy expert dispatches. Boundary probes on a 32-token trace matched
1,317 tensors byte-for-byte across all layers.

Basalt's recorded result is 2,757 tok/s at 15,806 tokens. The ZeroMoE fixture contains four seed nonce IDs in its
15,810-token count, and Basalt was not rerun for this work, so that ratio is provisional (58.8%), not an exact matched
benchmark. The mask work recovers prompt depth and about 5% at 11K; it does not close the throughput gap.

The saved Nsight Systems profile of a 3,279-token request attributes 17.2% of GPU kernel time to Flash Attention;
`mul_mat_q` kernels for IQ3_XXS, IQ2_S, and NVFP4 account for 14.9%, 12.0%, and 7.7%, respectively. The type IDs were
resolved from the GGML enum in the pinned build. An Nsight Compute counter run was deferred because NVIDIA driver
management calls repeatedly failed during the follow-up; the exact profile script and failed-attempt logs are saved
beside the Nsight report. Candidate binary SHA-256 is
`41ede327e4c0d3ef75e0c56ffdba8a68cf881df5a2d8a418071dd1b77e0de21a`; GGML base `8baabd53b77d1c48c6ef8d3b620436292f3f6231`.

### Inkling 2 Mini adaptive DSpark window, final policy, both cards (2026-12-06)

Supersedes the two adaptive tables above (earlier policy versions). Same files, prompts, config and method as above
(`UD-IQ3_XXS` + DSpark Q8_0, context 4096, 1200 new tokens, thinking off, temperature 0, one run each, `[REQUEST-DECODE-WALL]`
rate; CPU governor `performance`, quiet box). Binary: `feat/inkling2-dspark` 227fb9c6 plus the uncommitted
`models/base/inkling2_window.hpp`, `inkling2_dspark.{cpp,hpp}` and `inkling2_graph.cpp` changes.

| card | prompt | plain | fixed 8-row DSpark | adaptive (final) | rows used |
|---|---|---:|---:|---:|---|
| RTX 3090 | conversation | 85.6 | not rerun | 91.9 (+7%) | plain 419, 3 rows 300 of 730 rounds |
| RTX 3090 | structured JSON | 84.3 | not rerun | 134.6 (+60%) | 8 rows 239 of 256 rounds |
| RTX 3090 | prose | 84.7 | not rerun | 81.9 (-3%) | plain 695, 3 rows 106 |
| RTX 5060 Ti | conversation | 71.3 | 59.3 | 71.8 (+1%) | plain 853, 6 rows 63, 3 rows 38 |
| RTX 5060 Ti | structured JSON | 70.9 | not run | 105.9 (+49%) | 8 rows 240 of 254 rounds |
| RTX 5060 Ti | prose | 71.6 | 40.2 | 68.5 (-4%) | plain 831, 3 rows 57 |

What the policy does: drafts only as many tokens as the recent rounds used (3 tokens once 16 rounds in a row verified at
most 4 rows, with a full-width draft every 24 rounds); picks 1/2/3/4/6/8 verify rows per round from the head's token
confidence (acceptance learned per confidence bucket, prior 0.7 x bucket centre) and measured cost per row count (the
first round of each size, which builds its graph, is dropped); forces one plain step every 24 rounds so the plain cost
stays fresh; skips drafting while the predicted gain is below 0.95 and probes with exponential backoff (6 to 24 rounds),
verifying 3 rows on a probe so the acceptance estimate can recover.

Not reproducible run to run: the intermediate policy versions gave conversation 80.5 (5060 Ti) and 103.1 (3090) with
a more optimistic acceptance estimate, but that version lost 14% on 3090 prose. Gains of a few percent are inside the
single-run noise; the structured-output gain is not. Basalt on the 5060 Ti, matched prompts: conversation 80.7, prose 70.5,
structured JSON 139.8.

### Inkling 2 Mini: the two "no-op kernel" removals, bisected (2026-12-06, RTX 3090, plain decode, UD-IQ3_XXS)

Removing the one-token `ggml_repeat_4d` copy of the per-expert scale table (`scale_expert_projection`, `n_tokens == 1`) is
kept: the 1,200-token greedy output is bit-identical to the unpatched build on the conversation, prose and structured
prompts, and plain decode goes 85.6 / 84.7 / 84.3 to 86.6 / 86.3 / 85.1 tok/s (about +1%). Sharing one zero-filled sink
tensor (`ggml_fill`) across all attention layers is not safe and was dropped: with it the first 45 steps (all 2,634 boundary
dumps including logits) were bit-identical, but the 1,200-token output diverged at char 744 (conversation) and 444 (prose)
while the unpatched build repeats exactly (three identical runs). This was the unexplained step-27 logit change; the
cause is the shared fill node, not the repeat removal. Do not share one `ggml_fill` across layers.

Why Basalt's structured-output acceptance is higher (2026-12-06): our DSpark acceptance equals llama.cpp a105b192's on every
prompt checked (34.1% vs 34.1%, 13.0% vs 12.9%), so the draft code is faithful. Basalt's Inkling drafter is a different
model: its 0.6.1 notes name a "DFlash 2 drafter" with a 32,768-token draft vocabulary, its 0.6.0 notes a converter that
attaches the checkpoint's `mtp.safetensors` DSpark to a pack, against our official DSpark Q8_0 GGUF. The structured-output
gap (ours about 60% accepted, 3.7 of 7 drafts per round; Basalt 93.6%, 7.42-token windows) is therefore the drafter, not
the verify path or the window policy.

Inkling 2 Mini prefill batch sweep (RTX 5060 Ti, 11,769-token prompt, `UD-IQ3_XXS`, context 12800, `-ub`): default 1,610 tok/s;
1024: 1,603; 2048: 1,557; 512: 1,387; 256: 1,056; 4096: graph scheduler allocation fails. The default (one graph per
prompt) is the best setting; the batch size is not a lever for the prefill gap.

Plain decode kernel trace, Inkling 2 Mini `UD-IQ3_XXS`, RTX 3090 (2026-12-06, 60 generated tokens, conversation prompt):
about 2,700 kernels per step, 10.7 ms of kernel time against 11.5 ms wall (GPU about 93% busy, so launch gaps are not a lever).
Largest: Q8_0 `mul_mat_vec_q` 16.4% (219 calls per step, 8 us), IQ3_XXS experts 9.5%, NVFP4 experts 8.5%, `depth_mix` 7.9%,
`quantize_q8_1` 4.4% (1.3 us x 379 per step), rms_norm 3.2%, loop controller 5.6%. The tiny kernels (1-3 us each) add up to
about 2.7 ms per step; fusing half of them would give about 1.3 ms (+11%) after several patches, each needing a 1,200-token
greedy equality check. Plain decode is already level with Basalt on the 5060 Ti, so this is not the goal's bottleneck.

### Inkling prefill attention cross-engine breakdown and GQA experiment (2026-12-06, RTX 5060 Ti)

Input: the exact 15,810-token Basalt fixture, context 16,384, 32 generated tokens, `-ub 4096`; CUDA visible device 1 is the
RTX 5060 Ti. The ZeroMoE builds use source `227fb9c6` with the same dirty model snapshot, GGML base
`8baabd53b77d1c48c6ef8d3b620436292f3f6231`, CUDA 13.4.92, and native targets `86;120a`. The baseline GGML patch manifest
is `b98fb54a026daaab0d477bccf602f27e2703bf8671d2367c7e43652995d98b85`; the GQA4 experiment is `000f97a1890650eaaa5b7d854df28ace9715540a772b2cba1a06fe33f20aeb54`.

Nsight Systems, one profiled request, same 192 attention calls:

| engine / variant | attention kernel shape | grid / block | total | mean per call |
|---|---|---|---:|---:|
| ZeroMoE baseline | `flash_attn_ext_f16<128,128,64,1>` | `(72,1,1)` / `(32,4,1)` | 4.463 s | 23.246 ms |
| ZeroMoE GQA4 experiment | `flash_attn_ext_f16<128,128,16,4>` | `(72,1,1)` / `(32,4,1)` | 3.244 s | 16.894 ms |
| Basalt | custom `attn_prompt_kernel`, 64 positions x 3 query heads | `(64,8,1)` / 384 threads | 0.610 s | 3.178 ms |

The GQA4 build cuts ZeroMoE attention time by 27.3%; total GPU kernel time falls from 11.022 to 9.831 s. In an unprofiled
three-repetition run, prefill improves from 1,409.78 to 1,577.44 tok/s (+11.9%). Both builds pass the full-fit graph gate.
The GQA4 kernel still takes 5.3x Basalt's time per call. Basalt's trace was run with the same prompt and device; its CSV
device label says RTX 3090 because of CUDA device remapping, while the trace SQLite maps the process to the 5060 Ti UUID.

The code explains the first part of the gap. GGML enables its GQA grouping only when `mask->ne[2] == 1`; the Inkling
descriptor is `[7,1,q_heads]`, so the baseline selects `ncols2=1` and reloads/recomputes each shared K/V tile for each of
the three query heads. Basalt's CTA handles those three heads together. Basalt also preloads a relative-bias band and
computes `R x band` with Tensor Cores; ZeroMoE's descriptor loader calculates each bias with per-element table/sink
lookups. The grouped A/B quantifies the GQA contribution; the relative-bias and pipeline contributions have not been
isolated yet.

The GQA4 result is **not accepted**. The boundary A/B uses the diagnostic opt-in
`ZEROMOE_FULL_GRAPH_PROBE_KEEP_DERIVED_MASK=1`, which keeps the descriptor path active and omits the descriptor's raw
pointer record while capturing downstream boundaries. The 128 prefill rows of L0 attention raw output differ by RMS
`1.12e-4` (max `9.70e-3`); final generated-token
logits differ by RMS `0.60`. Router top-8 expert sets differ in 26 of 2,040 captured route vectors. A second `ncols2=2`
experiment worsens this to 46 vectors. Both variants pass the graph gate, which does not establish numerical correctness.
Their exact patches, binaries, build manifests, boundary dumps, and raw timing are archived in
`build_mtp_results/2026-12-06-inkling-relmask/gqa-descriptor-ab/`; neither experimental GQA patch remains in the active
GGML patch series.

### Inkling long-prompt query-tile experiment (2026-12-06, RTX 5060 Ti)

To separate GQA grouping from query-tile size, a second patch kept `ncols2=1` and forced `ncols1=16` for descriptor
prefill with at least 1,024 query rows. At 1,024 fixture tokens, context 4,096, and `-ub 1024`, one run measured
1,162.74 tok/s at the baseline `ncols1=64` and 1,114.00 tok/s at `ncols1=16` (-4.2%). Nsight showed the candidate kernel
`flash_attn_ext_f16<128,128,16,1>` still launched 72 CTAs of 128 threads; the tile change did not increase grid
parallelism. The graph gate passed, but the layer-0 boundary diverged substantially: prefill attention raw RMS
`3.23e-4` / max `2.35e-2`, with 1,074 changed expert sets among 16,376 captured route vectors. The patch is removed from
the active series. Artifacts: `build_mtp_results/2026-12-06-inkling-relmask/querytile16-ab/`.

### Inkling descriptor non-Stream-K experiment (2026-12-06, RTX 5060 Ti)

This test kept the baseline `ncols1=64,ncols2=1` FATTN tile and disabled Stream-K only for the Inkling descriptor path,
to expose independent query/head CTAs. With 1,024 fixture tokens, context 4,096, and `-ub 1024`, prefill fell from
1,162.74 to 331.80 tok/s. The graph gate passed, but boundary tensors contained Inf/NaN and routed IDs diverged. The
parallel-block split/combine path is not valid for this descriptor integration as implemented. Its patch is removed;
logs, boundary dumps, binary, and patch are archived in `build_mtp_results/2026-12-06-inkling-relmask/nostreamk-ab/`.

### Inkling prefill: masked-K skip + 2,048 batch (2026-12-07, RTX 5060 Ti)

Accepted GGML patches: `0041` (Inkling-only `ncols2=1` multi-stage cp.async) and `0043` (skip fully-masked K blocks
from the descriptor's per-tile visible range). Removed after measurement: `0042` (128-query CTA, 1.7-2.5% slower) and
`0044` (4x stream-k blocks, slower and router-ID drift).

| Build / config | Prefill tok/s | Decode tok/s | TTFT ms |
|---|---:|---:|---:|
| Clean reference, batch 1,024 | 1,619.86 | 47.06 | 9,821 |
| 0041, batch 1,024 | 1,781.84 | 47.08 | 8,934 |
| 0041+0043, batch 1,024 | 1,851.98 | 46.95 | 8,596 |
| **0041+0043, batch 2,048** | **1,973.32** | **46.93** | **8,072** |

Gate at 2,048: 1,280-token/32-token tokens equal, layer-0 `attn_raw`/`pre_moe`/`router_logits` bit-identical, router IDs
0 diff, and the 15,810-token generated tokens equal to the 1,024-batch reference. Attention kernel time fell from
2,513.8 ms/768 calls to 1,328.6 ms/384 calls. Only `prefill_batch_tokens=2048` is both fast and exact; 1,792, 2,112,
2,176, 2,240, 2,304, 2,560, and 3,072 flip a generated token (1,792 and 2,304 are ~1,974). Artifacts:
`build_mtp_results/2026-12-07-inkling-faithful-attn/`.

## Qwen4-35B-A3B UD-IQ4_NL graph-native MTP, RTX 3090 (2026-12-06)

Model `Qwen4-35B-A3B-UD-IQ4_NL` (2 shards); draft `mtp-Qwen4-35B-A3B-Q8_0.gguf`. RTX 3090 only, greedy, raw prompt,
200 generated tokens, governor `performance`, quiet box. ZeroMoE: branch `feat/qwen4-35b` (base 11bd3d55 plus the MTP
loader and draft changes), bench mode, 3 repetitions after a warm-up. Reference: llama.cpp a105b192
(`llama-speculative-simple --spec-type draft-mtp`, `llama-completion` for plain), same files and prompt text.
Config: `configs/qwen4-35b.toml` with `spec_type = "draft-mtp"`, `spec_draft_model`, `spec_draft_n_max`.

Decode tok/s:

| prompt | engine | plain | MTP n=1 | MTP n=2 | MTP n=3 |
|---|---|---|---|---|---|
| 19 tokens, context 4096 | ZeroMoE | 120.9 | 150.7 (90% accepted) | 146.0 (62%) | 138.9 (49%) |
| | llama.cpp | 124.6 | 153.3 (84%) | 157.5 (63%) | 141.0 |
| 5116 tokens, context 8192 | ZeroMoE | 119.4 | 138.8 (82%) | 132.8 (48%) | 110.2 (36%) |
| | llama.cpp | 120.3 | 138.4 (86%) | 141.6 (63%) | - |

Time to first token with MTP is worse: 43 -> 305 ms on the short prompt (the draft graph and its 1.3 GB of weights are
set up per request) and 1.36 -> 3.74 s on the long one (draft prompt catch-up). `graph_mtp_prompt_window = 512` gives
2.25 s at 136.7 tok/s, 64 gives 1.82 s at 131.6 tok/s.

Limits: the 4-token verify pass is not bit-identical to one-token decode (5 of 200 greedy picks differed from plain on
one prompt, by at most 0.39 logits; same routes, no growth after rollbacks). The draft block is a sparse-attention layer
and runs dense, so past 2,048 positions its drafts can differ from llama.cpp's. Not combined with
`qwen4exp_sparse_attention`.


## Qwen4-35B-A3B UD-IQ4_NL prefill at 14.6K tokens, RTX 3090 (2026-12-06)

`configs/qwen4-35b.toml` (dense attention), `-c 16896`, `bench/prompts/long_context/p16k_s1.txt` = 14,577 tokens, 8 generated
tokens, one warm-up then two repetitions, governor `performance`, quiet box (GPU-fbddd113). Binary `build_qsa/zeromoe`,
branch `feat/qwen4-35b` (HEAD 76e811ae). Prefill from `[PREFILL-DONE]`:

| prefill batch (`-ub`) | tok/s (warm-up, rep 1, rep 2) |
|---|---|
| default (whole prompt in one graph) | 3,979 / **4,195 / 4,210** |
| 4096 | 3,912 / 4,114 / 4,138 |
| 2048 | 3,406 / 3,543 / 3,538 |
| 1024 | 2,619 / 2,678 / 2,652 |
| 512 | 1,807 / 1,835 / 1,838 |

The default is best, so no config change. This replaces the 3,575 tok/s quoted in the goal note (an older build): llama.cpp's
4,080 on this card is now beaten by about 3%, and the Strata community figure (4,415) is within 5%. The prompt is 14,577
tokens here, not the 16K of the Basalt 5090 row, so depth is not matched to Basalt's number.

## Qwen4-35B-A3B decode against Basalt 0.7.0 (2026-12-07)

Basalt v0.7.0 Linux x64 and the official Qwen4 NVFP4 pack ran on the RTX 5060 Ti at 180 W. ZeroMoE used the same 5060 Ti,
the UD-IQ4_NL target and the Q8_0 MTP block. The exact Basalt `conv.ids` fixture is 38 tokens; ZeroMoE's Qwen4 chat
renderer with thinking off produced the same prompt. Both used context 8192, temperature 0.6, top-p 0.95, top-k 20,
and up to 1200 output tokens. The target weights differ (NVFP4 versus UD-IQ4_NL), and ZeroMoE uses a DDR-backed graph
hotset, so call this a same-card/workload comparison, not identical model files.

| Engine / mode | Decode tok/s | Acceptance / output per pass | Pass timing |
|---|---:|---:|---:|
| Basalt plain (`--spec 0`), 3 reps | **101.407 ± 0.931** | - | 9.61–9.96 ms/token |
| Basalt DFlash 2, 3 reps | **165.731 ± 8.260** | 65.329% mean; 2.383 tokens/window | 15.16–15.82 ms/window |
| ZeroMoE plain, 3 independent one-request processes | **56.94 ± 0.54** | - | 17.77 ms median step |
| ZeroMoE graph-native MTP n=1, 3 reps | **64.16** (63.85–64.16) | 83.8%; 1.84 tokens/cycle | p50 23.95 ms; p95 32.45 ms |

The ZeroMoE 5060 Ti runs used a 7 GiB per-expert graph hotset across 40 layers, with all experts preloaded in RAM. The
4,223-expert set covered 98.16% of a 200-token route survey; actual late decode miss fractions were about 7–8%.
Basalt held 11.7 GiB of experts in VRAM and 5.2 GiB in pinned RAM in plain mode; with DFlash 2 it held 9.3 GiB in VRAM
and 7.6 GiB in RAM. Basalt's expert-cache hits were 98.5–99.2% plain and 95.9–96.9% with DFlash 2.

### Target-step breakdown

The plain target path is already slower in ZeroMoE. On the 5060 Ti its per-layer host timing, summed over 40 layers,
was 8.61 ms waiting before the fork, 0.72 ms cold-lane CPU work, and 6.79 ms host gap for merge/submission/token
boundary (16.12 ms total; the request's decode-step median was 17.76 ms). The graph had 5,481 CUDA nodes, 41 CPU nodes
and 81 scheduler transitions. Basalt's one-token plain verify window was about 9.8 ms.

The speculative gap adds to this. ZeroMoE MTP n=1 produces 1.84 output tokens per cycle at about 64 tok/s steady. Basalt
DFlash 2 averages 2.38–2.69 output tokens per window at 15.2–15.8 ms/window and reaches 165.7 tok/s. Its block draft
does more useful work per target verification pass, while its one-token target pass is also faster.

ZeroMoE's 38-token prefill on the 5060 Ti took 2.97 s (12.8 tok/s): the planner capped the static expert hotset to
zero during prefill to keep a 1.70 GiB workspace, then rebuilt the 7 GiB budget for decode. This is a short-prompt
TTFT result, not a long-prefill baseline. On the 3090, the prior 14,577-token Qwen4 prefill result remains 4,195–4,210
tok/s against llama.cpp's 4,080 and the report-only Strata 4,415.

The multi-request plain 5060 run aborted on request 2 during retained-prefill graph reuse (`ggml_backend.cpp:355`,
`GGML_ASSERT(buffer)`). Three separate single-request processes were consistent at 56.33, 57.12 and 57.37 tok/s;
the three-request MTP run completed at 63.85–64.16 tok/s. The graph-reuse assertion remains an open reliability issue.

An alternate placement used 8 complete leading expert layers plus a 3.6 GiB per-expert hotset for the remaining 32
layers (6.85 GiB actual arena, 65 graph transitions instead of 81). On one sampled MTP request it measured 60.52 tok/s
steady, 53.81 wall and 15.47 tok/s prefill, versus 64.16 steady / 57.39 wall / 13.78 prefill for the all-per-expert
7 GiB placement. Reducing split boundaries did not improve decode; do not keep this candidate as the default.

### Sampling path improvement

At temperature 0.6, MTP initially spent 26.29 tok/s on the 3090 because its probability-vector callback computed all
248,320 vocabulary probabilities and fully sorted them for top-p at every target step. Progressive top-p prefix sorting
raised the same configuration to 97.98 tok/s. Adding optional `top_k = 20` raised it to 123.44; sampled plain with
top-k 20 measured 115.96. Default top-k is 0 (off), so existing recipes retain their previous distribution unless
configured. Greedy MTP on the same 3090 fixture measured 147.81 tok/s; compare sampling settings explicitly, since a
direct Basalt greedy one-shot accepted only 2.2% of DFlash proposals while Basalt's standard temperature-0.6 fixture
accepted 62–67%.

### DFlash 2 checkpoint feasibility

Fetched RadixArk's single BF16 Qwen4 DFlash 2 checkpoint (HF revision `cb9d9b2`, 790,326,352 bytes) and config into this
artifact folder. Converted it with the existing `tools/convert_dflash_gguf.py` to a 0.74 GiB BF16 GGUF; 81 tensors
verify, and the converter maps source target-layer IDs `[19,23,27,31,35]` to llama.cpp input taps `[20,24,28,32,36]`.
The Basalt pack metadata stores `[19,23,27,31,35]` and captures the next block's mixed input, which is the corresponding
layer output. The Basalt pack also supplied its 424,224-byte Qwen4 draft-vocabulary section (40,282 base IDs followed
by additional IDs for context rows).

The converted checkpoint loads as `draft-dflash2` in llama.cpp `a105b192` on the ZeroMoE UD-IQ4_NL target, but one
3090 sampled run accepted only 17.95% of proposals and measured 63.93 tok/s. The DFlash 2 card identifies
`RadixArk/Qwen4-35B-A3B-NVFP4` as its target; this is not an apples-to-apples DFlash quality result on the UD-IQ4_NL
target. [Checkpoint card](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).

ZeroMoE's existing `models/deepseek/dspark_draft` loader is DSv4-specific (it requires DSV4 expert and
hyper-connection fields) and cannot load this dense five-layer Qwen4 DFlash 2 model. A new Qwen4 drafter needs target
tap capture, draft KV rings, the 8-row causal block graph, and the selector/head shortlist. The detailed Basalt source
reference used for this feasibility pass is checkout `/home/ray/Projects/basalt` at `6f472f6f50f9b9069889c0cfc3801b6f99ff9031`;
the v0.7.0 Linux binary and official pack are in the artifact directory.

### Source/build state and next work

Uncommitted branch `feat/qwen4-35b`, HEAD `76e811ae`; the current `build_qsa/zeromoe` passes `tools/build_provenance.py
check`. GGML base `8baabd53b77d1c48c6ef8d3b620436292f3f6231`; applied patch-manifest SHA
`7725c8180ff6c6adf15eb45adca6ee5afe182dc4df4233e02b113ec723f85feb`; CUDA targets `86;120a`.

All run configs, commands, prompts/token IDs, raw logs, model/binary hashes, converted draft and source snapshots are in
`build_mtp_results/2026-12-07-qwen4-basalt-vs-zeromoe/`. Next: diagnose/fix retained-prefill graph reuse, reduce the
target's per-token wait and host gap, and implement a Qwen4-specific DFlash 2 block drafter. Current local 5060 Ti results
do not validate the user-reported 5070 Ti peak of 300 tok/s.


### Qwen4 MTP depth and GPU expert-residency follow-up (2026-12-07)

On the 3090, the sampled Q8_0 MTP checkpoint was fastest at draft depth 1: 123.44 tok/s median. Depth 2 fell to 116.64 and depth 3 to 97.27, as acceptance declined from 82–87% at depth 1 to 59–64% and 43–46%. Longer draft lengths emit more per cycle, but the current recursive one-layer MTP drafter loses too much acceptance and pays for wider target windows.

On the 5060 Ti, keeping MTP on CUDA while increasing the usage-ranked MoE hotset from 7.0 to 8.3 to 9.6 GiB raised median steady MTP decode from 64.16 to 69.89 to 73.58 tok/s; median wall rate rose from 57.39 to 60.85 to 63.07. This shows that additional expert residency helps and does not require CPU MTP. The runtime currently schedules the Qwen4 MTP expert ops and output head on CUDA; no CPU placement mode exists. A clean INFO profile attributed 11.049/19.106 s to the target window graph, 3.342 s to prefix commits, and 2.022 s to draft steps. Prior source instrumentation notes the CPU vocabulary head alone took about 13.6 ms per draft step. A full CPU drafter therefore looks unlikely to repay its cost with the roughly 5.3% gain measured from an extra 1.3 GiB of hotset.

The local Basalt NVFP4 pack does not run on the 3090 (`main card must be sm_120`); its valid local comparison is on the 5060 Ti. Run artifacts: `build_mtp_results/2026-12-07-qwen4-basalt-vs-zeromoe/`.


### Qwen4 same-card Basalt MTP / DFlash2 vs ZeroMoE MTP (2026-12-07)

Same RTX 5060 Ti, conversation fixture (38 tokens), context 8192, temp 0.6 / top-p 0.95 / top-k 20, int8 KV, up to 1200 output tokens. Basalt target is NVFP4; ZeroMoE target is UD-IQ4_NL, so weight formats and kernel paths differ.

| Engine / drafter | Decode tok/s | Rows/window | Output tokens/window | Target timing |
|---|---:|---:|---:|---:|
| Basalt MTP, 3 reps | 153.20 ± 4.53 | 2.63 | 2.09 | 11.94 ms mix verify; 13.64 ms full window |
| Basalt DFlash2, 3 reps | 165.73 ± 8.26 | 3.38 | 2.56 | 13.20 ms mix verify; 15.42 ms full window |
| ZeroMoE MTP depth 1, promotion off, 3 reps | 78.37 (77.78–79.44) | 2 | 1.85–1.87 | 16.37 ms target graph run; 23.43 ms full speculation/cycle |
| ZeroMoE MTP depth 2, promotion off, 3 reps | 70.99 (64.28–73.87) | 3 | 2.14–2.24 | wider verify was slower overall |

Within Basalt, DFlash2 improves over native MTP by 8.2% on this fixture: it emits more per window, while spending about 11% more time verifying each wider window. The earlier single Nsight DFlash rate of 155.9 tok/s is instrumented; do not compare it with unprofiled MTP. ZeroMoE's clean MTP profile attributes 10.724/15.347 s to target-window graph execution, 2.050 s to drafting, 2.197 s to sampling/driver/other, and 60 ms to prefix commit. Nsight on ZeroMoE MTP windows: 11.38 ms GPU kernels + 1.25 ms copies + 0.80 ms host sync + 0.65 ms other CUDA calls + 1.38 ms host-only work per window. Basalt's MTP verify averages 12.21 ms while processing 2.63 rows; ZeroMoE takes 16.37 ms for two rows. This points to the target graph and surrounding submission path as the larger gap. ZeroMoE's Qwen4 DFlash2 runtime is not implemented, so a DFlash-vs-DFlash ZeroMoE rate is not claimed. Full artifacts: `build_mtp_results/2026-12-07-qwen4-basalt-vs-zeromoe/`.


### Qwen4 extended route histogram / VRAM sweep (2026-12-07)

A plain 1,200-token route survey, accumulated on the previous 200-token histogram, grew observed routes from 5,307 to 8,338 entries (447,360 hits). With MTP depth 1 on CUDA and adaptive promotion off, the same sampled 5060 Ti workload measured 78.37 tok/s at a 9.6 GiB budget, 82.53 at 10.9 GiB (+5.3%), then fell to 66.08 at 12.0 GiB. The 12 GiB run had similar/higher MTP acceptance; the single-run clean profile shows the target graph `run` phase rose from 9.941 s/651 windows (15.27 ms/window) at 10.9 GiB to 13.960 s/665 windows (20.99 ms/window) at 12 GiB, while draft time stayed ~2.05 s/1200. Use 10.9 GiB as the best tested setting, not the highest budget.

Opt-in window markers at 10.9 GiB (S=2, 27 steady samples) split device time into attention 6.58 ms, HC 1.06 ms, MoE 5.91 ms and gap 0.02 ms; attention and MoE are the target kernels to optimize. A speculative router-usage survey crashed during graph build at `ggml_cpy` (`nelements(a) != nelements(b)`); the equivalent plain route survey succeeded. The MTP + route-tracking shape assertion is an open diagnostic bug. Detailed artifacts are in `build_mtp_results/2026-12-07-qwen4-basalt-vs-zeromoe/`.


### Qwen4 MTP decode thread control (2026-12-07)

At the same 10.9 GiB hotset, promotion-off route file, sampled fixture and MTP depth 1, `qwen4exp_decode_cpu_threads = 6` measured 85.50 tok/s median (84.44–86.65), versus 82.53 (80.35–82.84) with the default 10 decode threads (+3.6%). A clean one-run profile reduced target graph run from 9.941 s/651 windows (15.27 ms/window) to 9.307 s/642 windows (14.50 ms/window). Draft time was unchanged at about 2.05 s; other sampling/driver time fell 2.141→1.962 s. The earlier `omp_max_threads=6` trial changed only prefill CPU threads; decode still logged ten threads and did not improve rate. Use `qwen4exp_decode_cpu_threads` to tune graph decode.

`qwen4exp_sparse_attention=true` is currently rejected when Qwen4 graph MTP/windowing is enabled. The 38-token + 1200-output fixture stays below the QSA top-2048 indexer range anyway. Artifacts: `build_mtp_results/2026-12-07-qwen4-basalt-vs-zeromoe/zeromoe-5060-mtp-depth1-hotset10p9-promo-off-decode-threads6*` and `*decode-markers*`.


### Qwen4 native MTP draft-head shortlist (2026-12-07)

At the 10.9 GiB hotset, promotion off and six decode CPU threads, pointing `graph_mtp_draft_vocab` at the Basalt pack's 106,056-ID list improved ZeroMoE MTP from 85.50 tok/s median (full-vocabulary head) to 89.69 (89.29–91.32), +4.9% across three 1200-token repetitions with similar acceptance. The draft graph device allocation fell by 239,003,520 bytes (about 228 MiB). A one-run INFO profile showed draft-step time falling 2.046→1.401 s over 1,237 calls; those profiles generated different continuations, so use them for phase timing only. Combined best measured config is depth1 + promotion off + `qwen4exp_decode_cpu_threads=6` + 10.9 GiB hotset + `graph_mtp_draft_vocab`. It remains well below Basalt native MTP 153.20 tok/s, pointing back to the target graph and kernel path. The matching config/result artifacts are `zeromoe-5060-mtp-depth1-hotset10p9-threads6-draft-vocab*`.


### Qwen4 MTP shortlist sizing (2026-12-07, English conversation fixture)

At fixed 10.9 GiB expert budget, promotion off and six decode threads, scoring only 40,282 base-tier MTP vocabulary rows measured 94.44 tok/s median (92.38–95.17), versus 89.69 (89.29–91.32) with the 106,056-row Basalt list and 85.50 (84.44–86.65) with the full 248,320-row head. Acceptance was 80.7–83.7% for 40K, 83.1–84.5% for 106K and about 83–87% for full. A 20K base prefix fell back to 90.63 tok/s with 73.8–78.2% acceptance. Target verification remains exact, so only speculative efficiency changes. Keep 40K as a fixture-specific candidate; retain 106K for multilingual/general prompts until measured. MTP graph weights with 40K were 980,220,800 bytes. Run artifacts: `zeromoe-5060-mtp-depth1-hotset10p9-threads6-draft-vocab{,40k,20k}*`.

## Qwen4-35B-A3B MTP and DFlash2 against Basalt 0.7.0, matched seeds (2026-12-11)

RTX 5060 Ti (180 W), conv prompt (38 tokens), context 8192, temperature 0.6, top-p 0.95, top-k 20, up to 1,200
tokens, stopping at end-of-turn on both engines (ZeroMoE `--bench-stop-eos`). Seeds 777-780, 3 repetitions each (+1
warm-up for ZeroMoE). Basalt v0.7.0 `basalt-bench -t conv -r 3 --seed N -- --max-context 8192 --kv int8 --ple-io ram
--spec 8 [--drafter mtp]`, NVFP4 pack. ZeroMoE: UD-IQ4_NL, `feat/qwen4-35b` 5251d8e0, binary `build_mtp_mmvq`,
`qwen4exp_decode_cpu_threads = 6`. A seed gives different text in the two engines; averaging over seeds removes text
luck (single seeds move ZeroMoE by up to +/-10%). Basalt samples a new text per repetition; ZeroMoE repeats one per seed.

| Mode | 777 | 778 | 779 | 780 | Mean | vs Basalt |
|---|---:|---:|---:|---:|---:|---:|
| Basalt MTP | 151.0 | 155.9 | 153.9 | 154.0 | **153.7** | |
| ZeroMoE MTP depth 1, head subset (`sampled-mtp1-subset`) | 143.6 | 144.2 | 141.3 | 141.5 | **142.6** | 93% |
| ZeroMoE MTP depth 2, head subset | 136.9 | 140.5 | 142.9 | 138.1 | 139.6 | 91% |
| Basalt DFlash2 | 175.0 | 171.2 | 168.0 | 165.0 | **169.8** | |
| ZeroMoE DFlash2 K=7, `spec_dflash2_gate = 0.38`, expert budget 10.4 GiB | 152.3 | 156.2 | 156.5 | 141.1 | **151.5** | 89% |

Per round: Basalt MTP emits 2.0-2.3 tokens in 13.2-14.2 ms (mean 2.58 rows verified); ZeroMoE MTP depth 1 emits 1.85
tokens in ~13.0 ms. Basalt DFlash2 emits 2.5-3.0 tokens in 15.0-16.8 ms; ZeroMoE DFlash2 2.5-3.0 tokens in ~19 ms.
Full-length runs (`--ignore-eos`) cost ZeroMoE up to 6 tok/s on seeds whose answer ends early.

DFlash2 progression today (sampled, 4-seed mean, full length): 113 (start) -> 127 (taps from the HC-mixed layer input)
-> 137.5 (PLE gather cliff fix + adaptive verify width, gate 0.33) -> 147.7 (sparse sampled judge) -> 149.8 (gate
0.38). Raw logs: `build_mtp_results/2026-12-11-matched/` and `build_mtp_results/2026-12-11-rowcost/`.

Later the same night (same setup, binary rebuilt per row):

| Mode | 777 | 778 | 779 | 780 | Mean | vs Basalt |
|---|---:|---:|---:|---:|---:|---:|
| ZeroMoE DFlash2 K=7 gate 0.38, fecf2b1f (drafter inputs queued on its stream) | 154.5 | 158.1 | 158.9 | 143.0 | **153.6** | 90.5% |
| same, `spec_dflash2_weights = "q4_k"` | 154.9 | 148.0 | 149.9 | 146.5 | 149.8 | |
| same, K=6 (7-row window) | 156.6 | 149.9 | 141.3 | 141.4 | 147.3 | |
| same, K=5 (6-row window) | 143.9 | 147.3 | 147.6 | 147.4 | 146.6 | |

fecf2b1f produced the same text as 5251d8e0 on every seed, so its +2.1 is not text luck. q4_k drafts 0.25 ms faster per
round but emits 2.72 tokens/round against 2.86 for q8_0.

MTP depth 1 stays at 142.6. Its verify round (S=2) is 12.9 ms, of which ~10.2 ms is GPU kernels (Basalt's whole t2
window is 11.8 ms); the rest is the host chain of 40 layer splits (cudaGraphLaunch ~45 us plus an event wait per layer).
Measured and rejected on seed 777 (identical text in every case): `graph_early_ready_prelaunch = true` 12.92 ms (no
change), the same with a host-side gate release 13.03 ms, the opt-in async lane with a device all-hot short-circuit
14.16-22 ms (details in `docs/design/decode-async-cold-expert.md`).

**Cold op split, 8e77b610 (2026-12-12).** The fused CPU cold-expert op chunked gate/up by the 256-value Q8_K block, so
a 512-row expert had 2 work units for 6 threads. With 16-row units it drops from 128 to 81 us per call (bit-identical).

| Mode | 777 | 778 | 779 | 780 | Mean |
|---|---:|---:|---:|---:|---:|
| MTP depth 1, head subset, 8e77b610 | 145.4 | 148.6 | 144.2 | 144.6 | **145.7** (was 142.6) |
| DFlash2 K=7 gate 0.38, 8e77b610 | 154.5 | 152.3 | 161.3 | 140.0 | 152.1 |
| DFlash2, same day, 43966806 (old cold op) | | 148.0 | | 136.7 | |

DFlash2 rounds and acceptance are identical between the two kernels; the same-day A/B is +2.9% (778) and +2.6% (780).
On 2026-12-12 a clean 43966806 build gave 147.1 on seed 778 against 158.1 on 2026-12-10 with the same rounds,
so the box ran slower that day; compare DFlash2 only within one day. Under the same day's conditions the 153.6 row is
about 149, i.e. 8e77b610 is about +2.5% over it.

**Lane host-chain trims (2026-12-12), same day, same text on every seed.**

| Commit | Change | MTP 777 / 778 / 779 / 780 | MTP mean | DFlash2 777 / 778 / 779 / 780 | DFlash2 mean |
|---|---|---|---:|---|---:|
| 8e77b610 | cold op split | 145.4 / 148.6 / 144.2 / 144.6 | 145.7 | 154.5 / 152.3 / 161.3 / 140.0 | 152.1 |
| 6a66a29d | upload only changed cold-output rows, cheap all-hot layers | 146.6 / 149.5 / 145.5 / 145.7 | 146.8 | 155.9 / 153.7 / 163.0 / 141.8 | 153.6 |
| ad893a25 | one export kernel replaces the fork's snapshot + 4 D2H readbacks | 149.1 / 152.5 / 147.8 / 147.9 | 149.3 | 157.5 / 156.4 / 165.7 / 143.9 | 155.9 |
| af9214df | no doorbell kernel on the sync lane (clean HEAD build) | 149.6 / 152.9 / 148.5 / 148.5 | 149.9 | 157.5 / 155.6 / 165.0 / 143.4 | 155.4 |
| c1f72e0f | TimedDraft forwards the draft's device top-k support (clean HEAD build) | 152.5 / 155.9 / 150.9 / 151.2 | **152.6** | 157.5 / 155.2 / 165.1 / 143.1 | **155.2** |

c1f72e0f: one of the three sampling calls per MTP window (the draft's q draw / batched catch-up row) had no support
list because the profiling wrapper TimedDraft did not override `last_support()`, so it partial-sorted all 248K logits
(0.24 ms) instead of the 20 device top-k ids (0.003 ms). DFlash2 does not go through TimedDraft.

The 5060 Ti sits on PCIe 3.0 x8 (~6.3 GB/s measured), so the full 128 KB cold-output upload cost 21 us per layer.
Rejected: uploading the cold rows on the producer stream instead of the lane's output stream (148.75 vs 149.21),
MTP depth 2 (135.9 / 145.9 on 777 / 778), expert VRAM budget 12.0 / 12.5 GiB (124.0 / 120.0: the decode arena
shrinks), 8-11 cold-op threads (6 stays best), MADV_COLLAPSE on the CPU expert planes (no change).

Single-graph window with a device cold-expert handoff (`graph_early_ready_device_handoff`, uncommitted, patch in the
handoff directory): 2 splits per window instead of 82, identical text, but 141.4 tok/s over the 4 seeds against 145.7
for the split lane. The GPU waits ~1.8 ms per window in the lane-wait kernels, and the one-graph launch costs ~0.3 ms.

## Qwen4-35B-A3B after rebasing onto master 68899447 (2026-12-12)

Branch `merge/qwen4-35b` (rebased, experiment toggles removed). RTX 5060 Ti, UD-IQ4_NL, `bench/qwen4/conv-user.txt`,
600 tokens, `--bench-stop-eos`, 2 reps + 1 warm-up, seeds 777-780. ggml `build_ggml_merge`: 8baabd53b (ggml 0.27.0)
plus the full `patches/ggml` series through 0046.

| Build | MTP 777 / 778 / 779 / 780 | MTP mean | DFlash2 777 / 778 / 779 / 780 | DFlash2 mean |
|---|---|---:|---|---:|
| pre-rebase, `build_ggml_mmvq` (hand-edited, see below) | 152.2 / 155.8 / 151.0 / 151.3 | 152.6 | 158.8 / 156.5 / 165.3 / 144.1 | 156.2 |
| rebased, series through 0045 (no 2-warp change) | 151.6 / 143.9 / 147.0 / 149.2 | 147.9 | 155.2 / 147.7 / 140.7 / 140.6 | 146.0 |
| rebased, series through **0046** | 152.2 / 155.4 / 150.8 / 150.8 | **152.3** | 158.4 / 156.1 / 165.2 / 143.8 | **155.9** |

The pre-rebase and 0046 rows produce identical text on all 8 runs (seed 777 MTP: 6c9fa645).

**Where the drop came from.** The ggml in `build_ggml_mmvq`, used for every Qwen4 number since 2026-12-09, had been
hand-edited outside `patches/ggml`. The edit that matters gives 2-4 column quantized mat-vecs two warps instead of four
(`calc_nwarps`, generic NVIDIA table). Those are the verify windows. A clean build from the patch series lost it. That
cost 3% on MTP and 6% on DFlash2, and changed the text, because the cross-warp reduction order differs.

It is now patch 0046. Master's 0038-0043 (Inkling) do not affect Qwen4: every shared-path change in them is gated on
the Inkling mask descriptor or matches op patterns Qwen4 does not produce.

The same build carried edits that are not ported, either because they had no effect or because they sit behind
off-by-default switches:
- `__launch_bounds__(..., 2)` on the MMVQ kernel: measured, no effect.
- `ZEROMOE_MMVQ_WIDE` (wide MMVQ kernel).
- `ZEROMOE_HC_BLOCKIDX` (HC block-index kernels).
- `ZEROMOE_SCHED_TIMING` (scheduler split timing).

**0046 changes other models too.** Every model's 2-4 column quantized mat-vecs on NVIDIA round differently than
upstream; examples are the GLM NextN verify and the DSpark verify. Their frozen text baselines may shift, and their
verify speed was not re-measured.

Test 35 (Qwen4Exp shared-expert GGML runner vs CPU oracle, synthetic F32) fails at rel=0.001 > 1e-3. Master's own
source fails it identically with this ggml, and it also fails with ggml-cuda fusion disabled, so this branch did not
cause it.

## Qwen4-35B-A3B after the ggml 1.2.0 port (2026-12-12)

Code: c6b7c3dc (patch series ported to llama.cpp a48159cd9, ggml 1.2.0; 7 patches retired to `patches/obsolete`). ggml built
by `scripts/build_ggml.sh` for `86;120a`. Same setup as the section above: RTX 5060 Ti, Qwen4-35B-A3B UD-IQ4_NL + draft
`mtp-Qwen4-35B-A3B-Q8_0.gguf`, `bench/qwen4/conv-user.txt` (38 prompt tokens), 600 tokens, `--bench-stop-eos`, 2 reps +
1 warm-up, seeds 777-780, configs in `build_mtp_results/2026-12-11-rowcost/` (MTP depth 1 head subset; DFlash2 K=7 adaptive).

| ggml | MTP 777 / 778 / 779 / 780 | MTP mean | DFlash2 777 / 778 / 779 / 780 | DFlash2 mean |
|---|---|---:|---|---:|
| 0.27.0 + series through 0046 (section above) | 152.2 / 155.4 / 150.8 / 150.8 | 152.3 | 158.4 / 156.1 / 165.2 / 143.8 | 155.9 |
| **1.2.0** + ported series | 151.7 / 153.7 / 145.2 / 147.7 | **149.6** | 155.7 / 150.5 / 149.3 / 157.1 | **153.2** |

**The text changes from the first token (greedy too), so the rows above are not a matched A/B** and the -1.8% / -1.7% gap
is not attributed. New reference text md5 (first 8 hex of the generated-token file): MTP cfd71e58 1456c1f4 627ebffa
040f706d; DFlash2 903739e7 4fe83cf4 6840b20e 858a7396. The 0.27.0 hashes (seed 777 MTP 6c9fa645) no longer apply.

**Cause of the text change: an upstream accuracy fix.** llama.cpp `8fc037672` (#31247) computes the CUDA MMQ Q8_1
correction sum from the quantized values. Q4_K/Q5_K batched MMQ (2+ rows) was 2.4x less accurate before it
(standalone Q5_K K=256, 38 rows vs float64: 1.32e-2 -> 5.5e-3 rel. RMS). Qwen4's prefill runs on the Q5_K dense arena
(`graph_dense_requant`), so on 0.27.0 the layer-0 hyper-connection output in prefill was 13-15% off a float64 reference;
on 1.2.0 it is 0.6-2.9% (decode, identical in both, 3.1%). Reverting only that change in a 1.2.0 tree makes layer 0
bit-identical to 0.27.0. Teacher-forced NLL scored on the 0.27.0 text favours 0.27.0 (0.424 vs 0.449 over 300 steps) and
scored on the 1.2.0 text the gap shrinks (0.386 vs 0.397); the remaining spread is the same size as forcing cuBLAS F32
compute, i.e. rounding noise. Details: `docs/build-ggml.md`, "Qwen4 output change on 1.2.0".

Not re-measured on 1.2.0: Inkling 2, GLM-5.3 / Flash, MiMo, Ling (DeepSeek-V4.1: re-measured 2026-12-13, unchanged). Any of their frozen text baselines that
use Q4_K/Q5_K weights in a batched CUDA matmul (prefill, verify windows) may shift for the same reason.

## Inkling 2 DSpark: our own draft vocabulary, now the default (2026-12-13, RTX 5060 Ti)

`configs/spec/inkling2_draft_vocab.txt`: 32,768 ids, the 60 control tokens first, then by token frequency in source
code (90 MB, weight 0.4), technical docs (34 MB, 0.3) and WikiText-2 prose (13 MB, 0.3), tokenized with the GGUF's
own BPE and ZeroMoE's inkling2 pre-tokenizer regex. 79% of its ids are in Basalt's list. Used when
`dspark_draft_vocab` is unset (`"none"` scores every token). Inkling 2 Loop + DSpark Q8_0 draft, RTX 5060 Ti only,
greedy, 1,200 tokens, binary `bba08f27`, two runs per cell, adaptive DSpark (text is not run-to-run stable; speed only):

| draft vocabulary | conversation tok/s (accepted) | prose tok/s (accepted) |
|---|---|---|
| none (full head) | 79.97 / 77.94 (61.5 / 57.4%) | 70.57 / 70.78 (35.0 / 37.7%) |
| Basalt's list (not in the repo) | 90.96 / 89.45 (57.0 / 53.2%) | 74.37 / 74.33 (42.2 / 42.2%) |
| **ours** | **89.71 / 92.18** (59.6 / 55.9%) | 73.33 / 71.90 (37.9 / 31.7%) |
| ours as the default (no config key) | 88.77 (58.7%) | 73.01 (34.2%) |

Conversation +14% over the full head, matching Basalt's list; prose +3% (Basalt +5%). The prose gap is probably the
corpus: no chat-style text. Plain decode on the same card is about 74.7 tok/s.

Chat-weighted variant (rejected, 2026-12-13): adding 20k tokens of Inkling's own replies to 60 unrelated chat prompts as a
fourth class (weights code 0.35, docs 0.2, wiki 0.2, chat 0.25) gave conversation 85.66 / 88.71 vs the shipped list's
88.46 / 88.50 and prose 71.84 / 71.83 vs 72.39 / 71.87. Too little chat text to move the ranking; shipped list kept.

## DeepSeek V4.1 GSQ-RCO on one host, held-out prompts (2026-12-13)

`DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS` (5 shards, USB SSD) + Engram IQ4_NL, RTX 3090 + RTX 5060 Ti, `host_ram_gb` 118
(110 GiB), every expert resident (DDR 11,794-11,806 + VRAM 3,554-3,566 of 15,360; 0 disk reads). Same three held-out
prompts and forced tokens as the UD rows (384/384 tokens identical), binary `c90a45a9`, `[REQUEST-DECODE-WALL]` rates:

| profile | decode per prompt | all three | prefill | per decode token |
|---|---|---|---|---|
| `deepseek_v41_iq2xxs_fullres_dual_gpu.toml` (`h2d`, no CPU lane) | 12.66 / 14.21 / 12.12 | 12.9 | 95.0 / 94.9 / 94.2 | 592 MB uploads, 0 CPU experts |
| same + `split`, `graph_cache_moe_cpu_cold_decode = true` | 13.61 / 14.71 / 14.88 | **14.4** | **10.2 / 8.2 / 6.0** | 284 MB uploads, 39.2 CPU experts |
| UD-IQ2_XXS, tuned generic config (for reference) | | 13.38 | 62-81 | 381 MB uploads, 46.5 CPU experts, 4.7 SSD reads |

The CPU lane makes GSQ-RCO decode 7.5% faster than UD, but without `deepseek_prefill_expert_rounds` prefill also sends
every non-VRAM expert to the CPU (98 s of CPU expert time per request). Not yet measured: the same profile with
`deepseek_prefill_expert_rounds = 7`, `deepseek_prefill_helper_slots = 18` (UD's prefill settings).

Inkling DSpark per-width cost (2026-12-13, RTX 5060 Ti, new `rows used` fields: tokens and ms per round). Prose:
plain steps inside the DSpark loop 13.91 ms (pure plain decode 13.38 ms mean), 3-row rounds 12.65 ms/token (pay),
8-row rounds 15.58 ms/token (lose; 26 per request). Conversation plain steps 14.42 ms, 4-row rounds 9.8 ms/token.
The extra ~0.5-1.0 ms per plain step is the per-step draft inject (taps D2H + one inject graph). Tried and rejected:
queueing plain steps' taps and injecting them in one batch before the next draft. Prose plain steps fell to 13.5 ms,
but conversation acceptance dropped from 57-59% to 48-51% (85.7 / 82.4 tok/s vs 88.4): the batched inject graph's
rounding changes the draft's context. Restoring per-step inject returned 58.7% / 88.5 tok/s (two identical runs).

### GSQ-RCO single host: CPU lane, prefill rounds, dynamic slots (2026-12-13, now the profile and defaults, `a73d9a03`)

Same model, hardware, held-out prompts and forced tokens as the table above (384/384 identical in every row). Each row
adds one change to the one above it:

| change | decode per prompt | all three | prefill | uploads / CPU experts per token |
|---|---|---|---|---|
| `split` + CPU lane | 13.61 / 14.71 / 14.88 | 14.4 | 6-10 | 284 MB / 39.2 |
| + `deepseek_prefill_expert_rounds = 7`, `deepseek_prefill_helper_slots = 18` | 16.03 / 17.06 / 14.80 | 15.9 | 78-84 | 287 MB / 39.3 |
| + 1,600 pins / floor 40 / `move_on_promotion = false` | 16.05 / 16.95 / 14.82 | 15.9 | 78-84 | no effect: full residency fixes VRAM placement |
| + pins from a 30-prompt survey (instead of the request's own) | 16.57 / 15.89 / 15.05 | 15.8 | 77-84 | no effect, same reason |
| `full_moe_vram_dynamic_slots` 160 -> 480 | 17.59 / 18.76 / 16.13 | 17.4 | 84-90 | 217 MB / 35.9 |
| 160 -> 800, `full_moe_host_headroom_gb` 5 -> 2.5 | 18.05 / 19.57 / 16.60 | 18.0 | 88-96 | 190 MB / 34.6 |
| repo profile `deepseek_v41_iq2xxs_fullres_dual_gpu.toml` at `a73d9a03` (defaults) | 18.02 / 19.54 / 16.60 | **17.97** | 88-96 | 190 MB / 34.5 |

1,000 and 2,000 dynamic slots do not fit at 110 GiB: each dynamic slot moves a resident expert from VRAM to DDR, and the
full-residency DDR complement plus headroom then exceeds the budget (startup stops with a logged reason). 18.0 tok/s is
+34% over UD-IQ2_XXS (13.38) on the same prompts. In-sample reference (the 959-token benchmark prompt the pin file was
surveyed from, 64 greedy tokens): old profile 32.46 / 32.51 tok/s (first-to-last 32.00 / 32.05, the recorded value);
`split` + prefill rounds 33.22 / 34.21; prefill 105 vs 85 tok/s there.

DeepSeek defaults from `a73d9a03`: `deepseek_v41_decode_moe_strategy = "auto"` (split when
`graph_cache_moe_cpu_cold_decode` is on, else h2d), `deepseek_prefill_expert_rounds = 7`,
`deepseek_prefill_helper_slots = 18`. The older bench and cluster profiles keep their measured values explicitly.

### Qwen 3.8 Flash: `graph_early_ready_skip_all_hot` re-measured and rejected (2026-12-13, `463df06d` source)

UD-IQ3_XXS, RTX 3090 (experts) + RTX 5060 Ti present, 6 prompts x 128 greedy tokens, `--threads 10`. Mean decode tok/s over the
six prompts, quiet box (load < 8):

| rep | plain off / on | MTP n_max 3 off / on |
|---|---|---|
| 3 | 44.05 / 44.29 | 50.94 / 50.94 |
| 4 | 44.22 / 44.08 | 50.97 / 51.06 |

Text identical off vs on in every quiet rep. Only ~16 lane steps per request are all-hot with the 8,284-expert pool, so
the skip has nothing to save; the +1-1.5% of 2026-11-08 (UD-Q2_0, 12,000 pool) does not carry over. Default stays off.
A first rep showed +2% only because the baseline run was slow; a rep disturbed by a parallel build is discarded.
Current Qwen baselines on this box: plain 44.0-44.2, MTP 50.9-51.1 tok/s.

### GLM-5.3 Flash MTP: CPU/GPU-assist cost during verify steps, rejected (2026-12-13, `c4fe7414`)

AJ-IQ2_XXS, RTX 3090 + RTX 5060 Ti (draft on the 5060 Ti, draft experts on the CPU), MTP n_max 2, 6 prompts x 96
tokens. Verify cost per 3-row check step, requests 2-6 (independent of acceptance, which moves with the text):

| `graph_assist_cost_us` | ms per check step | decode tok/s, requests 2-6 |
|---|---|---|
| 417,600,980 (default) | 120.8 / 120.9 (repeat, identical text) | 18.18 / 18.18 |
| 500,600,980 | 119.3 | 18.32 |
| 600,600,980 | 120.9 | 18.30 |

Within ~1%: the split is not what limits verify. Plain steps cost 60 ms; a 3-row check costs ~2 plain steps because the
rows route to mostly different experts and 58% of GLM's routed experts run on the CPU from DDR (CPU-lane compute
4.4 -> 11.4 ms per step). Changing the cost also changes the text (CPU Q8_K vs GPU Q8_1 rounding), so tok/s differences
between costs mostly track per-prompt acceptance.

### Qwen 3.8 Flash MTP: background draft build (late draft start), rejected (2026-12-13, on `a821c3ab`, not committed)

Every greedy MTP request builds the 1.89 GB draft after prefill (~188 ms upload, inside REQUEST-DECODE-WALL). Tried: build
it in a `std::async` after the target decode graph is admitted, and let the shared loop start with the draft paused
(one-token rounds keep the target's wide rows; the draft catches up through the pause/resume path once ready; unit test
for greedy equality and row pairing passed). UD-IQ3_XXS, RTX 3090, MTP n_max 3, 6 prompts x 128 tokens, 2 reps:

| build | decode tok/s, requests 2-6 | late rounds per request |
|---|---|---|
| synchronous (current) | 51.10 / 51.48 | - |
| background | 47.38 / 48.22 | 1-2 |

Only 1-2 rounds fit in the build window: the build competes with them (GPU upload, a host core), so at most 1-2 tokens
are recovered (~1%). A late start also moves tokens to other verify-window rows, whose rounding differs, so the text
and per-prompt acceptance changed (prompt 3: 53 -> 37 tok/s); the free-running rates above are not a cost comparison,
but nothing suggests a gain worth keeping. Reverted; GLM keeps its draft between requests instead (its 0.7 GB draft
leaves room; Qwen's would cost the next prefill ~1.7 GiB of workspace).

### GLM-5.3 Flash plain decode: CPU profile (2026-12-13, `b12e13a0`)

AJ-IQ2_XXS, RTX 3090 + RTX 5060 Ti, Xeon W-2235 (6 cores, 4-channel DDR4-2933), `--threads 10`, 6 prompts x 96 tokens,
`perf record -F 299` (decode 16.3-17.5 tok/s under perf). Decode-portion CPU samples: libgomp spin-wait 52%,
`ggml_vec_dot_iq2_xxs_q8_K` 36.7% + `iq2_s` 3.1%, libcuda 4%. Expert kernels take ~22 ms of wall time per token
(about 220 ms of thread time over 10 threads) for ~1.36 GB of expert weights (194 CPU experts x 7.0 MB), i.e. ~62 GB/s
against ~75-80 GB/s practical (93.9 theoretical) for this memory. A perfect CPU kernel would save at most ~4-5 ms of
the 57 ms step (<8%); the rest of the CPU time is threads waiting on per-layer GPU work. Both GPUs are full of experts
(3090 2,275, 5060 Ti 2,339 = 38% of 12,096; 40% of routed traffic). GLM decode gains on this box need fewer expert
bytes (a smaller expert quant) or more VRAM; MTP verify scales the CPU bytes with the rows. The 462 startup
`[MOE-VRAM] evict_lru found NO victim` errors are a VRAM-unpinned pin tier asking for slots the full pinned set
already uses (harmless noise).

### Qwen 3.8 Flash plain decode: GPU timeline per token (2026-12-14, `63f98edc`)

UD-IQ3_XXS, RTX 3090 (experts) + RTX 5060 Ti present, `--threads 10`, 2 prompts x 128 tokens, nsys
`--cuda-graph-trace=node` (decode 32.3 tok/s under tracing vs ~44 without; host times are inflated, kernel and copy
times are not). Second request, per decode token, GPU 0 kernels + copies:

| | ms/token |
|---|---|
| GPU 0 busy | 15.50 |
| GPU 0 idle while the CPU step runs (cold experts, after the router result) | 5.49 |
| GPU 0 idle otherwise (launch, host, sync; inflated by tracing) | 9.33 |

Against the untraced ~22.7 ms/token: ~15.5 GPU work + ~5.5 waiting on the CPU experts leaves only ~1.7 ms of host/launch
idle. Hiding launches or submitting from another thread (the "per-layer host overhead" redesign) can win at most
~2 ms/token (~7-9%), consistent with the November launch-ahead result. The larger lever is the ~5.5 ms/token the GPU
waits for the CPU experts (fewer CPU experts or a faster CPU expert path), and the 15.5 ms of GPU work itself.

### Qwen 3.8 Flash plain decode: CPU profile (2026-12-14, `5dfb5734`)

UD-IQ3_XXS (2.05 MB per expert, 8,703 of 24,576 experts in VRAM), RTX 3090, Xeon W-2235, `--threads 10`, 6 prompts x 128
tokens, `perf record -F 499` (41.3-44.8 tok/s under perf; 21.1 ms per decode token). Samples inside the decode windows,
per token: expert dot kernels (`iq4_nl` 8.7%, `iq2_s` 6.9%, `iq3_xxs` 6.2% of all samples) 34.3 ms of thread time,
about 3.4 ms of wall time on 10 threads; `quantize_row_q8_K_ref` 1.4 ms of thread time; libgomp spin ~55% of samples.
37% of the 48 lane steps per token are all-hot; the rest carry ~1-2 CPU experts each (~40-60 per token, ~80-120 MB).
That is ~25-35 GB/s inside the kernels and ~13-19 GB/s over the whole 6.4 ms CPU step, far below the ~75-80 GB/s this
memory delivers (GLM's CPU experts reach ~62 GB/s). Unlike GLM, Qwen's CPU step is per-layer latency-bound (a 2-4 MB
job split over 10 threads, plus fork/barrier, activation quantization and the result upload), not bandwidth-bound.
With the GPU idle ~5.5 ms/token waiting on it, halving the per-layer CPU step would be worth roughly 2.5-3 ms/token
(~12%, estimate). Next measurement: a per-call breakdown of the lane CPU step (quantize, kernels, barrier, upload).

Per-call timing of the lane's CPU graph (temporary timers, since removed; 2 prompts x 128 tokens, second request,
45.4 tok/s): 48 lane calls per token, 54.3 CPU experts (111 MB), 5.49 ms of CPU graph per token. A call costs
~40 us plus ~78 us per CPU expert (1 expert 116 us, 2: 196, 3: 271, 4: 348; all-hot calls 7 us). So per-call overhead
is only ~1.1 ms/token; ~4.2 ms is the per-expert cost, which runs at ~26 GB/s (2.05 MB per 78 us), about a third of
what GLM's CPU experts reach. The difference: GLM's calls hold many experts, Qwen's hold 1-2, so ggml splits one small
expert's three matmuls over 10 threads with a barrier after each (libgomp spin ~55% of samples). Lever to test: the CPU
`mul_mat_id` rate for 1-2 experts per call at 10 threads (gate/up/down as one parallel pass, or fewer threads per op).

Standalone ggml CPU benchmark of one Qwen expert FFN (2026-12-14; gate/up 2560x640 IQ3_XXS or IQ2_S, down 640x2560
IQ4_NL, 1 token, 128 experts so weights stream from DDR; the prebuilt ggml the engine links). Per expert:

| gate/up type | k experts per call | 3 threads | 6 threads | 10 threads |
|---|---|---|---|---|
| IQ3_XXS | 1 | 192 us | 113 us | 113 us |
| IQ3_XXS | 4 | 178 us | 94 us (23 GB/s) | 94 us |
| IQ2_S | 1 | 163 us | 97 us | 104 us |
| IQ2_S | 4 | 150 us | 81 us (24 GB/s) | 83 us |

Per op at k=4: IQ3_XXS gate 31 us/expert (20 GB/s), IQ2_S gate 25 us (21 GB/s), IQ4_NL down 24-28 us (34-39 GB/s).
Time scales with physical cores (6) and not with hyperthreads, and more experts per call barely helps: the lane step is
bound by the IQ3_XXS/IQ2_S dot-product kernels (~3.5 GB/s per core), not by thread sync or DDR. These kernels
already carry our AVX-512 patches (0017 IQ3_XXS, 0037 IQ2_S), so a new kernel is not a cheap lever; the remaining one
is a CPU-faster quant (e.g. Q2_0 with the VNNI kernel, patches 0001/0016) for the CPU-resident experts (new GGUF).

### DeepSeek V4.1 Flash two-host: single-host defaults A/B (2026-12-14, `ccf3a9cc`)

GSQ-RCO IQ2_XXS + Engram IQ4_NL; host A RTX 3090 + RTX 5060 Ti (layers 0-19, Xeon W-2235), host B RTX 3090 + RTX 2080 Ti
(layers 20-39, Xeon W-2255), 10 GbE; one binary built for sm_75/86/120a and copied to host B. `best_*` configs, warm runs.

| run | h2d, no prefill rounds (best_* configs) | auto/split CPU lane + 7 prefill rounds + 18 helpers |
|---|---|---|
| plain decode, long document, 1,536 forced tokens | **29.7 tok/s** (A 14.28 + B 18.87 + link 0.54 ms) | 25.0 (A 16.75 + B 22.76 + link 0.56 ms) |
| prefill, 1,338 tokens | **166.3 tok/s** | 123.0 |
| pipelined DSpark, benchmark prompt, 512 tokens | **41.1 tok/s** (74.2% hits) | 33.1 (78.9% hits) |

The single-host defaults lose on two hosts: each host keeps all its experts in RAM and its 800 dynamic VRAM slots cover 20
layers, so uploaded misses are reused (host A 13,211 swap-ins vs 9,304 with the lane), while the CPU lane recomputes
them every token on cores shared with attention and network threads. The two-host configs keep h2d (commented there).
First runs after a cold start were lower (plain 28.4, DSpark 36.9). Host A's RTX 5060 Ti during DSpark decode: 9,780 MiB
before the 4.93 GB draft, 15,054 of 16,311 MiB with it (~1.2 GB margin, not over-reserved); plain leaves ~6.5 GB unused.

## DeepSeek V4.1 size-class VRAM cache, merged small classes, and wait clock warm-up (2026-12-16)

Committed source: worktree `/home/ray/Projects/ZeroMoE/.worktrees/dsv41-two-host`, branch `perf/dsv41-two-host`,
commit **`efdb52b644f886411fb007ce6a42d0202219bde6`** (clean; no dirty files in build paths; merged into
`master` by `757ddfa9`, with docs-only `44c49b22` added on top and identical build-path tree).
Measured binary: **`c1e10146079fde98777dccaa122c52dc6b2720ab715b567709b6f3a96c135b04`**
(`build_bins/zeromoe-c1e10146`, provenance PASS both hosts, GGML base `a48159cd9903ccaaa585f393ec086a0a921d89b5`,
patch manifest `7a12199a5152047caca91cb7ff206c34e492e35f9863bd206bc0e194d0675905`, `libggml-base` `8d2a9e7f…`).
(The docs/design guide added after this commit is docs-only outside build paths.)
Hosts: A RTX 3090 + RTX 5060 Ti, B RTX 3090 + RTX 2080 Ti, split 20; CPU governors `performance` on both.
Model: DeepSeek-V4.1-Flash-1017 GSQ-RCO IQ2_XXS + Engram IQ4_NL (`best_a_plain`/`best_b` configs, 1100 dynamic
slots, rounds 7, helper 0, `deepseek_miss_upload_device = 0`); host A reads local NVMe copy, host B its local copy.
Long workload: 1,338 prompt tokens, 1,536 forced decode tokens. Runs are under
`build_mtp_results/2026-11-23-dsv41-rdma-overlap/`.

### Size-class layout / merge decision

- `deepseek_size_class_merge_min_layers` defaults to **2**: only single-layer classes merge, with a 10% group
  padding cap; each merged pool stride is the row-alignment LCM of all members. Per-host stride padding is logged:
  GSQ A 0 B, B 122,757,120 B (0.176% of B's per-layer expert bytes); UD A and B 0 B.
- Threshold trials on GSQ (all with 1100 slots):
  - threshold 4: padding A 5.16% / B 5.63%; pins 2906 / 1899; deferrals A 0 / B 0-1; prefill 167.5-168.7, decode 31.7-31.8
  - threshold 3: padding A 5.16% / B 1.63%; pins 2906 / 2017; deferrals A 0 / B 192; prefill 169.2, decode 32.2
  - threshold 2 (adopted): padding A 0% / B 0.18%; pins A 3113 / B 2062; deferrals A 250 / B 417; prefill 168.8, decode 32.7
- Deferrals were not the prefill bottleneck (threshold 2 has the most and the best prefill); single-layer class
  capacity and the idle-GPU wake stall were. The 10% cap keeps UD's single-layer class standalone; without it UD
  merged a 1-layer into a 10-layer class and padding jumped to 9.78% (6.9 GB, pins 2842 -> 2518, decode 25.4).

### Committed-binary results (source `efdb52b6`, binary `c1e10146`)

| Run | Prefill tok/s | Decode tok/s | Notes |
|---|---:|---:|---|
| `dec16-sizeclass-gsq-commit2` | **169.0** | **32.7** | 7918.6 ms; A 13.75 + B 16.29 + link 0.51 ms |
| `dec16-sizeclass-gsq-commit3` | **168.8** | **32.8** | 7927.1 ms; A 13.75 + B 16.24 + link 0.50 ms |
| `dec16-sizeclass-gsq-commit4` | **169.0** | **32.8** | 7919.4 ms; A 13.77 + B 16.28 + link 0.48 ms |
| `dec16-sizeclass-gsq-commit1` (outlier) | 143.8 | 31.2 | Host A compute 4983 ms (normally ~3600); B normal 4014 ms |
| old-layout baseline 3 runs (`dec15-gsq-*long`) | 166.6 median | 31.4 median | prefill 8030.4/8033.5/8031.4 ms; bin `a08a0f2d`/`dfb65537` |
| `dec16-sizeclass-ud-commit1` | **100.9** | **26.0** | UD plain, committed `deepseek41_ud_split20_a_plain/b` configs |
| `dec16-sizeclass-ud-rel-all` | **101.1** | **26.1** | UD full decode release (`dynamic_decode=100000`), no gain |
| `dec16-sizeclass-gsq-dspark1` | — | **40.83** | 512 tokens, 398 hit / 113 miss; 12.73 s wall; old 41.56 (range 37.0-41.6) |
| `dec16-sizeclass-ud-dspark1` | — | **35.15** | 512 tokens, 414 hit / 97 miss; 14.76 s wall; old 33.87 (range 34-35.7) |

- Forced decode output vs old-layout baseline: **1526-1529 / 1537** tokens match (expected expert-layout delta range).
- **Honest wait clock warm-up accounting**: the old shared-pool layout never sent a first slab H2D to the idle secondary
  GPU and had no wake stall. Without the wait warm-up, size-class prefill is about **166 tok/s** (same as old layout);
  the +1.7% prefill improvement above comes from keeping GPUs at working clocks during the master's first-range compute.
  `keep_gpus_warm_while_waiting` now starts only **after `listener.accept` returns when the master connects** and stops
  at the first `on_step`; measured wait is **5.40 s** (log `[GPU] Wait clock keep-warm: 2 GPU(s) active for 5.40 s`),
  not while the server sits idle waiting for a connection (an earlier 217-222 s idle spin was rejected). B layer-20
  upload loop drops from ~107 ms to ~2.2 ms with the warm-up.
- **Cross-model 0047 check**: GLM-5.3-Flash-AJ-IQ2_XXS, single GPU, config
  `glm53flash_AJ_IQ2XXS_wholelayer8_cpu.toml` copy with `moe_cache_gb=12.0`, 23-token prompt, 8 greedy tokens,
  patched libs (`8d2a9e7f…`) vs unpatched `build_master_ggml12` libs (same GGML `a48159cd…`, no hint symbol):
  identical output `DNS: Domain Name System\n\n##`.

### Follow-up design

The UD decode gap is tracked in `docs/design/deepseek41-decode-cache-policy.md` (committed separately): victim ranking
at the current pin budget first, then pin release, validated on held-out prompts toward the 30 tok/s UD target.
Existing shared-pool/layer-local deletion and re-pin/pin-release unification remain follow-up work.

### Decode-cache policy follow-up status (2026-12-16, unmerged)

On the cleanup binary (`44c49b22` / `cc582ae1…`, same build paths as merged `757ddfa9`), the config-only victim-ranking
sweep on UD plain gave: `expert_evict_freq_bonus` 4096 = 26.3 decode / 100.8 prefill; 64 = 26.0 / 100.8; 0 = 26.0 /
100.7 (governors `performance`). The opt-in decode-demand ranking policy was then implemented on unmerged branch commit
`ca5f4e81` (`deepseek_decode_evict_policy` = `current` default / `bounded` / `lru`); candidate timing is pending because
a host reboot reset both CPU governors to `powersave`. The merged master does not include `ca5f4e81`.

## DeepSeek V4.1 UD-IQ1_M single-host prefill at 16K tokens, RTX 3090 + RTX 5060 Ti (2026-12-19)

Model `DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-00005.gguf` (UD-IQ1_M), host A (RTX 3090 24 GB + RTX 5060 Ti 16 GB, PCIe gen 3 x16/x8,
Xeon W-2235, ~125 GiB RAM), prompt-skip closure on, Basalt's 16,384-token community fixture, `--bench-ngen 8`, branch
`perf/dsv41-prefill-closure` at `a1547c7e`. Goal was 1,000 tok/s; **not reached**. Prefill is the engine's `[PREFILL]` line; every row is the full
16K prompt. Config: `single-host-a-res-v3.toml` (3090 `moe_cache_gb = 12.5`, 5060 Ti 14.5), `ZEROMOE_DSV41_PREFILL_ATTN_SUB=2048`,
`ZEROMOE_DSV41_PREFILL_MOE_SUB=2048` (temporary env toggles) for the 8,192-row rows.

| change | 16K prefill | note |
|---|---|---|
| 3,072-row chunks (starting point) | 306.6 tok/s | |
| 6,144-row chunks | 381.2 tok/s | |
| 8,192-row chunks | 442.7 tok/s | |
| + `full_moe_vram_dynamic_slots = 500` | 487.9 tok/s | |
| + `full_moe_vram_dynamic_slots = 700` | **524.3, 524.7 tok/s** | decode 18.5 tok/s; `check_full_graph_moe_run.py --full-fit` PASS; min MemAvailable 6.0 GB |
| 850 / 770 (+ larger VRAM caches) dynamic slots | host OOM kill | 700 is the ceiling at this host RAM |
| ping-pong rounds, helper slots 8 / 60, one 16,384-row chunk | lost / OOM / does not fit | see `build_mtp_results/2026-12-18-dsv41-iq1m-hosta/STATUS.md` |

Parity against the previous binary (`c6deb28e`, 8K prompt, 8 decode steps; llama.cpp cannot load this model on host A): defaults at 3,072 rows are bit-exact
(cosine 1) since `a1547c7e`; 8,192 rows, attention sub-slicing and dynamic slots reorder rounding (cosine 0.98-0.997, top-1 8/8), the same spread the old binary
shows between 2,048 and 3,072 rows. No teacher-forced llama.cpp comparison for this model on host A.

### Dynamic-slot split between the two cards (2026-12-20, `full_moe_vram_dynamic_primary_weight`)

The 16K profile showed the route node stages a layer's misses in the dynamic slots on both cards (layer 10: 87 on the 3090, 100 on the
5060 Ti), and the 5060 Ti chain (upload ~7 GB/s, then expert matmul ~1.9x slower) was the critical path of every heavy layer. The new root key
`full_moe_vram_dynamic_primary_weight` (default 1 = proportional to physical slots, unchanged behaviour) gives the decode/graph GPU a larger share
of the dynamic reserve. Same config as the table above (500 dynamic slots, 8,192-row chunks, `host_ram_gb = 124.5`), 16K prompt:

| weight | 3090 / 5060 Ti dynamic slots | 16K prefill |
|---|---|---|
| 1 | 232 / 268 | 487.6-487.9 tok/s |
| 2 | 316 / 184 | 534.8 |
| **4** | 387 / 113 | **571.4** (562.1 via the config key, `check_full_graph_moe_run.py --full-fit` PASS) |
| 6 | 419 / 81 | 563.1 |
| 16 | 466 / 34 | 546.4 |

Parity vs the previous binary (`c6deb28e`, 8K prompt, 8 decode steps): cosine 0.989-0.997, top-1 8/8, the same rounding-order band as the other variants.
A 700-slot run at weight 4 was killed by the host (exit 137, the known host-RAM edge); use 500 slots with this setting. Goal of 1,000 tok/s still not reached.


### Next-layer prefetch through the post-merge gate (2026-12-20)

The route node's lookahead issued uploads for the next layer only while the current layer's staged experts left dynamic slots free; on 36 of 40
layer-chunks they did not (`prefetched=0`), and the loop stopped at the first failed upload. Now the remaining pilot candidates wait for the
prefetch gate, which runs after the layer's FFN merge, releases that layer's slot holds (the copy streams already wait on the gate event) and then
issues the uploads, so they overlap the next layer's attention. Same config as above (weight 4, 500 dynamic slots, 8,192-row chunks), 16K prompt:
**605.7 tok/s** (was 562-571), demand misses 9,612 -> 4,740, layer-chunks with prefetch 5/40 -> 40/40, `check_full_graph_moe_run.py --full-fit` PASS, decode 18.7 tok/s.
Parity vs `c6deb28e` (8K prompt, 8 steps): cosine 0.984-0.996, top-1 8/8. Goal of 1,000 tok/s still not reached.

### One cross-GPU return per layer in prefill (2026-12-20)

The 16K profile (`p8`) showed each heavy layer returning two [D, S] f32 partial sums from the 5060 Ti to the 3090 through host memory (~25 ms each at
8,192 rows): the first-pass pool branch, then the helper's running sum. The first-pass branch now stays on the 5060 Ti and is added to the helper sum
before the single return; the round nodes still wait for it. 16K prefill **628.9 tok/s** (was 605.7; weight 4, 500 slots, 8,192-row chunks),
`check_full_graph_moe_run.py --full-fit` PASS, decode 18.3 tok/s.
Parity vs `c6deb28e` (8K prompt, 8 steps): 0.968-0.996, top-1 8/8. At 3,072 rows with defaults, where the previous commit was bit-exact (cosine 1), this change gives
0.969-0.996: the difference is only the fp32 summation order of the partial sums (the old binary's own 2,048 vs 3,072 rows spread is 0.990-0.997).
Goal of 1,000 tok/s still not reached.

### 1214 model: host-side gaps, masked-route skip, fused indexer and activation (2026-12-20)

Model `DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00001-of-00005.gguf` (local copy of the 1214 UD-IQ1_M upload) with the **1017** Engram sidecar
`DeepSeek-V4.1-Flash-1017-engram-IQ4_NL.gguf` (test only; the 1214 Engram file was not copied before host B went down). Host A (RTX 3090 +
RTX 5060 Ti, PCIe gen 3), same 16K fixture and env toggles as above, `single-host-a-1214.toml` + `full_moe_vram_dynamic_slots = 500`,
`full_moe_vram_dynamic_primary_weight = 4.0`, `prefill_batch_tokens = 8192`, `graph_engram_cache_mb = 400`. Single runs unless noted;
branch `perf/dsv41-prefill-closure` (temporary timing probes in two WIP commits, to be reverted before merge).

| change (commit) | 16K prefill | note |
|---|---|---|
| baseline `322ae8e4` on the 1214 model | 623.1 tok/s | |
| skip the duplicate Engram row refill, parallel graph-input copy (`cd1ffc61`) | 665.5 | the cached path refilled rows the build had just filled (0.6 s per chunk) |
| read later chunks' Engram rows during chunk 1 (`0707bd2c`) | 670.5 | noise on this fixture (its second half repeats the first); kept for non-repeating prompts |
| skip masked routes in the first expert pass (`9d7ecb6f`) | 697.1 | 8K prompt 603.5 -> 632.1 |
| fused lightning indexer (`GGML_OP_LIGHTNING_INDEXER`) for the block scores (`9c07d905`) | 723.7 | removes the permute copies (`cpy_scalar` 1.47 s); chunk-2 workspace 4.65 -> 4.27 GiB |
| pairwise join of the indexer's chunk masks (`fea64eda`) | 725.1 | exact |
| read only the sliding window's raw KV rows; allocate the layer scratch before the first prompt (`c8f1ef6f`) | 740.4, 740.3, 742.7 | KV state 0.17 -> 0.01 s per chunk; first-prompt scratch 0.25 s out of the request |
| batch the Engram row-cache lookups, gather straight into the graph input (`efc407ec`) | 752.9 | chunk-2 Engram fill 463 -> 151 ms |
| one `SWIGLU_CLAMP` node for the routed clamped activation, 3090 only (`afb3b6fe`) | 760.6 | TTFT 23.1 s, decode 16.3 tok/s, `check_full_graph_moe_run.py --full-fit` PASS, provenance PASS |
| prefill workspace cuts: planned graph-allocator placement (ggml patch 0050), in-place row joins, shared FILL shapes, KV tail outputs (`79c71aa6`..`88829ae1`) | 763.6, 764.4 | speed-neutral; 3090 graph buffer 3.23 -> 2.44 GiB at 8K, 8.67 -> 5.00 GiB at 16K |
| the 3090's copy stream no longer waits for the FFN-input copy to the 5060 Ti (`daf2d968`) | 787.7, 791.6 | 54 route gaps 1.46 -> 0.19 s (the 3090's MoE waited behind the host-staged 160 MiB copy); full-fit PASS, provenance PASS; parity below |

| extra rounds wait only for the 3090's first pass, not the 5060 Ti's (`dd34de32`) | 799.5, 797.6 | the CPU round node no longer synchronizes the helper stream (9-51 ms per layer) |
| the 5060 Ti takes up to half of an extra round (`8a7a7734`, `3be7269a`); helper input only from this layer's copy (`d61f2e5c`) | 801.0, 807.5; clean `1ea05e17`: **802.2, 799.1** | full-fit PASS, provenance PASS; 12/24 helper slots and ping-pong (722.4) re-tested on this basis: no gain |

Prefill numerics on host A (2026-12-20): moving experts between rounds or GPUs changes the fp32 summation order (~1e-5 in a few rows),
and near-tied top-6 routes then flip (layer 1: 7 of 4,096 rows with a different expert set, 6th-place weights within 0.005). The flips
grow through the layers, so decode logits after a placement change differ by cosine 0.97-0.999 (step 2 down to 0.78), top-1 8/8. Shown by
same-input traces: layer 0 bitwise-close in every row, every routed expert computed exactly once, every slot's bytes equal to the GGUF,
both GPUs' IQ1_M MUL_MAT_ID exact at prefill shapes (test-backend-ops), each placement deterministic with and without
CUDA_LAUNCH_BLOCKING. Without the helper (`deepseek_prefill_helper_slots = 0`) the logits differ from the helper runs by the same amount.
Compare placements with per-layer route sets, not logit cosine alone.

Parity at `daf2d968` (8K prompt, 8 greedy steps): vs `par15-head` cosine 0.99898-0.999996, top-1 8/8; two runs of this binary against each other
0.99831-0.999997, top-1 8/8, so within run-to-run noise. Ungating the 5060 Ti's copy stream as well: 784.4, 792.5 (no difference, gate kept).

One 16,384-row chunk after the workspace cuts (2026-12-20): fits with caches 11.5/13.5 GB, `full_moe_vram_dynamic_slots = 260`,
`graph_engram_cache_mb = 128`, `full_moe_host_headroom_gb = 6`: 696.5 tok/s vs 649.6 for 8K chunks at the same settings (+7.2%, rounds 366 -> 183),
but below 764.4 for 8K chunks with 500 dynamic slots. Host RAM (each VRAM dynamic slot pushes one expert to DDR under full residency) is the limit;
8K chunks stay the default on host A.

Parity at `afb3b6fe` vs the fused-indexer run (8K prompt, 8 greedy decode steps): cosine 0.99902-0.99999, top-1 8/8 (not bitwise; run-to-run expert
placement already changes the fp32 summation order). The masked-route skip alone: 0.99912-0.999996 vs its parent; the fused indexer: 0.99240-0.99997.

Tried and rejected (do not retest on this basis):
- Prefill borrowing of idle larger size-class dynamic slots for layers 0-4: 703.2 vs 725.1 (only class 1 is row-aligned for IQ1_M; the extra
  MUL_MAT_ID branch and eviction of the next layer's prefetch cost more than the saved rounds).
- `SWIGLU_CLAMP` on the 5060 Ti too: CUDA pool out of memory (GLU is not in-place in the graph allocator, the four-op chain reuses the gate/up
  buffers); with `MOE_SUB=1024` to make room 725.4.
- Helper slots 30 / 9: 721.1 / 707.3 (18 stays). Dynamic primary weight 6 / 3: 753.8 / 748.5 (4 stays).
- One 16,384-row chunk: the 3090 needs an 8.67 GiB graph buffer (live-set estimate 3.85 GiB); `moe_cache_gb` 9.5 exceeds the DDR budget, 10.5 still
  fails the graph allocation and the 16K scratch then gets the process OOM-killed.

Profile at `efc407ec` (nsys, 16K): window 21.4 s, 3090 kernels 12.1 s (`mul_mat_q` 4.85, flash attention 1.79, lightning indexer 1.38, mapped return
copy 0.59), 5060 Ti kernels 6.5 s (`mul_mat_q` 2.38, return copy to host 1.10, ids helper 0.68, clamp/silu/mul 1.31). 3090 idle: waiting on the
5060 Ti 2.3 s, uploads only 3.0 s, peer copies 1.0 s, nothing on the GPUs 2.9 s. H2D 65.7 GB to the 3090 + 32.8 GB to the 5060 Ti per 16K prompt
(each 8K chunk restreams most non-resident experts). Goal of 1,000 tok/s still not reached.

### 1214 model: 1,000 tok/s reached (2026-12-21)

Same model files, host, fixture and env toggles (`ZEROMOE_DSV41_PREFILL_ATTN_SUB=2048 ZEROMOE_DSV41_PREFILL_MOE_SUB=2048`; without them the 8K
graph does not fit the 5060 Ti and prefill falls back to 4K chunks). Config `best-1214.toml` (= `m1214-clean1`: 8K chunks, 32 rounds, 500
dynamic slots, primary weight 4.0, Engram cache 400 MB, 18 helper slots, `moe_cache_gb` 12.5 / 14.5) plus, from `b5d1a6b7` on,
`deepseek_prefill_graph_staging_slots = 288`. CPU governor `performance`. Raw logs: `build_mtp_results/2026-12-18-dsv41-iq1m-hosta/`.

| change (commit) | 16K prefill | note |
|---|---|---|
| start of the day: `1ea05e17` | 802.2, 799.1 | |
| 5060 Ti return in 8 slices; host-staged FFN-input copy to the 5060 Ti issued from the route node (`74ab7557`) | 822.9 | |
| pre-staged expert round: the route node copies the first overflow experts into a graph-GPU staging buffer and the helper's staging while the first pass runs; it replaces an extra round (`b5d1a6b7`, `deepseek_prefill_graph_staging_slots`) | 160 slots 882.5, 224 899.3, **288 928.2 / 926.1** | 64 slots built as an extra round instead: 810.8; 320+ slots do not fit the 8K graph workspace (352: CUDA error, 416: 4K-chunk fallback). 3090 cache 12.0 GB + 352 slots: 928.9 (no gain) |
| f16 keys for the fused lightning indexer (tensor-core kernel instead of the scalar one, as llama.cpp's f16 cache) (`d259df1a`) | 988.1, 1002.5 | indexer 1.38 -> 0.30 s of 3090 kernel time |
| upload the [D, S] embeddings and repeat them in the graph; skip the unused final-stream readback (`f585a977`) | 999.0, 997.8 | input copy 65 -> 17 ms, readback 60 -> 0 ms per chunk |
| parallel HC expansion; Engram lookup before fetch (`963bdaab`) | 1027.2, 1011.1 | expansion 86 -> 31 ms, chunk-2 Engram gather 155 -> 91 ms |
| reuse mapped host buffers across chunk graphs (`1020ef80`) | 1018.6, 1027.5; clean `1020ef80`: **1017.7, 1015.5, 1016.0** | build 294 -> 250 ms; full-fit PASS, provenance PASS (clean); TTFT 18.0 s (the first graph build, with ~1.3 s of cold Engram reads, is outside the prefill timer); RSS 110.8 GB |

Parity (8K prompt, 8 greedy decode steps, `tools/compare_logits.py`): top-1 8/8 for every commit. The host-side changes stay within
run-to-run noise (cosine 0.9915-0.99999). The pre-staged round does **not**: see "Logits depend on where experts run" below (an earlier
version of this line said it did; those parity runs had not enabled the staging slots). The f16 indexer keys move the logits further from the old f32-key runs (step 2
cosine down to 0.68-0.87, top-1 8/8): they change the indexer's top-k for near-tied blocks. Two f16 runs agree to 0.991-0.99999. The opt-in
reference indexer (`ZEROMOE_DSV41_REFERENCE_PREFILL_INDEXER`, matched to llama.cpp a48159cd) already casts the keys to f16, and llama.cpp's
fused call reads its f16 compressed cache, so f16 is the reference numerics. A teacher-forced comparison with llama.cpp on this model has not
been run (llama.cpp cannot load it on host A).

Rejected on this basis: helper slots 12 / 24 (808.9 / 822.6 vs 822.9); capping demand uploads so misses go to the pre-staged round (cap 0 /
60: 902.0 / 917.5 vs 928: fewer experts stay cached and misses rise).

Profile at `d259df1a` (nsys, 16K, 975.7 under nsys): window 16.6 s; 3090 kernels 10.1 s, 5060 Ti 5.5 s. 3090 idle 6.5 s: route nodes waiting
for demand uploads 1.44 s (55 layers, the first layer of a chunk 153 ms), the chunk boundary 0.96 s (now ~0.6 s), extra rounds in layers 0-4
and 38-39 ~1.5 s (layers 38/39 have 9.5 MB expert slabs). H2D per 16K prompt: 46 GB to the 3090, 21 GB to the 5060 Ti.

### Chunk boundary: host work (2026-12-22)

Same model files, host, fixture, config (`best-1214-v2.toml`), env toggles and governor. ggml rebuilt with the changed patch 0050
(`build_ggml_plan2`, a48159cd). Clean `c40cf8ee`: **1060.8, 1048.5, 1057.1 tok/s** (was 1017.7 / 1015.5 / 1016.0 at `1020ef80`), TTFT
17.0-17.2 s (was 18.0), provenance PASS, full-fit PASS. Parity: top-1 8/8, within run-to-run noise. The GPU gap between the two 8K chunks
went from ~610 to ~285 ms:

| part | before -> after (ms) | cause |
|---|---|---|
| graph allocation | 254 -> 49 | patch 0050 planner gathered and sorted all overlapping blocks per block; now a segment tree of merged ranges, same offsets (401 random cases), 40,000 blocks 2.7 s -> 93 ms (`9b8c1c11`) |
| MoE node build | 133 -> 15 | the shared helper return buffer was reallocated for each of the 20 layers whose rows the prompt closure shrinks (`c40cf8ee`) |
| Engram | 110 -> 54 | row-cache lookups shared over threads |
| payload buffers, finite check | - | pinned sizes rounded to 512 KiB steps so the second chunk allocates none; parallel check |

Not built, on the profile of this build: prefetching layers 0-1 during the boundary (chunk 2's first slices upload 3.9 GB and keep the 3090
as busy, 320 of 455 ms, as later slices with no upload, 315-362 ms). Extra rounds are now only in layers 25-26, 30-35 (one) and 38-39
(three); those layers are PCIe-bound (the 3090 also pulls experts from the 5060 Ti's cache peer-to-peer at 12.3 GB/s there), and staging
is at the most the 8K graph leaves room for.

### Cleaned recipe: current baseline (2026-12-22)

`e952c931`: the slice sizes are config keys (`deepseek_prefill_graph_attn_sub` / `_moe_sub` = 2048), the probes and A/B switches are
removed, and no environment toggle is needed. Config [`deepseek_v41_ud_iq1m_prefill_hosta.toml`](deepseek_v41_ud_iq1m_prefill_hosta.toml),
RTX 3090 + RTX 5060 Ti, PCIe gen3, UD-IQ1_M + 1017 Engram sidecar (speed test only), Basalt 16K fixture, governor `performance`:
**16K prefill 1051.8, 1045.0, 1046.1 tok/s**. Full-fit PASS, provenance PASS (clean source, ggml a48159cd).

### Logits depend on where experts run (2026-12-22)

A token's MoE output is the sum of six weighted experts, added in groups by where each one is computed (cached on either GPU, pre-staged,
extra round). Float addition is not associative, so a different placement changes the last bits, and later layers amplify that (quantized
matmuls and top-k routing). Measured on the 8K prompt, 8 greedy decode steps; top-1 matched 8/8 in every row:

| comparison | lowest logits cosine |
|---|---|
| same settings, run twice | 0.992-0.9998 |
| pre-staged round off, 3090 `moe_cache_gb` 12.5 vs 12.0 | 0.952-0.956 |
| pre-staged round on vs off | 0.915-0.928 |

The round itself computes the same result: at layer 0, where both runs have identical input, the MoE output of all 8,192 rows agrees to
about 1e-7 although 246 experts went a different way. A prototype that added the six results in route order made the prefill output logits
bit-identical with the round on and off (2,048-token chunks), so addition order was the whole prefill difference and the two GPUs' kernels
agree. It was not adopted: keeping results per route needs much more VRAM, the chunk falls back to 2,048 tokens and 16K prefill drops to
515 tok/s (round on 1056, round off 905). Decode was not covered by the prototype. The round stays on.

Consequence for validation: compare placements only with this spread in mind, and keep placement fixed when a change must reproduce logits.
No teacher-forced llama.cpp comparison exists for this model on host A.

### Two-host prefill, split 20, 1214 UD-IQ1_M (2026-12-22)

Host A RTX 3090 + RTX 5060 Ti (layers 0-19, CPU `performance`), host B RTX 3090 + RTX 2080 Ti (layers 20-39, CPU `powersave`), 10 GbE,
PCIe gen3. DeepSeek-V4.1-Flash-1214 UD-IQ1_M + 1017 Engram IQ4_NL (speed test only). `long2-prompt-tokens.txt` (2,406 tokens, one prefill
step), 16 forced decode tokens. `master` `5ee3d1f7` against branch `a4e193f4`, same day, same configs (the UD-IQ2_XXS split-20 longprompt
closure configs with the model paths replaced; not tuned for this model).

| prompt closure | `master` | branch |
|---|---|---|
| off | 134.5, 136.6 tok/s | 152.6, 156.5 tok/s |
| on | 136.6, 138.0 tok/s | 176.8, 176.1 tok/s |

Both hosts passed the full-fit gate in all eight runs; provenance PASS. All eight runs predicted the same 17 token ids (logits and hidden
states were not compared). `master` logs 4 `dummy preflight failed` errors per run (the run completes), the branch none. One further
`master` run did not start (host A had not yet released the previous run's RAM) and was repeated. The single-host slice and staging keys
are not set in these configs. Raw logs and configs: `build_mtp_results/2026-12-22-dsv41-two-host-prefill/` (`iq1m-*`).

### Single-host decode session, UD-IQ1_M 1214, bounded hybrid + EFT (2026-12-24)

Host A RTX 3090 + RTX 5060 Ti (PCIe gen3 x16/x8), 124.5 GiB host RAM. Model
`DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00001-of-00005.gguf` with the 1017 Engram IQ4_NL
sidecar. Settings: `full_moe_vram_dynamic_slots = 1662`,
`full_moe_ddr_backup_slots = 735`, `expert_hit_decay_interval = 8192`,
`expert_evict_freq_bonus = 4096`, `deepseek_decode_upload_eft = true` (upload each
decode miss to the GPU whose H2D queue finishes first), `freeze_usage_stats = true`.
Pins are the broad9 set surveyed from the same session document, so this workload is
partly in-sample. Workload: the 8-turn session, prompts 1,680-2,287 tokens, up to 640
generated tokens per turn (4,766 total, EOS stops), binary `e210bd31` on branch
`perf/dsv41-iq1m-decode`.

| run | decode tok/s | prefill tok/s | decode misses/token | decode D2H/token |
|---|---:|---:|---:|---:|
| 740-slot all-COPY baseline | 16.63 | 204.3 | 54.77 | 0 |
| hybrid bounded COPY/MOVE, 1-in-5 placement | 17.50 | 196.8 | 46.88 | ~10 |
| hybrid bounded COPY/MOVE + EFT | **18.68** | 200.9 | 46.78 | 11.04 |

EFT per-turn decode: 19.25, 18.01, 17.99, 18.21, 18.92, 18.45, 19.46, 19.15 tok/s.
Full-fit gate PASS, 0 fallback swap buffers, 0 decode MOVEs. A teacher-forced A/B
(8 turns x 160 forced tokens, same binary family settings) gave EFT 18.36 tok/s
against 17.20 tok/s for 1-in-5 placement, faster in 8/8 turns; repeat EFT runs gave
18.34 / 18.32 tok/s. Deferring decode D2H to quiet layers was implemented and removed
after measuring -4.8% decode. `ZEROMOE_DSV41_VERIFY_EXPERTS=1` PASS on these runs
(every DDR and VRAM expert byte-identical to the model file); this is not a
teacher-forced llama.cpp logit comparison, and repeated same-setting runs are not
route-bitwise stable. Artifacts:
`build_mtp_results/2026-12-22-dsv41-iq1m-hosta-decode/hybrid-eft-640/` (config
`session-hybrid-2000-b735-eft.toml`).

### MiniCPM5-15B-A2.5B IQ2_M, all on one GPU (2026-12-25)

Commit `049b1407`, bartowski `MiniCPM5-15B-A2.5B-IQ2_M.gguf` (5.41 GiB). Decode: 512-token prompt, 512 greedy tokens,
context 1024, graph time. Prefill: random tokens, 512-token batches. Reference: llama.cpp `a48159cd9`.

| GPU | Steady decode tok/s (llama.cpp) | Prefill 512 tok/s (llama.cpp) | Prefill 2048 tok/s (llama.cpp) |
|---|---|---|---|
| RTX 3090 | 203.5-204.2 (205.9) | 6,662 (6,556) | 6,029 (6,377) |
| RTX 5060 Ti | 150.0 (149.0) | 4,680 (4,627) | 4,349 (4,550) |

Teacher-forced logits are bitwise equal to llama.cpp on both GPUs. Scope and method: `docs/models/minicpm5-15b.md`; logs:
`build_mtp_results/20261225-minicpm5-049b1407-pp512-tg512/`.

### Qwen4-35B-A3B UD-IQ1_S on a MacBook Air M3, MLX backend (2026-12-25)

Commit `350a91cc`, MLX 0.32.5, 16 GiB, n-gram table on an external T7, context 2048, 150 greedy tokens, two runs, machine in
normal use. All experts resident: decode 28.3-29.5 tok/s plain, 35.0-43.6 with `--draft mtp`; 2,688-token prompt 177 tok/s;
peak footprint 9.2-10.0 GiB. With a 6 GiB plan: 17.6 plain, 21.4 with the draft. Tables and method:
`docs/design/mlx-mac-backend.md#qwen4`.

### Qwen4-35B-A3B UD-IQ2_XXS on a MacBook Air M3, MLX backend (2026-12-25)

**Baseline: 25 tok/s plain, 31 tok/s with `--draft mtp`** (decode, 11 GiB plan, survey file).

**Hardware:** MacBook Air 13" M3 (`Mac15,12`), 16 GiB, macOS 26.7.3, MLX 0.32.5. **Code:** `0c8ac5ba`.
**Model:** `Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf` (11.06 GiB) on the internal SSD. **The engram (n-gram table, file 2,
10.73 GiB) is on an external USB drive (Samsung T7)** and is read row by row for every token.
**Run:** `--memory-gib 11 --usage-file bench/profiles/qwen4_35b_a3b.usage --ctx-size 2048 --predict 100`, 3 prompts that are not
in the survey, greedy; tok/s over all three prompts.

| Memory plan | Survey | Experts in memory (plain / MTP) | Plain tok/s | MTP tok/s |
|---|---|---:|---:|---:|
| **11 GiB** | yes | 96% / 85% | **24.7, 24.2, 25.3, 25.1, 24.8, 25.2** | **31.5, 30.2, 31.7, 30.5, 28.7** |
| 10 GiB (default) | yes | 84% / 73% | 22.2, 22.2, 22.3, 20.3 | 27.4, 22.0, 25.6, 26.6 |
| 10 GiB | no | 84% / 73% | 20.0, 19.5 | 20.2 |

Peak footprint at 11 GiB: 10.93-10.95 GiB. Spotlight indexing on the Mac can halve these rates; runs it or other programs
disturbed (17.4 plain and 17.7 MTP at 11 GiB) are listed in `docs/design/mlx-mac-backend.md#qwen4`.
**Engram on the internal SSD instead: about +2% plain, nothing measurable with MTP** (same day, `0c8ac5ba`, 11 GiB plan,
alternating runs on a quiet machine after a warm-up run):

| Engram on | Plain tok/s | MTP tok/s |
|---|---:|---:|
| USB drive (T7) | 25.1, 24.8, 25.2 | 31.7, 30.5, 28.7 |
| internal SSD | 25.7, 25.7, 25.4 | 26.0, 31.7, 30.6 |

That is 0.8 ms per plain token, close to the difference in read time: the 16 rows of a token take 1.4 ms from the USB drive and
0.4 ms from the internal one (median, uncached). An earlier session with other programs active could not resolve it.
At the end of the same session, engram on USB, 10 GiB plan: MTP 25.6, 26.6, plain 20.3; then plain 16.2 and MTP 14.9 with
unchanged misses after 7 minutes of nonstop runs. Heat (no fan) is the likely cause but was not checked.
For comparison, UD-IQ1_S with both files on the same USB drive, same commit and prompts: 43.3 tok/s with MTP (one run).

## Shared batched prefill: GLM 5.3 Flash, Ling 3.1 Flash, and DeepSeek V4.1 Flash (2026-12-25, RTX 3090 + RTX 5060 Ti, `perf/shared-prefill`)

One run per GLM row; two runs for DeepSeek 16K and Ling 2K. Runs are under `build_mtp_results/2026-12-24-shared-prefill/`.

| Model, prompt | Chunk | Prefill | Notes |
|---|---|---|---|
| GLM 5.3 Flash AJ-IQ2_XXS, 4,096 tokens | 1,024 | 218 tok/s | |
| GLM 5.3 Flash AJ-IQ2_XXS, 4,096 tokens | 2,048 | **299–302 tok/s** | recommended chunk size (`6345bd6c` retime: 299.0 tok/s, bitwise identical logits) |
| GLM 5.3 Flash AJ-IQ2_XXS, 4,096 tokens | 4,096 | 180 tok/s | prefetch ring does not fit |
| GLM 5.3 Flash AJ-IQ2_XXS, 8,192 tokens | 2,048 | **301 tok/s** | |
| GLM 5.3 Flash AJ-IQ2_XXS, 8,192 tokens | 4,096 | 165 tok/s | |
| Ling 3.1 Flash AD-IQ1_S, 2,048 tokens | 512 | 24.6 / 24.7 tok/s | op-offload off / on (does not engage at 512) |
| Ling 3.1 Flash AD-IQ1_S, 2,048 tokens | 1,024 | 39.7 tok/s | `prefill_op_offload=true` (default for Ling, 64 GiB DDR pool) |
| Ling 3.1 Flash AD-IQ1_S, 2,048 tokens | 2,048 | **74.3-74.4 tok/s** | `prefill_op_offload=true` (default for Ling); two runs, identical logits |
| DeepSeek V4.1 Flash UD-IQ1_M, 16,384 tokens | 8,192 | **1,053-1,054 tok/s** | three runs (`6345bd6c` retime: 1,053.95 tok/s, `cosine=0.99994`); 8K logits within run-to-run spread |
| MiMo V2.6 Flash GSQ-RCO 3-bit, 4,096 tokens (host B, 3090 only) | 512 | 58.1 tok/s | 8 chunks; decode 10.23 tok/s |
| MiMo V2.6 Flash GSQ-RCO 3-bit, 4,096 tokens (host B, 3090 only) | 1,024 | 103.9 tok/s | 4 chunks (+79% vs 512); decode 10.62 tok/s |
| MiMo V2.6 Flash GSQ-RCO 3-bit, 4,096 tokens (host B, 3090 only) | 4,096 (`sub=2048`) | 186.0 tok/s | 1 chunk, 2 slices (2x PCIe copies); decode 10.76 tok/s |
| MiMo V2.6 Flash GSQ-RCO 3-bit, 4,096 tokens (host B, 3090 only) | 4,096 (unsliced) | **314.5 tok/s** | 1 chunk, 1 PCIe copy/layer (`339f960a` fix); decode 10.43 tok/s |

Use 2,048-token chunks for GLM. GLM prefill figures from before `f64775bd` (including the 2026-10-16 rows above) came from wrong expert output and are not comparable.
For Ling, the CPU path was killed at the 95 GiB cap with a 2,048-token chunk; first-step logits of the 2,048-token GPU-offload run match the 512-token CPU run at cosine 0.9945 with the same top token, and `scripts/check_kernel_numerics.sh` passes.
For MiMo (host B, RTX 3090 only, `CUDA_VISIBLE_DEVICES=0`, `moe_cache_gb=12.0`, 90 GiB DDR pool; artifacts in `~/ZeroMoE/worktrees/shared-prefill/build_mtp_results/2026-12-25-mimo-hostb-3090/`), first-step logits of 1K/2K/4K chunks match 512 at cosine 0.9911–0.9955 with the same top token (steps 0–1 match across all four; 1K/2K/4K match through step 2).
GLM, Ling, and MiMo do not have a llama.cpp comparison yet, and all three fail `check_full_graph_moe_run.py --full-fit` because their memory plan reports `memory_plan=unknown`.
### DeepSeek V4.1 Flash 1214, one RTX 3090 (Host B): ZeroMoE vs Strata on UD-IQ1_M and GSQ-RCO-IQ1_S (2026-12-24)

This section documents a same-host comparison run on 2026-12-24. It was
written after the runs; the Q1_0 code change needed for the GSQ-RCO runs was
committed separately as `72716d25` on `feat/preload-all-moe-default`. The
default-preload patch itself was still uncommitted in the benchmarked source
snapshot (see Provenance). This documentation entry is intentionally left
uncommitted.

#### Hardware, models, and workload

- Host B only: Intel Xeon W-2255 (10 cores / 20 threads), 125 GiB RAM, no swap,
  Linux 6.18.66-2-cachyos-lts. One visible GPU used: RTX 3090 24 GiB
  (compute capability 8.6, driver 620.85.02); the second GPU (RTX 2080 Ti) was
  idle. Before each run, no competing `zeromoe`/`strata-dsv41`/`llama-*`/
  `ollama`/`vllm` process was present. `MemAvailable` never fell below
  7.4 GiB in the ZeroMoE preload runs.
- Models (local under `/llm/models/DeepSeek-V4.1-Flash-1214/` on Host B):
  - `UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00001-of-00005.gguf`
    (132.2 GB of routed experts; 40 layers x 384 experts = 15,360).
  - `DeepSeek-V4.1-Flash-1214-GSQ-RCO/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf`
    (97 GiB total; copied from Host A the same day; checksums not verified).
  - Both engines used the same 1214 Engram sidecar
    `DeepSeek-V4.1-Flash-1214-engram-IQ4_NL.gguf`.
  - Not run: UD-IQ1_S, GSQ-RCO-IQ1_M, DSpark, dual-GPU, long prompts/contexts,
    and Host A. (Strata's higher published GSQ-RCO numbers are not reproduced
    or refuted by this single-GPU plain-decode test.)
- Workload identical for every engine/model: prompt file `zm-prompt.txt`,
  one line `Write a short C++ function to compute the Fibonacci sequence.`
  (17 tokens; token IDs
  `0,128803,21750,260,3107,345,13,13,2019,304,23917,270,26509,8205,16,128804,128822`),
  128 generated tokens, greedy (`temperature = 0.0`, `top_p = 1.0` in the
  ZeroMoE TOML; Strata `--dspark none`).
- Timing boundary: the reported decode rate is steady decode only, excluding
  model load / graph build / expert preload (reported separately below) and
  excluding prefill. ZeroMoE numbers are `decode_tok_s` from
  `--stats-file` JSONL (rep 1 = first request in the process, rep 2 = the same
  prompt repeated in the same process). Strata was run once per model, so its
  rates are single samples against ZeroMoE's two reps.

#### How each engine was configured and invoked

ZeroMoE (`feat/preload-all-moe-default`, default expert preload; no residency
keys in the TOML, so the new default supplied them):

- Configs (Host B results dir, see Artifacts): `q-fit-survey.toml` for
  UD-IQ1_M; `iq1s-zm.toml` for GSQ-RCO-IQ1_S, identical except `model_path`
  (GSQ file) and `pin_file = ""` (no survey for the GSQ run).
- Key settings: `host_ram_gb = 124.5`, `ram_pinned_budget_gb = 116.0`,
  `moe_cache_gb = 16.6` (single `[[gpus]]` entry, device 0, `dense_gb = 7.9`,
  `kv_cache_gb = 2.0`), `graph_alloc_floor_mib = 512`,
  `prefill_batch_tokens = 512`, `context_size = 4096`, `io_uring = true`,
  `graph_cache_moe_graph/decode/async_upload = true`, `deepseek_prefill_read_ahead = 4`,
  `omp_max_threads = 10`, `expert_fetch_threads = 10`,
  `prefetch_worker_threads = 6`, `freeze_usage_stats = true`.
  UD-IQ1_M run: `pin_file = "configs/bench/deepseek_v41_ud_iq1m1214_decode_pins.txt"`.
- The default auto-enabled bounded VRAM+RAM residency: UD-IQ1_M got 1,697
  dynamic VRAM slots (1,903 VRAM experts total, 13,462 in DDR, 5 backups);
  GSQ-RCO-IQ1_S got 2,297 dynamic slots (2,552 VRAM, 12,815 DDR) because its
  mean slab is smaller. Startup read 139.80 GB (UD-IQ1_M) / 103.83 GB
  (GSQ-RCO-IQ1_S) from disk into RAM+VRAM before the first request
  (`[FULL-RESIDENCY-CHECK] resident=15360/15360`, 0 missing).
- Command:
  `CUDA_VISIBLE_DEVICES=0 ZEROMOE_GENERATED_TOKEN_FILE=<out>.tokens build/zeromoe bench --config <toml> --bench-prompt <R>/zm-prompt.txt --bench-ngen 128 --bench-reps 2 --bench-warmup 0 --stats-file <out>.stats.jsonl`

Strata (`/tmp/strata-dsv41`, plain decode, all other options default):

- UD-IQ1_M:
  `/tmp/strata-dsv41 --model <UD-IQ1_M shard 1> --engram <1214-engram-IQ4_NL.gguf> --gpus 0 --max-context 8192 --dspark none --vision off --ids 0,128803,21750,260,3107,345,13,13,2019,304,23917,270,26509,8205,16,128804,128822 --n 128`
- GSQ-RCO-IQ1_S: same command with the GSQ shard-1 model path.
- Strata copied its CPU-lane experts into RAM at load (13,595 experts /
  117.0 GB in 29.1 s for UD-IQ1_M; 12,813 / 81.5 GB in 23.1 s for
  GSQ-RCO-IQ1_S) and kept 1,765 (UD) / 2,547 (GSQ) experts in VRAM.

#### Results (decode tok/s; prefill in parentheses)

| Model | Strata (plain, 1 run) | ZeroMoE rep 1 | ZeroMoE rep 2 (same process) | ZeroMoE vs Strata |
|---|---:|---:|---:|---:|
| UD-IQ1_M | 12.25 (prompt 1.67 s) | 14.87 (prefill 1.47 s) | 15.97 (prefill 1.18 s) | +21% / +30% |
| GSQ-RCO-IQ1_S | 16.15 (prompt 1.03 s) | 20.85 (prefill 1.62 s) | 23.02 (prefill 0.84 s) | +29% / +43% |

Expert-cache misses during decode: ZeroMoE 0 in both models (100% hit);
Strata reported 0.1 MB/token (UD-IQ1_M) and 0.0 MB/token (GSQ-RCO-IQ1_S) of
decode disk reads. ZeroMoE RSS at exit: 113.02 GB (UD-IQ1_M), 80.96 GB
(GSQ-RCO-IQ1_S). Both ZeroMoE runs passed
`python3 tools/check_full_graph_moe_run.py <log> --full-fit` (gate PASS, graph
decode only). GSQ-RCO-IQ1_S required two fixes first (commit `72716d25`):
adding GGUF type 41 `Q1_0` (128 elements / 18 bytes, MMQ-capable; used for
gate/up in 24 of 40 layers) to ZeroMoE's quant tables, and accepting the 3D
`attn_output_a.weight` shape `(4096, 1024, 8)` in the DeepSeek V4.1 prefill
graph output projection.

#### Provenance

- ZeroMoE UD-IQ1_M runs: source base `a2bbf9b4a303d082a066c47f543bd9406c0c17f4`
  plus the uncommitted default-preload patch; binary sha256
  `49a0efe89f446f6dfdb00c8add22f835ff72f6e4f6fd5fef78c2f3711298dfab`.
  GSQ-RCO-IQ1_S run: same base plus the Q1_0/3D-attn_output patch (later
  committed as `72716d25`); binary sha256
  `636d0f3fbd8dc8e6801f779896139099320ba2f8837dc75b1fb8b33d44c78054`,
  source snapshot sha256 `433bf5babcdcd221a9f166186c5a3dbe646562afc82cb29b66ab3c4705a1a6ef` (`source_dirty = true`).
  Build: Release, CUDA architectures `75;86` (native sm_86 kernel for the
  3090), GCC 16.2.1 / NVCC 13.5 (`cuda_13.5.r13.5`), ggml base
  `a48159cd9903ccaaa585f393ec086a0a921d89b5` with the ZeroMoE ggml patch
  manifest (sha256 `9e097c0ebb6367813cd04de122d0319cfc63a20ef953e62e124888318350f036`;
  project patches are part of the measured implementation, not
  kernel-identical to upstream). The UD-IQ1_M and GSQ-RCO-IQ1_S ZeroMoE runs
  therefore used two builds of the same patch series, differing only by the
  Q1_0 additions.
- Strata: source `b931c30634583e5db46bb8ef95433b13d588c249` (main checkout
  `/home/ray/Projects/Strata`), binary built in `build-dsv41-sm86/`, sha256
  `a254f0e33f006f8a5eba7b7bc3b55e5255b177233a6e09e7d4ceadb9a873ceef`
  (the copy at Host B `/tmp/strata-dsv41`); its log identifies the one-GPU
  decode path as "v1.1.27's path" (`DS4_STREAM=0`).
- Correctness caveat: no teacher-forced llama.cpp logit/hidden-state
  comparison exists yet for the 1214 UD-IQ1_M or GSQ-RCO-IQ1_S setups, so
  which engine's output is correct is unresolved. Within ZeroMoE, UD-IQ1_M
  output tokens were identical to its own reference token file in every
  compared run; GSQ-RCO-IQ1_S tokens were not cross-checked. Strata and
  ZeroMoE generated different tokens from the same prompt.

#### Artifacts (Host B)

`~/zeromoe-preload-default/build_mtp_results/2026-12-24-a2bbf9b4-hostb-1x3090-full-preload/`:
`zm-prompt.txt`, `q-fit-survey.{toml,log,stats.jsonl,tokens}`,
`iq1s-zm.{toml,log,stats.jsonl,tokens}` (note: this stats file also contains
the two earlier failed seq-1 error lines from the pre-fix runs; the successful
run is the final two `ok` lines), `strata-hostb-sameprompt-plain.log` (UD-IQ1_M),
`strata-hostb-gsq-iq1s-plain.log` (GSQ-RCO-IQ1_S), plus the `partial*.source.patch`
and `partial*.build-info.json` provenance files for the preload patch series.

### DeepSeek V4.1 Flash 1214 GSQ-RCO IQ1_S without a config (Host A, 2026-12-27)

Branch `feat/automatic-setup` on `31606044` (uncommitted), `zeromoe bench --model <file> --engram-model <file>`, 16K context, forced tokens,
one run per cell. Prompt 105 tokens and 600 generated, except the last row (2,512 and 1,024).

| GPUs | missed experts | prefill tok/s | decode tok/s |
|---|---|---|---|
| RTX 3090 + RTX 5060 Ti | copied (automatic) | 50 | 25.38, 25.50 |
| RTX 3090 | copied | 36 | 20.67 |
| RTX 3090 | shared with the CPU (automatic) | 36 | 23.01 |
| RTX 3090, document | shared with the CPU (automatic) | 200 | 23.03 (19.83 when copied) |

Logs: `build_mtp_results/2026-12-26-dsv41-1214-compare/repin-test/{auto-2gpu-final,bal-1gpu-copy,bal2-1gpu-share,nll-iq1s}`.

Long prompts, same branch, 11,045-token prompt (`bench/prompts/long_context/p16k_s1.txt`), 17,408 context, 200 forced tokens, one run each:

| Model, GPUs | prefill tok/s | decode tok/s |
|---|---|---|
| IQ1_S, both, batches of 2,048 (before) | 385 | 23.04 |
| IQ1_S, both, 4,096 in slices (automatic) | 544 | 23.17 |
| IQ1_S, RTX 3090 | 528 | 21.95 |
| UD-IQ1_M, both | 467 | 16.72 |

Results: `build_mtp_results/2026-12-27-auto-long-prompt/{s-auto,s-auto-4k,s-auto-1gpu,m-auto-4k}` (engine logs deleted after the numbers were taken; `bench.json`, prompts and token files stay).

The CPU side by the number of misses in a layer (docs/design/automatic-setup.md, section 4), IQ1_S, 600 forced tokens: both GPUs 25.16 tok/s with the
CPU lane ready (0.7 CPU experts per token), so it stays off there (25.38 to 25.53); RTX 3090 alone 23.01 and 23.04.

### Other models from the model path alone (2026-12-27)

Branch `feat/automatic-setup`, `zeromoe bench --model <file> --temp 0`, prompt `bench/prompts/long.txt` (about 1,500 tokens), 200 tokens (100 on host B), one run each.

| Model | GPU | prefill tok/s | decode tok/s |
|---|---|---|---|
| MiniCPM5-15B-A2.5B IQ2_M | host A RTX 3090 | 2,833 | 198 |
| Inkling-2-Mini UD-IQ4_XS | host A RTX 3090 | 1,392 | 84 |
| Qwen3.6-35B-A3B UD-IQ4_XS | host A RTX 3090 | 2,726 (10.7 before) | 136 (48.8 before) |
| Qwen3.6-35B-A3B UD-IQ2_M | host A RTX 5060 Ti | 2,141 | 104 (115 with a 16-token prompt, 2026-10) |
| Qwen4-35B-A3B UD-IQ1_S | host A RTX 3090 | 1,525 | 117 |
| Ornith-1.5-122B UD-IQ3_XXS | host B RTX 3090 | 535 | 25.8 |
| MiMo-V2.6-Flash GSQ-RCO 3-bit, batches of 2,048 (automatic) | host B RTX 3090 | 169, 171 | 14.18, 14.27 |
| the same, batches of 512 | host B RTX 3090 | 59.4, 59.4 | 14.24, 14.35 |
| NemoChonk-Flash-422B GSQ-RCO-IQ2_XXS, context 16,384 (automatic), 100 tokens | host B RTX 3090 | 142.6 (51.2 before) | 20.63 (10.78 before) |
| the same with `configs/nemochonk-flash.toml`, context 8,192 | host B RTX 3090 | 150.8 | 20.89 |
| NemoChonk-Flash-422B GSQ-RCO-IQ2_XXS, context 16,384 (automatic), 200 tokens, model file on the network | host A RTX 3090 + RTX 5060 Ti | 158.7 | 19.48 |
| GLM-5.3-Flash AJ-IQ2_XXS (87.35 GB), 4,503-token prompt, 60 tokens | host A RTX 3090 + RTX 5060 Ti | 261.2 (156.6 before leaving room for the read-ahead) | 13.48 |
| the same file, 1,440-token prompt, 200 forced tokens | host A RTX 3090 + RTX 5060 Ti | 267 | 12.87 |
| the same with `GLM-5.3-Flash-MTP-Q4_K.gguf`, 3 draft tokens, its experts on the CPU (automatic) | host A RTX 3090 + RTX 5060 Ti | 271.4 (127.9 before) | 15.00 |
| Qwen3.8-Flash-Next UD-Q2_0 with `mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf`, 3 draft tokens, 1,569-token prompt, 200 forced tokens | host A RTX 3090 | 403-423 | 57.7-58.6 (52.0 without a draft) |

Results: `build_mtp_results/2026-12-27-more-families/`, `build_mtp_results/2026-12-27-draft-experts/` (engine logs deleted after the numbers were taken; `bench.json`, prompts and token files stay).

### After 21 more settings came from the model (2026-12-27)

Branch `feat/automatic-setup`, committed as `cf9f166a`, started with only the model path. Each row repeats an earlier run with the same model file and prompt;
the settings ZeroMoE prints were compared too and are the same, except for two of the layer-by-layer path on Ornith, which its graph does not use.

| Model | GPU | prefill tok/s, before / now | decode tok/s, before / now | runs now |
|---|---|---|---|---|
| DeepSeek-V4.1-Flash-1214 GSQ-RCO IQ1_S, 105 + 600 forced tokens | host A RTX 3090 + RTX 5060 Ti | 50-51 / 52 | 25.50-25.53 / 24.53, 25.48, 25.48 | 3 |
| GLM-5.3-Flash AJ-IQ2_XXS, 1,440 + 200 forced tokens (same output) | host A RTX 3090 + RTX 5060 Ti | 267 / 267 | 12.87 / 12.85 | 1 |
| Qwen3.8-Flash-Next UD-Q2_0, 1,569 + 200 forced tokens | host A RTX 3090 | 408 / 416 | 52.0 / 50.5 (median step 18.7 / 19.0 ms) | 1 |
| MiMo-V2.6-Flash GSQ-RCO 3-bit, 1,702 + 100 tokens (same output) | host B RTX 3090 | 169, 171 / 164 | 14.18, 14.27 / 14.02 | 1 |
| Ornith-1.5-122B UD-IQ3_XXS, 1,569 + 100 tokens (same output) | host B RTX 3090 | 535 / 514 | 25.8 / 25.5 | 1 |
| NemoChonk-Flash-422B GSQ-RCO-IQ2_XXS, 1,466 + 100 tokens, new CPU measurement | host B RTX 3090 | 142.6 / 131-151 | 21.15 / 21.06-21.14 | 3 |
| Qwen4-35B-A3B UD-IQ4_NL with `configs/qwen4-35b.toml`, 68 + 200 tokens (same output); before = master's build of 2026-12-14 | host A RTX 3090 | 262 / 300 | 126.1 / 129.2 | 1 |

The V4.1 runs passed the check of every expert byte in RAM (15,360) and VRAM (4,657).

Results: `build_mtp_results/2026-12-27-model-table/` (engine logs deleted after the numbers were taken; `bench.json`, prompts and token files stay);
logs of the V4.1 runs: `build_mtp_results/2026-12-26-dsv41-1214-compare/repin-test/table-iq1s*`.

### After the next 8 settings went, 96 to 88 (2026-12-27)

Qwen3.8-Flash-Next UD-Q2_0, host A RTX 3090, branch `feat/automatic-setup` after `cf9f166a` (uncommitted), one run each. This model's list of layers and its per-layer
limit are now worked out; all 48 layers got their most used experts in VRAM, as before. The output is the same 200 forced tokens (profile: 100).

| Started from | prefill tok/s, before / now | decode tok/s, before / now | experts in VRAM |
|---|---|---|---|
| model path, 1,569 tokens | 416 / 401 | 50.45 / 50.43 (median step 18.95 / 19.02 ms) | 11,688, unchanged |
| model path and `mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf`, 3 draft tokens, 1,569 tokens | 413 / 398 | 57.7 / 56.8 | 10,579 |
| `configs/qwen38-flash.toml`, 1,529 tokens, context 2,048 | - / 418 | - / 49.0 | 11,921 |

Then eight `graph_*` settings went (73 to 65; list in `docs/design/settings-review.md`). The first row again, same tokens: prefill 409, decode 50.68 tok/s (median step
18.89 ms), 11,688 experts in VRAM. `bench.json` and token files: `build_mtp_results/2026-12-27-model-table/{b2,b3}-qwen38*` (logs deleted).

### Qwen state handoff: no gain, setting removed (2026-12-27)

`qwen4exp_prefill_state_handoff` kept the recurrent state on the GPU between prompt batches and into decode. Qwen4-35B-A3B UD-IQ4_NL started from its
model path (every expert in VRAM), host A RTX 3090, build of `cf9f166a`, runs alternated and forced to the same tokens, two each:

| Prompt | handoff | prefill tok/s | first token | decode tok/s | lowest free VRAM |
|---|---|---|---|---|---|
| 1,569 tokens | off | 847, 861 | 2.21, 2.13 s | 113.9, 111.5 | 3.5 GiB |
| 1,569 tokens | on | 834, 832 | 2.11, 2.12 s | 112.0, 111.2 | 2.7 GiB |
| 4,905 tokens | off | 2,350, 2,344 | 2.85, 2.73 s | 113.1, 114.3 | 3.2 GiB |
| 4,905 tokens | on | 2,300, 2,301 | 2.67, 2.67 s | 111.6, 113.2 | 1.8 GiB |

It saves up to 0.2 s before the first token and costs 0.8-1.5 GiB of VRAM. Results: `build_mtp_results/2026-12-27-model-table/handoff-*` (logs deleted).

### GLM 5.3 (the full model) from its model path, and a hang fixed (2026-12-27)

Branch `feat/automatic-setup` on `31606044` (uncommitted). Host A, RTX 3090 + RTX 5060 Ti, 125 GiB RAM. GLM-5.3 UD-IQ2_M, 239 GB, the copy written by
`gguf_tool pack` (4 KiB aligned; each expert still takes three reads), on one drive, without the store on the second drive. One run each. The 80 tokens
of rows 2 and 3 are forced to those of row 1.

| Setup | prompt batch | RAM left free / pool | experts in VRAM | 22-token prompt, decode of 80 |
|---|---|---|---|---|
| hand-written recipe with its usage file | 63 | 84 GiB pool | 22.0 GiB | 1.66 tok/s |
| automatic, predicted experts only read ahead | 63 | 16 / 84.2 GiB | 20.3 GiB | **1.66** |
| automatic, two predicted experts also copied to the GPU | 63 | 16 / 84.2 GiB | 20.3 GiB | 1.54 |
| automatic, three copied (free-running text) | 63 | 16 / 84.2 GiB | 20.3 GiB | 1.53 |
| automatic, three copied (free-running text) | 512 | 24 / 76.3 GiB | 15.1 GiB | 1.34 |
| recipe started without the usage file its script passes | 63 | 84 GiB pool | 0 | 1.01 |

A 1,430-token prompt (`bench/prompts/long.txt`):

- Batches of 512: 122.5 s, 11.7 tok/s, then 1.11 tok/s over 24 tokens. With 16 GiB left free, available RAM fell to 9.7 GiB and the memory guard stopped
  allocations for a moment.
- Batches of 63 (the recipe's default too): stopped by the 600 s limit. A prompt is only batched from 64 tokens up, so after the first 63 tokens it ran one
  token at a time (591 steps of about 0.85 s).

The automatic setup therefore uses batches of 512, 24 GiB left free, and does not copy predicted experts. This exact combination was planned (`--plan`) but
not timed; the rows above put its decode between 1.3 and 1.7 tok/s. The faster single-machine results on the model page need the store of cold experts on a
second NVMe drive, which stays a manual choice.

**Hang fixed.** With predicted experts copied to the GPU (`graph_pilot_copy`, on by default when `graph_pilot_stage` > 0), a run stopped for good after 10 tokens.
The helper threads shared one counter between copy jobs: a helper still leaving a small job could take a piece of the next, larger one and drop it, and the
worker then waited for that piece while it held the pool's lock. No thread stacks could be taken from the stopped run, so the link to it is by
reasoning: a stress test of the old code hangs within 40 jobs, and up to 7 of them had a piece that was
not copied exactly once, so an expert could also have been computed from a stale slot. With the fix, the run with two copied experts finished. `models/graph/copy_pool.hpp` gives every job its own counters;
`tests/test_copy_pool.cpp` runs 200,000 jobs. The two-host profiles `glm53_split39_a.toml` and `glm53_split40_a.toml` use this path and were exposed.

Results: `build_mtp_results/2026-12-27-model-table/glm53-*` (logs deleted).

### Two hosts with fewer settings: DeepSeek V4.1 Flash (2026-12-27)

Branch `feat/automatic-setup` against local master `31606044`. DeepSeek-V4.1-Flash-1017 GSQ-RCO IQ2_XXS with Engram IQ4_NL, layers split at 20, 10 GbE, PCIe gen3,
CPU governors on `performance`. Host A: RTX 3090 + RTX 5060 Ti, Engram table on a USB SSD. Host B: RTX 3090 only (its RTX 2080 Ti was reserved). One run each; the full-fit
graph gate passed on both hosts in every run. "Before" is `cf9f166a` plus uncommitted work with the old `dspark_*` settings; "now" is the same tree with them removed.

| Run | build | prefill tok/s | decode tok/s | host A / host B ms per token |
|---|---|---|---|---|
| 1,338-token document, 1,536 forced tokens | master | 147.2 | 25.8 | 16.20 / 22.07 |
| the same | now | 146.6 | 26.1 | 15.66 / 22.11 |
| 959-token prompt, 512 free tokens | before | 126.1 | 25.8 | 19.07 / 19.20 |
| the same with the DSpark draft, old settings | before | - | 35.3 (74.6% accepted) | |
| the same with the DSpark draft, only `spec_draft_model` on host A | now | - | 35.0 (75.0% accepted) | |

With forced tokens, 1,528 of 1,537 predictions equal master's. The free text of the two draft runs differs from token 64 on.

These rates are below the record of 2026-12-16 (169 prefill, 32.8 decode, 40.8 with the draft; host A 13.75 ms, host B 16.3 ms). Master is just as slow in this setup, so the settings
are not the cause. The setup differs in two ways: host B ran without its second GPU (14.4 expert copies from RAM per token) and host A's Engram table had moved from NVMe to the USB SSD
(1.4 s to read the rows of the 1,338-token prompt). Decode was not tested with either undone. For the prompt, one run shows the drive's
share: with the 43,455 rows of the 959-token prompt still in the page cache, reading them took 0.11 s instead of 1.06 s, and host A's prompt time was 2.7 s instead of 3.4-3.7 s.

### Quick runs after the `graph_*` settings went from 73 to 65 (2026-12-27)

Started with only the model path, one run each; "before" is the row of the same model above or, for Ling, the runs of 2026-12-26.

| Model | GPU | prefill tok/s, before / now | decode tok/s, before / now | output |
|---|---|---|---|---|
| GLM-5.3-Flash AJ-IQ2_XXS, 1,440 + 200 forced tokens | host A RTX 3090 + RTX 5060 Ti | 267 / 266 | 12.85 / 12.82 | same |
| MiMo-V2.6-Flash GSQ-RCO 3-bit, 1,702 + 100 tokens | host B RTX 3090 | 164-171 / 168 | 14.0-14.3 / 14.1 | same |
| Ling-3.1-flash AD-IQ1_S, 1,574 + 200 tokens (128 before) | host A RTX 3090 + RTX 5060 Ti | 79.5 / 79.2 | 6.56-6.59 / 6.66 | differs from the 4th token on, now equal to llama.cpp |

Ling's text had already changed in `cf9f166a`. llama.cpp (build of 2026-12-10, CPU only, greedy) was given the same 1,574 token ids: its 64 tokens equal the new text. The runs of 2026-12-26
took llama.cpp's second choice at the 4th token, a near tie (24.52 against 24.21). Ling's logits depend on which experts the CPU computes (`docs/experiments/ggml-cpu-activation-rounding.md`);
which change in `cf9f166a` moved them was not isolated.

That comparison also showed that ZeroMoE sent Ling's `<role>` tags as plain text. With the special tokens the prompt has 1,562 tokens: 79.0 prefill, 6.74 decode tok/s (one run, same setup), and
llama.cpp, following ZeroMoE's 200 tokens, has the same first choice at 193 steps and ZeroMoE's token as its second choice at the other 7 (`docs/models/ling31-flash.md`).

Tests on host B (before the Ling fix): 36 of 40 pass and the native suite passes. `inkling2_attention`, `inkling2_stack`, `cluster_coro` and `server_tests` fail, and four test programs do not build, all as on master.

### ZeroMoE vs Strata on DeepSeek V4.1 Flash 1214, long replies (Host A, 2026-12-27)

ZeroMoE `868cb68f` (clean build) against Strata `464a7bde8` (its latest commit that day), RTX 3090 + RTX 5060 Ti, PCIe gen 3, 125 GiB RAM, CPU governor `performance`.
The same 107 prompt tokens (a request for a Three.js page), greedy, context 16,384, no draft model, each engine until the model ended its reply. One run per cell, one engine at a time on an
otherwise idle machine. The Engram table (1214, IQ4_NL) was read over NFS from host B by both.

- ZeroMoE: `--model`, `--engram-model`, `--ctx-size 16384 --predict 14000 --serve`, no config file, no survey; key formats `f8_e4m3`, `fp4_e4m3` and `mxfp4`; the CPU computed no experts.
- Strata: `--gpus 0,1 --gpu-mode split --max-context 16384 --dspark off`; its CPU computed 29 (IQ1_S) and 48 (IQ1_M) experts per token.

| Model | Engine | prompt | reply tokens | decode tok/s |
|---|---|---|---|---|
| GSQ-RCO IQ1_S | ZeroMoE | 2.14 s | 6,122 | 30.22 |
| GSQ-RCO IQ1_S | Strata | 4.07 s | 5,665 | 26.82 |
| UD-IQ1_M | ZeroMoE | 2.69 s | 11,711 | 20.56 |
| UD-IQ1_M | Strata | 5.46 s | 11,318 | 17.94 |

ZeroMoE by 1,000 tokens, IQ1_S: 27.8, 30.2, 32.2, 33.0, 30.4 tok/s. UD-IQ1_M: between 19.4 and 22.8, without a trend.

On 2026-12-26, with hand-written configs without re-pinning, ZeroMoE reached 22.70 and 23.02 tok/s (IQ1_S) and 17.35 (UD-IQ1_M). It now loads 17.0 instead of 39.5 experts per token from RAM
(UD-IQ1_M: 30.0 instead of 51.4): re-pinning is on, and the expert cache on the RTX 3090 is 16.1 instead of 12.5 GB (15.1 for UD-IQ1_M). Strata was as fast as the day before (26.77 and 17.73).

The replies are not the same text: greedy, but the two UD-IQ1_M replies split after 367 characters. Three of the four pages work (scene drawn, moving, drag and zoom). **ZeroMoE's UD-IQ1_M page
stays black**: the model argues with itself in code comments and closes the script without an animation loop. Its page of the day before, from the same prompt, does draw. 47% of that page is
comments, and 40% of Strata's.

**Is ZeroMoE less accurate? No difference found.** UD-IQ1_M read the same 3,806 tokens in both engines (ZeroMoE: decode with forced tokens; Strata: `--score`), same GPUs, Engram table and versions:

| Text | tokens | loss ZeroMoE | loss Strata | same top token | KL |
|---|---|---|---|---|---|
| page written by Strata with IQ1_S | 1,300 | 0.2258 | 0.2298 | 98.8% | 0.0015 |
| page written by ZeroMoE with IQ1_S | 1,300 | 0.2289 | 0.2292 | 99.2% | 0.0016 |
| `docs/design/model-family-framework.md` | 1,099 | 2.4427 | 2.4441 | 95.7% | 0.0089 |
| all | 3,699 | 0.8855 | 0.8875 (difference 0.0019 +- 0.0016) | 98.0% | 0.0037 |

No token's loss differs by more than 2. Strata also read the black page and scored its last 1,500 tokens (positions 10,318 to 11,818): it picks ZeroMoE's token at 99.0% of them, and where the
script closes too early, closing it is its most likely next step as well. The black page is this model file's behavior, not a ZeroMoE error. Not compared: llama.cpp, IQ1_S, a second text at long context.

All pages so far (26 and 27 December, same prompt, tested in a browser): UD-IQ1_M works in 2 of ZeroMoE's 4 finished replies and in both of Strata's, GSQ-RCO IQ1_S in 3 of 4 and in both. Two of
ZeroMoE's three broken pages predate its tokenizer fix. That is too few pages to rank the engines.

Results: `build_mtp_results/2026-12-27-strata-compare/` (pages, replies and scripts) and `2026-12-27-score-compare/` (`result.txt`, `result-end.txt`, scripts); logs and logits deleted.

## Speed review of every model after the automatic setup (2026-12-27)

Question: did the settings cleanup and the automatic setup make a model slower? Every model ran three ways on the same day: the build of 2026-12-25 (`da052d7d`) with the
tuned config, the current code (`8e648dae`, same engine code as `200d9013`) with that config, and the current code with only `--model`. `zeromoe bench --temp 0 --verbosity 3`, one
warm-up, performance governor. Host A unless noted.

### Qwen4-35B-A3B UD-IQ4_NL, RTX 3090: the automatic setup was slower, fixed

200 tokens, two runs, prompts of 68 / 1,569 / 14,577 tokens. "Fixed" is branch `perf/dynamic-drafts`.

| Setup | first token, s | decode, tok/s | decode with MTP, tok/s |
|---|---|---|---|
| 25 Dec, `configs/qwen4-35b.toml` | 0.07 / 0.46 / 4.20 | 127-130 / 126-128 / 122 | 169-170 / 161-165 / 162-163 (1 draft) |
| current code, the config | 0.26 / 0.57 / 4.42 | 129-130 / 128-129 / 123-124 | 170 / 163-165 / 162-164 (1 draft) |
| automatic, before | 0.71 / 1.92 / 6.30 | 112 / 105-111 / 109 | 132-135 / 145-150 / 130-132 (3 drafts) |
| automatic, fixed | 0.26 / 0.56 / 4.40 | 130.7 / 129.6 / 124.2 | see below |

The model fits in the VRAM of one GPU, but the automatic setup treated it like the ones that do not: a set of most used experts plus a CPU step per layer (81 switches between GPU and CPU per
token), a set that prompts cannot use, and 3 draft tokens. Now all expert layers go on the GPU. 200 forced tokens: logits bit-identical to the config's. The first token is 0.1-0.2 s later than
on 25 December because `qwen4exp_prefill_state_handoff` was removed; it helped only without a draft and cost 0.8-1.5 GiB. UD-IQ1_S: 3,902 tok/s prefill (1,569 tokens), 138 tok/s decode.

**Draft tokens per step, chosen by the engine.** MTP Q8_0, master `44892f55` plus the branch, seven texts in one launch per column, each forced to the reply of a plain run
(300 tokens, two runs each), tok/s:

| Text | 1 | 2 | 3 | chosen per step |
|---|---|---|---|---|
| B-tree | 153 | 145 | 123 | 150 |
| coding task | 155 | 142 | 130 | 155 |
| maths | 173 | 180 | 169 | 181 |
| palindrome | 167 | 156 | 137 | 164 |
| code review | 168 | 172 | 156 | 169 |
| story | 150 | 142 | 124 | 150 |
| 1,540-token prompt | 165 | 172 | 162 | 175 |
| all texts | 161.1 | 156.9 | 140.8 | 162.5 |

So the engine's choice is never more than 2% behind the best fixed length, but on average only 1% faster than one draft per step. The graphs of the other two lengths add 0.03 s to the first
token, so short replies gain nothing. With drafts the same question at temperature 0 can get another wording, because the number of tokens verified together changes the rounding.

Drafts delay the first token, since the draft model also reads the last 2,048 prompt tokens: 0.40 instead of 0.25 s with 39-57 tokens, 2.2 instead of 0.56 s with 1,540. After a 1,540-token prompt
they save time only for replies of more than about 1,000 tokens. The build of 25 December does the same.

The first version of the engine's choice was slow: the confidence of a draft was a softmax over 248K tokens with a scalar `exp` (0.98 ms per draft, now 0.08), and the slow first runs of each
request's new graphs were learned as normal step times.

**Two errors found while checking (both fixed on the same branch):**

- Every request after the first started from leftovers of the previous prompt: `qwen4exp_full_graph_run()` did not clear the convolution history of the per-layer embedding
  (`qwen4exp_ple_conv_history`) at a new prompt. One prompt of 37 tokens asked four times in one launch, the same forced reply of 16 tokens: requests 2-4 against request 1 lowest cosine
  0.9625, logits up to 3.7 apart, another first token. Fixed: all four bit-identical, request 1 as before, speed unchanged. Models with such a layer (`ple_layer` >= 0 in the log line
  "execute candidate") are affected; earlier comparisons with llama.cpp are only valid for the first request of a process. Qwen 3.8 Flash UD-Q2_0, RTX 3090, no drafts,
  expert_promotion off, a 1,744-token prompt after an 83-token request against the same prompt in a fresh process, 40 forced steps: before 38 of 40 first choices equal, mean KL 0.0136,
  maximum 0.078; fixed: identical logits, and the fresh run as before.
- `zeromoe` with a prompt and `zeromoe bench` sent Qwen4 the prompt format of Qwen 3.8 (other reasoning line, a line break after `<think>`); the server was right. Now the tokens equal the
  model's own template rendered with Jinja and tokenized by llama.cpp: four prompts, each with effort xhigh, high, off, and low with a system prompt.

### MiniCPM5 15B-A2.5B IQ2_M and Inkling 2 Mini UD-IQ3_XXS, RTX 3090: no change

MiniCPM5: 166 tok/s (25 Dec), 167-168 (config), 197-198 (automatic); prefill about 5,750 tok/s with 1,491 tokens. The config sets no temperature, so it samples at 0.7; that is
probably the difference. Inkling: 87-88 tok/s and about 2,040 tok/s prefill in all three.

### MiMo V2.6 Flash GSQ-RCO 3-bit, host B, RTX 3090: longer prompt batches

64 tokens per prompt, one run each.

| Setup | 1,702 tokens | 4,293 tokens | 15,634 tokens | decode | least free VRAM |
|---|---|---|---|---|---|
| 25 Dec, tuned config, batches of 4,096 | 172 | 222 | - | 10.7-12.5 | - |
| automatic, batches of 2,048 | 169 | 185 | 206 | 14.1-14.2 | 1,254 MiB |
| automatic, 4,096 and 0.65 GB more reserve (now) | 168 | 265 | 325 | 14.3 | 1,244 MiB |

Repeated with 96 forced tokens, `242420b1` without and with this change, one start each: 169 / 186 / 205 against 168 / 268 / 326 tok/s, decode 14.2-14.3 against 14.0-14.1, first token
of the longest prompt 76.7 against 48.7 s, least free VRAM 1,254 and 1,240 MiB. Compared with llama.cpp the larger batches cost no accuracy.

Found on the way: MiMo's text was split by the wrong rule (up to a third more tokens). Fixed; numbers for both in `docs/models/mimo26-flash.md`, last section. `zeromoe bench` removes the line
breaks of its prompt files, so the token counts here are those of the text on one line.

### Ornith 1.5 122B UD-IQ3_XXS, host B, RTX 3090: the automatic setup is the fastest

Automatic: 535 tok/s prefill (1,569 tokens), 26.3-26.4 decode. `configs/ornith-1.5-122b.toml`: 169 and 24.4-25.4; the build of 25 December stops at the second request with it.
