# NemoChonk-Flash-422B-A24B (Mistral 5 Flash Preview)

**Status: supported** for the scope below (accepted by the owner on 2026-12-26).

**Supported scope:** the GSQ-RCO IQ2_XXS file below; RTX 3090 + RTX 2080 Ti, or the RTX 3090 alone; every expert in RAM or VRAM (125 GiB
host); context size 8192 with prompts up to 2,663 tokens; text through the CLI with `configs/nemochonk-flash.toml`.

**Not tested or not supported:** other quantizations, longer contexts or prompts, hosts where experts must be read from disk, the API server, tool
calls, vision. MTP is optional (see "MTP").

**Accuracy rule** (the same as for Ling 3.1 Flash): with all experts on the CPU the logits are bitwise equal to llama.cpp; the kernel check
`scripts/check_kernel_numerics.sh` passes; a repeated launch of the shipped setup is bitwise identical. Logits in the shipped setup are
**not** equal to llama.cpp, because CPU and CUDA round activations differently (see "Validation").

GGUF architecture `nemochonk`, family `NemoChonk`. File under test:
`NemoChonk-Flash-422B-A24B-Preview-GSQ-RCO-IQ2_XXS-0000{1,2,3}-of-00003.gguf`, 124,707,234,752 bytes (116.1 GiB), 1,348
tensors, text only (no MTP or vision tensors). Test host: host B (RTX 3090 24 GiB + RTX 2080 Ti 11 GiB, Xeon W-2255
10C/20T, 125 GiB RAM, no swap).

SHA-256 of the shards:

- 1: `2367ca05c749c17d72673e72abb5c37df8ae685a569f7c28a8c2e60f87e0544c`
- 2: `476bb5cbc9beeb87e6ee4d53e8baf6581e34b4a9ecc8edf412c6c50a4b2a4d10`
- 3: `71a9c63f6d85d43093cd5d13d8f1c1758968eb75c02492ef8816d02f036786db`

## Topology

- 52 layers, width 5632, three residual streams (hyper-connections with static read/write/mix weights), vocabulary 262144.
- 12 attention layers (3, 7, 11, 15, 19, 23, 27, 32, 36, 40, 44, 48): 32 query heads, one KV head of 256, no positional
  encoding, and a lightning indexer (8 heads of 128) that keeps the best 2048 cells once the KV window is larger than that.
- 40 recurrent layers ("GDP"): 40 groups, convolution of 4, a 128x128 delta state per group, three Householder updates per token.
- Feed-forward: dense (22528) in layers 0, 1, 50, 51; none in 12 layers; MoE in 36 layers (3-5, 7-9, 11-13, 15-17, 19-21,
  23-25, 27-30, 32-34, 36-38, 40-42, 44-46, 48, 49).
- MoE: 512 experts, 10 used, one shared expert. Sigmoid router; the selection bias is added to the logits; weights are
  normalized and scaled by 3.16. Experts work in a 1536-wide latent space and have **no gate matrix**: up (7168), then
  `relu(16 tanh(x/16))^2`, then down. Router and experts read the state from *before* the layer's attention; the shared
  expert reads the state after it.
- Expert types: mostly IQ2_XXS, some IQ2_XS, IQ3_XXS and MXFP4. Experts are 104.9 GiB, the dense weights on the GPU 10.3 GiB.
- Some tensors are stored with trailing dimensions of 1; the validator ignores them.

## Block map

Reference: llama.cpp `a48159cd9` (the pinned ggml base) plus upstream commit `80ca635e1`, which adds `src/models/nemochonk.cpp`.
Adapter: `models/base/nemochonk_graph.cpp`; validation: `models/base/nemochonk_spec.hpp`.

| Stage | llama.cpp | ZeroMoE | Notes |
|---|---|---|---|
| Stream read + norm | graph constructor | `Builder::read` | `mul_mat(read, streams)`, then RMS norm (eps 1e-5) |
| Stream write | graph constructor | `Builder::write` | mix first, then add the update times the write weight |
| Attention | `build_attn` | `Builder::mqa` | F16 KV padded to 256 cells, flash attention, F32 accumulation |
| Indexer | `build_indexer_mask` | `Builder::indexer_mask` | layer norm (eps 1e-6); see "Differences" |
| Recurrent layer | `build_gdp`, `build_conv_state`, `build_delta_net` | `Builder::gdp` | convolution and delta state are written in the same graph |
| Router | `build_moe_ffn` | `Builder::moe` | sigmoid probabilities, bias on logits, `route_weights` |
| Routed experts | `build_moe_ffn` (`LLM_FFN_RELU_SQR`) | `moe_routed::relu_clamp_sqr`, shared MoE block | weighted down output, summed in top-k order |
| Shared expert, combine | `build_ffn` | `Builder::moe` | shared + latent_up(RMS norm(routed)) |
| Head | graph constructor | `Builder::build` | collapse streams, RMS norm, output matrix |

### Differences from the reference

1. **Early CPU lane (decode).** The shared lane multiplies expert outputs by the router weights on the CPU and adds them on
   the GPU. llama.cpp's CUDA backend does both in one fused multiply-add kernel. That is one extra rounding per addition
   (5e-8 relative, measured at the first MoE layer on the same input). With `graph_early_ready = false` the result is bitwise
   equal to llama.cpp.
2. **Indexer on the GPU.** The CUDA kernel exists for 4, 16, 32 and 64 heads; this model has 8, so llama.cpp runs the operation
   on the CPU. A score is a sum over heads, so ZeroMoE runs two CUDA passes of 4 heads and adds them. On the same random input
   (2,560 keys, 64 queries) the relative error against float64 is 2.1e-7 (CPU: 8.5e-8), and neither changes a top-2048 pick.

## Reference profile

MiMo V2.6 Flash (`docs/models/mimo26-flash.md`): the closest measured ZeroMoE profile, because its graph also owns the expert
storage (hot experts in the VRAM of two GPUs, the rest in DDR), and its file is of similar size (107.7 GiB). It shares no
layers with this model, so only runtime mechanisms transfer.

| Area | MiMo | NemoChonk | Disposition |
|---|---|---|---|
| Expert storage | graph-owned hot sets + DDR store | same runtime | Transfer |
| Expert source | model file, no separate store | same | Transfer |
| Early CPU lane | on | on | Transfer; numerics above |
| Prefill batch, op-offload threshold | 512, 256 tokens | 2048, 256 tokens | Batch model-specific, measured below; threshold transferred, unverified |
| Phase cache | optional | 12,288 MiB | Model-specific, measured below |
| GPU assist slots | off | 2 (3090) + 1 (2080 Ti), fixed cost split "280,500,1000" us | Model/host-specific, measured below |
| CPU threads | 6 (host A) | 9 (host B: 10 cores, one left free) | Host-specific; 7 threads are slower, 10 are 5% faster but leave no core free |
| Usage survey | MiMo prompts | own survey required | Model-specific |
| KV window | 128-token sliding window | full, rebuilt every 256 cells | Model-specific |

## Validation (2026-12-25, RTX 3090, all experts on the CPU, lane off, op-offload off)

| Check | Result |
|---|---|
| Tokenizer against `llama-tokenize`, mixed-script text | 5,324 / 5,324 ids equal |
| Taps, 263-token prompt + 10 forced tokens: layer inputs, router probabilities and weights, MoE output, all streams | 2,332 / 2,332 tensors bitwise equal |
| Token rows with a different expert set | 0 / 9,828 |
| Logits, 263-token prompt + 118 forced tokens | 119 / 119 frames bitwise equal |
| Convolution and delta state after prefill and after each forced token | 880 / 880 tensors bitwise equal |
| `check_full_graph_moe_run.py --full-fit --require-full-graph-prefill` | pass |

The logits are sensitive to where experts run. Moving the experts of layers 3-5 from the CPU to the GPU in llama.cpp itself
changes its logits by up to 0.14 relative RMS (cosine 0.990) on these 11 frames; the top token never changed. ZeroMoE with the
early lane on differs from llama.cpp by at most 0.098 on the same frames.

Long prompt (2,663 tokens + 10 forced, indexer active), same placement:

| Run | Logits against llama.cpp | Indexer picks that differ |
|---|---|---|
| ZeroMoE, indexer on the CPU like llama.cpp (temporary build) | 11 / 11 frames bitwise equal | not traced |
| ZeroMoE, indexer on the GPU in two passes (shipped) | relative RMS 0.018-0.151; top token differs in frame 1 | prefill 9,387 of 15.1 M |
| llama.cpp with the experts of layers 7-49 on the GPU | relative RMS 0.022-0.172; top token never differs | prefill 84,128 of 15.1 M |

In frame 1 the two leading tokens are 0.43 logits apart in the reference. The first difference is one pick in layer 7; it grows
through the later layers. The CPU-indexer run shows that the rest of the graph is exact on this path.

### Shipping placement (hot experts on both GPUs, early lane and GPU assist on)

263-token prompt + 118 forced tokens, 119 logits frames:

| Comparison | Relative RMS, median / max | Frames with another top token |
|---|---|---|
| ZeroMoE without phase cache, against llama.cpp | 0.032 / 0.452 | 1, 107 |
| ZeroMoE with phase cache, against llama.cpp | 0.033 / 0.503 | 107 |
| llama.cpp with the experts of layers 3-5 on the GPU, against itself | max 0.384 | 1 of 119 |
| ZeroMoE with the shipped config, two launches | **0 / 0 (119 / 119 frames bitwise equal)** | none |

Launches are repeatable because the pinned budget is rounded down to whole GiB (`memory/expert_store.hpp`). Before that, the DDR
pool followed the free RAM at startup and pinned 8,714 against 8,711 experts. An unpinned expert is never sent to a GPU assist, so
three experts ran on another device and the logits differed from frame 48 on (up to 0.447). Two launches can still differ if the
free RAM falls on either side of a whole GiB; `graph_offload_ddr_gib` fixes the pool size.

Reproduce: `tools/inkling2_reference_trace.cpp` (llama.cpp side), `ZEROMOE_FULL_GRAPH_PROBE_DIR` (ZeroMoE side),
`tools/compare_minicpm5_trace.py --layers 52 --graph-only attn_out ffn_out pre_moe`.

## Expert swapping (2026-12-26)

The experts that the phase cache adds to the 3090 after prefill (1,368, 7.85 GiB) follow the text during decode. The GPU assist already copies up
to two missing experts per layer to the 3090 and computes them there. Swapping keeps those copies: they replace the slots of the layer with the lowest
`last step used + number of uses`, by a copy within the card, so nothing extra crosses PCIe (`models/graph/phase_expert_swap.hpp`). The permanent hot
sets on both GPUs do not change. It is on by default for this model; `expert_promotion = "off"` keeps the fixed list.

Decode tok/s, `bench/prompts/mtp_suite`, free-running, context 2048, harmonic mean over the prompts, one value per launch:

| Host | Test | Fixed list | Swapping | Change |
|---|---|---|---|---|
| A (3090 + 5060 Ti, 10 threads, governor `performance`) | 6 prompts x 200 tokens | 16.14, 16.17 | **19.49, 19.48** | +21% |
| A | 2 prompts x 1,000 tokens | 15.56 | **19.13** | +23% |
| A, 3090 alone | 2 prompts x 200 tokens | 14.41 | **18.45** | +28% |
| A, one session: short, 2,862-token, short, 2,862-token, short prompt | 200 tokens each, context 4096 | 15.29 | **18.71** | +22% |
| B, the same session, `powersave` | 200 tokens each, context 4096 | - | **19.03** | - |
| B (3090 + 2080 Ti, 9 threads, governor `powersave`) | 6 prompts x 200 tokens | 16.82, 16.81 | **19.91, 19.91** | +18% |

On host A the experts outside VRAM fall from 3.7 to 2.1 of 10 per layer, and the time spent on them from 30 to 21 ms per step.

* **Output.** With the fixed list the logits are bitwise identical to the version before swapping. With swapping an expert can run on the GPU instead of
  the CPU, which rounds differently: over 119 forced tokens the most likely token is the same at every step, and the logits differ by 2.5% (median
  relative RMS, 30% at most). Two launches with the same requests are bitwise identical. A request repeated **within** a session need not be, because
  the resident experts carry over; use `expert_promotion = "off"` for the repeated-request check.
* **Rejected: copying missing experts from RAM** (Qwen4Exp's `ExpertPromotionPolicy`, commit `b2c7ec61`). The extra PCIe traffic costs most of the gain:
  17.8 tok/s with the 12 + 20 budget, 19.4 with 4 and 19.0 with 2 copies per step, against 20.3 for in-card copies and 17.0-17.1 for the fixed list
  (host A, two prompts, one launch each).
* **Simulated on recorded routes:** 73% (host A) and 69% (host B) of the routed experts come from VRAM, against 54% and 47% with the fixed list. The
  DeepSeek-V4.1 LRFU variants (survey counts as a prior, half-lives, remembered counts) change that by at most 0.1 point. Making the permanent
  sets swappable as well would add 1-2 points and needs a few GB more RAM; not built.

## Performance (2026-12-25, host B, governor `performance`, before expert swapping)

Matched against llama.cpp: RTX 3090 only, 1 + 255 tokens, context 256, 10 threads, same GGUF.

| Engine | Decode tok/s |
|---|---|
| llama.cpp, `-ngl 99 -ncmoe 46` (its best placement that fits), 3 repetitions | 9.87 |
| ZeroMoE | **15.60** |

`tools/check_full_graph_moe_perf.py` passes with ratio 1.58 (0.90 required).

RTX 3090 + RTX 2080 Ti, 9 threads, 263-token prompt, 118 forced tokens:

| Setup | Prefill tok/s | Decode tok/s |
|---|---|---|
| Fastest decode: no prefill op-offload, no phase cache | 35 | 17.28 |
| Shipped config (`configs/nemochonk-flash.toml`), context 8192, 2 launches | 43.1, 44.0 | 16.40, 16.39 |
| Shipped config, RTX 3090 alone | 43.3 | 16.30 |
| Shipped config, both GPUs, 2,663-token prompt + 64 free-running tokens | 145.5 | 18.62 |

Prefill of 2,663 tokens with op-offload: 72 / 111 / 145 tok/s with chunks of 512 / 1024 / 2048 tokens. The phase cache puts
1,368 more experts (7.85 GiB) on the 3090 after prefill, which takes 0.72 s. With it, the RTX 2080 Ti adds less than 1% to decode on this host.

Decode steps measured with the same prompt: usage ranking from a 10-prompt survey 11.5 -> 12.8; assist 2 + 1 slots 15.8
(2+0: 15.45, 3+1: 14.45, 4+2: 12.45, 6+3: 11.4); fixed cost split 16.1; threaded expert activation in the CPU lane 17.28.

## MTP

This export has no MTP weights (block count 52, no `nextn` tensors); they are published separately:
`mtp-NemoChonk-Flash-422B-A24B-Preview-MXFP4.gguf` (9.44 GB, ggml-org, SHA-256 `93dcf84e...3e4ebf02`; experts in 4-bit MXFP4). MTP works but
is **off by default, because it does not pay**: with expert swapping it is between 2% faster and 2% slower on host B and 2-7% slower on host A. To enable it, add before `[[gpus]]`:

```toml
spec_type = "draft-mtp"
spec_draft_model = "/path/to/mtp-NemoChonk-Flash-422B-A24B-Preview-MXFP4.gguf"
spec_draft_n_max = 1
# spec_draft_cpu_moe = true   # draft experts in DDR: 1.2 GiB instead of 6.8 GiB of VRAM, 7 ms instead of 3.5 ms per draft pass
# spec_draft_device = 1           # default: the second GPU
```

**With expert swapping** (same six prompts x 200 tokens, draft on the second GPU, one value per launch):

| Host | Plain | MTP |
|---|---|---|
| B (governor `powersave`) | 19.91, 19.91 | **20.43, 20.23, 20.30, 20.24** |
| A (governor `performance`) | **19.49, 19.48** | 19.14 |

Swapping speeds up plain steps more than 2-token steps, so less is left for MTP to gain.

**Long replies and mixed sessions** (context 4096, `--verbosity 3`, one value per launch, commits `67bdc0b0` to `c9d964ac`). Long replies: an essay, JSON, a
refactoring and a C server, 1,000 tokens each. Mixed session: short, 2,862-token, short, 2,862-token, short prompt, 200 tokens each.

| Host | Test | Plain | MTP |
|---|---|---|---|
| A (3090 + 5060 Ti) | long replies | **19.68, 19.69** | 18.70 |
| A | mixed session | **18.68, 18.71** | 17.44 |
| B (3090 + 2080 Ti) | long replies | 19.84, 19.95 | 20.24, 19.57, 20.23 |
| B | mixed session | **19.03, 19.04** | 18.59, 18.77, 18.74 |

On host A the draft takes 6.8 GiB of the 5060 Ti from hot experts (1,046 instead of 2,252), which makes plain steps about 10% slower.

`WindowPolicy` options used here (`robust_costs`): one slow step, such as the first after a long prompt, raises the learned cost by at most 10%, and while
drafting is paused the average of several probes decides when to resume. Before, one slow step nearly stopped drafting for the rest of a session (17.20 in
the mixed session on host B).

**Tried without gain:**

* **Longer drafts.** A step of 1 / 2 / 3 / 4 tokens takes 55 / 89 / 127 / 184 ms on host A, so a third token costs about as much as the plain step it
  replaces: 18.19 tok/s with up to three drafts against 18.84 with one. Keep `spec_draft_n_max = 1`.
* **Another CPU/GPU split** (`graph_assist_cost_us`, assist slots): 19.40-19.62 over five settings on host A, 20.08-20.80 over four on host B, within the
  spread of repeated launches.
* **Draft experts on the CPU, host B:** 20.09 on the long replies; a draft pass takes 7.1 instead of 3.7 ms.

**Before swapping**, six prompts of `bench/prompts/mtp_suite` x 200 free-running tokens, context 2048, one value per launch (harmonic mean of the
prompts; the time the draft needs to read the prompt is included). The texts differ between MTP and plain decoding, and launches of the same setup
differ by up to 7%:

| Host | Plain | Draft on the second GPU | Draft experts on the CPU |
|---|---|---|---|
| B (3090 + 2080 Ti, 9 threads) | 16.31, 16.11, 16.68 | **17.68, 16.52** | 17.17 |
| A (3090 + 5060 Ti, 10 threads, model over NFS) | 15.54, 16.01 | 15.51 | 13.92 |

**Why the gain is small.** A 2-token step costs 97-104 ms against about 60 ms for one token (1.6 times), because the second token brings its own cold
experts from DDR. With 77-79% of the drafts accepted that leaves at most about 10% before the cost of the draft. The draft also takes VRAM that
otherwise holds hot experts (host B, second GPU: 167 instead of 1,369). `WindowPolicy` therefore verifies a draft only when its confidence makes that
pay and runs a one-token step otherwise. Re-quantizing the draft to 2 bits was rejected: it lowers acceptance and saves little.

**Accuracy.** 2-token steps do not reproduce one-token steps exactly, and the text can differ. The deviation is as large as the one caused by
processing the prompt in batches of 160 + 103 instead of 263 tokens (all experts on the CPU, forced tokens, 5 positions x 36 MoE layers): the final
hidden state differs by 2-35% against 2-25%, and the same ten experts are chosen in 150 against 163 of 180 cases. This falls under the accuracy rule
above. MTP applies to fresh prompts only, not to prompts that reuse a cached prefix.

Draft acceptance with this IQ2_XXS target, measured in llama.cpp (`llama-server`, 3090, `-ncmoe 47`, 9 threads, draft on the 2080 Ti with
its experts on the CPU, `bench/prompts/mtp_suite`, 6 prompts x 96 greedy tokens):

| Draft tokens | Accepted | llama.cpp decode tok/s |
|---|---|---|
| 0 | - | 9.02 |
| 1 | 229 / 282 = 81.2% | 7.16 |
| 3 | 313 / 495 = 63.2% | 5.58 |

**Step cost.** One draft token yields 1.81 tokens per cycle, so a 2-token step plus the draft must cost less than 1.81 plain steps. An earlier
version of this note said that a 2-token step costs 2.2 plain steps. That was a measuring error: `prefill_min_batch` (64) turned all but the first
of those steps into one-token steps. Measured on host A (RTX 3090 + RTX 5060 Ti, Xeon W-2235, 10 threads, model over NFS, shipped config), median
over consecutive parts of one 520-token prompt, so the text differs between the rows:

| Tokens per step | CPU lane without GPU assist | With GPU assist (6 + 2 slots) | Against one token |
|---|---|---|---|
| 1 | - | 79.5 ms | 1.0 |
| 2 | 172 ms | **125.9 ms** | 1.6 |
| 3 | 237 ms | 170.5 ms | 2.1 |

The assist was off for steps of several tokens because `layer_experts_take_mmq` required a gate matrix, which these experts do not have.

## Long prompts after short ones

Three faults that only showed in sessions of several prompts, all fixed on 2026-12-26:

* The graph of a short prompt kept the phase cache in use, so a later long prompt could not have its VRAM and ran in batches of 128 tokens: 21 tok/s
  instead of 168 (2,862 tokens, host A).
* After a long prompt about 200 MB less VRAM is free. The phase cache then gave up all its experts and the decode graph was rebuilt for every token:
  7-8 tok/s. It now keeps what fits (1,337 of 1,368 experts).
* A prompt below 256 tokens runs next to the phase cache. After a 1,000-token MTP reply 0.01 GiB of VRAM was left on host A and a CUDA call failed. MTP
  now reserves 320 MiB more, and a short prompt that finds less than 256 MiB free takes the cache's VRAM like a long one (0.7 s to refill).

When ggml aborts, its backtrace forks the process, and the kernel then copies the pinned expert pool: a cgroup or the host can run out of memory, which
hides the real error. It is the last line of stdout/stderr, not in the log file. `GGML_NO_BACKTRACE=1` avoids the copy.

Test speed with `bench` runs that alternate short and long prompts, not only with one prompt length.

## Expert ranking

`docs/ssd-offload/data/nemochonk_survey36_usage_decode.txt`: 36 prompts (code, agents and tool calls, long documents, mathematics, five
languages, writing), 14,600 decode tokens. Tested on six prompts that are not in it (`bench/prompts/mtp_suite`), host B, both GPUs, 300 tokens each:

| Ranking | Routes covered by the 2,141 / 3,491 hottest experts | Decode tok/s, 2 runs |
|---|---|---|
| 10 prompts, 1,590 tokens | 29.6% / 41.0% | 15.29, 15.32 |
| 36 prompts, 14,600 tokens | 32.8% / 43.9% | **16.49, 15.96** |
| Ranked on the test prompts themselves (upper bound) | 50.6% / 64.8% | - |

## Loading and memory

Dense weights, hot experts, the RAM pool and the MTP draft are read with `O_DIRECT` (`memory/offload_store.hpp`,
`models/graph/direct_weight_loader.hpp`). Before, about 28 GiB of mapped file pages stayed in memory while the 96 GiB pool filled, and the memory guard
stopped 4 of 6 launches from host A's local disk. Now 5 of 5 start there in about 50 s with 12 GiB free. The MTP draft was still loaded through a mapping
at first, which stopped one of two launches on host B; with direct reads 3 of 3 start.

## Starting without a config (2026-12-27)

`zeromoe --model <file>` sets up what `configs/nemochonk-flash.toml` sets by hand, with a context of 16,384 instead of 8,192 tokens and the expert
survey from `data/usage/nemochonk-flash.usage`. The cost split between CPU and GPU comes from the measured machine: "250,500,500" us on host B
with the RTX 3090 alone (the config has "280,500,1000"). The CPU part is timed with four experts in one operation; one at a time it came out as 350.

Prompt of 1,466 tokens, 100 tokens, host B, RTX 3090 alone, one run each: 142.6 tok/s prefill and 20.63 tok/s decode, against 150.8 and 20.89 with
the config. Without automatic setup the same command gave 51.2 and 10.78.
On host A with both GPUs (RTX 3090 + RTX 5060 Ti), the same prompt and 200 tokens: 158.7 tok/s prefill and 19.48 tok/s decode, one run;
the lowest free VRAM was 368 MiB on the RTX 3090 and 2,009 MiB on the RTX 5060 Ti. That run still used the older CPU timing ("350,500,900").
With the new CPU timing, host B, three runs: 131, 145 and 151 tok/s prefill; decode as before (21.1 tok/s without the first step, 21.15 before).

## Host B notes

`/llm` is a mergerfs (FUSE) mount. Mapping the model through it caches every page twice, which does not fit in RAM and causes
constant disk reads during decode, for llama.cpp as well. Use the real paths (`getfattr -n user.mergerfs.fullpath <file>`),
for example through a directory of symlinks.
