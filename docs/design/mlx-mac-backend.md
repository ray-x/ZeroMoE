# MLX backend on macOS

Status: **working path, layer-0 parity exact, full-model parity in progress**.
The backend loads the oQ MLX checkpoint, tokenizes it, pages routed experts from
the safetensors shards or the compact store, and generates coherent text.
Layer-0 teacher-forced parity is now bit-exact through the routed experts and
the layer output; full-model teacher-forced parity has not been accepted yet.

## Scope

- Platform: Apple Silicon, macOS.
- Format: MLX safetensors directories with `config.json` and `tokenizer.json`.
- Families: `inkling2_loop` (Inkling 2 Mini / Inkling 2 Small) and `minicpm5_moe` (MiniCPM5-15B-A2.5B, see
  [MiniCPM5](#minicpm5)). `create_mlx_model()` selects one from `model_type`; both implement `MlxModel`
  (`backends/mlx/mlx_model.hpp`). Sections before "MiniCPM5" describe Inkling 2.
- Entry point: `zeromoe_mlx` (`ZEROMOE_MLX_ONLY=ON` builds it without the GGML
  CPU engine).

## Memory policy

Apple Silicon has one physical memory pool. The backend budgets the MLX
recommended working set and treats it as the old "VRAM+DDR" tier; the rest of
the expert table stays on NVMe.

| Class | Size (Mini oQ4e) | Residency |
|---|---:|---|
| Dense + attention + router + controllers + norms | 1.69 GiB | Unified memory, **wired** by default; read on every layer visit |
| Routed experts | 12.81 GiB | LRU cache in unified memory; cold experts read from the safetensors mmap on NVMe |
| KV + convolution state | 0.06 GiB at 256 ctx | Unified memory, wired; grows with context |
| Vision tower / DSpark MTP | ~1.2 GiB | DDR/NVMe; load only when requested |

The default plan on a 16 GiB M3:

```
device budget             10.89 GiB  (92% of the 11.84 GiB recommended set)
dense/attention            1.69 GiB
state + workspace          1.06 GiB
expert cache               8.14 GiB
expert store on disk      12.81 GiB
```

`--expert-cache-gib` overrides the cache size. `--memory-fraction` moves the
wired budget. A 32 GiB Mac fits the full expert table and should disable NVMe
paging.

## Loading and alignment

Safetensors tensor offsets are only 8-byte aligned (often `6 mod 16`). MLX's
vectorized copy paths assume a more aligned source and silently produced
garbage/NaNs. Whole tensors are therefore read straight into MLX-owned memory
(`MlxTensorStore::load`), and `load_rows` copies each mapped slice through a
64-byte-aligned staging buffer before handing it to MLX. Expert slices are read
directly from a process-lifetime read-only mmap, so the source pages remain
file-backed and reclaimable by macOS.

## Kernel layout

The oQ layout is the oMLX runtime layout:

- Sliding `attn.in_proj` rows: `q | k | v | r | gate | sink`.
- Full `attn.q_proj` rows: `q | r | gate | sink`.
- Full `k_proj`/`v_proj`: projection rows followed by dynamic-conv taps.
- `mlp.experts.w13`: interleaved `[gate0, up0, gate1, up1, ...]` rows.
- NVFP4 experts: `global_scale / (448 * 6)` is applied after the matmul.

## Current validation

Against an independent MLX layer-0 reference and the oMLX Python model:

- Embedding, Q/K/V/R projection, clipping, relative table, mask and sink:
  exact.
- Attention: exact after porting oMLX's decode/verify Metal kernel and fixing
  the short-convolution weight-dtype rounding.
- Post-attention conv / MLP input: exact for the layer-0 trace.
- Router logits, route IDs and route weights: exact for the layer-0 trace.
- Expert math: 8.2e-8 relative RMS (float32 summation noise) with the same
  routes. The earlier 4e-3 gap was not the gather kernel: oMLX's
  `verify_experts.gather` is designed to reproduce `gather_qmm` bit for bit.
  It was the NVFP4 tensor-scale placement. oMLX applies
  `global_scale / (448 * 6)` in the matmul output dtype (bf16) before the fp32
  activation, and folds the w2 scale into the fp32 route weights before the
  weighted sum. Matching that placement closed the gap.
- Layer-0 output: bit-exact after the MLP short convolution.
- Full 48-visit trace (5 prompt tokens): visits 0-6 are bit-exact. Divergence
  starts at visit 7 with 1.6e-5 relative RMS. It is two bf16 output elements
  flipping by one ulp because oMLX's router normalization and the expert sum
  reduce in a different float32 association order (7.6e-8 on the route
  weights); there is no structural mismatch. Full-model logits agree on the
  argmax at every prompt position, with 3e-3 to 1e-2 relative RMS.
- The first full-attention layer (layer 5) needed two dynamic-conv fixes:
  adding the bf16 static and dynamic taps in float32, and rounding the conv
  result to the activation dtype before casting to the output dtype.
- Coherent smoke: `The capital of France is` -> ` Paris.`; a 41-token country
  prompt answered ` Brussels.`. This is a smoke check, not parity acceptance.

## Next parity work

The decode and short-prefill attention paths now use the oMLX Metal kernels.
For prefill blocks longer than 32 queries the current fallback runs the decode
kernel per query row; it is coherent but slower, and does not yet use oMLX's
`flash_banded_attention` prefill kernel.

The routed-expert path uses `gather_qmm` over a per-layer stack of the selected
experts, matching oMLX's short-block math. oMLX's `verify_experts.gather` only
reorders the same per-pair arithmetic to reuse weights, so it is a throughput
optimization, not a parity requirement. The depth-mix kernel is already the
oMLX kernel.

On this 16 GiB M3 the expert table does not fit. Expert reads now use an
optional compact store: one aligned record per expert, one `pread` per expert,
and `gather_qmm` over the selected experts. The matched 5-token prompt runs at
about 3.1 tok/s prefill and 3.1 tok/s decode for 32 generated tokens, up from
0.25/0.88 with scattered safetensors reads. That is faster than oMLX 0.60
(2.2 tok/s) on the same prompt. A 22-token chat prompt prefills at 4.5 tok/s and
decodes at 3.0 tok/s.

For prefill blocks of 128 or more query tokens, sliding layers use the ported
oMLX flash prefill kernel; full-attention layers stay on the row-wise decode
kernel. The threshold is tunable with `--flash-prefill-min-tokens`.

Layer-0 flash attention is bit-exact with oMLX on a 242-token prompt. At the
full-model level the mixed path (flash on sliding layers, row-wise on full
layers) is closest to oMLX: 4.7e-2 relative RMS at the last position, versus
5.8e-2 for row-wise everywhere and 1.35e-1 for flash on every layer; argmax
matches in all three. Full-attention layers avoid the flash kernel because
oMLX's long full-attention path uses NAX, which the flash kernel does not
reproduce. Long-prompt wall time varies with system load and is not used to
rank the kernels.

The store is generated outside the repository:

```
python3 tools/build_mlx_expert_store.py \
  --model <model-dir> \
  --out <cache-dir>/Inkling-2-Mini-oQ4e-mtp-expert-store
```

It is ~12.8 GiB. The runtime falls back to safetensors when `--expert-store` is
not supplied.

### Expert cache policy: CUDA-matched LFRU + pinning

The unified-memory expert cache uses the CUDA VRAM cache's policy:

```
score = last_used + hit_count * expert_evict_freq_bonus
```

- `expert_evict_freq_bonus` defaults to 64 (`--evict-freq-bonus`, or
  `ZEROMOE_MLX_EVICT_FREQ_BONUS`). Hit counts halve every 4096 hits, matching
  the CUDA cache's decay so a once-hot expert does not stay sticky after a
  topic change.
- Eviction picks the minimum score among entries that are not pinned.
- A pinned set is excluded from eviction, mirroring `ExpertLocation::pinned`.

The residency tiers also mirror the CUDA settings:

| Setting | MLX flag | Default |
|---|---|---|
| Pinned hot-set budget | `--pinned-experts N` | 1024 |
| Per-layer pins (0 = auto) | `--pin-topk-per-layer N` | 0 |
| Pin distribution | `--pin-strategy per_layer_topk\|global_topn` | `per_layer_topk` |
| Global-strategy floor | `--pin-global-floor-per-layer N` | 1 |
| Tier-2 unpinned prewarm | `--pin-vram-lru-fraction F` | 0.0 |
| Runtime pin after N hits | `--pin-threshold N` | 8 |
| Decode-time repin | `--expert-repin`, `--expert-repin-swaps`, `--expert-repin-min-hits` | off, 4, 2 |

`--usage-file PATH` ranks the startup set. Tier 1 loads and pins the selected
experts; Tier 2 prewarms the next-ranked experts but leaves them evictable. The
pin budget is capped at 75% of the estimated cache slots so a small
`--expert-cache-gib` cannot consume the dynamic reserve. Runtime pinning also
stops at that budget. If every dynamic slot is ever exhausted, the cache evicts
the coldest pin and logs a warning rather than failing the load.

On the 16 GiB M3 the automatic plan gives an 8.14 GiB expert cache. Held-out
five-prompt misses (20-prompt survey, 1,024 pins):

| `--expert-cache-gib` | Misses | Evictions | Swap used after |
|---:|---:|---:|---:|
| 8.14 (auto) | 1,764 | 848 | 3.8 GB |
| 9.5 | 1,407 | 154 | 3.8 GB |
| 10.5 | 1,376 | 0 | 5.3 GB |

9.5 GiB cuts misses 20% with no extra pressure; 10.5 GiB adds only 2% and
starts swapping. The default stays conservative for other apps, but 9.5 GiB is
the recommended ceiling for this 16 GiB machine.

`--dump-usage PATH` writes the per-(layer, expert) route histogram in the shared
`layer expert count` format. `--prompt-file PATH` runs each non-empty line as a
prompt in one process, resetting the model state between prompts but keeping
the expert cache (a session).

### Survey and residency results

The initial survey set is `bench/inkling2_survey_prompts.txt` (the first five
entries of the project's mixed survey set). Five-prompt session on the 16 GiB
M3, 85 prompt tokens and 160 decoded tokens:

| Residency | Expert misses | Evictions |
|---|---:|---:|
| cold, no usage file | 5,173 | 3,233 |
| Tier-2 prewarm only, 30% (unpinned) | 4,655 | 3,315 |
| CUDA-matched: 1,024 pinned + no Tier 2 | **4,102** | **3,186** |

Pinning cuts misses by 12% versus the unpinned prewarm and 21% versus cold.
The five prompts touch 2,879 distinct experts against 1,940 cache slots, so the
cache remains capacity-bound; most of the remaining misses are prompt-specific
experts outside the shared hot set.

Held-out prompt (France, not in either survey), 32 decoded tokens:

| Residency | Misses | Evictions |
|---|---:|---:|
| cold | 1,709 | 0 |
| 5-prompt survey, unpinned 30% | 1,241 | 0 |
| 20-prompt survey, 1,024 pinned | **941** | 14 |

The broader 20-prompt survey (`inkling2_usage_20p.txt`, 2,927 rows) generalizes
better to a held-out general-knowledge prompt than the 5-prompt set.

Held-out general-knowledge set (`bench/inkling2_heldout_general.txt`, five
prompts not in either survey), 51 prompt + 40 decoded tokens:

| Residency (20-prompt survey unless noted) | Misses | Evictions | Decode |
|---|---:|---:|---:|
| cold, no usage file | 2,629 | 689 | 1.37 tok/s |
| Tier-2 prewarm 30%, no pins | 2,095 | 731 | 1.81 tok/s |
| 512 pins | 2,145 | 717 | 1.76 tok/s |
| 1,024 pins, 5-prompt survey | 1,897 | 981 | 2.75 tok/s |
| **1,024 pins, 20-prompt survey** | **1,764** | 848 | **3.03 tok/s** |

The 20-prompt survey with 1,024 pins cuts misses by 33% versus cold and 16%
versus Tier-2-only. A 512-pin budget is worse than Tier-2-only on this held-out
set: the pinned-but-unused experts consume dynamic capacity. The pin budget
must cover enough of the workload; 1,024 is the CUDA default and works best
here. The 1,024-pin rows also pay a 1.8-2.4 s startup preload.

Wall-clock varies with OS page-cache state; miss and eviction counts are
deterministic and are the primary comparison. The earlier pinned 5-prompt
wall-clock was discarded because the data volume was 99% full at the time.

Eviction-policy A/B at 8 decoded tokens per prompt:

| Policy | Misses | Evictions |
|---|---:|---:|
| LRU (`--evict-freq-bonus 0`) | 3,428 | 1,488 |
| LFRU, bonus 64 (default) | 3,418 | 1,478 |
| LFRU, bonus 4096 | 3,397 | 1,457 |

The policy difference is small at this cache size; the frequency term matters
for longer, single-topic sessions where the working set fits and repeated hits
compete with new experts.

Wall-clock numbers for the pinning run are omitted deliberately: the internal
data disk was at 99% capacity (5.2 GiB free) during that run, and expert reads
degraded from ~2 ms to 20-50 ms per 4.3 MiB record. Miss counts are
deterministic and remain comparable; rerun wall-clock after freeing disk space.

### Expert I/O prefetch

`--no-expert-prefetch` disables the background reader; it is on by default.
During decode, the runtime records each visit's routed experts and, on the next
token, prefetches the previous token's routes for visits up to
`--expert-prefetch-window` ahead (default 4). The worker only performs `pread`
into a 256 MiB host staging buffer; it makes no MLX calls. The main thread
materializes staged records when it needs them, so no MLX object is touched
from two threads.

Measured behavior:

- On the 8.14 GiB default cache, a single prompt's working set fits and the
  previous token's experts are the most recently used; they are still resident,
  so prefetch stages nothing. It does not help a workload that already fits.
- Under 2 GiB cache pressure, the previous token's experts are evicted. Over 32
  decode tokens prefetch staged 104 records, dropped 22, and consumed 60 (35
  jobs, 0.13-0.23 s of background read). In the first cold pair, load time fell
  from 17.4 s to 15.6 s and decode rose from 1.16 to 1.29 tok/s. Alternating
  16-token warm runs were within noise.
- Ceiling: when the compact store is page-cached, a miss is dominated by host
  component copies and `mx::copy` to the GPU, not `pread`. Prefetch removes only
  the read. It matters most when the disk is cold or throttled, which is exactly
  when the earlier 20-50 ms/miss runs occurred.

The remaining stall is new experts that were not in the previous token's route
set; those cannot be predicted from token-to-token reuse.

### Zero-copy expert records

The compact store already returns one aligned record per expert. Materializing
an expert used to copy every component (`w13`, scales, `w2`, ...) into a
separate host buffer before the GPU upload. The components are now zero-copy
host views into that one record, kept alive by a shared owner until the last
view is released. This removes a ~4.3 MiB memcpy per miss from the critical
path; the same bytes are uploaded.

Matched France decode, 32 tokens, 8.14 GiB cache: expert load fell from
3.59-3.61 s to 3.26 s. At 2 GiB cache, 16 tokens: load fell from 4.36-4.50 s
to 2.58 s and decode rose from 2.67-2.71 to 3.85 tok/s. The 2 GiB comparison
also benefited from a warmer page cache; the change itself is strictly fewer
copies.

The GPU upload then became the next lever. Each expert record is now copied to
the GPU **once** as a `uint8` array and its components are typed `mx::view`
slices of that buffer, replacing 4-6 separate `mx::copy` calls per expert.
Matched France decode: 8.14 GiB load 3.26 -> 2.99 s and 32-token decode
3.40 -> 4.23 tok/s; 2 GiB 16-token load 2.58 -> 2.44 s and decode
3.85 -> 4.24 tok/s. Full-model logits against oMLX are unchanged (same
relative RMS and argmax at every prompt position), so the typed views are
value-identical.

The upload still runs on the main thread; overlapping it would require a
second MLX stream with an explicit event dependency.

The decode loop still waits on the router indices once per layer to discover
cache misses. Instrumentation on the matched 32-token run puts that wait at
7.4-8.0 s (GPU work for the preceding attention/router segment) and host
dispatch at 3.7-4.3 s, of which 3.6-4.2 s is blocking expert loading; pure
slot-map and stack bookkeeping is ~0.08 s. A device-side slot map would
therefore save under 1%, so it is not worth implementing on its own. Usage
pinning/preload is a cold-start optimization, not a steady-state fix. The useful target
is overlapping the NVMe expert loads with GPU work, for example by prefetching
each layer's previous-token experts during decode.

## ANE

MLX does not expose the Apple Neural Engine. `backends/mlx/ane_bridge.mm` reports
ANE availability through Core ML and is the boundary for a future
MLProgram/Core ML subgraph path. The first milestone runs the graph on the Metal
GPU.

## Build

```bash
cmake -S . -B build-mlx -DCMAKE_BUILD_TYPE=Release -DZEROMOE_MLX_ONLY=ON
cmake --build build-mlx -j
./build-mlx/zeromoe_mlx --model /path/to/mlx-model --prompt "Hello" --ctx-size 2048
```

The full build also adds `zeromoe_mlx` on Apple Silicon when `ZEROMOE_MLX=ON`
and MLX is found.

## MiniCPM5

Checkpoint: [`anerjy/MiniCPM5-15B-A2.5B-oQ3h-mlx`](https://huggingface.co/anerjy/MiniCPM5-15B-A2.5B-oQ3h-mlx),
revision `b661c974`, 7.14 GB. Code: `backends/mlx/mlx_minicpm5.cpp`.

```
python3 tools/mlx_minicpm5_router_bias.py ~/models/MiniCPM5-15B-A2.5B-oQ3h-mlx   # once
./build-mlx/zeromoe_mlx --model ~/models/MiniCPM5-15B-A2.5B-oQ3h-mlx --chat --prompt "Hello" --ctx-size 4096 --predict 512
```

`--no-think` drops the thinking block and `--system TEXT` adds a system message.

- **Router biases.** The checkpoint stores `e_score_correction_bias` as bfloat16. The values sit near 170-260 and differ
  by about 0.02 within a layer, so the 160 values of a layer collapse to one or two (checked on layers 1, 5, 14 and 27,
  maximum error 0.36-0.65) and the router picks wrong experts. The tool above fetches the float32 values from OpenBMB's
  MLX checkpoint (about 0.1 MB) into `zeromoe_router_bias.safetensors`; the engine refuses to run without them.
- **Experts.** oQh format version 1: 3- and 4-bit codes with one scale per output row, in a basis rotated by signs and a
  256-wide Walsh-Hadamard transform. The engine rotates the activation, runs `gather_qmm` with shared unit scales, and
  multiplies by the row scale. Other oQh versions, group-scaled experts and plain affine experts are rejected.
- **Memory.** Weights 6.64 GiB, KV 0.11 GiB at context 4096, workspace estimate 0.50 GiB: about 7.3 GiB with every
  expert resident. By default the plan is what macOS reports as available at startup (`kern.memorystatus_level`) less
  1 GiB, and at most the working-set budget; `--memory-gib F` sets it by hand. For a 16 GiB Mac use 6-8 GiB. If the
  model does not fit the plan, part of the experts is read on demand (next section). The smallest plan is about 2.2 GiB
  at a short context.

- **Parity check.** Run the engine with `--prompt-ids`, `--force-ids` and `--trace-dir`, then
  `tools/mlx_minicpm5_reference.py`, which runs mlx-vlm's own model with the experts expanded to float32 matrices.

### Paging

- Experts live in two slot pools (3/3/4-bit and 4/4/4-bit layers) of preallocated arrays. A miss is read with `pread`
  straight into its slot by up to six threads. There is no separate expert store to build.
- **Prompt.** All prompt chunks go through one layer before the next layer starts, so a layer's experts are read once.
- **Decode.** Waiting for each layer's routes means 27 GPU round trips per token. Instead the whole token runs as if every
  expert were resident; the routes seen then name nearly all missing experts, which are read together, and the pass
  repeats from the first layer that missed.
- **Exactness.** On Metal, logits are bitwise equal between the resident plan and 6, 4 and 2.6 GiB plans at the same
  `--prefill-chunk`, checked with every pass fixed at 8 tokens (52-token prompt, batches of 8 and 32), and at 6 and 4 GiB
  for a 1,436-token prompt. Normal draft runs can still differ, because the policy picks pass sizes from timings.
- **Large prompt batches** gather the layer's experts into a compact array first. MLX uses its fast sorted kernel only from
  four rows per matrix in the weight array, which a whole pool never reaches.
- **Eviction.** LFRU with a bonus of 4 per use (`--evict-freq-bonus`). Replaying the routes of 10 held-out prompts (IQ2_M
  routes, 26 of 27 MoE layers) gave, in MiB read per decoded token after a 256-token prompt:

  | Expert memory | bonus 0 (LRU) | 4 | 16 | 64 | 1024 |
  |---|---:|---:|---:|---:|---:|
  | 1.36 GiB | 165 | 164 | 178 | 300 | 333 |
  | 2.20 GiB | 88 | 85 | 94 | 176 | 229 |
  | 3.20 GiB | 39 | 35 | 40 | 69 | 127 |
  | 4.20 GiB | 14 | 11 | 13 | 23 | 53 |

- **Usage survey.** `--dump-usage` and `--usage-file` work, but a warm start changes little: decode misses are the same
  after the first tokens, and prompt reads fall by 1-16% depending on the plan. Pinning a survey's experts was clearly
  worse than letting the cache adapt, so nothing is pinned.
- Bypassing the macOS file cache for expert reads made no difference in speed (12.2 against 12.0 tok/s at 6 GiB) or in
  free memory; it stays bypassed so that the plan covers all memory the model uses.

### DSpark draft

`--draft PATH` takes [`MiniCPM5-15B-A2.5B-DSpark-Q4_K_M.gguf`](https://huggingface.co/keinebenutzer/MiniCPM5-15B-A2.5B-DSpark-Q4_K_M.gguf)
(255 MB) or OpenBMB's BF16 checkpoint directory, which is quantized to 4 bits while loading. The draft reads the outputs
of layers 1, 7, 13, 19 and 25 and proposes 7 tokens per pass. Every emitted token is the target's own pick, for greedy
and for sampled decoding. `models/spec/window_policy.hpp` chooses how many proposals to verify from the draft's
confidence and measured pass times, and stops drafting while it does not pay. Pass times are measured at load, because
the first use of a batch size compiles Metal pipelines; without that the policy could give up at once.

The policy runs with `patient = true` here. Without it one slow round, often the first after a prompt, stopped the draft, and
the pauses between trials then doubled although every checked token was right: the math prompt gave 68 or 39 tok/s from run to
run. With it four runs of 150 tokens gave 69-71 tok/s, thinking on and off; the general prompt gave 38-40, plain decoding
42 (one run, math prompt). CUDA models that share the policy keep the old behaviour, which was not measured again.

Batches of different size round differently, so greedy text can differ from plain decoding at near ties. llama.cpp shows
the same on CUDA.

### Results (2026-12-25)

MacBook Air 13" M3 (`Mac15,12`, 16 GiB), macOS 26.7.3, MLX 0.32.5, `MiniCPM5-15B-A2.5B-oQ3h-mlx` (7.14 GB), DSpark
Q4_K_M, context 2048, greedy, up to 150 tokens, prompts of 21-52 tokens. GPU idle before each run, load average 2-6.
Math at 6 and 7 GiB: commit `f9621eb0`, two alternating runs each. The rest: `d3474ee6`, mostly one run per cell; later
commits changed only paged prompts, buffer sizes and the plan.

| Plan | Prompt | Plain tok/s | DSpark tok/s | Tokens per target pass |
|---|---|---:|---:|---:|
| 7.6 GiB, all resident | math | 39.3, 44.1 | 75.2 | 6.2 |
| 7.6 GiB, all resident | code | 38.9 | 68.3 | 4.8 |
| 7.6 GiB, all resident | general | 37.5 | 34.7 | 1.1 |
| 7.6 GiB, all resident | Chinese (67 tokens) | 38.4 | 32.8 | 1.0 |
| 7 GiB | math | 21.6, 21.7 | 29.8, 29.0 | 5.1 |
| 6 GiB | math | 15.1, 15.5 | 19.2, 19.1 | 4.8 |
| 6 GiB | general | 15.2 | 14.7 | 1.0 |
| 5 GiB | math | 10.2 | - | |

- The draft is off unless `--draft` is given. Use it for math and code. On text it cannot predict it costs about 14% over 120
  tokens (first trial drafts) and about 5% over 450 tokens (Chinese; 38.2 against 40.2 tok/s, one run each). The policy
  now waits up to 96 tokens between trials instead of 24; with 24 the 450-token run gave 34.3 tok/s. A new prompt is
  tried again within a few tokens.
- **Fully loaded with a draft needs 7.7 GiB** (7.66 at context 2048, 7.72 at 4096): use `--memory-gib 8`. The table's 7.6 GiB
  draft runs predate the draft's workspace being counted; that setting now reads some experts from disk.
- A 1,436-token prompt takes 4.0 s resident and 7.0 s at 6 GiB from a cold cache (10.2 s before `f9621eb0`).
- Peak memory footprint at 6 GiB: 5.79 GiB (short prompt), 5.96 (1,436 tokens), 5.97 (1,436 tokens and draft). At 7 GiB:
  6.78 with a draft. Resident without a draft: 6.97-7.45.
- Throughput varies: under sustained load one 7 GiB run gave 17.1 tok/s.
- The first version, which copied weights out of a file mapping, gave 5.0 tok/s fully resident after a 25 s load.
- **Open:** earlier the same day, several 6 GiB runs did not finish within 24-40 s. The process was waiting for the GPU.
  With the machine quiet the same binary ran normally with no swap growth, so another program using the GPU is likely, but
  GPU use was not recorded during the slow runs.

DSpark with llama.cpp `a48159cd9` on the RTX 3090 (IQ2_M target, Q4_K_M draft, block 7, 200 tokens): math 499, code 405,
general 163, Chinese 94 tok/s, against 191-194 plain; 7.1, 5.7, 2.1 and 1.2 tokens per target pass.

Not tested on a Mac: prompts beyond 1,436 tokens, sampling quality, long sessions, and Inkling 2 after the shared changes to
weight loading and sampling.

### Parity (2026-12-25)

Measured on MLX's Linux CPU build. Reference: mlx-vlm 0.8.6 with MLX 0.33.0, with the same corrected router biases.

- 112 prompt tokens in three batches plus 6 forced tokens: the top token agrees in 9 of 9 frames, logit cosine at least
  0.9981 against mlx-vlm in bfloat16.
- 6 prompt tokens in two batches plus 5 forced tokens: the top token agrees in 7 of 7 frames, logit cosine at least
  0.9981 against mlx-vlm in bfloat16. Layer 0 is bitwise equal.
- Expert sets differ in some rows, by about as much as bfloat16 itself causes. On the two prefill batches, against mlx-vlm
  in float32: 37 of 162 rows for this engine (logit cosine at least 0.9996) and 42 of 162 for mlx-vlm's own bfloat16 run
  (at least 0.9983).
- Tokenizer: 8,617 of 8,617 ids equal to Hugging Face `tokenizers` on a mixed-script text. The single-turn chat prompt
  text equals the checkpoint's template with thinking on and off, with and without a system message.

## Qwen4

Model: [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), `UD-IQ1_S`: 9.75 GB of weights
(file 1) and the n-gram table (file 2). Code: `backends/mlx/mlx_qwen4.cpp`, stage order from llama.cpp's
`src/models/qwen4exp.cpp`.

```
./build-mlx/zeromoe_mlx --model ~/models/Qwen4-35B-A3B-GGUF --chat --prompt "Hello" --ctx-size 4096 --predict 512 --draft mtp
```

`--model` takes the first `.gguf` file or a directory holding one model. The two files must have their original names in one
directory; either may be a symlink, so the n-gram table can live on an external disk.

- **Not loaded.** Token embeddings and the n-gram table are read row by row (16 table rows per token). During a prompt the
  rows of the next batch are read while the GPU computes the current one.
- **Experts** stay in the file's IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S and IQ3_XXS blocks. `mlx_iq.cpp` decodes them inside the matrix
  product.
  Routes are sorted by expert, and up to 8 neighbours with the same expert share the decoding. Other expert formats are
  rejected.
- **Precision.** Dense products and the KV cache use float16; residual streams, norms, the delta net and experts float32.
  float16 was closer to an all-float32 run than bfloat16.
- **Fused stages.** `mlx_qwen4_ops.cpp` runs the steps between matrix products (stream norm and mean, convolution, routing,
  combining) as single Metal kernels.
- **Prompt batches** are 128 tokens by default: 128, 256 and 512 gave 180, 177 and 165 tok/s, and larger ones need more memory.

### Guessing ahead (`--draft mtp`)

The file's multi-token prediction block guesses two tokens per pass and the model checks them in one batch. Every emitted
token is the model's own pick, greedy or sampled. It takes about 0.7 GiB more. When guesses are rejected, only the delta-net
states and the convolution histories have to go back: the state update runs again for the kept tokens from saved inputs. On
the first rejections of a run the result was within 9e-4 of a plain pass, the size of float16 rounding between batch sizes.
`models/spec/window_policy.hpp` stops guessing while it does not pay. Batch sizes round differently, so greedy text can
differ from plain decoding at near ties.

### Paging

If the model does not fit the memory plan (`--memory-gib F`, or what macOS reports as available less 1 GiB, and at most
10 GiB on a 16 GiB Mac), part of the
experts is read on demand.

- One slot pool per expert layout, filled at load, LFRU eviction as for MiniCPM5. `--usage-file` fills it with the experts a
  survey used most, otherwise in index order. `--dump-usage` writes a survey (only while experts are paged).
- **Decode** runs groups of five layers as if every expert were resident, reads what the routes show to be missing, and
  repeats from the first layer that missed, with the delta-net states of the later layers restored. Groups of 3, 5 and 8
  layers gave 16.5, 16.6 and 16.1 tok/s at 6 GiB; the whole model as one group, with pools empty at the start, 11.2.
- **Prompts** go through one layer in runs of 1,024 tokens.
- **Exactness.** Logits and all traced layer tensors are bitwise equal to a fully resident run: 69-token prompt and 12 forced
  tokens at 6 and 4.2 GiB (4.2 GiB before layers were grouped), 2,688-token prompt and 4 forced tokens at 6 GiB.

### Results (2026-12-25)

MacBook Air 13" M3 (`Mac15,12`, 16 GiB), macOS 26.7.3, MLX 0.32.5, commit `350a91cc`, `Qwen4-35B-A3B-UD-IQ1_S`, n-gram
table on an external T7 drive; the fully resident draft runs use the next commit, with the policy change below. Context 2048, greedy, 150 tokens, prompts of 33-50 tokens. The machine was in normal use
(load average 4-7), so rates vary.

| Plan | Prompt | Plain tok/s | `--draft mtp` tok/s | Tokens per pass |
|---|---|---:|---:|---:|
| all resident | math | 29.4, 29.1, 28.3 | 43.6, 40.0 | 2.3, 2.1 |
| all resident | code | 28.7, 29.0 | 38.7, 35.0 | 2.1, 2.1 |
| all resident | general | 29.5, 29.0 | 41.2, 39.7 | 2.2, 2.2 |
| 8 GiB | math | 21.6 | - | |
| 6 GiB | math | 17.6 | 21.4 | 2.1 |
| 5 GiB | math | 15.7 | - | |

| Peak memory footprint | |
|---|---:|
| all resident, 69-token prompt, context 2048 | 9.20 GiB |
| all resident, 2,688-token prompt, context 4096 | 9.44 GiB |
| the same with `--draft mtp` | 9.99 GiB |
| `--memory-gib 6`, 2,688-token prompt, context 4096 | 6.02 GiB |

A 2,688-token prompt takes 15.2 s resident (177 tok/s) and 21.3 s at 6 GiB.

### UD-IQ2_XXS (2026-12-25)

`Qwen4-35B-A3B-UD-IQ2_XXS` (file 1: 11.06 GiB on the internal SSD; the n-gram file, identical to UD-IQ1_S's, on an
external USB drive, a Samsung T7), commit
`0c8ac5ba`, same machine. The experts take 8.67 GiB, so they are always paged on 16 GiB. Three prompts that are not in the
survey, 100 greedy tokens each, context 2048; tok/s over all three:

| Plan | Survey | Plain | Misses | `--draft mtp` | Misses |
|---|---|---:|---:|---:|---:|
| 10 GiB | none | 20.0, 19.5 | 2,402 | 20.2 | 4,150 |
| 10 GiB | `bench/profiles/qwen4_35b_a3b.usage` | 22.2, 22.2, 22.3, 20.3 | 801 | 27.4, 22.0, 25.6, 26.6 | 2,197-2,358 |
| 11 GiB | the same | 24.7, 24.2, 25.3, 25.1, 24.8, 25.2 | 84 | 31.5, 30.2, 31.7, 30.5, 28.7 | 886-945 |

- Spotlight indexing and other programs slowed many runs; these started with Spotlight idle. Left out as disturbed: draft
  runs of 14.7-15.1 (no survey), 17.0 and 18.7 (survey), 17.7 (11 GiB), and a plain run of 17.4 at 11 GiB with 84 misses.
  An early pair for the n-gram comparison (18.9 and 21.9 plain from the USB drive at 11 GiB) is left out too. The draft rates
  vary more than the plain ones.
- **Where the n-gram file is hardly matters.** On the internal SSD plain decode was about 2% faster (25.7, 25.7, 25.4 against
  25.1, 24.8, 25.2 tok/s at 11 GiB, alternating on a quiet machine); with the draft no difference was measurable. Reading the 16
  rows of a token takes 0.4 ms there and 1.4 ms from the USB drive.
- After about 7 minutes of nonstop runs, the last two at 10 GiB fell to 16.2 (plain) and 14.9 (draft) with unchanged misses.
  Heat is the likely cause (no fan), but macOS logged no thermal warning. They are not in the table.
- With no misses (same prompt again) decode runs at 25 tok/s plain and 28-29 with the draft: that is the limit of paging work.
- The survey covers 48 prompts: 12 general ones and every third of `tests/moe_usage_survey/prompts` without the LRU cache one.
- Peak footprint at the default 10 GiB plan, 1,863-token prompt: 9.77 GiB plain, 10.17 GiB with the draft.
- Did not help: other eviction weights (simulated), groups of 10 or 40 layers, smaller prompt batches (more memory, slower).
- Logits and traced tensors are bitwise equal at 5, 6, 9 and 10 GiB, with and without the survey. Decoders match ggml on 5.1
  million random values per new format. **Not compared with llama.cpp on this file.**

### Parity (2026-12-25)

Reference: llama.cpp `a48159cd9`, UD-IQ1_S, 69-token prompt and 12 forced tokens, all 81 positions. llama.cpp rounds
activations to 8 bits, so its own CPU and CUDA runs differ; that difference is the yardstick.

| Comparison | Same top token | Median logit cosine |
|---|---:|---:|
| llama.cpp CPU and CUDA | 74 of 81 | 0.991 |
| this engine and llama.cpp CUDA | 72 of 81 | 0.994 |
| this engine and llama.cpp CPU | 73 of 81 | 0.991 |

- 2,688-token prompt, where attention selects blocks: 12 of 12 forced tokens have the same top token as CUDA, logit cosine
  0.988-0.999 (commit `8cd92bc5`).
- Decoded weights equal ggml's bit for bit for the four expert formats. Token ids equal llama.cpp's on 310 mixed lines
  (5,473 ids).

Sampling (`--temp 0.7 --top-p 0.95`) cost 15 ms per token before it stopped sorting the whole vocabulary; plain decoding of
the same text rose from 20.6 to 28.6 tok/s.

Not tested: other quantizations, contexts beyond 4,096 tokens, long sessions, images, tool calls.
