# MLX backend on macOS

Status: **working path, layer-0 parity exact, full-model parity in progress**.
The backend loads the oQ MLX checkpoint, tokenizes it, pages routed experts from
the safetensors shards or the compact store, and generates coherent text.
Layer-0 teacher-forced parity is now bit-exact through the routed experts and
the layer output; full-model teacher-forced parity has not been accepted yet.

## Scope

- Platform: Apple Silicon, macOS.
- Format: MLX safetensors directories with `config.json` and `tokenizer.json`.
- First family: `inkling2_loop` (Inkling 2 Mini / Inkling 2 Small).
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
garbage/NaNs. `MlxTensorStore` copies each mapped tensor slice through a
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

For prompts of 128 or more query tokens the runtime uses the ported oMLX flash
prefill kernel; shorter prompts keep the exact decode kernel per row. The flash
kernel is currently slower than the row-wise path at 41 tokens on this M3, so
the threshold is 128.

The store is generated outside the repository:

```
python3 tools/build_mlx_expert_store.py \
  --model <model-dir> \
  --out <cache-dir>/Inkling-2-Mini-oQ4e-mtp-expert-store
```

It is ~12.8 GiB. The runtime falls back to safetensors when `--expert-store` is
not supplied.

### Expert cache policy: LFRU

The unified-memory expert cache is the machine's DDR pool. It uses the same
recency + frequency score as the CUDA cache:

```
score = last_used + hit_count * expert_evict_freq_bonus
```

`expert_evict_freq_bonus` defaults to 64 (`--evict-freq-bonus`, or
`ZEROMOE_MLX_EVICT_FREQ_BONUS`). Hit counts halve every 4096 hits, matching the
CUDA cache's decay so a once-hot expert does not stay pinned after a topic
change. A frequently used expert therefore survives a burst of newer accesses
that plain LRU would evict for.

### Usage collection and preload

`--dump-usage PATH` writes the per-(layer, expert) route histogram in the shared
`layer expert count` format used by `core/route_usage.hpp`. `--prompt-file PATH`
runs each non-empty line as a prompt in one process, resetting the model state
between prompts but keeping the expert cache (a session). `--usage-file PATH`
preloads the highest-count experts at load; each layer gets a byte quota
proportional to its share of the survey routes, and the preload stops at
`--usage-preload-fraction` (default 0.30) so decode still has headroom.

The survey set is `bench/inkling2_survey_prompts.txt` (the first five entries of
the project's mixed survey set). In-sample results on the 16 GiB M3, five
prompts, 85 prompt tokens and 160 decoded tokens:

| Run | Expert misses | Evictions | Load time | Decode |
|---|---:|---:|---:|---:|
| cold, no usage file | 5,173 | 3,233 | 79.1 s | 1.19 tok/s |
| usage preload to 80% | 3,979 | 3,611 | 73.9 s | 1.20 tok/s |
| usage preload to 30% | 4,655 | 3,315 | 75.2 s | **1.63 tok/s** |

A preload that filled the cache (80%) was counterproductive: it read 6.56 GiB
before the first token and left no room, so the first prompt still evicted 259
entries. At 30% (600 experts, 2.50 GiB) the first prompt has zero evictions and
runs at 3.19 tok/s, and the session improves from 1.19 to 1.63 tok/s. Prompts
2-5 still do not improve: the five prompts touch 2,879 distinct experts against
1,940 cache slots, so the cache is capacity-bound and the survey's top set is
mostly the shared cold-start set. Wall time is NVMe-bound, and the run-to-run
spread is dominated by whether the OS page cache still holds the 12.8 GiB
store.

Held-out check (the France prompt is not in the survey), 32 decoded tokens,
same 8.14 GiB cache:

| Preload | Misses | Evictions | Preload time | Load time | Decode |
|---|---:|---:|---:|---:|---:|
| none (warm page cache) | 1,709 | 0 | - | 3.68 s | 3.25 tok/s |
| 30% (612 experts, 2.55 GiB) | 1,241 | 0 | 1.10 s | 2.57 s | **4.11 tok/s** |
| 50% (984 experts, 4.10 GiB) | 1,005 | 38 | 1.69 s | 2.59 s | 3.53 tok/s |
| 80% (1,572 experts, 6.56 GiB) | 745 | 366 | 3.10 s | 7.68 s | 1.93 tok/s |

A modest preload pays for itself on a held-out prompt; filling the cache does
not. The default is 0.30.

At 8 decoded tokens per prompt, the eviction policy A/B is:

| Policy | Misses | Evictions |
|---|---:|---:|
| LRU (`--evict-freq-bonus 0`) | 3,428 | 1,488 |
| LFRU, bonus 64 (default) | 3,418 | 1,478 |
| LFRU, bonus 4096 | 3,397 | 1,457 |

The policy difference is small at this cache size; the frequency term matters
for longer, single-topic sessions where the working set fits and repeated hits
compete with new experts. The default stays at the project's 64.

The decode loop still waits on the router indices once per layer to discover
cache misses. Instrumentation on the matched 32-token run puts that wait at
7.4-8.0 s (GPU work for the preceding attention/router segment) and host
dispatch at 3.7-4.3 s, of which 3.6-4.2 s is blocking expert loading; pure
slot-map and stack bookkeeping is ~0.08 s. A device-side slot map would
therefore save under 1%, so it is not worth implementing on its own. Usage
preload is a cold-start optimization, not a steady-state fix. The useful target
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
