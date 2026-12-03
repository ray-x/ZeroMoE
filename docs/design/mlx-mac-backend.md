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

The decode loop still waits on the router indices once per layer to discover
cache misses. Instrumentation on the matched 32-token run puts that wait at
7.4-8.0 s (GPU work for the preceding attention/router segment) and host
dispatch at 3.7-4.3 s, of which 3.6-4.2 s is blocking expert loading; pure
slot-map and stack bookkeeping is ~0.08 s. A device-side slot map would
therefore save under 1%, so it is not worth implementing on its own. The useful
target is overlapping the NVMe expert loads with GPU work, for example by
prefetching each layer's previous-token experts during decode.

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
