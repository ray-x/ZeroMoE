# MLX backend on macOS

Status: **in progress**. The backend loads the oQ MLX checkpoint, tokenizes it,
pages routed experts from the safetensors shards, and produces non-NaN logits.
Teacher-forced layer-0 parity is not complete yet because the reference runtime
uses custom Metal kernels whose accumulation order differs from equivalent MLX
ops.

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
- Attention: ~3.1e-3 relative RMS difference (manual contraction vs oMLX's
  custom banded/sink kernels).
- Post-attention conv / MLP input: ~4e-3.
- Router selection: exact for the same input, but the selection margin is as
  low as 8e-4, so the upstream 4e-3 difference flips expert routes.
- Expert math: ~3e-3 to 5e-3 for the same input; route flips then dominate.
- Generated text is therefore not coherent yet. A coherent sample is only a
  smoke check; parity requires the reference operation order.

## Next parity work

The reference runtime (`omlx/patches/inkling2/kernels.py`) dispatches three
attention kernels by shape:

- `_decode_attention` for one query,
- `gqa_flash_decode_attention` for short verify/prefill blocks,
- `flash_banded_attention` for prefill blocks of 32 or more queries.

It also uses custom short-convolution, depth-mix, routing and expert kernels.
Bitwise parity requires porting those kernels (or calling the reference
runtime). Equivalent `matmul + softmax` is close but not enough for this model's
near-tie routing.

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
