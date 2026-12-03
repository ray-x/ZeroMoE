# MLX backend on macOS

Status: **working smoke path, parity in progress**. The backend loads the oQ
MLX checkpoint, tokenizes it, pages routed experts from the safetensors shards,
and generates coherent short-prompt text. Layer-0 teacher-forced parity is exact
through the MLP input; the routed-expert gather path remains ~4e-3 relative and
full-model teacher-forced parity has not been accepted yet.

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
- Expert math: ~4e-3 relative RMS for the same routes; the remaining gap is the
  reference's expert gather path (`gather_qmm`/`verify_experts`) versus the
  per-expert `quantized_matmul` used here.
- Layer-0 output: ~3.7e-3 relative RMS, amplified by the MLP short convolution.
- Coherent smoke: `The capital of France is` -> ` Paris.`; a 41-token country
  prompt answered ` Brussels.`. This is a smoke check, not parity acceptance.

## Next parity work

The decode and short-prefill attention paths now use the oMLX Metal kernels.
For prefill blocks longer than 32 queries the current fallback runs the decode
kernel per query row; it is coherent but slower, and does not yet use oMLX's
`flash_banded_attention` prefill kernel.

The remaining numerical gap is the routed-expert path. oMLX gathers experts
with `gather_qmm`/`verify_experts` and a slot cache; this backend still runs one
`quantized_matmul` per selected expert. Porting that gather path is required for
teacher-forced route parity. The depth-mix kernel is already the oMLX kernel.

On this 16 GiB M3 the expert table does not fit. After switching expert reads
from random mmap faults to batched `pread`, batching MLX copies per layer, and
using `gather_qmm` over the selected experts, the matched 5-token prompt runs at
about 1.2 tok/s prefill and 1.5 tok/s decode for 32 generated tokens (from
0.25/0.88 before). Expert loading is still 16-18 s of a 21-25 s run; the
remaining gap to oMLX (2.2 tok/s) is expert read throughput and host-side route
mapping, not MLX copies (copy time is ~0.1 s).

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
