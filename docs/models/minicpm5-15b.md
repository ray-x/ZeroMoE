# MiniCPM5-15B-A2.5B

GGUF architecture `minicpm5_moe`, family `MiniCPM5`. 28 layers (layer 0 dense), gated GQA attention (32 heads, 2 KV
heads), 160 routed experts (16 used, sigmoid router with a selection bias) plus one shared expert.

**Supported scope:** `MiniCPM5-15B-A2.5B-IQ2_M.gguf` (bartowski, 5,805,700,384 bytes, 5.41 GiB, sha256 `b7632292…6aec6`),
one GPU holding everything (RTX 3090 or RTX 5060 Ti), contexts up to 4096 tokens, text through the CLI.

**Not tested or not supported:** other quantizations, longer contexts, a model that does not fit in VRAM (the graph has no
fallback; startup fails), tied-head GGUFs (rejected), API serving (no chat template yet), tool calls, speculative decoding.

## Run

`build/zeromoe --config configs/minicpm5-15b.toml`. The tokenizer needs a build with PCRE2 (`libpcre2-8`).

## Implementation

`models/base/minicpm5_graph.cpp` builds one GGML graph for prefill and decode; `minicpm5_spec.hpp` validates metadata and
the exact tensor set. Operation and node order follow llama.cpp `a48159cd9` (`src/models/minicpm5-moe.cpp`,
`src/llama-graph.cpp`), including F16 KV cells padded to 256, flash attention with F32 accumulation, the early expansion of
the router weights and the expert views before their additions. Like llama.cpp, the last layer keeps only the row whose
logits are needed. Prefill runs in 512-token batches (`prefill_batch_tokens`).

## Validation (2026-12-25)

ZeroMoE commit `049b1407` (clean tree) with patched ggml `build_ggml_0050`; reference: upstream llama.cpp `a48159cd9`,
`-ngl 99`, flash attention, context 4096. Same prompt and forced tokens in both engines. Results are the same on the
RTX 3090 and the RTX 5060 Ti:

| Check | Result on each GPU |
|---|---|
| Per-layer taps, 240-token prompt + 10 forced tokens: attention, FFN input, router logits/probabilities/weights, MoE and layer outputs | 3,036 / 3,036 tensors bitwise equal |
| Token rows with a different expert set | 0 / 6,511 |
| Logits without taps, 240-token prompt | 201 / 201 frames bitwise equal |
| Logits without taps, 1,500-token prompt (3 prefill batches) | 201 / 201 frames bitwise equal |
| `check_full_graph_moe_run.py --full-fit --require-full-graph-prefill` | pass |

Tokenizer: 8,803 of 8,803 ids equal to `llama-tokenize` on a mixed-script text. The single-turn chat prompt equals the GGUF
template's with thinking on and off, with and without a system message.

Reproduce with `tools/inkling2_reference_trace.cpp` (llama.cpp side), `ZEROMOE_FULL_GRAPH_PROBE_DIR` (ZeroMoE side) and
`tools/compare_minicpm5_trace.py`. Run one ZeroMoE process at a time: the startup preflight refuses a second one.

## Performance (2026-12-25)

Decode: 512-token prompt, 512 generated tokens, context 1024, greedy, 6 threads; three ZeroMoE runs, five llama-bench
repetitions, performance governor. Prefill: random tokens, five repetitions after a warmup. Logs:
`build_mtp_results/20261225-minicpm5-049b1407-pp512-tg512/`.

| GPU | Workload | ZeroMoE tok/s | llama.cpp tok/s | Ratio |
|---|---|---|---|---|
| RTX 3090 | steady decode (graph time) | 203.5 – 204.2 | 205.9 | 0.99 |
| RTX 3090 | prefill 512 | 6,662 | 6,556 | 1.02 |
| RTX 3090 | prefill 2048 | 6,029 | 6,377 | 0.95 |
| RTX 5060 Ti | steady decode (graph time) | 150.0 | 149.0 | 1.01 |
| RTX 5060 Ti | prefill 512 | 4,680 | 4,627 | 1.01 |
| RTX 5060 Ti | prefill 2048 | 4,349 | 4,550 | 0.96 |

Request-level greedy decode is 202.0 – 202.7 tok/s (3090) and 148.8 – 148.9 (5060 Ti). Sampling costs more: about 165 tok/s
on the 3090 with the default temperature (one pre-commit run), because the full logits are read back and sampled on the
host. The first request also uploads the weights and builds the graph; its time to first token was 0.96 – 0.97 s (3090) and
1.17 – 1.18 s (5060 Ti) with the file in the page cache.

## DSpark draft (llama.cpp only)

ZeroMoE's CUDA graph has no DSpark support for this model yet. As a guide to what a port could gain, llama.cpp `a48159cd9`
on the RTX 3090 with the IQ2_M target, `MiniCPM5-15B-A2.5B-DSpark-Q4_K_M.gguf` (255 MB), block 7, greedy, 200 tokens:
math 499, code 405, general text 163 and Chinese 94 tok/s, against 192-194 without a draft.

The MLX backend for Macs supports the draft; see [the MLX design note](../design/mlx-mac-backend.md#minicpm5).
