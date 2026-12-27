# Ling 3.1 Flash (BailingMoE3)

- **Arch / family:** `bailingmoe3` → `BailingMoE3`. KDA + gated MLA, 72 layers, MoE layers 4+
  (68) routed experts.
- **Model:** `/path/to/models/ling-3.1-flash/Ling-3.1-flash-AD-IQ1_S-00001-of-00004.gguf`
- **Placement:** no-copy offload graph; 72 GiB DDR pool, 3.0 + 12.5 GiB GPU caches, 3700 pinned
  VRAM slots, GPU assist 3 + assist2 1.

## Starting without a config

`zeromoe --model <file>` is enough (RTX 3090 + RTX 5060 Ti, both PCIe 3.0, 6-core CPU, one run each on 2026-12-26). AD-IQ1_S, prompt of 1,574 tokens, 128 forced tokens: prompt 80-82 tok/s, decode
6.3-6.4 tok/s. The shipped usage survey comes from a very short chat, so a survey of your own work (`<model>.usage` beside the model) should do better.

## Canonical recipe (short decode, 32 tokens)

```bash
LING_DDR_GIB=72 LING_CAP_GIB=95 LING_STOP_GIB=20 \
LING_GPU0_CACHE_GIB=3.0 LING_GPU1_CACHE_GIB=12.5 \
LING_PINNED_VRAM_CAPACITY=3700 LING_OFFLOAD_PINNED=0.5 \
LING_GPU_ASSIST=3 LING_ASSIST2_SLOTS=1 \
LING_USAGE_FILE="$PWD/bench/ling/reference-audit/usage-hi-there-robust4.pin" \
LING_LOG=/tmp/ling-short.log LING_BIN=./build/zeromoe \
bench/ling/reference-audit/run.sh --threads 10
```

Metric: `[REQUEST-DECODE-OUTPUT]` (first output to last output), *not* the shutdown `Rates:` line
(`docs/ling-3.1-flash-benchmark-method.md`).

## Frozen baseline

| Metric | Value |
|---|---|
| Decode (band) | **9.0 – 11.5 tok/s** (measured 10.2–10.3; doc 10.15) |
| Prefill (2 tokens) | ~1.5 tok/s (startup-dominated) |

## Tricks applied (why)

- **No-copy offload graph**: the graph aliases existing VRAM slots and streams cold experts from
  the DDR pool; no MoE weights are copied into the graph.
- Ling batched MMQ selects the patched negative-id skip automatically for graph batches over 64
  tokens. Smaller batches keep valid dummy ids, avoiding the measured two-token prefill regression.
  The threshold also avoids the expert-0 row-compaction overrun on large batches.

- **Long prompts:** `graph_prefill_op_offload` is enabled by default for Ling, copying cold experts to the GPUs in
  batched prefill: 74 tok/s on 2,048 tokens with `prefill_batch_tokens = 2048` against 25 on the CPU path (2026-12-25,
  `configs/bench/perf-baselines.md`). Pass `--graph-prefill-op-offload false` to use the CPU path.

## Gotchas

- **Prompt tags (2026-12-27):** `<role>` and `</role>` are special tokens (157151, 157152). Until this date ZeroMoE sent them as plain text, 12 extra tokens
  for one question, and the server left out `detailed thinking on` when there was no system message. Text and tokens recorded before that, including
  `bench/ling/reference-audit/baseline.tokens`, come from the wrong prompt. Checked against llama.cpp on the CPU, which followed ZeroMoE's 200 tokens on a 1,562-token prompt:
  its first choice was the same token at 193 steps, its second at the other 7 (margins 0.02-1.01).
- Host RAM is the limit on a 125 GiB box: the routed experts are 114.9 GiB. Since 2026-12-13 the dense host copies
  (14.4 GiB) are freed once the graph's device owner holds them, which leaves
  room for a ~100 GiB DDR pool (`--graph-offload-ddr-gib 100`, `host_ram_gb = 118`): 1.0 miss per token, 7.73 tok/s on
  6 prompts x 128 tokens against 5.71 at 64 GiB (`configs/bench/perf-baselines.md`). The recipe below still uses 72
  GiB, and `run.sh` refuses `host_ram_gb` above MemAvailable - 21.5 GiB.
- The decode target (10 tok/s) is met only at the threshold with no margin; treat a drop below 9.0
  as a regression.
- `LING_BIN` must point at the candidate binary — the runner otherwise hardcodes `build-ling/zeromoe`.
- Requires the host-node hook (early-CPU lane) or decode falls to ~3 tok/s.
