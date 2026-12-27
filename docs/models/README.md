# Per-model playbook

This directory is the **knowledge store** for per-model tuning. One file per model records the
canonical recipe, the frozen baseline, the tricks applied *and why*, and the gotchas — so that
tuning knowledge survives when work moves to the next model, and so the regression gate
(`bench/regression_gate.sh`) has a frozen baseline to compare against.

The profile fields follow the design review: key by **hardware, model dimensions, quantization,
memory budgets and execution phase**, and record **prefill throughput, time-to-first-token,
decode throughput, peak memory, and the selected strategy**.

| Model | Family (GGUF arch) | Quant | Decode band (tok/s) | Starter profile | Model notes |
|---|---|---|---|---|---|
| Qwen 3.8 Flash | `Qwen4Exp` (`qwen4exp`) | Q2_0 | 39 – 43 | [`qwen38-flash.toml`](../../configs/qwen38-flash.toml) | [`qwen38-flash.md`](qwen38-flash.md) |
| Qwen3.6 35B-A3B | `Qwen` (`qwen35moe`) | UD-IQ2_M | 115.1 – 115.4 | [`qwen36_35b_a3b_iq2m_5060_tg400.toml`](../../configs/bench/qwen36_35b_a3b_iq2m_5060_tg400.toml) | [`qwen36-35b-a3b.md`](qwen36-35b-a3b.md) |
| GLM 5.3 Flash | `GLM5NEXT` (`glm5next`) | AJ-IQ2_XXS | 14.2 (3090), 16.6 (+ 5060 Ti) | [`glm53-flash.toml`](../../configs/glm53-flash.toml) | [`glm53-flash.md`](glm53-flash.md) |
| Ling 3.1 Flash | `BailingMoE3` (`bailingmoe3`) | AD-IQ1_S | 9.0 – 11.5 | [`ling31-flash.toml`](../../configs/ling31-flash.toml) | [`ling31-flash.md`](ling31-flash.md) |
| DeepSeek 4.1 Flash | `DeepSeek_V41` (`deepseek41`) | Q2_K | 1.8 – 3.2 | [`deepseek41-flash.toml`](../../configs/deepseek41-flash.toml) | [`deepseek41-flash.md`](deepseek41-flash.md) |
| GLM 5.3 | `GLM_DSA` (`glm-dsa`) | UD-IQ2_M | 1.8 – 2.4 | [`glm53-dsa.toml`](../../configs/glm53-dsa.toml) | [`glm53.md`](glm53.md) |
| MiMo V2.6 Flash RL | `mimo2` (`mimo2`) | GSQ-RCO 3-bit | Not frozen | [`mimo26-flash.toml`](../../configs/mimo26-flash.toml) (experimental) | [`mimo26-flash.md`](mimo26-flash.md) |
| MiniCPM5 15B-A2.5B | `MiniCPM5` (`minicpm5_moe`) | IQ2_M | 202 – 203 (3090) | [`minicpm5-15b.toml`](../../configs/minicpm5-15b.toml) | [`minicpm5-15b.md`](minicpm5-15b.md) |
| NemoChonk Flash 422B-A24B (Mistral 5 Flash Preview) | `NemoChonk` (`nemochonk`) | GSQ-RCO IQ2_XXS | 16.3 – 16.4 (3090, + 2080 Ti) | [`nemochonk-flash.toml`](../../configs/nemochonk-flash.toml) | [`nemochonk-flash.md`](nemochonk-flash.md) |

New to the project? `zeromoe --model <file>` sets itself up for every model above except Inkling 2 Small,
which needs its profile. [`configs/starter.toml`](../../configs/starter.toml) does the same
from a file. The per-model profiles carry placement and backend choices for one machine and are not portable
defaults. Results without a config: [README](../../README.md#run-a-model).

## Baseline provenance

MiMo V2.6 Flash RL is experimental: it has no frozen baseline yet, and
correctness parity and a regression witness remain pending. The top-level
profile is a correctness starter, not a performance recommendation.

The decode bands above were measured once on the merged master (`b02ed63`), 2026-10-21, on the
box in `docs/GLM5.3-baseline.md` §1: Xeon W-2235 (6C/12T, AVX-512 VNNI), 125 GiB RAM, RTX 3090
(24 GiB, PCIe 3 x16) + RTX 5060 Ti (16 GiB, PCIe 3 x8), two NVMe. The reference binary is
`build/zeromoe`, built Release with a local ggml checkout (`ZEROMOE_GGML_ROOT=<local
llama.cpp>/ggml`) and, for those measurements, a prebuilt ggml tree carrying the early-CPU
scheduler host-node hook. An in-tree ggml build against a manually edited fork silently drops
this hook and disables the CPU lane, see the "gotchas".

The consolidated measurements and benchmark-only profiles are in
[`configs/bench/perf-baselines.md`](../../configs/bench/perf-baselines.md).

## In progress

Qwen3.6-35B-A3B has passed full-graph execution, teacher-forced parity, and the decode performance gates; it is listed with the accepted model profiles above.

Ornith 1.5 122B (`qwen35moe`) is **supported but untuned** via the Qwen35 MoE full-graph adapter. Full-graph prefill and decode pass with zero layered forwards, and teacher-forced routed outputs match llama.cpp. On the RTX 3090 a 1088-token prompt prefills at **103 tok/s** (1024-token batches) and decodes at 24-35 tok/s depending on the usage histogram. It does not implement the Qwen3.8 prefill workflow (whole-layer VRAM block plus op-offload staging), so prompt throughput stays below llama.cpp; see the model note for the gap. See [`ornith-1.5-122b.md`](ornith-1.5-122b.md).

The bands are deliberately wide (≈±15 %) because the models are **not bit-deterministic** under
near-tie routing and single-run decode spread is real (e.g. Qwen 24.6–28.7 tok/s). A regression is
a *sustained* drop below the band, not a single low run.

## When to run the gate (tiered policy)

A full run is ~15 min, so it is not needed for every change:

| Change | Gate |
|---|---|
| Non-graph (tokenizer, config parsing, API server, docs, CPU-only kernels unrelated to the graph) | none — run `make test-components` |
| Graph change in one model (model A) | before merge, run **one other model** as a witness (catches shared-machinery breakage cheaply) |
| Major change / release candidate | run **all six** |

Fast witnesses: `--models qwen38` (single 3090) or `--models ling31`.

## How to re-baseline / run the gate

```bash
bench/regression_gate.sh ./build/zeromoe                  # all six (~15 min)
bench/regression_gate.sh ./build/zeromoe --models qwen38,ling31
bench/regression_gate.sh ./build/zeromoe --models ling31   # one specific model
bench/regression_gate.sh --help
```

The gate prints the binary's sha256 and the checkout revision, runs each model's recipe, extracts
`[REQUEST-DECODE-OUTPUT]` (falling back to `Rates:` `decode=`), and FAILs any selected model with a
missing measurement or an out-of-band rate. Coherence is *not* auto-checked — read the logged text.

## Common gotchas (all models)

- **Build must link the host-node hook.** See the note above; verify with
  `nm -D build/zeromoe | grep sched_early_cpu`.
- **Preflight RAM margin.** `startup_preflight` needs `host_ram_gb + 21.5 GiB` of `MemAvailable`;
  several recipes exceed it on a 125 GiB box. The regression gate uses
  `--force-start` under `scripts/run_capped.sh`, which applies `MemoryMax` and
  `MemorySwapMax=0` to bound the benchmark process.
- **Benign teardown crash.** DeepSeek and GLM 5.3 abort at `exit()` with `CUDA error: driver
  shutting down` (a `ggml` CUDA buffer freed in a static/`unique_ptr` destructor during teardown).
  Decode completes and all metrics print first; it is pre-existing, not a merge regression.
- **Non-determinism.** Judge by long-run coherence, not exact tokens.
