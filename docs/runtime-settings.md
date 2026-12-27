# Runtime settings: host-node mode, CPU threads, CUDA schedule

Three environment variables control how the Qwen4Exp CPU/GPU decode path executes. They interact, so they are
documented together. All numbers below were measured on the project's reference box (Xeon W-2235, 6 cores / 12 threads,
RTX 3090, Qwen3.8-Flash-Next UD-IQ1_M, plain 22 GPU / 26 CPU layers unless stated), 80-token decode, idle machine,
interleaved repetitions. Methodology and raw results: `tests/option_b_split_reverify_howto.md` sections 14-16.

## `ZEROMOE_QWEN4EXP_HOST_NODE`

**History only:** the settings it needs (`qwen4exp_cpu_offload*`) were removed on 2026-12-26 because it was slower. The variable has no effect.

| | |
|---|---|
| Values | `1` enables. Unset or anything else = off (only the first character `1` counts). |
| Default | off |
| Scope | Qwen4Exp full-graph **decode** only (`S == 1`). Prefill is unaffected. |
| Needs | Qwen4Exp full-graph decode (the default); TOML `qwen4exp_cpu_offload = true` and `qwen4exp_cpu_offload_layers = [...]`; complete preloaded DDR expert arenas for those layers (`ram_preload_all_experts = true`). |

**What it does.** Each layer listed in `qwen4exp_cpu_offload_layers` has its routed-MoE FFN replaced by a `GGML_OP_CPY`
marker. While the CUDA graph is captured, the marker expands to *device-to-host copy -> `cudaLaunchHostFunc` callback ->
host-to-device copy*. The callback runs the CPU MoE (a ggml `MUL_MAT_ID` graph over the DDR arena) and returns the already
weighted, reduced result. The CPU work therefore lives *inside* the captured CUDA graph, so the whole decode graph is a
single backend split (`splits=1`, `transitions=0` in the `[GGML-QWEN-FULL]` log) instead of ~50-100 scheduler splits.

**Important behaviours**

* Offload layers configured but this variable unset: full-graph decode is disabled with
  `[GGML-QWEN-FULL-DECODE] disabled: CPUOffload layers are configured, but the opt-in cudaHostNode bridge is disabled`
  and decode falls back to the layered path.
* A layer that also has a planned Option-B static hot/cold split keeps the split; the whole-layer marker is bypassed for it.
* Enabling it makes the CUDA schedule default to `blocking` (see below).
* A CUDA *conditional* node cannot contain host nodes (instantiate fails with `invalid argument`), so host-node mode cannot
  be combined with `ZEROMOE_QWEN4EXP_MASTER_GRAPH` conditional bodies. See howto section 10.
* Detailed Qwen graph and replay timing follows `--verbosity 5`. DEBUG timing can add synchronization overhead; the Phase 2 + host-node path has had profiling-only failures, so use it for diagnosis rather than performance measurement.

**Performance.** Not a throughput feature today. Plain scheduler-split decode: **28.0 tok/s**. All 26 CPU layers as host
nodes: **22.6 tok/s** (81%) with the blocking schedule, 18.2 tok/s with the old spinning schedule. Use it when you need a
single captured graph (the Phase 2 master-graph gate requires it), not for speed.

### Host-node CPU thread placement

Host-node mode pins its CPU worker threads to distinct CPUs in the process's
allowed affinity set. The matched A/B showed 26.25 tok/s with pinning versus
22.70 tok/s without it (+15.6%, identical output). Pinning is fixed on for
host-node mode; it is not applied to scheduler-split execution.

### Host-node GPU weighted reduce (fixed on)

The measured GPU reduce policy is now fixed: it improved Qwen host-node decode by 1.65%. The callback returns unweighted expert outputs, and the GPU applies router weights and sums after the marker.

| | |
|---|---|
| Values | `0` disables; anything else / unset = enabled |
| Default | on, only takes effect when `ZEROMOE_QWEN4EXP_HOST_NODE=1` |
| Effect | The callback returns the unweighted `[D, topk]` expert outputs (no CPU weighted-reduce tail, no weights D2H); the GPU does mul by router weights + sum over topk after the marker. |

Measured (6 interleaved runs each, idle box): 26.46 vs 26.03 tok/s (+1.65%, every ON run >= every OFF run except one). Output text identical in the checked pair; the reduction order differs from the CPU path so it is not guaranteed bit-identical.

## CPU thread count (`-t`, `--threads`)

CPU worker threads use the same global option for every model. Set `--threads N` on the
ZeroMoE command line or `omp_max_threads = N` in the config. If unset, ZeroMoE uses its
automatic process-wide thread limit. The old model-specific `*_CPU_THREADS` environment
variables and `ZEROMOE_QWEN_HOST_NODE_THREADS` were removed.

## `ZEROMOE_CUDA_SCHEDULE`

**History only:** removed on 2026-12-27; ZeroMoE always uses `auto`.

| | |
|---|---|
| Values | `auto`, `blocking`, `spin`. Anything else, including unset or empty, selects the default. |
| Default | `auto` (`cudaDeviceScheduleAuto`). **Exception:** `blocking` when `ZEROMOE_QWEN4EXP_HOST_NODE=1` and this variable is unset/empty. An explicit value always wins. |
| Effect | Sets the CUDA device scheduling flags once per device at startup (`cudaSetDeviceFlags`). Logged as `[CUDA-SCHEDULE] device=N mode=...`. Controls how a thread waits in `cudaStreamSynchronize`/event waits: `auto` and `spin` busy-wait, `blocking` sleeps and is woken by an interrupt. |

**Why `auto` is the default.** With CUDA graphs on, blocking wake-up latency hurt full-graph decode (about 5.8 ms/token in
`cudaStreamSynchronize` vs 0.9 ms with `auto`), and llama.cpp itself never overrides the mode. In plain scheduler-split mode the
generation thread is part of the OpenMP team, so spinning costs nothing extra.

**Why host-node mode uses `blocking`.** The CPU callback runs on a CUDA driver thread that acts as OpenMP team master while the
generation thread waits in `cudaStreamSynchronize`. A spinning wait burns a 13th runnable thread on a 12-logical-CPU machine and
every OpenMP barrier stalls on stragglers. The wait happens once per token here, so the wake-up latency is irrelevant.
Measured: 18.18 -> 22.63 tok/s (+24.4%).

`spin` is available but has no measured use case.

## Recommended combinations

| Mode | `HOST_NODE` | `--threads` | `CUDA_SCHEDULE` | `OMP_WAIT_POLICY` |
|---|---|---|---|---|
| Plain scheduler-split decode (22/26, Option-B 0/44/4) | unset | auto | unset (`auto`) | leave default (spinning) |
| Host-node / single-graph capture | `1` | auto | unset (auto-selects `blocking`) | leave default |
| Limit CPU workers for any model | unchanged | `--threads 11` | `auto` | leave default |

Leave `OMP_WAIT_POLICY` and `GOMP_SPINCOUNT` at their defaults: on 0/44/4, passive waiting cost 11% (30.43 vs 34.31 tok/s) and
`GOMP_SPINCOUNT=1000` cost 6%, even though a CPU-only microbenchmark favours passive (threads idle during GPU phases between CPU
splits, so waking them every split costs more than spinning saves).

Also check before benchmarking: another process using the CPU or GPU (a compile, `llama-bench`, a second `zeromoe`) inflates
or blocks results; the engine's preflight refuses to start if free RAM/VRAM is insufficient.

## Decode graph setup: arena borrowing and bootstrap (defaults)

The engine prepares reusable device arenas at startup and the first decode graph borrows compatible arenas, so graph construction
 takes ~0.1 s instead of 3+ s. If a borrowed build fails, it releases retained owners and retries with fresh arenas. This policy is fixed; the lazy-bootstrap and force-recreate env overrides were retired.

For Option-B per-expert split configs the startup step also uploads the ~13 GiB split arena once (+~2.7 s startup) and keeps it resident while prompts
are short; a long prompt (roughly more than ~120 tokens on a 24 GiB card) releases it before prefill and rebuilds it for that request's decode.
See `tests/option_b_split_reverify_howto.md` section 18 for measurements.

## Qwen full-graph prefill state handoff

A chunked prompt keeps the state at the end of each chunk in a device buffer, which the next chunk loads. Before
2026-12-06 every chunk after the first started from zero state with this setting on.

**History only:** `qwen4exp_prefill_state_handoff` was removed on 2026-12-27 and the handoff is always off (same speed, 0.8-1.5 GiB more VRAM).

For Qwen full-graph inference, `qwen4exp_prefill_state_handoff = true` keeps
prefill GDN state on the GPU for decode and defers host readback until a layered
fallback needs it. The default is `false`. It retains the prefill scheduler's
activation workspace during decode (about 0.18 GiB in the latest 3090 pp23
test, plus reusable GPU zero-state buffers; size depends on prompt shape and
placement). Fresh prefills use immutable CUDA zero-state inputs instead of
clearing and uploading recurrent state on every request. KV and PLE host snapshots remain
available. Prompt caching, MTP, and compact expert staging use the host path.
The environment override was removed; use the TOML setting. The A/B runner
generates temporary configs with the setting toggled for each arm.
See [the state-handoff A/B guide](../tests/qwen4exp_state_handoff_howto.md) for
reproduction commands, measured timings, and the memory tradeoff.
Full-GPU Qwen graphs omit the artificial CPU staging node and compute the
prefill output projection on GPU. `tests/qwen4exp_bee_fullgpu_compare.sh`
checks warm prefill and matched first-to-last decode performance against Bee.

## Qwen4 sparse attention

`qwen4exp_sparse_attention = true` (default `false`) runs a full-attention layer that carries an indexer the way
llama.cpp does: each token scores the mean key of every earlier block of 4 positions, keeps the best `top_k / 4` blocks
and its own incomplete block, and attends to those cells only. Up to `top_k` (2048) tokens of context this is dense
attention, with bitwise identical output. It works with plain prefill and decode; MTP, the prompt cache, a decode
window, a second GPU and layer ranges are refused. The decode key cache adds 640 bytes per context position per
indexer layer (0.24 GiB for 10 layers at 40K context).

Qwen4-35B-A3B UD-IQ4_NL, RTX 3090, 2026-12-06 (dense / sparse, tok/s):

| Prompt tokens | Prefill | Decode |
|---|---|---|
| 5,873 | 4562 / 4415 | 119.8 / 110.6 |
| 14,527 | 4189 / 4058 | 115.9 / 108.5 |
| 29,693 | 3443 / 3199 | 111.0 / 107.7 |

On a 13,425-token prompt, teacher-forced for 16 frames against llama.cpp `a105b192`, the mean logit cosine was
0.961-0.975 sparse and 0.941-0.956 dense across four prefill chunk sizes. The first frame
is about 0.97 in both modes; per-layer parity of this model is not yet established.
