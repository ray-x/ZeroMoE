# Removed Qwen runtime settings: host-node mode, CUDA schedule, state handoff

History, moved from `docs/runtime-settings.md` on 2026-12-27. **None of these settings exist any more.** The text is kept for its measurements.
All numbers are from Qwen3.8-Flash-Next UD-IQ1_M on a Xeon W-2235 (6 cores / 12 threads) with an RTX 3090, plain 22 GPU / 26 CPU layers unless
stated, 80-token decode, idle machine, interleaved repetitions. Method and raw results: `tests/option_b_split_reverify_howto.md` sections 14-16.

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
See [the state-handoff A/B guide](../../tests/qwen4exp_state_handoff_howto.md) for
reproduction commands, measured timings, and the memory tradeoff.
Full-GPU Qwen graphs omit the artificial CPU staging node and compute the
prefill output projection on GPU. `tests/qwen4exp_bee_fullgpu_compare.sh`
checks warm prefill and matched first-to-last decode performance against Bee.
