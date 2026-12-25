# Live telemetry

`--telemetry` publishes the running engine's state to `/dev/shm/zeromoe-live-<pid>` so that another process can show
it live. The file has mode 0600, is removed on shutdown, and is meant to be mapped read-only. Without the flag every
hook is one null-pointer check. The browser dashboard is a separate project, `ZeroMoE-monitor`.

A crash leaves the file behind (a few MB at most). Readers must check that the pid in its name is alive.

## Contents

The header and array layout are defined in `core/live_telemetry.hpp`; all values are little-endian. Readers check
`magic` and `version`. Any layout change bumps `version`.

| Data | Updated by |
|---|---|
| Phase, prompt progress, generated tokens, the last 512 step times | generation loop |
| VRAM slots of the tiered cache (`GpuTopology`) | sampler thread, every 50 ms |
| VRAM slots owned by a full graph (static hot set and run-time promotions) | the graph's placement and promotion code |
| Decode and prefill route counts per layer and expert | sampler, or the promotion step where it reads the routes |
| VRAM hits and misses, promotions, evictions | promotion step |
| VRAM of dense weights, context (KV cache and recurrent state), decode graph, prefill graph, draft model and staging buffers, per GPU | where each buffer is allocated and freed |
| Experts read from the model files: count per expert, total reads and bytes | the functions that read an expert |
| Experts held in DDR, and which of them are pinned | sampler, about once a second; GLM's offload tier reports each change itself |

The sampler only uses `try_lock`; when the engine holds a cache lock it skips that round. It makes no CUDA calls after
startup.

## Two hosts

Start both processes with `--telemetry` and run one monitor on each host. Each publishes only the layers it owns; the
other layers have an expert size of 0. Both show the token rate of the whole pipeline. The tail node reports a step when
the next one arrives, so its count is one token behind.

## Limits

- Sampled data misses a slot change that is undone within 50 ms.
- A slot is flagged pinned when nothing can evict it. The others are replaced by a score of recency and use count.
- Expert reads are counted when the engine reads the file. With `direct_io = false` the page cache can serve them without
  touching the drive. Models whose graph copies weights from a mapped file (MiniCPM5, Inkling) report none.
- VRAM that no graph reports, such as driver overhead and allocator padding, is not in any region (about 0.6 to 1.1 GiB in the
  runs below). GLM's NextN draft reports its weights and KV cache but not its graph workspace.
- Slots are listed in slot order. They are not physical VRAM addresses.
- Exact hit rates and promotions need `expert_promotion` (`auto`/`on`, or `observe` for hits only) on Qwen, or GLM's
  promotion. Other setups show routes only if the engine counts them itself (`route_freq`): MiMo, and GLM or Qwen
  without promotion or usage tracking, report no decode routes. Telemetry never adds graph operations to get them.
- With GLM promotion the graph's table renames slots of the first table (`kGraphOverlay`) instead of describing extra
  memory. This path has not been checked on hardware: it needs GLM-5.3 Flash with promotion on.

## Cost

Measured 2026-12-25 with `zeromoe bench`, alternating runs with and without `--telemetry`, 800 or 600 forced-length greedy
tokens, two requests per run, three runs each, one RTX 3090. The averages are over all requests.

| Model | Commit | Decode off / on | Prefill off / on |
|---|---|---|---|
| Qwen4-35B-A3B UD-IQ1_S (19.8 GiB), all experts on the GPU, 8,122-token prompt | `87272f67` | 128.1 / 128.0 tok/s | 4,631 / 4,640 tok/s |
| Qwen3.8 Flash Q2_0 experts (62.6 GiB), hot set with promotions, no draft | `baeb1f44` | 68.2 / 68.5 tok/s | not compared (short prompt) |

Two hosts (Qwen4-35B-A3B UD-IQ1_S, split 20, one RTX 3090 each, 1,500 steps, `baeb1f44`): off 127.4 to 128.7 tok/s (5 runs), on
119.0 to 129.4 (7 runs, median 126.8). The median step is the same (7.67 ms); some runs with telemetry had more slow steps. The
sampler thread uses 2.9 ms of CPU in 5 s, so a cost of about 1% there is neither shown nor excluded.

## Checked on hardware

One RTX 3090 per host, telemetry on. "Unreported" is NVML's used VRAM minus all slots and regions.

| Model | Hosts | What was seen | Unreported |
|---|---|---|---|
| Qwen4-35B, MiniCPM5 | 1 (Qwen4 also 2) | slots, regions, routes | not recorded here |
| Qwen3.8 Flash Q2_0 experts + MTP draft | 1 | promotions, hits and misses, draft 1.98 GiB (engine log: 2,121.9 MB) | 1.1 GiB |
| Inkling 2 Mini UD-IQ4_XS | 1 | 3,072 pinned slots, dense, context | 0.6 GiB |
| MiMo V2.6 Flash GSQ-RCO 3-bit | 1 | pinned slots, prefill graph, DDR tier, reads from the drive; no routes | 0.8 GiB |
| GLM-5.3 UD-IQ2_M | 1 | 204 phase-cache slots, DDR tier with evictions, staging, reads from the drive; no routes | 0.8 GiB |
| DeepSeek V4.1 Flash UD-IQ1_M, split 20 | 2 (3090 + 5060 Ti; 3090) | slots of both tables, routes, DDR, reads | 0.8 and 0.6 GiB; 1.1 GiB |

Not run: DFlash2, DSpark and GLM NextN drafts, GLM's hot sets on the core or second GPU, and Ling.
