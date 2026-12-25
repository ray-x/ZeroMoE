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
| VRAM of dense weights, context (KV cache and recurrent state), decode graph and prefill graph, per GPU | where each buffer is allocated and freed |
| Experts read from the model files: count per expert, total reads and bytes | the functions that read an expert |
| Experts held in DDR, and which of them are pinned | sampler, about once a second |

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
  touching the drive. Models whose graph copies weights from a mapped file (MiniCPM5) report none.
- VRAM that no graph reports, such as draft models and driver overhead, is not in any region.
- Slots are listed in slot order. They are not physical VRAM addresses.
- Exact hit rates and promotions need `expert_promotion` (`auto`/`on`, or `observe` for hits only) on Qwen, or GLM's
  promotion. Other setups show routes only if the engine counts them itself (`route_freq`): MiMo, and GLM or Qwen
  without promotion or usage tracking, report no decode routes. Telemetry never adds graph operations to get them.
- With GLM promotion the graph's table renames slots of the first table (`kGraphOverlay`) instead of describing extra
  memory. This path has not been checked on a GLM run yet.
