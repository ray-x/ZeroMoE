# Configuration simplification: the user states reserves, the engine plans the rest

Status (2026-12-27): **replaced by [automatic-setup.md](automatic-setup.md)**, which was built, and by [settings-review.md](settings-review.md), which records what
happened to each key. Phases 0 to 2 below were done; sections 2, 3 and 6 describe a plan that was not followed exactly. The text is the proposal of 2026-11-27.

Inventory of the keys at that time:
[configuration-knob-audit.md](configuration-knob-audit.md) (generated; about 240 root keys in `core/engine_config.hpp` and 138 typed
`graph_*` settings in `models/graph/graph_settings.hpp`). How settings resolve today: [settings-resolver.md](settings-resolver.md).

## 1. Principle

llama.cpp users say what they want (model, context, cache type) and what to keep free; the program works out the rest. ZeroMoE asks
for dozens of sizes that depend on the model, the host and the quantization (an 84, 87 or 112 GiB expert pool; a hot-set budget per
GPU). On 2026-11-27 this caused an unannounced empty hot set (the coverage warning fired, but nothing said the hot set was empty), disk loads on one host and a wrong pool size (section 7). The engine already
plans memory (`Fits` / `Insufficient` / `Unknown`, `[GLM-PLAN]`); the knobs should shrink to what only the user can know.

## 2. The user-facing surface

| Setting | Meaning | Default |
|---|---|---|
| `model_path` | model file or folder | required |
| `spec_type`, `spec_draft_model` | speculation on/off and its draft model | off |
| `context_size` | tokens of context | family default |
| `kv_cache_type` (new) | KV dtype: `f16`, `q8_0`, `q4_0` where the family supports it | `f16` |
| KV size | not a setting: KV follows `context_size` and `kv_cache_type`. `[[gpus]] kv_cache_gb` is removed (nothing allocated from it; section 3) | derived |
| `vram_reserve` (new) | VRAM left free per GPU, e.g. `"10%"` or `"2GiB"`; per-GPU override in `[[gpus]]` | `10%` |
| `host_ram_reserve` (new) | host RAM left free; the expert pool sizes itself from available RAM minus this | `10%` |
| `embedding_device` | `auto`, `cpu` or `gpu` (unchanged) | `auto` |
| topology | which GPUs (`[[gpus]]` / visible devices), cluster layer range, peer address | single host, all visible GPUs |
| threads | `-t/--threads` (core counts differ per host) | automatic |

Request-level sampling (`temperature`, `top_p`, `max_new_tokens`) stays accepted as defaults but belongs to the request, not the
starter config. Diagnostic, tracing and bench-only keys move to an `[advanced]` section that the starter does not list.

If the context does not fit, startup fails with the planner's numbers and names the reserve to lower; it never degrades quietly.

## 3. What the new settings replace

| Group | Today | Becomes |
|---|---|---|
| VRAM sizing | `[[gpus]]` `dense_gb`, `kv_cache_gb`, `moe_cache_gb`, `moe_cache_reserve_gb`; `graph_alloc_floor_mib`; `graph_dense_scratch_reserve_mb`; `graph_decode_reserve_trim_mib`; `pinned_vram_capacity`; `active_layer_capacity` | planner output under `vram_reserve` |
| Runtime floor | `vram_min_free_mb` (one reader, `CudaManager::vram_has_headroom`) | internal constant (256 MB). Not merged into `vram_reserve`: a percentage floor refused 11,632 allocations and cost 2.6x (recorded in `engine_config.hpp`) |
| Hot sets | `graph_core_hot_gib`, `graph_gpu1_hot_gib`, `graph_gpu1_layers`, `graph_gpu1_min_layer`, `graph_device_expert_layers`, `graph_phase_cache_mib`, `graph_phase_cache_reserve_mib` | automatic: free VRAM after dense weights, KV, graph workspace and the reserve |
| Host RAM | `host_ram_gb`, `ram_pinned_budget_gb`, `graph_offload_ddr_gib`, `graph_offload_pinned_fraction`, `pin_ram_fraction`, `mem_guard_*`, `graph_mem_guard_floor_mb` | `host_ram_reserve`; pool, pinned share and guard thresholds derived from it |
| Qwen second GPU | `graph_gpu1_whole_layers`, `graph_remote_experts`, `graph_remote_expert_set`, `graph_early_ready_prelaunch` | removed (section 7: no gain) |

Old keys are accepted during the transition: each logs one WARN naming its replacement and acts as an override of the planner's
choice until removed. A key is deleted only after a release in which it warned.

## 4. The startup plan line

Every start logs one line per GPU and one for host RAM, whatever the family, so a degraded plan is visible without reading the
coverage lines:

    [PLAN] GPU 0 RTX 3090: dense 6.5 GiB, KV 0.2 GiB (ctx 4096, f16), workspace 1.7 GiB, reserve 2.4 GiB, hot set 2,761 experts (13.9 GiB)
    [PLAN] host: pool 98.0 GiB holds 9,984 of 9,984 experts (0 cold from disk), reserve 12.5 GiB, usage file <path> (found)

Findings that already existed (`models/graph/graph_health.hpp`, via `report_preflight`, abort under `graph_preflight_strict`): uncovered experts,
idle VRAM after the graph is built (GLM and MiMo only; it did not fire with 15.5 GiB idle in the single-GPU IQ1_S runs because it reports only
when `decode_mode` is set), expert loads during decode. Phase 1 adds: a usage file that is missing, empty or unconfigured, and an empty hot set
(GLM partial residency, Qwen global pool), plus the `[PLAN]` line itself. The idle-VRAM check still needs fixing for the case above.

## 5. The usage file

The hot set is ranked from a usage file (`pin_file`). Today a missing or misnamed file gives an empty hot set silently (on
2026-11-27 an IQ1_S run with fresh file names aborted at layer 38 in `early_ready_lane.hpp`). Proposal: the default path derives from
the model (family plus a hash of the file names and sizes); a missing file logs a loud WARN and the engine falls back to a default
ranking instead of an empty set.

## 6. Phases (each phase is measured against the baselines and ends in a commit)

0. Docs: remove the stale `--prompt` instructions (README, `setup.sh`, `docs/configuration.md`). Done.
1. Plan line, usage-file and empty-hot-set warnings (GLM, Qwen). Logging only. Done; the idle-VRAM check is still open.
2a. `host_ram_reserve` sizes the automatic expert pool (`auto_ddr_gib`); a hand-set `graph_offload_ddr_gib` warns. Done.
2b. `vram_reserve`: a dual-role or MoE GPU with no `moe_cache_gb` / `moe_cache_reserve_gb` fills its expert cache with the VRAM left after the dense weights minus
    the reserve (the existing `moe_cache_reserve_gb` rule). `dense_gb`, `kv_cache_gb`, `moe_cache_gb`, `moe_cache_reserve_gb` and `vram_min_free_mb` warn once and are still
    honoured. Recipes that set `moe_cache_gb` keep their sizes. MiMo (needs `moe_cache_gb > 0`) and GLM's 0.5 GB assist pool still depend on `moe_cache_gb`.
    The graph families' own hot-set budgets (GLM core/second GPU, Qwen option B) do not read it yet: that is phase 3.
2c. `kv_cache_type` (deferred until a quantised KV is wanted: per-family allocation, attention path and parity checks).
3. GLM: hot sets always automatic, including the single-GPU core hot set (see section 7).
4. Qwen: remove the second-GPU hot set, whole-layer placement, remote experts and launch-ahead.
5. Move diagnostic keys to `[advanced]`; delete keys that warned for a release.

Gates for every phase: Qwen 3.8 plain on one 3090, 16K prompt (about 61 tok/s decode); GLM-5.3 IQ2_M two hosts, split 39, 96 forced
tokens (110.5 ms/token); DeepSeek-V4.1 DSpark token stream identical to the 2026-11-26 recording; `check_full_graph_moe_run.py
--full-fit`.

## 7. Evidence (2026-11-27)

**Qwen second GPU.** Qwen 3.8 plain, 16K prompt, 64 tokens, 5 reps after a warmup, master `838716e`, host A. Means of reps 1-5:

| | decode tok/s | decode p50 | prefill tok/s |
|---|---|---|---|
| 3090 only | 60.15 | 16.2 ms | 2,111 |
| 3090 + 5060 Ti, `graph_gpu1_hot_gib = 11.5` | 41.65 | 23.4 ms | 2,097 |
| 3090 only, repeated | 61.39 | 16.1 ms | 2,098 |

The 2026-11-08 measurement had the two-GPU run level with one 3090 (45.4 against 45.6 tok/s). It is now about 32% slower; the cause
is not investigated. Raw results: `logs/qwen-2gpu/` (not tracked).

**GLM-5.3 UD-IQ1_S, split 39, 96 forced tokens, one 3090 per host.**
Expert pool 87 GiB on host B: 8,878 of 9,984 experts in DDR, 672 misses, 509 disk loads, 483 ms/token. Pool 112 GiB: all 9,984 in DDR,
0 loads, 243 ms/token. Neither run built a VRAM hot set (`VRAM=0`); the single-GPU config gets none today and says nothing about it.
The IQ2_M pair never held every expert in DDR either: the VRAM hot sets covered the rest.

## 8. Open questions

- Reserve syntax: percent, GiB or both (`"10%"`, `"2GiB"`).
- Whether 10% is the right default for both reserves on a 24 GB card and a 125 GiB host.
- Which families can honour `q8_0` / `q4_0` KV; a family that cannot should refuse the setting, not ignore it.
- Next topic once phase 0-1 land: why Qwen with two GPUs is slower than one 3090, and how a hybrid pair can beat a single card.
