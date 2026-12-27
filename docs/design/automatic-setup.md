# Automatic setup: ZeroMoE plans itself from the model file and the machine

Status (2026-12-27): **DeepSeek V4.1 Flash, Qwen 3.8 Flash, GLM-5.3 Flash, GLM-5.3, Ling 3.1 Flash, MiMo V2.6 Flash
and NemoChonk Flash set themselves up from the model path; MiniCPM5, Inkling 2 Mini, Qwen4-35B and Ornith start from it too.** Root keys went from 287
to 78, of which 29 are for users and 49 advanced, `graph_*` settings from 146 to 65. Open: steps 4 and 6 and the other model families (section 8). It continues
[config-simplification.md](config-simplification.md) (phases 0 to 2b are done) and replaces its sections 2, 3 and 6.

Goal: `zeromoe --model <file>` runs well on any supported machine. A config file is optional. The user states what only the user can
know; ZeroMoE reads the model, measures the machine, makes a plan in memory, prints it and runs.

## 1. Where we started

- `core/engine_config.hpp` read **287 root keys**. On top come about 140 `graph_*` settings, 10 `[[gpus]]` fields and 82 `ZEROMOE_*` environment
  variables (many are diagnostics). Every root key is listed with a verdict in [settings-review.md](settings-review.md).
- Checked against the 60 maintained configs: 103 root keys are set in none of them, 47 only ever to the default, 56 always to the same other
  value, 78 vary; the last 3 are only read inside the config code. All 287 reached code, so none could be deleted blindly.
- The shipped `configs/deepseek41-flash.toml` sets 58 root keys and two `[[gpus]]` tables.
- Of the 92 root keys in the DeepSeek V4.1 UD-IQ1_M config used on 2026-12-26, 30 equal the built-in default and 48 differ from it (14 more are
  `graph_*` and memory guard keys, not compared). About 8 are real user choices.
- A fixed number is right for one machine and one file. Examples from that config: it left 5.7 GiB of an RTX 3090 unused with
  IQ1_S; its pinned experts, chosen from a survey of other text, covered 16.5% of the expert use of a new prompt, the same as a random choice.
- llama.cpp has more options than we do (about 380) and is still easy to start, because almost none has to be set. So the target is not only
  fewer keys: **no key may be required for good speed.**

## 2. What llama.cpp does

| Topic | llama.cpp default | Lesson |
|---|---|---|
| Placement | `--fit` is on: it changes only values the user left unset, to fit free device memory, and keeps 1 GiB free per device | plan by default; never override an explicit value |
| GPU layers | `auto` / `all` / a number | one setting with `auto`, not several sizes |
| Context | 0 = the model's own, reduced by `--fit` if needed (minimum 4096) | read it from the model, then fit it |
| Threads | -1 = physical / math cores | one number |
| Load mode, flash attention | `auto` | the machine decides |
| Sampling | defaults, overridable per request | not part of the setup |
| Host RAM | `--fit` assumes it is unlimited | **we must do better:** RAM is our main limit |
| Speed of the machine | not measured | **we must do better:** see section 3 |

## 3. What decides ZeroMoE's behaviour

Nobody should type these. They are read or measured at every start; the measurements should take about a second in total.

| Fact | How | What it decides |
|---|---|---|
| **Copy rate RAM to GPU, per GPU** | time a few expert-sized copies from pinned RAM on each GPU, alone and together | whether a missed expert is copied or computed on the CPU; how work is split between GPUs. Covers PCIe 3/4/5, x4/x8/x16 and slow slots without knowing which it is |
| **CPU time per expert** | run the model's own expert kernel with 1, 2, 4 ... threads | the other side of that choice, and the thread count. Covers core count, clock, AVX-512/VNNI and DDR4/DDR5, because this kernel is usually limited by RAM bandwidth |
| **Free VRAM per GPU** | CUDA, after dense weights, KV and workspace are placed | expert cache size |
| **Available RAM** | `/proc/meminfo` and the cgroup limit | full RAM copy, partial copy, or experts left on storage |
| GPU speed and features | CUDA device properties | which GPU runs the dense layers; which kernels can be used |
| Storage read rate | measured while loading | read-ahead, direct I/O; only matters if experts stay on storage |
| **Expert size, count and quant** | GGUF | all of the above per layer (mixed quants have several sizes) |
| **Experts used per token** | GGUF | cost of a miss; smallest useful cache |
| Dense size, KV bytes per token, trained context | GGUF | what is left for experts; largest context |
| Extra parts (draft/MTP layers, Engram) | GGUF / files next to it | speculation and side files |
| **Which experts this session uses** | counted while running | cache content. A survey file is only a starting guess |

## 4. The decisions

**Where a missed expert runs.** For each expert size:

    gpu_ms = bytes / copy_rate(gpu) + gpu_compute        cpu_ms = measured on n threads

Done for DeepSeek V4.1 (2026-12-27, `models/graph/miss_balance.hpp`): every GPU link and the CPU is a worker, and a missed expert goes to
the one that would finish it first; finished CPU jobs correct the measured CPU time. So **the number of misses in a layer decides**: the
first are copied, later ones stop waiting for the link. A copied expert is also in VRAM for the next tokens, so the CPU must win by a part of
a copy: 0.25 with one GPU, 0.65 with two (measured: that many extra misses later per expert left on the CPU). Experts sent to the CPU, for
5.7 MB experts and a CPU at 7.6 GB/s (calculated; only the PCIe 3.0 x16 rows were run):

| Misses in one layer | 1 | 2 | 3 | 4 | 6 | 10 |
|---|---|---|---|---|---|---|
| PCIe 3.0 x4 | 1 | 1 | 2 | 3 | 4 | 7 |
| RTX 3090, PCIe 3.0 x16 | 0 | 1 | 1 | 1 | 2 | 4 |
| PCIe 4.0 x16 | 0 | 0 | 0 | 1 | 1 | 2 |
| PCIe 5.0 x16 | 0 | 0 | 0 | 0 | 0 | 1 |

With both of host A's GPUs, 95% of the layers miss at most two experts (none 48%, one 34%, two 13%), and keeping the CPU lane ready costs
about 1% there (25.16 tok/s against 25.38 to 25.53). So the planner turns the CPU side on only if the CPU would take the second miss of a layer. GSQ-RCO IQ1_S on host A, CPU 7.4 to 8.5 GB/s from run to run, forced tokens, one run per cell:

| GPUs | text | copy every miss | shared with the CPU |
|---|---|---|---|
| RTX 3090 (12.3 GB/s) | 600 tokens of a web page | 20.67 tok/s | 23.01 (+11%) |
| RTX 3090 (12.3 GB/s) | 1,024 tokens of a document | 19.83 tok/s, loss 1.926 | 23.03 (+16%), loss 1.918, same top token 97.5% |
| RTX 3090 + RTX 5060 Ti (19.2 GB/s) | 600 tokens of a web page | 25.38 and 25.50 tok/s | 24.94 and 25.06 with a cost of 0 and 0.25, 25.16 with 0.65 |

The rule rests on these two cases; other CPUs and PCIe 4.0/5.0 are not measured. It stays off when experts are on storage.
Known trap: the CPU rounds activations differently from CUDA (`docs/experiments/ggml-cpu-activation-rounding.md`), so sharing changes
logits slightly.

**Memory**, in this order, each step using what the previous one left:

1. Dense weights, KV and workspace on the fastest GPU, then the next one.
2. Experts fill every GPU up to `vram_reserve`.
3. RAM: a full copy if it fits, else a partial copy, else the coldest experts stay on storage. (Implemented for DeepSeek V4.1:
   `choose_repin_mode()` and `apply_expert_preload_default()`; these two become one planner.)
4. If the context does not fit: lower an automatic context; stop with the numbers for an explicit one.

**Prompt batches.** DeepSeek V4.1 reads long prompts in batches of 4,096 tokens, with attention and experts cut into slices of 2,048. Host A,
16K-token prompt file (11,045 tokens for this model), 2026-12-27, one run each:

| Model, GPUs | batches of 2,048 | 4,096 in slices (automatic) |
|---|---|---|
| GSQ-RCO IQ1_S, RTX 3090 + RTX 5060 Ti | 385 tok/s | 539, 544 |
| GSQ-RCO IQ1_S, RTX 3090 | - | 528 |
| UD-IQ1_M, RTX 3090 + RTX 5060 Ti | - | 467 |

A batch of 8,192 needs about 2.4 GB more on the first GPU and more than 2.2 GB on the second one, where it ran out of memory. The hand-tuned prompt profile
(`configs/bench/deepseek_v41_ud_iq1m_prefill_hosta.toml`, about 1,050 tok/s on 16,384 tokens) does that with a smaller expert cache and 288 staging slots,
at the cost of decode speed. A batch that does not fit is halved.

MiMo V2.6 Flash also takes 4,096: every batch copies about 75 GB of experts, whatever its size. Host B, RTX 3090, 15,634-token prompt: 325 tok/s
against 206 with 2,048, the same decode speed, 1.2 GB of VRAM left at the lowest point.

**Does the model fit in the VRAM of one GPU?** `gpu_for_whole_model()` answers that first (experts, dense weights, the draft and 1.5 GB), and the
`[PLAN]` lines say so. Few supported models do: Qwen4-35B, MiniCPM5 and Inkling 2 Mini on a 24 GB card. For Qwen4-35B the answer changes two things:
the GPU computes every expert layer as a whole, without the split between VRAM and CPU that costs time even when no expert is missing, and an MTP
draft has room for the graphs of three lengths.

**Speculative decoding.** `spec_draft_model` alone turns it on; the draft file and the model family say which method it is made for
(MTP, DFlash2 or DSpark). `spec_type = "none"` keeps it off. For a Qwen model that fits in VRAM, every step drafts 1 to 3 tokens
(`WindowPolicy`, `stepwise`): one more token is drafted when its chance of being kept, learned from the draft's confidence, is worth the time a draft
pass and a verified row take at the present speed. `spec_draft_n_max` fixes the number. Models that do not fit keep a fixed number, because the graphs
of the other lengths would take VRAM from the experts.

**Cache content.** Start from a usage file if there is one, then let re-pinning follow the session.

**Threads.** The fastest count from the probe, minus one core for the main thread.

## 5. What the user sets

| Setting | Values | Default |
|---|---|---|
| `model` | file or folder | required |
| `context` | tokens | the model's own, as far as it fits |
| `ram_limit` | `auto` or GB: the total memory ZeroMoE may use | `auto`: what is available minus a reserve |
| `vram_reserve` | GiB or % per GPU | existing key |
| `devices` | list of GPUs | all supported GPUs |
| `threads` | `auto` or a number | `auto` |
| `kv_cache_type` | `auto`, `f16`, ... | `auto`: the model's own format |
| `moe_offload` | `auto`, `gpu` (always copy), `cpu` (always compute on the CPU) | `auto` |
| `spec_type`, `spec_draft_model` | speculation | `auto` once it is proven faster per model, else off |
| `usage_file` | path or `off` | automatic path per model file |
| `peer` | address of a second host | none |
| `host`, `port`, API key, log level | server | as today |

Temperature, top-p, reply length and reasoning effort belong to the request; the server keeps defaults for them.

## 6. Settings that become one

| New | Replaces |
|---|---|
| `ram_limit` | `host_ram_gb`, `host_ram_reserve`, `host_ram_startup_margin_gib`, `ram_pinned_budget_gb`, `pin_ram_fraction`, `full_moe_host_headroom_gb`, `ram_cache_total_experts`, `ram_cache_layer_adaptive`, `mem_guard*` (4), `graph_mem_guard_floor_mb`, `host_pressure_watchdog_floor_mb`, `graph_offload_ddr_gib`, `graph_offload_pinned_fraction` |
| `vram_reserve` | `[[gpus]]` `vram_gb`, `dense_gb`, `kv_cache_gb`, `moe_cache_gb`, `moe_cache_reserve_gb`, `active_layer_*`; `vram_min_free_mb`, `pinned_vram_capacity`, `active_layer_capacity`, `attn_score_gpu_max_*`, `graph_*hot_gib`, `graph_phase_cache_*` |
| `devices` | `[[gpus]]` `device_id`, `name`, `role`; `deepseek_pin_device`, `deepseek_miss_upload_device`, `full_moe_vram_dynamic_primary_weight`, `graph_prefill_split`, `mtp_draft_device`, `dspark_device` |
| `moe_offload` | `cpu_offload_max_experts`, `cpu_affinity_layers`, `graph_cache_moe_cpu_cold*`, `deepseek_decode_cpu_*` (3), `qwen4exp_cpu_offload*`, `graph_gpu_assist_slots`, `graph_prefill_op_offload` |
| (automatic: expert cache) | `require_full_moe_residency`, `ram_preload_all_experts`, the other `full_moe_*` (3), `expert_repin*` (3), `expert_evict_*`, `expert_hit_decay_interval`, `move_on_promotion`, `promote_*`, `ram_vram_promote_*` (13), `speculative_*promote*`, `vram_evict_demote_to_ram`, `pin_*` strategy keys |
| `usage_file` | `pin_file`, `prefill_pin_file`, `freeze_usage_stats`, `graph_offload_usage_file` |
| `threads` | `omp_max_threads`, `attn_score_threads`, `expert_fetch_threads`, `prefetch_worker_threads`, `io_uring_workers`, `active_layer_upload_worker_threads`, `deepseek_cpu_lane_threads`, `qwen4exp_decode_cpu_threads` |
| `kv_cache_type` | `dsv41_kv_window_format`, `dsv41_kv_compressed_format`, `dsv41_kv_index_format` |
| `spec_*` (2) | `dspark_*` (15), `mtp_*`, `spec_dflash2_*`, `spec_mtp_gate`, `spec_draft_n_max`, `inkling_draft_checkpoint` |
| (automatic: storage) | `direct_io`, `io_uring`, `drop_pages`, `disk_batch_padding*`, `prefetch_*` (10) |
| (automatic: GPU kernels) | `expert_gpu_activation`, `moe_gpu_accum`, `moe_ggml_*`, `dense_bf16_*`, `attn_*_gpu`, `dsv4_*_gpu`, `graph_cache_moe_*` |

Three classes result: **user** (section 5, documented), **automatic** (no key), **advanced** (an `[advanced]` table for tests and benchmarks,
printed when used). A key moves to "no key" only when the automatic value is at least as good on every baseline that sets it.

## 7. The plan

The plan is a plain struct in memory, made once after the model headers are read and before anything large is allocated:

    HardwareFacts + ModelFacts + UserSettings  ->  make_plan()  ->  SetupPlan  ->  the existing EngineConfig fields

`make_plan()` is a pure function, so tests can feed it machines we do not own (8 GB GPU with PCIe 5.0, 64 GB RAM, one or two GPUs, no
AVX-512). Filling the existing fields means each model family can move over separately. No file is written: hardware, free memory and
drivers change between starts, and a stale file is worse than a one-second probe. It is always printed. Today the facts are
printed (host A, UD-IQ1_M):

    [PLAN] GPU 0 NVIDIA GeForce RTX 3090: 23.3 of 23.6 GiB free, copies from RAM 12.3 GB/s alone, 12.3 GB/s with all GPUs copying; one expert 0.62 ms
    [PLAN] GPU 1 NVIDIA GeForce RTX 5060 Ti: 15.4 of 15.5 GiB free, copies from RAM 6.9 GB/s alone, 6.9 GB/s with all GPUs copying; one expert 1.11 ms
    [PLAN] CPU: 6 cores, 12 threads; one expert 0.86 ms on 10 threads; 114 GiB RAM available   (now also: in a group of four)
    [PLAN] model: 40 layers x 384 experts, 123.1 GiB; 7.6 MB per expert in most layers, 5 size(s); 240 experts used per token (measured in 0.7 s)

The decisions follow, with their reason (how many experts go where, RAM mode, the copy/CPU split). `--plan` prints the plan and exits, which is also the first thing to ask for in a bug report. An
explicit setting always wins and is marked `(set by you)`; if it is clearly slower than the automatic value, the plan says so.

## 8. Order of work

Each step ends in a commit and is compared with the recorded baseline using forced tokens; a drop above 3% stops the step.

1. **Remove keys. Done** (reasons in [settings-review.md](settings-review.md)). Most are constants now, so the compiler
   finds code that still writes them. What a model family or the thread count decides is set in `settle()` (`core/auto_setup.cpp`), for
   automatic and hand-written setups alike.
2. **Facts and `--plan`. Done** (`core/hardware_facts.cpp`, `core/engine_runner_facts.cpp`): every MoE start on a GPU prints the measurements, which
   take 0.5 to 0.7 s. Reports only.
3. **DeepSeek V4.1 automatic setup. Done** (`core/auto_setup.hpp` plans, `core/auto_setup.cpp` applies, `tests/test_auto_setup.cpp`). It runs when
   there is no config, or the config lists no `[[gpus]]`; every key that is written still wins, and a config with `[[gpus]]` is untouched. It
   chooses the GPUs and their roles, the VRAM reserve (grows with the context), the pinned/evictable split, the RAM limit (available minus 8 GB),
   threads, and a usage file per model under `~/.cache/zeromoe/`. If the experts do not fit in VRAM and RAM, the coldest stay on storage.
   Results: docs/models/deepseek41-flash.md, "Starting without a config".
4. **Copy or CPU for a missed expert. Done for DeepSeek V4.1** (section 4). GLM-5.3 Flash and NemoChonk split each layer's misses by
   the measured costs. `moe_cache_cpu_share` (0 to 1) replaces the automatic choice.
5. **Other families. Done: Qwen 3.8 Flash, Qwen4-35B, GLM-5.3 Flash, GLM-5.3, Ling 3.1 Flash, MiMo V2.6 Flash, NemoChonk Flash.** They get one GPU with dense layers and experts; GLM, Ling, MiMo and NemoChonk also put experts on
   the others, Qwen does not (a second GPU made it 32% slower). All experts stay in RAM, except for GLM-5.3 (full): 219 GB of experts, so the least used ones are read from the drive. For Qwen and Ling the RAM limit is the experts, twice the dense weights (they are in RAM twice while loading), the draft model and 13.7 GB (the memory guard keeps 10 GiB of it free); Qwen says so when it gets less. They start from a usage
   survey: the user's own (`<model>.usage` beside the model), else the one in `data/usage/` made with a model of the same shape
   (layers and experts); Qwen models without one start from an even ranking. Results are in each model's page under
   docs/models/. MiniCPM5, Inkling 2 Mini and `qwen35moe` (Ornith) need no plan: their graphs fit themselves to one GPU. Open:
   two hosts, and an expert store on a second drive (GLM-5.3, DeepSeek), which stays a manual choice. Inkling 2 Small starts from the model path, but its experts (172 GiB) do not fit in 125 GiB of RAM and a
   24 GB GPU, so it reads the disk for every token; ZeroMoE says so at the start, for any model that does not fit.
   NemoChonk and GLM Flash take the time of one expert on the CPU and on each GPU (`assist_cost_us`) from the measurement, rounded to 50 us so
   that the same machine keeps the same split. The CPU time is measured with four experts in one operation, as the graphs run them: one at a
   time the threads wait for each other after every small step, which gave 0.55-0.60 ms instead of 0.33 ms for GLM Flash, too little work for
   the CPU and 12.0 instead of 13.0 tok/s.
   A draft model: with `spec_draft_cpu_moe = "auto"` the experts of an MTP draft go to the CPU when that costs less time per token than the
   VRAM they leave saves, from the measured CPU and PCIe speed and the usage survey. The dense part stays on the GPU.
   For Qwen, a prompt batch below 256 tokens keeps its RAM experts on the CPU (68 tokens: 1.8 s against 3.7 s); a longer one copies them to
   the GPU (712 tokens: 3.7 s against 8.5 s).
6. **Merge the keys** of section 6. Done; the old names were read with a warning for one merge (`aad46ae7`) and are gone now.

Known issue, still open for configs with `[[gpus]]` that set no residency keys: the default preload keeps one DDR copy, so it runs out of free swap buffers and allocates new ones while decoding
(2026-12-26, IQ1_S, 105-token prompt and 150 tokens: DDR grew from 10,660 to 10,764 experts, above the planned size).

Models and machines without a measured baseline keep their present defaults until one exists.
