# Configuring ZeroMoE

Most runs need no configuration: `zeromoe --model <file>` reads the model file, measures the machine and sets up the rest.
`--plan` shows the result without running it. [`configs/starter.toml`](../configs/starter.toml) is the same with a file.
[Running a model](running.md) has the first steps; this page lists the settings.

What decides the setup, and what you may want to choose:

| Decided by the machine or the model (measured, not set) | Yours to choose |
| --- | --- |
| VRAM and generation of each GPU | `model_path` / `--model` |
| PCIe copy speed of each GPU, measured at startup | `context_size` / `-c` |
| CPU speed on this model's experts, measured at startup (DDR speed is part of it) | `host_ram_gb` / `--ram`: use at most this much RAM |
| Free RAM | `--device 0,1`: use only these GPUs; `--main-gpu`: only this one |
| Expert size, count and layers, dense size | `omp_max_threads` / `-t`: CPU threads |
| Which experts are used most | sampling, reply length, speculative decoding, server options |
| Where missed experts run, and the experts of a draft model | overrides for both: `moe_cache_cpu_share`, `spec_draft_cpu_moe` |

Rules:

* A key you write always wins over the automatic value.
* The table below has all the settings meant for users; every other key is **advanced**. Put those under `[advanced]`, so that the file
  shows what replaces ZeroMoE's own choice. ZeroMoE names them at the start when it would have set itself up.
* A default that depends on the machine or on taste keeps an override, with llama.cpp's name where it has one (table below). Only
  internal tuning values are advanced or gone.
* A config with a `[[gpus]]` table is a manual setup: memory budgets and placement are then yours. The profiles in `configs/`
  work this way.
* `--model` alone is enough for every [supported model](supported-models.md) except Inkling 2 Small. That one and two-PC runs need a profile
  from `configs/`.
* All other thread counts follow `omp_max_threads`. Unset, ZeroMoE leaves CPU threads free for the main thread.

| Setting | Default |
| --- | --- |
| `model_path` | required |
| `engram_model_path` | DeepSeek V4.1: found next to the model |
| `context_size` | 16,384 tokens |
| `host_ram_gb` | what the model needs, as far as it is free |
| `vram_reserve` | planned per GPU |
| `omp_max_threads` | the CPU's threads minus a few for the main thread |
| `prefill_batch_tokens` | prompt tokens per batch, by model: 2,048 to 4,096; smaller saves VRAM |
| `moe_cache_cpu_share` | `"auto"`: the measured CPU and PCIe speeds split the experts that are not in VRAM; `0` copies all to a GPU, `1` computes all on the CPU |
| `kv_cache_type` | `"auto"`: the format the model was trained with (DeepSeek V4.1) |
| `pin_file` | the expert use remembered for this model, else a shipped survey |
| `spec_draft_model`, `spec_type` | off; naming the draft file turns it on |
| `spec_draft_n_max` | draft tokens per step, by model. An MTP draft for a Qwen model that fits in the VRAM of one GPU: 1 to 3, chosen for every step; a number you set is used for every step |
| `spec_draft_cpu_moe` | `"auto"`: experts of an MTP draft on the CPU when that costs less time than the VRAM they free saves; its dense layers stay on the GPU |
| `spec_draft_p_min` | `0` (off); Qwen: stop drafting below this probability; two hosts with a DSpark draft: 0.5, below it the draft runs again instead of using its next token |
| `spec_draft_device` | GPU of the draft, for every kind (MTP, DFlash2, DSpark): the model's GPU; NemoChonk and DSpark take the second one |
| `max_new_tokens`, `temperature`, `top_p`, `top_k`, `repeat_penalty`, `system_prompt`, `enable_thinking`, `reasoning_effort`, `prompt_cache` | sampling and reply defaults |
| `cluster_serve`, `cluster_connect` | one host. With two, `cluster_layer_range` gives each its layers; a draft (`spec_draft_model`) goes on the host with `cluster_connect` only |
| `log_path`, `log_level` | no file, `INFO` |

The list lives in `core/user_settings.hpp`.

The same choices in llama.cpp:

| llama.cpp | ZeroMoE option | Setting |
| --- | --- | --- |
| `-c, --ctx-size` | same | `context_size` |
| `-t, --threads` | same | `omp_max_threads` |
| `-ub, --ubatch-size` | same | `prefill_batch_tokens` |
| `-dev, --device` | same | - |
| `-mg, --main-gpu` | `--main-gpu` (only this GPU) | - |
| `--fit-target` | - | `vram_reserve` |
| `-ctk`, `-ctv` | - | `kv_cache_type` |
| `--moe-cache-cpu-share` | same | `moe_cache_cpu_share` |
| `-md, --spec-draft-model`, `--spec-type`, `--spec-draft-n-max` | same | `spec_draft_model`, `spec_type`, `spec_draft_n_max` |
| `-cmoed, --spec-draft-cpu-moe` | same, and `--no-spec-draft-cpu-moe` | `spec_draft_cpu_moe` |
| `--spec-draft-p-min` | same | `spec_draft_p_min` |
| `-devd, --spec-draft-device` | same | `spec_draft_device` |
| `-ngl`, `-cmoe`, `-ncmoe`, `-ts`, `--moe-cache-mib`, `--moe-cache-fit` | - | planned from the free VRAM; `[advanced]` or `[[gpus]]` for a manual setup |

`moe_cache_cpu_share` acts on DeepSeek V4.1, GLM-5.3 Flash, MiMo V2.6 Flash and NemoChonk Flash. All but DeepSeek copy at most two or three
experts per layer to the first GPU and one to the second, so the CPU computes the rest even with a share of 0. Other models compute every expert that is not in VRAM on the CPU.

Other differences from llama.cpp: there is no `--prompt`. Type the text at the prompt or pipe it in (`echo "Hello" | zeromoe ...`). There is no
equivalent of `--split-mode`; with several GPUs, ZeroMoE plans what each one holds, or you do in `[[gpus]]` tables.

## Where a setting can be written

| Place | For |
| --- | --- |
| Command line | one run; wins over the file ([CLI reference](cli-reference.md)) |
| TOML file, root keys | your lasting choices |
| TOML file, `[advanced]` | keys that replace a choice ZeroMoE would make itself |
| TOML file, `[[gpus]]` tables | a manual setup: roles, memory budgets and cache sizes per GPU |

In the file, write root keys above the first `[[gpus]]` table. Keys below it belong to that GPU.

`zeromoe_cpu`, the CPU-only engine, has a smaller command line, uses `omp_max_threads`, and rejects `graph_*` keys. Do not give it a CUDA profile.

## Advanced settings

ZeroMoE chooses these itself. They matter for experiments and for the hand-tuned profiles in `configs/`.

| Purpose | Settings |
| --- | --- |
| Which experts are in VRAM and RAM | `graph_device_expert_layers`, `graph_offload_*`, `moe_cache_gb` in `[[gpus]]` |
| Expert use counts | `pin_file`, `prefill_pin_file`, `graph_offload_usage_file`, `graph_usage_record_file` |
| How experts are read | `direct_io`, `drop_pages`, `expert_pack` ([below](#expert-pack-files)) |
| Extra VRAM experts during decode | `graph_phase_cache_mib`, `graph_phase_cache_reserve_mib` ([design](design/phase-cache.md)) |
| Inkling 2 Small placement | `inkling_expert_placement`: a TSV map of the experts kept on the GPUs |

[The settings review](design/settings-review.md) lists every setting, and says why others were removed.

### Graph settings

`zeromoe --help-settings` lists the `graph_*` settings with their meaning, range and default per model. For each one the order is:

**common default < model family default < TOML file < command line**

Every one has an option: `graph_prefill_chunk = 256` in the file is `--graph-prefill-chunk 256` on the command line. The option takes the same values.

```toml
# Root settings, above [[gpus]]
graph_device_expert_layers = 2      # whole layers of experts kept on the GPU: 0, or 2 and more
graph_prefill_op_offload = "auto"   # only settings documented as automatic accept "auto"
```

- Values are real TOML types: `true`/`false`, whole numbers, fractions from 0 to 1, and strings for paths or `"auto"`.
- An unknown name, a wrong type or range, a `graph_*` key below `[[gpus]]`, or a setting that the model does not support stops the start.
- The `[SETTINGS]` lines at the start show each value and where it came from.
- Values are fixed at the start. Changing the file later has no effect on a running engine.

## Expert pack files

For a packed-expert GGUF, `tools/build_expert_pack.py` writes a second copy of the routed expert weights in which each
expert's record starts on a 4 KiB boundary: one file with every expert's gate+up bytes and one with its down bytes. With
`direct_io = true` the engine reads each record straight into the expert's RAM slab (two reads per expert, no staging
copy). The bytes are verbatim, so results do not change.

```sh
python3 tools/build_expert_pack.py <model_dir> <gate_up_out> <down_out> --dry-run   # sizes first
python3 tools/build_expert_pack.py <model_dir> <gate_up_out> <down_out> --verify
```

```toml
# Root setting, before [[gpus]]: the gate+up file, then the down file
expert_pack = "/fast-drive-a/gate_up.zmx, /fast-drive-b/down.zmx"
```

The two files together are about as large as the routed experts themselves. Putting them on two drives splits every
expert read across them. Startup fails if a pack does not match the model's tensors; rebuild it after changing the
model files. Layers whose per-expert gate+up size is not a multiple of 4096 are left out and read from the GGUF.
