# Model pages

One page per model: what was tested, the setup that produced the best numbers and why, the baseline to compare with, and known limits. For an overview of
speeds and output checks see [supported models and benchmarks](../supported-models.md).

| Model | GGUF architecture | Page | Hand-tuned profile |
|---|---|---|---|
| DeepSeek V4.1 Flash | `deepseek41` | [page](deepseek41-flash.md) | [`deepseek41-flash.toml`](../../configs/deepseek41-flash.toml) |
| GLM 5.3 | `glm-dsa` | [page](glm53.md) | [`glm53-dsa.toml`](../../configs/glm53-dsa.toml) |
| GLM 5.3 Flash | `glm5next` | [page](glm53-flash.md) | [`glm53-flash.toml`](../../configs/glm53-flash.toml) |
| Inkling 2 Mini | `inkling2_loop` | [page](inkling2-loop.md) | - |
| Inkling 2 Small | `inkling2` | [page](inkling2-small.md) | [`inkling2-small.toml`](../../configs/inkling2-small.toml) (required) |
| Ling 3.1 Flash | `bailingmoe3` | [page](ling31-flash.md) | [`ling31-flash.toml`](../../configs/ling31-flash.toml) |
| MiMo V2.6 Flash | `mimo2` | [page](mimo26-flash.md) | [`mimo26-flash.toml`](../../configs/mimo26-flash.toml) |
| MiniCPM5 15B-A2.5B | `minicpm5_moe` | [page](minicpm5-15b.md) | [`minicpm5-15b.toml`](../../configs/minicpm5-15b.toml) |
| NemoChonk Flash 422B-A24B (Mistral 5 Flash Preview) | `nemochonk` | [page](nemochonk-flash.md) | [`nemochonk-flash.toml`](../../configs/nemochonk-flash.toml) |
| Ornith 1.5 122B | `qwen35moe` | [page](ornith-1.5-122b.md) | [`ornith-1.5-122b.toml`](../../configs/ornith-1.5-122b.toml) |
| Qwen 3.8 Flash | `qwen4exp` | [page](qwen38-flash.md) | [`qwen38-flash.toml`](../../configs/qwen38-flash.toml) |
| Qwen4-35B-A3B | `qwen4exp` | no page yet | [`qwen4-35b.toml`](../../configs/qwen4-35b.toml) |

**Obsolete:** [Qwen 3.6 35B-A3B](qwen36-35b-a3b.md) (`qwen35moe`) is no longer supported since 2026-12-27; use Qwen4-35B-A3B instead. Its page keeps the best results.

You rarely need the profiles: `zeromoe --model <file>` sets itself up for every model except Inkling 2 Small. They fix placement and memory
sizes for one machine, so adapt paths and sizes before using one ([tuned profiles](../running.md#tuned-profiles)).

## For developers

**Record results.** Put the recipe, the baseline and the reasons on the model's page, and every measurement in
[`perf-baselines.md`](../../configs/bench/perf-baselines.md), with GPUs, model file, commit and prompt. Compare a result with the section that file's index names. A sustained
drop of more than 5% is a regression; one slow run is not, because routing near ties and other programs change single runs.

**When to test speed.**

| Change | Test |
|---|---|
| Tokenizer, config parsing, API server, docs, CPU-only kernels that no graph uses | `make test-components` only |
| Graph change in one model | that model, and one other model as a witness for the shared code |
| Major change or release | all models |

`bench/regression_gate.sh ./build/zeromoe [--models qwen38,ling31]` runs fixed recipes for six models and checks the decode speed, not the text. Its limits date from October 2026
and are far below today's speeds, so do not rely on a pass; compare with `perf-baselines.md`.

**Known pitfalls.**

- **ggml without ZeroMoE's patches.** A build against an unpatched ggml silently loses the CPU lane for experts. Check with `nm -D build/zeromoe | grep sched_early_cpu` and see
  [building ggml](../build-ggml.md).
- **RAM.** The hand-tuned recipes need `host_ram_gb` plus about 21.5 GiB of available RAM. Use `scripts/run_capped.sh` for experiments near the limit; it stops the run instead of
  letting the machine swap.
- **Repeatability.** Two runs can differ in single tokens when an expert moves between CPU and GPU. To compare two builds, force the same tokens
  ([environment variables](../env-vars.md#comparing-runs)).
