# Environment variables

ZeroMoE is configured with a [config file and command-line options](configuration.md), not with environment variables. The variables below are for the API key,
for comparing runs, and for tracing. They are read when the process starts, or when the traced step runs; set them before starting `zeromoe`.

Older scripts and notes use many other `ZEROMOE_*` names. The engine ignores those. For Qwen and GLM models, the `[GRAPH-CONFIG]` lines in the log list
every `ZEROMOE_*` variable that is set and mark those nothing has read so far. Their replacements, where there is one, are `graph_*` settings
(`zeromoe --help-settings`).

## Normal use

| Variable | Effect |
| --- | --- |
| `ZEROMOE_API_KEY` | API key for `--serve`, the same as `--api-key`. Do not log it. |
| `CUDA_VISIBLE_DEVICES` | CUDA's own variable: hides GPUs from the process. `--device` does the same for one run. |

## Comparing runs

To compare two builds or setups, both must decode the same tokens: record them once, then force them in every run ([validation](validation.md)).

| Variable | Effect |
| --- | --- |
| `ZEROMOE_GENERATED_TOKEN_FILE` | Write each generated token ID to this file, one per line. With a draft it is written at the end of the reply. |
| `ZEROMOE_TEACHER_FORCE_TOKEN_FILE` | Decode these token IDs instead of the model's own choice. With an MTP draft: greedy only, and the file needs at least as many IDs as the run asks for. |
| `ZEROMOE_TEACHER_FORCE_REQUEST_DIR` | The same for several requests: `request-<k>.tokens` in this folder, counted from 0. |
| `ZEROMOE_PROMPT_TOKEN_FILE` | Write the prompt's token IDs to this file. |
| `ZEROMOE_PROMPT_TOKEN_INPUT_FILE` | Read the prompt as token IDs from this file, so that two engines process the same prompt. |
| `ZEROMOE_SAMPLING_SEED` | Seed for sampling at a temperature above 0. |
| `ZEROMOE_LOG_DECODE_LOGITS` | Log a hash of each step's logits, at normal verbosity. |
| `ZEROMOE_WINDOW_LOGITS_DUMP` | Speculative decoding: write the logits of the checked tokens, in the format of `tools/compare_logits.py`. |
| `ZEROMOE_BENCH_SILENT` | Do not print tokens or sample VRAM in the timed part. `zeromoe bench` sets it. |

To write the raw logits of normal decoding, use the option `--graph-decode-logits-dump <file>`.

## Tracing a graph

| Variable | Effect |
| --- | --- |
| `ZEROMOE_FULL_GRAPH_PROBE_DIR` | Write tensors of the model graph to this folder. |
| `ZEROMOE_FULL_GRAPH_PROBE_LAYER` | Only this layer. |
| `ZEROMOE_FULL_GRAPH_PROBE_KEEP_DERIVED_MASK` | Keep derived masks in the probe. |
| `ZEROMOE_QWEN4EXP_PROBE_DUMP` | Qwen: write FFN, router and selected expert tensors to this folder. |
| `ZEROMOE_QWEN4EXP_PROBE_DUMP_LAYER` | Limit those to one layer (`N`) or a range (`N-M`). |
| `ZEROMOE_QWEN4EXP_PROBE_LAYER` | The layer whose gate, up, activation and down steps are kept in detail. |
| `ZEROMOE_QWEN4EXP_PROBE_ROUTES_DIR`, `ZEROMOE_QWEN4EXP_PROBE_ROUTED_ONLY_DIR` | Write only the routes, or only the routed expert outputs. |
| `ZEROMOE_QWEN4EXP_HOTSET_GROW_OFF` | Qwen: keep the planned number of experts in VRAM instead of filling space left at decode time, so that two runs hold the same ones. |
| `ZEROMOE_PROBE_DUMP` | Write data for `bench/next_layer_probe_fit.py`, a study of predicting the next layer's experts. |

DeepSeek V4.1 (`ZEROMOE_DSV41_*`) and the MLX engine (`ZEROMOE_MLX_*`) have more trace and reference switches. They are documented where they are read:

```bash
git grep -n -E 'ZEROMOE_(DSV41|MLX)_' -- core models backends
```

## Build options

These are CMake options (`-D<name>=<value>`), not environment variables.

| Option | Default | Effect |
| --- | --- | --- |
| `CMAKE_BUILD_TYPE` | empty | Always set it to `Release`; empty compiles without optimization. |
| `GGML_CUDA` | ON, except on macOS | Build the CUDA engine. |
| `GGML_AVX512_VNNI` | what the build machine has | Use AVX-512 VNNI. |
| `GGML_OPENMP` | ON | OFF uses ggml's own thread pool. |
| `ZEROMOE_METAL` | ON on Apple Silicon | CPU engine on macOS: use Metal for large matrix products while reading the prompt. |
| `ZEROMOE_MLX`, `ZEROMOE_MLX_ONLY` | see `make mlx` | Build the MLX engine as well, or only it. |
| `ZEROMOE_BUNDLED_PCRE2` | OFF | Download PCRE2 and link it statically. |
| `ZEROMOE_GGML_COMMIT` | `a48159cd9903` | llama.cpp commit whose `ggml/` is built. Another commit changes the numerics: validate again. |
| `ZEROMOE_GGML_ROOT` | empty | Use this ggml source folder instead. |
| `ZEROMOE_GGML_PREBUILT_DIR` | empty | Use ready-built ggml libraries, which must contain ZeroMoE's patches ([building ggml](build-ggml.md)). |
