# Running a model

First [install ZeroMoE](install.md) and get a GGUF of a [supported model](supported-models.md).

- [Start](#start)
- [Common options](#common-options)
- [Config file](#config-file)
- [Tuned profiles](#tuned-profiles)
- [API server](#api-server)
- [Draft models](#draft-models)
- [Two PCs](#two-pcs)
- [Watch a running engine](#watch-a-running-engine)
- [If something goes wrong](#if-something-goes-wrong)

## Start

```bash
./build/zeromoe --model /path/to/model.gguf
```

Type a message at the prompt; `:q` or `exit` ends the session. To ask one question from a script, pipe it in:

```bash
echo "Hello" | ./build/zeromoe --model /path/to/model.gguf
```

`--model` takes a folder or one file. For a split GGUF, name the first part.

ZeroMoE reads the file, measures the GPUs, PCIe links, CPU and free RAM, and places the model. To see the plan without running the model:

```bash
./build/zeromoe --model /path/to/model.gguf --plan
```

Stop other programs that use the GPU or much RAM first. ZeroMoE plans once, with what is free at the start.

This works for every supported model except Inkling 2 Small, which needs [its profile](../configs/inkling2-small.toml). DeepSeek V4.1 Flash also needs its Engram table; it is found next to the model, or named with `--engram-model`.

## Common options

| Option | Meaning | Default |
|---|---|---|
| `-c, --ctx-size N` | tokens of prompt and reply together | 16,384 |
| `-n, --predict N` | longest reply, in tokens | 1,024 |
| `--ram GB` | use at most this much RAM | what the model needs, as far as it is free |
| `--device 0,1` | use only these GPUs | all that help |
| `--main-gpu ID` | use only this GPU | - |
| `-t, --threads N` | CPU threads | all but a few |
| `--temp F` | temperature; 0 always picks the most likely token | 0.7 |
| `--system-prompt TEXT` | instructions for the whole conversation | none |

Names follow llama.cpp where it has the same option. All options: `zeromoe --help`, or the [CLI reference](cli-reference.md).

## Config file

To keep your choices in a file, copy the starter and set `model_path`:

```bash
cp configs/starter.toml my-model.toml
./build/zeromoe --config my-model.toml
```

```toml
model_path     = "/path/to/model.gguf"
context_size   = 32768
max_new_tokens = 2048
host_ram_gb    = 96
temperature    = 0.0
```

- Everything except `model_path` is optional. What you leave out is set up automatically; what you write always wins.
- An option on the command line wins over the file.
- A file with a `[[gpus]]` table turns the automatic setup off: you then place everything yourself. Write all other keys above the first `[[gpus]]`.

The [configuration guide](configuration.md) lists every user setting.

## Tuned profiles

The files in [`configs/`](../configs/) and [`configs/bench/`](../configs/bench/) were tuned by hand on the [test machines](supported-models.md#test-machines). Use one to repeat a benchmark or as a starting point for similar hardware. Before starting it, correct the file paths in it and check that its memory sizes suit your machine. For everything else, start with `--model`.

## API server

```bash
./build/zeromoe --model /path/to/model.gguf --serve
```

This serves OpenAI Chat Completions and Anthropic Messages on `http://127.0.0.1:8080`, one request at a time:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"zeromoe","messages":[{"role":"user","content":"Hello"}],"max_tokens":128}'
```

- `--host`, `--port`, `--alias` and `--request-timeout` change the address, the model name and the 600-second limit.
- Any address other than this PC needs a key: `--api-key KEY` or the variable `ZEROMOE_API_KEY`.
- `max_new_tokens` is also the most a request may ask for. Raise it, or pass `-n`, for coding agents.
- Tool calls work with the Qwen models only. MiniCPM5, NemoChonk Flash and Inkling 2 cannot be served yet.
- Each request processes its whole prompt again; the prompt cache is off when serving on a GPU.

[API server guide](api-server.md)

## Draft models

A small draft model proposes tokens and the main model checks several at once, which can make decoding faster:

```bash
./build/zeromoe --model /path/to/model.gguf --spec-draft-model /path/to/draft.gguf
```

ZeroMoE recognizes the method from the draft file. `--spec-draft-n-max N` sets how many tokens are proposed at a time (default 3).

| Model | Draft | Measured gain |
|---|---|---|
| Qwen 3.8 Flash | MTP | 50-52 → 57-59 tok/s without a config file; more with [the tuned profile](../configs/bench/qwen38-flash-q2_0exps-mtp.toml) |
| Qwen4-35B-A3B | MTP | 121 → 151 tok/s; DFlash2 also works but is slower |
| GLM 5.3 Flash | MTP | 12.9 → 15.0 tok/s without a config file |
| Inkling 2 Mini | DSpark | about +20% on conversation, none on prose |
| DeepSeek V4.1 Flash | DSpark | two PCs only: 32.8 → 40.8 tok/s |
| NemoChonk Flash | MTP | no reliable gain |

The gain depends on the text: predictable text such as code gains most.

## Two PCs

Two Linux PCs can share one model: the first runs the lower layers, the second the rest. This works with DeepSeek V4.1 Flash and GLM 5.3, and needs a profile for each PC; `--model` alone does not set it up. Qwen 3.8 Flash can be split too, but that was slower than one PC with an RTX 3090.

1. Build the same commit on both PCs, without local changes. They refuse to work together otherwise.
2. Copy the model to both, and adapt a pair of files from [`configs/cluster/`](../configs/cluster/). `cluster_layer_range` gives each PC its layers, for example `"0:20"` and `"20:40"`.
3. Start the second PC first:

```bash
./build/zeromoe --config host-b.toml --cluster-serve 10.0.1.2:17601      # second PC, its own address
./build/zeromoe --config host-a.toml --cluster-connect 10.0.1.2:17601    # first PC, where you type
```

A draft model goes into the first PC's file only. The connection has **no password and no encryption**: use a direct cable or a private network. 10 GbE was used for the [published numbers](supported-models.md#two-pcs).

[DeepSeek example with scripts](../bench/deepseek41/cluster/README.md) · [GLM 5.3 notes](models/glm53.md) · [design](design/cluster-pipeline.md)

## Watch a running engine

`--telemetry` publishes what fills each GPU's memory, which experts are used, moved or read from the SSD, and the token rate. ZeroMoE-monitor, a separate project, shows it in a browser. The cost was below 0.5% of decode speed on one RTX 3090. [Live telemetry](live-telemetry.md)

For a fixed, repeatable speed test, use `zeromoe bench`; see [performance measurement](performance-measurement.md).

## If something goes wrong

| Symptom | What to do |
|---|---|
| The start stops with a memory message | The message has the numbers. Close other programs, lower `-c`, or use a smaller quantization. |
| "unsupported" at the start | This GGUF's architecture or tensor layout has no adapter; see [supported models](supported-models.md). |
| Much slower than the published numbers | Check `--plan`: experts read from the SSD cost the most. Also check that no other program is using the CPU or GPU. |
| "API serving has no chat template for this model" | This model works on the command line only. |
| You want to report a problem | Send the log of a run with `--log-file run.log --verbosity 5`, and the output of `--version` and `--plan`. |
