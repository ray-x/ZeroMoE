# ZeroMoE

[![License: GPL-3.0](https://img.shields.io/badge/license-GPL--3.0-blue.svg)](LICENSE)
[![CI](https://github.com/ray-x/ZeroMoE/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/ray-x/ZeroMoE/actions/workflows/ci.yml)

ZeroMoE runs large Mixture-of-Experts (MoE) models on one PC, including models several times larger than its VRAM. It is a C++/CUDA engine for GGUF files, and it keeps the most-used experts on the GPU, the others in RAM, and what does not fit in RAM on the SSD.

On a 2019 workstation with 128 GB of RAM, started with nothing but `--model` (2026-12-27):

| Model | Size | GPU | Prefill | Decode |
|---|---|---|---:|---:|
| DeepSeek V4.1 Flash 1214, GSQ-RCO IQ1_S | 104 GB + 111 GB Engram table | RTX 3090 + RTX 5060 Ti | 544 tok/s | 25.5 tok/s |
| NemoChonk Flash 422B, GSQ-RCO IQ2_XXS | 125 GB | RTX 3090 + RTX 5060 Ti | 159 tok/s | 19.5 tok/s |
| Qwen 3.8 Flash, UD-Q2_0 | 70 GB | RTX 3090 | 416 tok/s | 50-52 tok/s, 57-59 with MTP |
| Qwen4-35B-A3B, UD-IQ1_S | 10 GB + 12 GB n-gram table | RTX 3090 | 3,902 tok/s | 138 tok/s |

Prefill was measured on prompts of about 1,500 tokens (DeepSeek: 11,045), mostly in single runs. Only the Qwen4-35B weights are small enough for the VRAM of these cards.
[All models, benchmarks and test conditions](docs/supported-models.md)

## Quick start

You need Linux, an NVIDIA GPU, a CPU with AVX-512, and a [supported GGUF](docs/supported-models.md).

```bash
git clone https://github.com/ray-x/ZeroMoE && cd ZeroMoE
./setup.sh
./build/zeromoe --model /path/to/model.gguf --plan        # what this machine can do with the model
echo "Hello" | ./build/zeromoe --model /path/to/model.gguf
```

Prebuilt binaries for Ubuntu, Arch Linux, Windows and macOS are on the [releases page](https://github.com/ray-x/ZeroMoE/releases). See [installing](docs/install.md) and [running a model](docs/running.md).

## What it does

- **Sets itself up.** It reads the model file, measures your GPUs, PCIe links, CPU and free RAM, and decides where everything goes. A config file is optional.
- **Adapts while it runs.** With DeepSeek V4.1 Flash, Qwen 3.8 Flash and NemoChonk Flash, experts that the current text uses often move into VRAM.
- **Uses the CPU and GPU together.** When an expert is not in VRAM, it is either copied to the GPU or computed on the CPU, whichever the measured speeds favor for that model.
- **Says when a model does not fit.** Each model has its own checked graph and memory plan. If the plan fails, the start or the request stops with a reason instead of quietly running a slow path.
- **Speculative decoding** with MTP, DFlash2 and DSpark draft models.
- **Splits a model over two PCs**, so that each holds only its own layers.
- **Serves an API** compatible with OpenAI Chat Completions and Anthropic Messages.

## How it differs

ZeroMoE concentrates on one case: MoE models that are too large for your GPU, on Linux with NVIDIA. It uses [ggml](https://github.com/ggml-org/ggml), the tensor library of llama.cpp, with its own patches, but it is not a llama.cpp fork.

| | ZeroMoE | [llama.cpp](https://github.com/ggml-org/llama.cpp) | [Strata](https://github.com/Niko1221/Strata) |
|---|---|---|---|
| Models | [a dozen MoE families](docs/supported-models.md) | nearly every open model, MoE or not | about ten models, as ready-made packs or GGUF |
| Hardware | NVIDIA on Linux; some models on Apple Silicon or CPU only | almost anything | NVIDIA, AMD, Intel Arc, Apple Silicon |
| Interface | command line and API server | command line, API server, web page, library | desktop app and terminal |
| Expert placement | planned from measured speeds, on by default | options you set, or `--moe-cache-fit` | automatic |
| Images | no | yes | yes |

**Choose llama.cpp** for other models or hardware, or when the model fits in VRAM: speed is then about the same. **Choose Strata** for a desktop app, or for AMD and Intel GPUs. **Choose ZeroMoE** when the experts do not fit in VRAM and speed matters.

Same machine, same model file, decode speed:

| Model | GPU | ZeroMoE | Other engine |
|---|---|---:|---:|
| NemoChonk Flash 422B, IQ2_XXS | RTX 3090 | 15.6 tok/s | llama.cpp: 9.9 tok/s |
| DeepSeek V4.1 Flash 1214, GSQ-RCO IQ1_S | RTX 3090 + RTX 5060 Ti | 30.2 tok/s (one run) | Strata: 26.8 tok/s (one run) |
| DeepSeek V4.1 Flash 1214, GSQ-RCO IQ1_S | RTX 3090 | 20.9-23.0 tok/s | Strata: 16.2 tok/s (one run) |
| MiniCPM5 15B, IQ2_M (fits in VRAM) | RTX 3090 | 204 tok/s | llama.cpp: 206 tok/s |

These are a few cases, not a survey. On Qwen 3.8 Flash, a fork of Strata was faster than ZeroMoE. [Conditions and more comparisons](docs/supported-models.md#compared-with-other-engines).

## Documentation

| | |
|---|---|
| [Install](docs/install.md) | download or build: Linux, macOS, Windows |
| [Run a model](docs/running.md) | options, config file, API server, draft models, two PCs |
| [Supported models](docs/supported-models.md) | models, benchmarks, comparisons |
| [All documentation](docs/README.md) | settings, command line, validation, design |

## Development

`make test-components` runs the CPU tests; with CUDA, `make test` runs the full suite. Read [validation](docs/validation.md) before changing a model's graph and [performance measurement](docs/performance-measurement.md) before quoting a speed. CI checks formatting against [`.clang-format`](.clang-format).

## License

GNU General Public License v3 only. See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md).
