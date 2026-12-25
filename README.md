# ZeroMoE

[![License: GPL-3.0](https://img.shields.io/badge/license-GPL--3.0-blue.svg)](LICENSE)
[![CI](https://github.com/ray-x/ZeroMoE/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/ray-x/ZeroMoE/actions/workflows/ci.yml)

ZeroMoE is a high-performance C++/CUDA inference engine optimized for full-graph MoE execution and AVX-512 VNNI, designed to run large open-weight MoE models locally. It uses tiered storage and compute resources to fit models within local RAM and VRAM limits, supporting multiple popular open-weight MoE families.

Linux with NVIDIA CUDA is the main target. The CPU engine also runs on macOS. Windows support is still in progress.

## Build

On Linux with an NVIDIA GPU and CUDA toolkit:

```bash
./setup.sh
```

Or build with CMake:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

The CUDA engine requires an x86-64 CPU with AVX-512 F/CD/BW/DQ/VL. AVX-512 VNNI is enabled when the build host supports it; `-DGGML_AVX512_VNNI=OFF` disables it. The first build fetches pinned dependencies, so it needs network access. Clone the repository with Git rather than downloading a source ZIP; the build checks its Git provenance.

On macOS, build the CPU engine and run the component tests with:

```bash
make build
make test-components
```

The macOS executable is `build-macos/zeromoe_cpu`. See [the configuration guide](docs/configuration.md) for more build and configuration options.

Windows support is in progress. The documented build paths currently cover Linux CUDA and macOS CPU; there are no native Windows build instructions yet.

## Run a model

ZeroMoE does not include or download model weights. Put a supported GGUF outside the repository, then run:

```bash
echo "Hello" | ./build/zeromoe --model /path/to/model.gguf
```

For repeatable runs, copy the starter profile and set `model_path`:

```bash
cp configs/starter.toml my-model.toml
echo "Hello" | ./build/zeromoe --config my-model.toml
```

Check [supported models and their profiles](docs/models/README.md) before choosing a model. The profiles under [`configs/`](configs/) may also need local paths for mirrors, expert stores, or usage data. See the [configuration guide](docs/configuration.md) for TOML setup. Run `./build/zeromoe --help` or use the [CLI reference](docs/cli-reference.md) for command-line options.

## How CUDA MoE works

CUDA MoE models run through the shared full-graph runtime. Each supported GGUF architecture and tensor layout needs a registered model adapter; a family name alone does not guarantee support. The engine checks the adapter and plans graph memory before running. An unsupported model fails at startup, and a graph build or execution failure is fatal for that request. Memory fallback is allowed only when the planner finds that the graph does not fit and the model supports fallback.

- [Model support and setup](docs/models/README.md)
- [Full-graph design and memory rules](docs/design/full-graph-model-onboarding.md)
- [Runtime settings](docs/runtime-settings.md)
- [Benchmark profiles and measurements](configs/bench/README.md)

## Model family support and benchmarks

### Hardware setup (A 7 years old workstation)
- **CPU:** Xeon W-2235 (6 cores / 12 threads, AVX-512 with VNNI, released Q4 2019)
- **RAM:** 128 GB DDR4 2933 MHz
- **GPUs:** RTX 3090 (24 GB, PCIe Gen3 x16) + RTX 5060 Ti (16 GB, PCIe Gen3 x8)
- **Storage:** NVMe + SATA SSDs (for offload), zram swap only
- **Software:** Linux (CachyOS), CUDA 13.3, driver 610.57.04

### Supported model families and performance with Dell 5820 (v2019)

| Model family | Quant / GGUF used in tests | Hardware | Prefill (peak) | Decode (peak seek/speed) | Notes |
|---|---|---|---|---|---|
| **GLM 5.3 Flash** | AJ IQ2_XXS (decode); AJ IQ2_XXS / GSQ-RCO 3.0-bit (prefill) | 3090 + 5060 Ti | **272.7 tok/s** (4090 tokens, AJ IQ2_XXS, 2026-10-16) | **16.7 tok/s** plain, **18.0 tok/s** with MTP (6 unseen prompts, 2026-12-13) | The earlier 15.84 tok/s (GSQ-RCO) was in-sample: its expert ranking was fitted on the same prompts. See [perf-baselines](configs/bench/perf-baselines.md). |
| **GLM 5.3 DSA** | UD-IQ2_M | 3090 + 5060 Ti | **12.95 tok/s** (426 tokens) | **1.9-2.1 tok/s** (with retarget; best run 2.06 first-to-last) | SSD-bandwidth bound full-graph path. |
| **Qwen 3.8 Flash** | UD-IQ3_XXS (+ MTP draft Q4_K_M); earlier GSQ-RCO Q2_0 / UD-IQ1_M | 3090 only | **548 tok/s** (5895 tokens, UD-IQ1_M, 2026-10-16) | **44.0-44.2 tok/s** plain, **50.9-51.1 tok/s** with MTP (UD-IQ3_XXS, 6 prompts x 128 tokens, 2026-12-13); GSQ-RCO Q2_0 measured 45-50 / 64-83; Q2_0-expert version of UD-Q2_0 with MTP: **97-100 tok/s** over a 1,500-token reply to a 2K prompt (second host's 3090, 2026-12-25) | Decode is bound by the per-layer CPU/GPU hand-off (CPU experts plus host time between layers). See [perf-baselines](configs/bench/perf-baselines.md). |
| **DeepSeek V4.1 Flash** | GSQ-RCO IQ2_XXS + Engram IQ4_NL, see [bench config](configs/bench/deepseek_v41_iq2xxs_fullres_dual_gpu.toml) | 3090 + 5060 Ti | **88-96 tok/s** (held-out prompts)<br>**~1,050 tok/s** (UD-IQ1_M, 16K prompt, [config](configs/bench/deepseek_v41_ud_iq1m_prefill_hosta.toml), 2026-12-22) | **18.0 tok/s** (held-out prompts, 110 GiB host RAM, every expert in RAM or VRAM, 2026-12-13) | UD-IQ1_M figure is prefill only; its logits depend on where experts run ([details](docs/models/deepseek41-flash.md)). CPU lane for part of the RAM-resident misses; up to ~32 tok/s on a prompt the pinned experts were chosen from. |
| **MiMo V2.6 Flash** | See [bench config](configs/bench/mimo26_flash_gsq_rco_3bit_ingraph_dual.toml) | 3090 + 5060 Ti | **80.4 tok/s** (1022 tokens) | **13.4-15.7 tok/s** | Dual-GPU, in-graph decode. |
| **Ling 3.1 Flash** | AD-IQ1_S, see [bench config](configs/bench/ling/) | 3090 + 5060 Ti | **22.2 tok/s** (1771 tokens) | **10.1 tok/s** (32-token check prompt); **7.7 tok/s** on 6 varied prompts x 128 tokens with a 100 GiB DDR pool | Full-graph prefill. Host RAM is the limit: see [ling31-flash.md](docs/models/ling31-flash.md). |
| **Inkling 2 Mini** | UD-IQ3_XXS (+ DSpark draft Q8_0) | 3090 only; 5060 Ti only | - | 3090: **80-87 tok/s** plain. 5060 Ti: ~75 plain; DSpark **88.5-92.2 tok/s** on conversation, 72-73 on prose (2026-12-13) | DSpark uses the shipped 32,768-id draft vocabulary by default (`configs/spec/inkling2_draft_vocab.txt`, +14% on conversation). See [inkling2-loop.md](docs/models/inkling2-loop.md). |
| **Inkling 2 Small** | IQ2_XXS (split GGUF) | 3090 + 2080 Ti (second host) | **50.5 tok/s** (1,024 tokens) | **13.0 tok/s** (2.2x llama.cpp) | See [inkling2-small.md](docs/models/inkling2-small.md). |
| **Qwen 3.6 35B-A3B** | UD-IQ2_M (`qwen35moe`) | 5060 Ti only | - | **115 tok/s** (95.9% of llama.cpp) | Full-fit; passed the graph, parity and decode gates. See [qwen36-35b-a3b.md](docs/models/qwen36-35b-a3b.md). |
| **Ornith 1.5 122B** | `qwen35moe` GGUF (IQ3_XXS) | 3090 only | **~103 tok/s** (1024-token batches) | **23.5-30.9 tok/s** (full-graph, usage hotset) | **Supported, untuned, unoptimized**; See [ornith-1.5-122b.md](docs/models/ornith-1.5-122b.md). |
| **MiniCPM5 15B-A2.5B** | IQ2_M (`minicpm5_moe`) | 3090 only; 5060 Ti only | 3090: **6,662 tok/s**; 5060 Ti: **4,680 tok/s** (512 tokens) | 3090: **204 tok/s** (99% of llama.cpp); 5060 Ti: **150 tok/s** (101%) | Full-fit; logits bitwise equal to llama.cpp. CLI only, no API chat template yet. See [minicpm5-15b.md](docs/models/minicpm5-15b.md). |
| **NemoChonk Flash 422B-A24B** (Mistral 5 Flash Preview) | GSQ-RCO IQ2_XXS (`nemochonk`), see [config](configs/nemochonk-flash.toml) | 3090 + 2080 Ti (second host) | **43 tok/s** (263 tokens); **145 tok/s** (2,663 tokens) | **16.4 tok/s**; 3090 only: **16.3 tok/s** (matched run: 1.58x llama.cpp) | Needs about 105 GiB of RAM for experts. CLI only, no MTP yet. See [nemochonk-flash.md](docs/models/nemochonk-flash.md). |

*Numbers are from [configs/bench/perf-baselines.md](configs/bench/perf-baselines.md) and the model docs in [docs/models/](docs/models/), on the hardware above unless a row names other GPUs. Performance varies by quantization, placement, and run conditions. See individual model docs in [docs/models/](docs/models/) for specific setup.*

## Development

Run `make test-components` for the CPU component suite. On Linux with CUDA, `make test` runs the full engine suite. See [the tools guide](tools/README.md) for GGUF packing and verification, [validation](docs/validation.md) for model correctness checks, and [performance measurement](docs/performance-measurement.md) for benchmark practice.

The repository uses [`.clang-format`](.clang-format) for C++, CUDA, and headers. Format files as you change them; CI checks changed first-party files.

The engine also has an OpenAI and Anthropic compatible API server. See [the API server guide](docs/api-server.md) for setup and current limits.

## License

GNU General Public License v3 only. See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md).
