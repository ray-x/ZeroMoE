# ZeroMoE

[![License: GPL-3.0](https://img.shields.io/badge/license-GPL--3.0-blue.svg)](LICENSE)
[![CI](https://github.com/ray-x/ZeroMoE/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/ray-x/ZeroMoE/actions/workflows/ci.yml)

ZeroMoE is a high-performance C++/CUDA inference engine optimized for full-graph MoE execution and AVX-512 VNNI, designed to run large open-weight MoE models locally. It uses tiered storage and compute resources to fit models within local RAM and VRAM limits, supporting multiple popular open-weight MoE families.

Linux with NVIDIA CUDA is the main target. The CPU engine also runs on macOS. The Windows port is new and has not been validated with models yet.

## Download

Prebuilt binaries for Ubuntu, Arch Linux, Windows and macOS are on the [releases page](https://github.com/ray-x/ZeroMoE/releases), as tagged releases and a rolling nightly. [Binary releases](docs/binary-releases.md) lists the supported GPUs, the CPU requirement and the installation steps.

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

On Windows, see [building on Windows](docs/binary-releases.md#building-on-windows).

## Run a model

ZeroMoE does not include or download model weights. Put a supported GGUF outside the repository, then run:

```bash
echo "Hello" | ./build/zeromoe --model /path/to/model.gguf
```

ZeroMoE reads the model file, measures the GPUs, PCIe links, CPU and free RAM, and sets itself up. Add `--plan` to see the result without running it. These options change it: `-c` (context), `--ram` (RAM limit), `--main-gpu` (use only this GPU), `--device` (the GPUs to use) and `-t` (CPU threads). The [configuration guide](docs/configuration.md) lists the others, with their llama.cpp names.

Started like this, with no config file (2026-12-27, about 1,500 prompt tokens unless noted, mostly single runs):

| Model file | GPU | Prefill | Decode |
|---|---|---|---|
| DeepSeek V4.1 Flash 1214 GSQ-RCO IQ1_S | 3090 + 5060 Ti | 544 tok/s (11,045 tokens) | 25.5 tok/s (105-token prompt) |
| GLM 5.3 Flash AJ-IQ2_XXS | 3090 + 5060 Ti | 267 tok/s | 12.9 tok/s, 15.0 with MTP |
| Qwen 3.8 Flash UD-Q2_0 | 3090 | 416 tok/s | 50-52 tok/s, 58 with MTP |
| Qwen4-35B-A3B UD-IQ1_S | 3090 | 1,525 tok/s | 117 tok/s |
| Qwen 3.6 35B-A3B UD-IQ4_XS | 3090 | 2,726 tok/s | 136 tok/s |
| MiniCPM5 15B-A2.5B IQ2_M | 3090 | 2,833 tok/s | 198 tok/s |
| Inkling 2 Mini UD-IQ4_XS | 3090 | 1,392 tok/s | 84 tok/s |
| Ornith 1.5 122B UD-IQ3_XXS | 3090 (second host) | 514-535 tok/s | 25.5-25.8 tok/s |
| MiMo V2.6 Flash GSQ-RCO 3-bit | 3090 (second host) | 164-171 tok/s | 14.0-14.3 tok/s |
| NemoChonk Flash 422B GSQ-RCO IQ2_XXS | 3090 + 5060 Ti | 159 tok/s | 19.5 tok/s |
| Ling 3.1 Flash AD-IQ1_S | 3090 + 5060 Ti | 80-82 tok/s | 6.3-6.4 tok/s |
| GLM 5.3 UD-IQ2_M (239 GB, partly read from the SSD) | 3090 + 5060 Ti | 11.7 tok/s | 1.3-1.7 tok/s (22-token prompt) |

Inkling 2 Small and two-host runs still need a profile from `configs/`.

To keep settings in a file, copy the starter and set `model_path`:

```bash
cp configs/starter.toml my-model.toml
echo "Hello" | ./build/zeromoe --config my-model.toml
```

Check [supported models and their profiles](docs/models/README.md) before choosing a model. The profiles under [`configs/`](configs/) may also need local paths for mirrors, expert stores, or usage data. See the [configuration guide](docs/configuration.md) for TOML setup. Run `./build/zeromoe --help` or use the [CLI reference](docs/cli-reference.md) for command-line options.

### Serve an API

```bash
./build/zeromoe --config my-model.toml --serve
```

This serves OpenAI Chat Completions and Anthropic Messages on `http://127.0.0.1:8080`, one request at a time. Listening on any other address needs an API key. The [API server guide](docs/api-server.md) lists the endpoints and current limits.

### Use a draft model

Qwen 3.8 Flash, Qwen4-35B and GLM 5.3 Flash can decode faster with a separate MTP draft GGUF:

```bash
./build/zeromoe --config my-model.toml --spec-draft-model /path/to/mtp-draft.gguf --spec-draft-n-max 2
```

The gain depends on the model and the text. Tuned examples are [Qwen 3.8 Flash](configs/bench/qwen38-flash-q2_0exps-mtp.toml) and [GLM 5.3 Flash](configs/bench/glm53flash_mtp_offload_pool.toml). [DeepSeek V4.1 Flash](docs/models/deepseek41-flash.md) and [Inkling 2](docs/models/inkling2-loop.md) use DSpark drafts instead.

### Watch a running engine

Add `--telemetry` to publish the engine's live state to `/dev/shm`: what fills each GPU's VRAM, which experts are routed, promoted or read from disk, and the token rate. ZeroMoE-monitor, a separate project, shows it in a browser. On one RTX 3090, decode speed with and without `--telemetry` differed by less than 0.5%. See [live telemetry](docs/live-telemetry.md) for the contents, limits and measurements.

## How CUDA MoE works

CUDA MoE models run through the shared full-graph runtime. Each supported GGUF architecture and tensor layout needs a registered model adapter; a family name alone does not guarantee support. The engine checks the adapter and plans graph memory before running. An unsupported model fails at startup, and a graph build or execution failure is fatal for that request. Memory fallback is allowed only when the planner finds that the graph does not fit and the model supports fallback.

- [Model support and setup](docs/models/README.md)
- [Full-graph design and memory rules](docs/design/full-graph-model-onboarding.md)
- [Runtime settings](docs/runtime-settings.md)
- [Two-host pipeline](docs/design/cluster-pipeline.md)
- [Benchmark profiles and measurements](configs/bench/README.md)

## Model family support and benchmarks

### Hardware setup (a seven-year-old workstation)
- **CPU:** Xeon W-2235 (6 cores / 12 threads, AVX-512 with VNNI, released Q4 2019)
- **RAM:** 128 GB DDR4 2933 MHz
- **GPUs:** RTX 3090 (24 GB, PCIe Gen3 x16) + RTX 5060 Ti (16 GB, PCIe Gen3 x8)
- **Storage:** NVMe + SATA SSDs (for offload), zram swap only
- **Software:** Linux (CachyOS), CUDA 13.3, driver 610.57.04

### Supported model families and performance with Dell 5820 (v2019)

| Model family | Quant / GGUF used in tests | Hardware | Prefill (peak) | Decode (peak) | Notes |
|---|---|---|---|---|---|
| **GLM 5.3 Flash** | AJ IQ2_XXS (decode); AJ IQ2_XXS / GSQ-RCO 3.0-bit (prefill) | 3090 + 5060 Ti | **302 tok/s** (4,096 tokens, 2K chunks, AJ IQ2_XXS, 2026-12-25; 301 tok/s at 8,192 tokens) | **16.7 tok/s** plain, **18.0 tok/s** with MTP (6 unseen prompts, 2026-12-13) | The earlier 15.84 tok/s (GSQ-RCO) was in-sample: its expert ranking was fitted on the same prompts. See [perf-baselines](configs/bench/perf-baselines.md). |
| **GLM 5.3 DSA** | UD-IQ2_M | 3090 + 5060 Ti | **12.95 tok/s** (426 tokens) | **1.9-2.1 tok/s** (with retarget; best run 2.06 first-to-last) | SSD-bandwidth bound full-graph path. |
| **Qwen 3.8 Flash** | UD-IQ3_XXS (+ MTP draft Q4_K_M); earlier GSQ-RCO Q2_0 / UD-IQ1_M | 3090 only | **548 tok/s** (5895 tokens, UD-IQ1_M, 2026-10-16) | **44.0-44.2 tok/s** plain, **50.9-51.1 tok/s** with MTP (UD-IQ3_XXS, 6 prompts x 128 tokens, 2026-12-13); GSQ-RCO Q2_0 measured 45-50 / 64-83; Q2_0-expert version of UD-Q2_0 with MTP: **97-100 tok/s** over a 1,500-token reply to a 2K prompt (second host's 3090, 2026-12-25) | Decode is bound by the per-layer CPU/GPU hand-off (CPU experts plus host time between layers). See [perf-baselines](configs/bench/perf-baselines.md). |
| **Qwen4-35B-A3B** | UD-IQ4_NL (+ MTP draft Q8_0) | 3090 only; 5060 Ti only | 3090: **4,195-4,210 tok/s** (14,577 tokens, 2026-12-06) | 3090: **121 tok/s** plain, **151 tok/s** with MTP (19-token prompt, 2026-12-06). 5060 Ti: **150 tok/s** with MTP (4 seeds, 2026-12-12) | Bring-up: first-token logits were checked against llama.cpp; per-layer and route parity were not. Profile: [qwen4-35b.toml](configs/qwen4-35b.toml). |
| **DeepSeek V4.1 Flash** | GSQ-RCO IQ2_XXS + Engram IQ4_NL, see [bench config](configs/bench/deepseek_v41_iq2xxs_fullres_dual_gpu.toml) | 3090 + 5060 Ti | **88-96 tok/s** (held-out prompts)<br>**~1,050 tok/s** (UD-IQ1_M, 16K prompt, [config](configs/bench/deepseek_v41_ud_iq1m_prefill_hosta.toml), 2026-12-22) | **18.0 tok/s** (held-out prompts, 110 GiB host RAM, every expert in RAM or VRAM, 2026-12-13) | UD-IQ1_M figure is prefill only; its logits depend on where experts run ([details](docs/models/deepseek41-flash.md)). CPU lane for part of the RAM-resident misses; up to ~32 tok/s on a prompt the pinned experts were chosen from. |
| **MiMo V2.6 Flash** | See [bench config](configs/bench/mimo26_flash_gsq_rco_3bit_ingraph_dual.toml) | 3090 + 5060 Ti (decode); 3090 only (prefill) | **314.5 tok/s** (4,096 tokens, 4K chunk, 3090 only, 2026-12-25; 58.1 tok/s at 512) | **13.4-15.7 tok/s** | Dual-GPU, in-graph decode; single-GPU 3090 prefill (`op-offload` unsliced on host weights). |
| **Ling 3.1 Flash** | AD-IQ1_S, see [bench config](configs/bench/ling/) | 3090 + 5060 Ti | **74.4 tok/s** (2,048 tokens, 2K chunk, 2026-12-25; 24.6 tok/s CPU path) | **10.1 tok/s** (32-token check prompt); **7.7 tok/s** on 6 varied prompts x 128 tokens with a 100 GiB DDR pool | Full-graph prefill. Host RAM is the limit: see [ling31-flash.md](docs/models/ling31-flash.md). |
| **Inkling 2 Mini** | UD-IQ3_XXS (+ DSpark draft Q8_0) | 3090 only; 5060 Ti only | - | 3090: **80-87 tok/s** plain. 5060 Ti: ~75 plain; DSpark **88.5-92.2 tok/s** on conversation, 72-73 on prose (2026-12-13) | DSpark uses the shipped 32,768-id draft vocabulary by default (`configs/spec/inkling2_draft_vocab.txt`, +14% on conversation). See [inkling2-loop.md](docs/models/inkling2-loop.md). |
| **Inkling 2 Small** | IQ2_XXS (split GGUF) | 3090 + 2080 Ti (second host) | **50.5 tok/s** (1,024 tokens) | **13.0 tok/s** (2.2x llama.cpp) | See [inkling2-small.md](docs/models/inkling2-small.md). |
| **Qwen 3.6 35B-A3B** | UD-IQ2_M (`qwen35moe`) | 5060 Ti only; 3090 only | 3090: **2,726 tok/s** (1,569 tokens, UD-IQ4_XS, no config, 2026-12-27) | 5060 Ti: **115 tok/s** (95.9% of llama.cpp); 3090: **136 tok/s** (UD-IQ4_XS) | Full-fit; passed the graph, parity and decode gates. See [qwen36-35b-a3b.md](docs/models/qwen36-35b-a3b.md). |
| **Ornith 1.5 122B** | `qwen35moe` GGUF (IQ3_XXS) | 3090 only | **~103 tok/s** (1024-token batches) | **23.5-30.9 tok/s** (full-graph, usage hotset) | **Supported, untuned, unoptimized**; See [ornith-1.5-122b.md](docs/models/ornith-1.5-122b.md). |
| **MiniCPM5 15B-A2.5B** | IQ2_M (`minicpm5_moe`) | 3090 only; 5060 Ti only | 3090: **6,662 tok/s**; 5060 Ti: **4,680 tok/s** (512 tokens) | 3090: **204 tok/s** (99% of llama.cpp); 5060 Ti: **150 tok/s** (101%) | Full-fit; logits bitwise equal to llama.cpp. CLI only, no API chat template yet. See [minicpm5-15b.md](docs/models/minicpm5-15b.md). |
| **NemoChonk Flash 422B-A24B** (Mistral 5 Flash Preview) | GSQ-RCO IQ2_XXS (`nemochonk`), see [config](configs/nemochonk-flash.toml) | 3090 + 2080 Ti (second host) | **43 tok/s** (263 tokens); **145 tok/s** (2,663 tokens) | **19.9 tok/s**; 3090 + 5060 Ti: **19.5 tok/s**; 3090 only: **18.5 tok/s** (with expert swapping; matched run without it: 1.58x llama.cpp) | Needs about 105 GiB of RAM for experts. CLI only. MTP works but brings no reliable gain, off by default. See [nemochonk-flash.md](docs/models/nemochonk-flash.md). |

*Numbers are from [configs/bench/perf-baselines.md](configs/bench/perf-baselines.md) and the model docs in [docs/models/](docs/models/), on the hardware above unless a row names other GPUs. Performance varies by quantization, placement, and run conditions. See individual model docs in [docs/models/](docs/models/) for specific setup.*

### Two hosts

A model can be split by layers across two machines, so that each holds only its share of the experts. Host A has the RTX 3090 + RTX 5060 Ti above; host B has a Xeon W-2255 and an RTX 3090 + RTX 2080 Ti. The link is 10 GbE.

| Model | Split | Prefill | Decode | Configs |
|---|---|---|---|---|
| **DeepSeek V4.1 Flash** GSQ-RCO IQ2_XXS | layers 0-19 / 20-39 | **169 tok/s** (1,338 tokens) | **32.8 tok/s** plain, **40.8 tok/s** with DSpark (2026-12-16, both GPUs of host B, Engram table on NVMe) | [`deepseek41_split20_best_*`](configs/cluster/), [driver](bench/deepseek41/cluster/README.md) |
| **GLM 5.3** UD-IQ2_M | layers 0-38 / 39-77 | - | **9.0 tok/s** with the model's NextN draft (2026-11-27) | [`glm53_split39_*`](configs/cluster/), [notes](docs/models/glm53.md) |

These runs measured speed only; their output was not validated against llama.cpp. The connection between the hosts has no authentication or encryption, so use a direct cable or a private network.

## Development

Run `make test-components` for the CPU component suite. On Linux with CUDA, `make test` runs the full engine suite. See [the tools guide](tools/README.md) for GGUF packing and verification, [validation](docs/validation.md) for model correctness checks, and [performance measurement](docs/performance-measurement.md) for benchmark practice.

The repository uses [`.clang-format`](.clang-format) for C++, CUDA, and headers. Format files as you change them; CI checks changed first-party files.

## License

GNU General Public License v3 only. See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md).
