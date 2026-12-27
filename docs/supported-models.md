# Supported models and benchmarks

Support is per GGUF architecture and tensor layout. Each family has its own graph adapter, which checks the file before anything large is allocated; an unsupported file stops at the start. The [model pages](models/README.md) have the setup, baselines and known limits of each model.

- [Models](#models)
- [Speed without a config file](#speed-without-a-config-file)
- [Best measured speed](#best-measured-speed)
- [Two PCs](#two-pcs)
- [Apple Silicon](#apple-silicon)
- [Compared with other engines](#compared-with-other-engines)

## Models

"Output check" says how far the output was compared with llama.cpp on the same tokens. It applies to the file named on the model page, not to every quantization.

| Model | GGUF architecture | Starts from `--model` | Drafts | API server | Output check against llama.cpp |
|---|---|:---:|---|:---:|---|
| [DeepSeek V4.1 Flash](models/deepseek41-flash.md) | `deepseek41` | yes | DSpark, on two PCs only | yes | **not passed**: the first choice differs on some tokens; the page explains why |
| [GLM 5.3 Flash](models/glm53-flash.md) | `glm5next` | yes | MTP, DFlash2 | yes | no per-token comparison recorded |
| [GLM 5.3](models/glm53.md) | `glm-dsa` | yes | MTP (NextN) | yes | not measured |
| [Qwen 3.8 Flash](models/qwen38-flash.md) | `qwen4exp` | yes | MTP | yes | none recorded on the model page |
| [Qwen4-35B-A3B](../configs/qwen4-35b.toml) | `qwen4exp` | yes | MTP, DFlash2 | yes | first token only |
| [Qwen 3.6 35B-A3B](models/qwen36-35b-a3b.md) | `qwen35moe` | yes | - | yes | passed: bitwise equal in all 40 layers (short prompt, UD-IQ2_M) |
| [Ornith 1.5 122B](models/ornith-1.5-122b.md) | `qwen35moe` | yes | - | yes | routed expert outputs match; not repeated with the automatic setup |
| [MiMo V2.6 Flash](models/mimo26-flash.md) | `mimo2` | yes | - | yes | passed on one short prompt; long prompts not checked |
| [Ling 3.1 Flash](models/ling31-flash.md) | `bailingmoe3` | yes | - | yes | same first choice on 193 of 200 tokens, the second choice on the others |
| [NemoChonk Flash 422B](models/nemochonk-flash.md) | `nemochonk` | yes | MTP, no reliable gain | no | passed: bitwise equal with all experts on the CPU |
| [MiniCPM5 15B-A2.5B](models/minicpm5-15b.md) | `minicpm5_moe` | yes | - | no | passed: bitwise equal |
| [Inkling 2 Mini](models/inkling2-loop.md) | `inkling2_loop` | yes | DSpark | no | passed: bitwise equal in batches up to 1,024 tokens |
| [Inkling 2 Small](models/inkling2-small.md) | `inkling2` | no, use [its profile](../configs/inkling2-small.toml) | DSpark checkpoint | no | passed: bitwise equal with the same placement |

ZeroMoE reads text only; images are not supported. When experts move between CPU and GPU, results change slightly, in llama.cpp too: the two round activations differently ([measurements](experiments/ggml-cpu-activation-rounding.md)).

The CPU-only engine (`zeromoe_cpu`) covers fewer models than the CUDA engine.

## Test machines

| | Host A (Dell 5820, 2019) | Host B |
|---|---|---|
| CPU | Xeon W-2235, 6 cores, AVX-512 VNNI | Xeon W-2255, 10 cores, AVX-512 VNNI |
| RAM | 128 GB DDR4 | 128 GB DDR4 |
| GPUs | RTX 3090 24 GB (PCIe 3.0 x16), RTX 5060 Ti 16 GB (PCIe 3.0 x8) | RTX 3090 24 GB, RTX 2080 Ti 11 GB |
| System | Linux (CachyOS), CUDA 13 | Linux (CachyOS) |

Host A unless a row says host B. Every number comes from [`perf-baselines.md`](../configs/bench/perf-baselines.md) or a model page, which have the commits, commands and prompts. Speed depends on the quantization, the prompt and what else the machine is doing.

## Speed without a config file

Started with only `--model`, 2026-12-27. Prompts of about 1,500 tokens unless noted; mostly single runs.

| Model file | GPU | Prefill | Decode |
|---|---|---:|---:|
| DeepSeek V4.1 Flash 1214 GSQ-RCO IQ1_S | 3090 + 5060 Ti | 544 tok/s (11,045 tokens) | 25.5 tok/s (105-token prompt) |
| GLM 5.3 Flash AJ-IQ2_XXS | 3090 + 5060 Ti | 261-267 tok/s | 12.8-13.5 tok/s, 15.0 with MTP |
| Qwen 3.8 Flash UD-Q2_0 | 3090 | 401-416 tok/s | 50-52 tok/s, 57-59 with MTP |
| Qwen4-35B-A3B UD-IQ1_S | 3090 | 1,525 tok/s | 117 tok/s |
| Qwen 3.6 35B-A3B UD-IQ4_XS | 3090 | 2,726 tok/s | 136 tok/s |
| MiniCPM5 15B-A2.5B IQ2_M | 3090 | 2,833 tok/s | 198 tok/s |
| Inkling 2 Mini UD-IQ4_XS | 3090 | 1,392 tok/s | 84 tok/s |
| NemoChonk Flash 422B GSQ-RCO IQ2_XXS | 3090 + 5060 Ti | 159 tok/s | 19.5 tok/s |
| NemoChonk Flash 422B GSQ-RCO IQ2_XXS | 3090 (host B) | 131-151 tok/s | 21.1 tok/s |
| Ornith 1.5 122B UD-IQ3_XXS | 3090 (host B) | 514-535 tok/s | 25.5-25.8 tok/s |
| MiMo V2.6 Flash GSQ-RCO 3-bit | 3090 (host B) | 164-171 tok/s | 14.0-14.3 tok/s |
| Ling 3.1 Flash AD-IQ1_S | 3090 + 5060 Ti | 79 tok/s | 6.7 tok/s |
| GLM 5.3 UD-IQ2_M (239 GB, partly read from the SSD) | 3090 + 5060 Ti | 11.7 tok/s | 1.3-1.7 tok/s (22-token prompt) |

## Best measured speed

These use tuned profiles, and prefill and decode often come from different profiles. Expect less without tuning.

| Model | File | GPU | Prefill | Decode |
|---|---|---|---|---|
| DeepSeek V4.1 Flash 1017 | GSQ-RCO IQ2_XXS, Engram IQ4_NL ([profile](../configs/bench/deepseek_v41_iq2xxs_fullres_dual_gpu.toml)) | 3090 + 5060 Ti | 88-96 tok/s | 18.0 tok/s on prompts not used for tuning (2026-12-13) |
| DeepSeek V4.1 Flash | UD-IQ1_M ([prefill profile](../configs/bench/deepseek_v41_ud_iq1m_prefill_hosta.toml)) | 3090 + 5060 Ti | about 1,050 tok/s, 16K prompt (2026-12-22) | - |
| GLM 5.3 Flash | AJ-IQ2_XXS | 3090 + 5060 Ti | 302 tok/s, 4,096 tokens (2026-12-25) | 16.7 tok/s, 18.0 with MTP, 6 prompts (2026-12-13) |
| GLM 5.3 | UD-IQ2_M | 3090 + 5060 Ti | 13.0 tok/s, 426 tokens | 1.9-2.1 tok/s |
| Qwen 3.8 Flash | Q2_0 experts, [made from UD-Q2_0](models/qwen38-flash-q2_0-expert-requant.md) | 3090 | 2,016-2,047 tok/s, 15,639 tokens (2026-11-26) | 59-60 tok/s; with MTP 75-78, 16K prompt (2026-11-26); with MTP 97-100, 2K prompt, 1,500-token reply (host B, 2026-12-25) |
| Qwen 3.8 Flash | UD-IQ3_XXS | 3090 | - | 44 tok/s, 51 with MTP, 6 prompts (2026-12-13) |
| Qwen4-35B-A3B | UD-IQ4_NL ([profile](../configs/qwen4-35b.toml)) | 3090 | 4,195-4,210 tok/s, 14,577 tokens (2026-12-06) | 121 tok/s, 151 with MTP (2026-12-06) |
| Qwen4-35B-A3B | UD-IQ4_NL | 5060 Ti | - | 150 tok/s with MTP (2026-12-12) |
| Qwen 3.6 35B-A3B | UD-IQ2_M | 5060 Ti | - | 115 tok/s |
| MiMo V2.6 Flash | GSQ-RCO 3-bit ([profile](../configs/bench/mimo26_flash_gsq_rco_3bit_ingraph_dual.toml)) | 3090 (prefill), 3090 + 5060 Ti (decode) | 314.5 tok/s, 4,096 tokens (2026-12-25) | 13.4-15.7 tok/s |
| Ling 3.1 Flash | AD-IQ1_S ([profiles](../configs/bench/ling/)) | 3090 + 5060 Ti | 74 tok/s, 2,048 tokens (2026-12-25) | 7.7 tok/s, 6 prompts, 100 GiB of experts in RAM; 10.1 on a 32-token check |
| Inkling 2 Mini | UD-IQ3_XXS | 3090 | 1,556 tok/s, 8,192 tokens | 80-87 tok/s |
| Inkling 2 Mini | UD-IQ3_XXS, DSpark Q8_0 | 5060 Ti | - | 75 tok/s; with DSpark 88-92 on conversation, 72-73 on prose (2026-12-13) |
| Inkling 2 Small | UD-IQ2_XXS | 3090 + 2080 Ti (host B) | 50.5 tok/s, 1,024 tokens | 13.0 tok/s |
| MiniCPM5 15B-A2.5B | IQ2_M | 3090 | 6,662 tok/s, 512 tokens | 204 tok/s |
| MiniCPM5 15B-A2.5B | IQ2_M | 5060 Ti | 4,680 tok/s, 512 tokens | 150 tok/s |
| NemoChonk Flash 422B | GSQ-RCO IQ2_XXS ([profile](../configs/nemochonk-flash.toml)) | 3090 + 2080 Ti (host B) | 145 tok/s, 2,663 tokens | 19.9 tok/s |

## Two PCs

One model can be split by layers over two PCs, so that each holds only its own experts. Hosts A and B, 10 GbE:

| Model | Split | Prefill | Decode | Profiles |
|---|---|---|---|---|
| DeepSeek V4.1 Flash 1017 GSQ-RCO IQ2_XXS | layers 0-19 / 20-39 | 169 tok/s, 1,338 tokens | 32.8 tok/s, 40.8 with DSpark (2026-12-16) | [`deepseek41_split20_best_*`](../configs/cluster/), [script](../bench/deepseek41/cluster/README.md) |
| GLM 5.3 UD-IQ2_M | layers 0-38 / 39-77 | - | 9.0 tok/s with NextN (2026-11-27) | [`glm53_split39_*`](../configs/cluster/), [notes](models/glm53.md) |

DeepSeek needs both GPUs of host B and the Engram table on NVMe for this. Without host B's second GPU and with the table on a USB SSD it reached 147 prefill, 26 decode and 35 with DSpark (2026-12-27). The output of two-PC runs was not compared with llama.cpp. [How to set it up](running.md#two-pcs).

## Apple Silicon

The separate MLX engine, `zeromoe_mlx`, on a MacBook Air M3 with 16 GB (2026-12-25, up to 150 tokens):

| Model | Decode | With a draft |
|---|---:|---:|
| Qwen4-35B-A3B UD-IQ1_S, all in memory | 28-30 tok/s | 35-44 tok/s (MTP) |
| Qwen4-35B-A3B UD-IQ2_XXS, partly read from the SSD | about 25 tok/s | 31 tok/s (MTP) |
| MiniCPM5 15B-A2.5B oQ3h (MLX file), all in memory | 38-44 tok/s | 75 tok/s on math, 68 on code; slower on general text (DSpark) |

Inkling 2 is implemented but untested on a Mac. Details: [the MLX backend](design/mlx-mac-backend.md).

## Compared with other engines

Same machine, same model file, greedy decoding. These are single comparisons with one version of each engine, not a general ranking.

| Model | GPU | Test | ZeroMoE | Other engine |
|---|---|---|---:|---:|
| NemoChonk Flash 422B IQ2_XXS | 3090 (host B) | decode, 255 tokens | 15.60 tok/s | llama.cpp, 9.87 |
| Inkling 2 Small UD-IQ2_XXS | 3090 + 2080 Ti (host B) | decode | 13.01 tok/s | llama.cpp, 5.83 (all experts on the CPU) |
| Inkling 2 Mini UD-IQ3_XXS | 3090 | prefill, 8,192 tokens | 1,556 tok/s | llama.cpp, 857 |
| MiniCPM5 15B IQ2_M, fits in VRAM | 3090 | decode, 512 tokens | 203.5-204.2 tok/s | llama.cpp, 205.9 |
| MiniCPM5 15B IQ2_M, fits in VRAM | 5060 Ti | decode, 512 tokens | 150.0 tok/s | llama.cpp, 149.0 |
| Qwen 3.6 35B-A3B UD-IQ2_M, fits in VRAM | 5060 Ti | decode, 400 tokens | 115.2 tok/s | llama.cpp, 120.7 |
| Qwen4-35B-A3B UD-IQ4_NL | 3090 | decode with MTP, best setting of each | 150.7 tok/s | llama.cpp, 157.5 |
| DeepSeek V4.1 Flash 1214 GSQ-RCO IQ1_S | 3090 + 5060 Ti | decode, one reply of about 6,000 tokens | 30.22 tok/s | Strata, 26.82 |
| DeepSeek V4.1 Flash 1214 UD-IQ1_M | 3090 + 5060 Ti | decode, one reply of about 11,500 tokens | 20.56 tok/s | Strata, 17.94 |
| DeepSeek V4.1 Flash 1214 UD-IQ1_M | 3090 (host B) | decode, 128 tokens | 14.87, 15.97 tok/s | Strata, 12.25 (one run) |
| DeepSeek V4.1 Flash 1214 GSQ-RCO IQ1_S | 3090 (host B) | decode, 128 tokens | 20.85, 23.02 tok/s | Strata, 16.15 (one run) |
| Qwen 3.8 Flash, Q2_0 experts | 3090 | decode with MTP, 16K prompt | 81.8 tok/s | Speedy, 95.8; 74.2 with its output-changing shortcut off |
| Qwen 3.8 Flash, Q2_0 experts | 3090 | prefill, 16K prompt | 2,013 tok/s | Speedy, 2,125 |

How to read them:

- When a model fits in VRAM, ZeroMoE and llama.cpp are about equally fast. The difference appears when experts have to live in RAM.
- llama.cpp ran NemoChonk with 46 layers of experts on the CPU (`-ncmoe 46`). Its newer expert cache (`--moe-cache-mib`, `--moe-cache-fit`) was not tested.
- Strata on the 3090 alone was commit `b931c306` on 2026-12-24, with a 17-token prompt and no draft model; neither engine's output was checked. On both GPUs it was `464a7bde8` on 2026-12-27, one run each, no draft model. There, three of the four web pages the model wrote work; ZeroMoE's UD-IQ1_M page does not, because the model ended its script too early. On the same text both engines predict equally well ([details](../configs/bench/perf-baselines.md)).
- [Speedy](https://github.com/DevDock-AI/Speedy) is a fork of Strata tuned for Qwen 3.8 Flash (2026-11-14). By default it adds the CPU's expert results one layer late, which changes the output.
- Ornith 1.5 122B read prompts more slowly than llama.cpp in the last matched test (0.56x at 512 tokens, 2026-11). Its prefill has become about five times faster since, but the comparison was not repeated.
- Speed says nothing about whether the output is right; see the output check in the [model table](#models).
