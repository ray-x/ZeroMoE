# Qwen 3.8 Flash on two GPUs in one process

Status: scoping (2026-11-07). Branch `qwen-two-gpu`, off master `bc8a0b4`.

## Goal

Run the Qwen 3.8 Flash (qwen4exp) full graph with experts on both GPUs of one host (RTX 3090 24 GB + RTX 5060 Ti 16 GB),
as GLM and DeepSeek V4.1 already do. Today the Qwen graph uses one CUDA device (`g.device`) plus the CPU.

## What exists

* **GLM** (`models/glm/ggml_glm5next_graph_*.cpp`): `g.gpu1` is a second CUDA backend in the scheduler; per layer the routed
  experts are split into `hot` (GPU 0), `hot1` (GPU 1) and cold (CPU) sets; each set is its own expert matmul on its own
  backend and the partial results are added. Pieces: `second_gpu_device()`, `alias_opt.secondary_device`,
  `g.expert1_buffer`, `assign_gpu1_hot(g, gib)`, `move_expert_to_gpu1()`, settings `use_gpu1`, `gpu1_hot_gib`,
  `gpu1_layers`, `gpu1_min_layer`, `lane_with_gpu1`, `prefill_gpu1` (`models/graph/graph_settings.hpp`).
* **DeepSeek V4.1** (`models/deepseek/ggml_deepseek_v41_graph*.cpp`): scheduler built with `{cuda, gpu1, cpu}` when the
  cache-MoE graph has a second vault GPU.
* **Qwen today** (`models/qwen/`): scheduler `{cuda, cpu}` (`ggml_qwen4exp_graph.cpp:645`,
  `ggml_qwen4exp_graph_decode_prepare.cpp:485`); per-expert hot/cold split builds a GPU branch and a CPU branch per layer
  (`ggml_qwen4exp_graph_build_moe.cpp` ~788-); expert arena, dense arena and state arena are allocated on `g.device`.

## Plan

1. Backend: second CUDA backend in the Qwen scheduler when a second device is configured; `second_gpu_device()` reuse.
2. Arena: a per-expert split arena on GPU 1 (`expert1_buffer`), sized from its own free VRAM; dense weights, KV/GDN/PLE
   state and the head stay on GPU 0.
3. Placement: rank experts globally, fill GPU 0 hot set, then GPU 1 hot set (by byte budget), rest cold on CPU;
   or whole layers on GPU 1 (`gpu1_layers`) as a simpler first step.
4. Graph: third branch (or whole-layer placement) with `ggml_backend_sched_set_tensor_backend` for the GPU 1 tensors;
   check CUDA-graph capture with two devices in one scheduler, the early-ready CPU lane and expert promotion.
5. Gates (CLAUDE.md): `check_full_graph_moe_run.py --full-fit`, teacher-forced logits vs a control placement
   (cosine, top-1; placement changes the numerics, so not bit-exact across placements), then repeated benchmarks.

## Numbers to compare with (UD-Q2_0, `/home/ray/vllm-workspace/qwen3.8-flash-next/UD-Q2_0`)

| Setup | tok/s | Source |
|---|---|---|
| ZeroMoE, one RTX 3090 | ~37.5 (26.7 ms/token, 16 arbitrary prompt tokens) | `docs/design/cluster-pipeline.md` 11b |
| ZeroMoE, two processes, layer split 32 over a 1 GbE link shim | ~37.0 | same |
| llama.cpp (BeeLlama), one process, both GPUs, `-ncmoe 22 -ts 24/16`, tg128 | 26.65 | same |

Target: a single process with both GPUs at least matching the pipeline split without its second process or the 40 KiB hop.
