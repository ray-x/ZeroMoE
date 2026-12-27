# One launch per decode run

Status: in use for every Qwen4Exp decode graph since 2026-12-27; results at the end.

## Problem

A Qwen 3.8 Flash decode run has 48 layers, and most experts sit in VRAM. The experts that do not are computed by the CPU
("early-ready lane", `models/graph/early_ready_lane.hpp`). Until now the lane was a CPU node in the graph, so ggml's scheduler
cut the graph at every layer:

    GPU part of layer 1 -> host waits for it -> CPU experts -> upload -> launch the GPU part of layer 2 -> ...

That costs a host wake-up, an upload and a CUDA graph launch per layer, also for the many layers without any CPU expert.
Measured on an RTX 3090 (UD-Q2_0 experts, plain decode, 13.9 ms per token): 9.4-10.8 ms waiting for the GPU part,
3.2 ms between the end of the CPU work and the next wait, 0.04-2.5 ms computing experts.

Earlier attempts kept the 48 launches and moved work around them: launching ahead of the lane
(`qwen-launch-hiding.md`) and running the lanes on worker threads (`decode-async-cold-expert.md`). Neither helped. The second page
ends with the conclusion used here: launch the run once and hand the experts over on the device.

## How it works

The graph has no CPU node any more, so it is one split that ggml replays as a few CUDA graphs of 512 nodes, queued back to back.

1. **Fork** (`zm_lane_export_kernel`): writes the layer input, routed experts and weights to mapped host memory, then its turn
   number to `flags->ready`. It counts turns in device memory, so nothing has to be reset between two runs and a stale flag never
   matches.
2. The GPU goes on with the experts it has and the shared expert.
3. The main thread polls `ready`, computes the CPU experts into mapped host memory and writes the turn number to `flags->done`
   (`EarlyReadyLane::run_joined`).
4. **Join** (`zm_lane_join_kernel`): looks the routed experts up in the layer's CPU mask. No CPU expert: it writes zeros and does not wait.
   Otherwise it waits for `done` and copies only the rows of CPU experts.

The operators, their order and the row layout are the same as before, so the results are the same bit for bit.

## Rules

* **The launch runs on its own thread** (`models/graph/graph_launcher.hpp`). A launch can block behind the GPU, the GPU may be waiting for
  the main thread, so the main thread must not launch. This matters most in the first two runs, which are issued kernel by kernel.
* **The main thread makes no CUDA call while it serves the lanes**, for the same reason.
* **The main thread computes the experts**, not the launcher: a second thread gets its own OpenMP team, which made the CPU experts
  3-5 times slower in the earlier attempt. For the same reason the graph may not contain other CPU nodes.
* **A lost hand-over cannot hang the GPU:** the join gives up after 10 s and sets `flags->failed`, which fails the run
  (`qwen4exp_lanes_ok`). The host gives up after 20 s.
* Experts are swapped and route tables rewritten only between two runs.

`one_launch_possible()` in `ggml_qwen4exp_graph_build.cpp` lists when the old path is still used: a second GPU or a remote worker for experts,
a pipeline node, GPU assist, layer timing, and GPUs before Volta (no CUDA graphs).

## Results (2026-12-27)

Master `242420b1` against the same source with this change, temperature 0.

Output: identical to the last bit. Qwen 3.8 Flash (Q2_0 experts, 3 drafts, after a 9,982-token prompt, forced text): 196 of 196
rows of window logits, in two runs. Qwen4-35B-A3B UD-IQ4_NL: 200 plain steps and 838 MB of window logits.

Qwen 3.8 Flash UD-Q2_0, RTX 3090 + Xeon W-2235, 3 drafts, 300 forced tokens per reply, six replies in one process:

| Reply | Before | After | ms per cycle |
|---|---|---|---|
| math | 67.5 tok/s | 70.3 | 49.3 -> 47.3 |
| btree | 56.3 | 59.1 | 43.2 -> 41.2 |
| code12k | 54.9 | 56.7 | 46.2 -> 44.7 |
| story, second time | 55.6 | 57.3 | 38.1 -> 37.0 |
| btree, second time | 61.0 | 63.4 | 39.5 -> 38.0 |

Qwen 3.8 Flash with Q2_0 experts, RTX 3090 + Xeon W-2255, 3 drafts, 400 forced tokens, two rounds (first / repeated prompt):

| Prompt | Before | After |
|---|---|---|
| story (83 tokens) | 74.0 / 82.5 tok/s | 77.1 / 83.5 |
| p16k (14,577 tokens) | 87.6 / 88.7 | 93.7 / 94.4 |
| code12k (9,982 tokens) | 70.5 / 77.8 | 73.7 / 78.1 |

On the first machine both builds accepted the same drafts and had the same misses. On the second one the new build used about 16 MiB
more VRAM, so the 14,577-token prompt left room for 10,261 instead of 10,273 experts. From there on it missed slightly more
(5.98% instead of 5.85% in the last reply) and needed 155 instead of 152 cycles there.

Qwen4-35B-A3B UD-IQ4_NL, RTX 5060 Ti 16 GB (not all experts fit), 200 tokens, first / repeated prompt: plain 70.1 / 78.3 -> 72.5 / 79.0
and 67.7 / 75.8 -> 72.4 / 76.8 tok/s; 1 draft 89.4 / 100.9 -> 94.3 / 103.3 and 93.0 / 106.1 -> 98.8 / 108.5 tok/s.

Other models with early-ready lanes (GLM, DeepSeek, MiMo, NemoChonk) never call `prepare_join()` and keep the old path. They were not
measured again.
