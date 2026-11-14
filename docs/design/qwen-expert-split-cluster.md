# Qwen in-layer expert split across nodes (design, not built)

Goal: distribute each layer's routed-expert (FFN) work across two nodes so both GPUs compute in parallel, instead of the
serial layer pipeline (measured: 78% of one RTX 3090 at best, `qwen-two-gpu.md`).

## Shape
- Master (RTX 3090 node) runs attention/GDN, router, shared expert, its hot experts, and its CPU lane.
- Worker (RTX 5060 Ti node) holds the experts the master does not (the GPU-1 set of the in-process design,
  `graph_gpu1_hot_gib`) and computes them for the same layer input.
- Per layer, the master sends `{input3 [D], ids[topk], weights[topk]}` (about 10 KiB) right after the router and receives the
  weighted partial sum `[D]` (10 KiB), summing it with its own hot + cold result. Same positions as the in-process GPU1 branch
  (`build_moe.cpp`: `hot1_weighted`), and as the fused cold CPU node (`cold_ffn_fused`): the remote lane is a CPU custom
  node (`ggml_map_custom` on `g.cpu`) that sends, then blocks on the reply; the early-ready scheduler hook already lets
  other segments run while a CPU node is pending.
- Transport: `net/` from `feature/cluster-pipeline` (`ClusterLink`, sessions); a new STEP kind `EXPERTS(layer)`.

## Ceiling and cost
- Upper bound = the in-process two-GPU path (zero link cost): 45.4/43.5 tok/s vs 45.6/43.0 for one 3090 (level).
  A network lane can only add latency to that, so the best outcome of this build is "close to" single node, not faster,
  unless the 5060 Ti time hides entirely under the master's own work.
- Per-token cost = 40 expert layers x link round trip not hidden by master work. Loopback ~0.05 ms/layer (2 ms/token);
  1 GbE ~0.45 ms/layer (~22 ms/token, a loss); 10 GbE / RDMA ~0.1 ms/layer.
- Hidden when worker_time(layer) + RTT < master_time(layer) on the other lanes (about 0.4 ms/layer on the 3090).

## Milestones (each gated)
1. Parity: worker process computes `weights * expert_ffn(ids)` for one layer; compare bitwise with the in-process GPU1
   branch on the same inputs (teacher-forced, `compare_decode_logits.py`).
2. Remote lane node + worker serve loop on loopback; measure tok/s vs one 3090 and vs in-process two-GPU.
3. Overlap: issue the send at router time, join at the layer's add; measure hidden fraction.
4. Real link (needs a >=10 GbE or RDMA path between two hosts; the current host pair has only loopback and 1 GbE).

Decision rule: stop at milestone 2 if loopback is below ~90% of one 3090, since a real link only lowers it.

## Status (2026-11-08)
- Branch/worktree `qwen-expert-split` = `qwen-two-gpu` + `feature/cluster-pipeline` merged (conflicts only in
  `ggml_qwen4exp_graph_internal.hpp` and `_settings.cpp`; both sides kept). Not yet built or run after the merge.
- Wire: add `MsgType::ExpertStep` / `ExpertResult` (opaque payload: layer, topk ids+weights, input `[D]` F32 / partial `[D]` F32)
  next to `DecodeStep`/`Result` in `net/cluster_protocol.*`; session/handshake reused.
- Worker (not written): a process that loads only the routed-expert tensors for its set into one GPU arena (reusing
  `bind_or_allocate_expert` / `init_gpu1_expert_arena`) and runs `moe_routed::expert_ffn` per request, with no dense layers.
  This is the first big piece; the master side is the CPU custom node beside `qwen4exp_cold::build`.

## Progress (2026-11-08, later)
- Done: `MsgType::ExpertStep`/`ExpertResult` + allocation-free codec in `net/cluster_protocol.*`, round-trip test
  `tests/test_cluster_expert_wire.cpp`; merged branch builds against the native ggml (exit 0).
- Worker spec (next): standalone `expert_worker` that opens the GGUF (`GGUFFile`, expert planes are contiguous with a fixed
  per-expert stride, see `bind_device_expert_gather`), copies its expert set into compact per-layer gate/up/down GPU tensors
  (set = the same `plan_expert_vram_split` GPU1 pool the master computes; the master sends it in the handshake so the two cannot
  disagree), and serves `ExpertStep` with `moe_routed::expert_ffn` (mul_mat_id gate/up, `ggml_swiglu_split`, mul_mat_id down),
  then multiplies by the routing weights and sums over the top-k axis in the engine's add order.
- Master (next): CPU custom node beside `qwen4exp_cold::build` that sends the layer's GPU1 routes and receives the partial.

## Milestone 1 result: expert worker (2026-11-08)
`tools/expert_worker.cpp` (pure ggml; `--selftest`, `--listen`, `--client`), UD-Q2_0, layer 5, 64 of 512 experts resident, D=2560.
- Parity: compact per-expert GPU tensors vs the full expert tensors on the same GPU: relative RMS **0.0** (6 trials, 8 routes).
  Against the CPU backend it is 1.4-1.6e-2, which is the known CPU Q8_K vs CUDA Q8_1 activation rounding, not a defect.
- Loopback round trip to a worker on the RTX 5060 Ti (client and worker on one host, TCP 127.0.0.1): 4 routes p50 80 us (p95 86),
  worker compute 57 us; 8 routes p50 98 us (p95 107), worker compute 77 us.
- Serialised worst case: 40 expert layers x ~0.1 ms = ~4 ms/token; hidden behind the master's per-layer work (~0.4 ms) it is ~0.
  So on loopback the lane is cheap enough to try; a real 1 GbE link adds ~0.3-0.4 ms per layer and is the open question.
Next: the master-side CPU node (send routes at router time, join at the layer add) and the end-to-end teacher-forced run.

## Milestone 2 result: end-to-end remote expert lane on loopback (2026-11-08)
Master = zeromoe (RTX 3090 only visible, `CUDA_VISIBLE_DEVICES=0`), UD-Q2_0, global pool 12,000 + `graph_gpu1_hot_gib = 11.5`, min layer 24;
the 6,337 experts of that second pool (layers 24-47, 8.96 GiB) are served by `expert_worker` on the RTX 5060 Ti (separate process,
TCP 127.0.0.1) through the CPU custom node in `models/qwen/remote_expert_lane.cpp` (env `ZEROMOE_REMOTE_EXPERTS`,
`ZEROMOE_REMOTE_EXPERT_SET`; experimental). Native sm_86+sm_120a ggml. Decode tok/s, 3 reps, 128 tokens:

| config | short | mid |
|---|---|---|
| one RTX 3090 | 45.61 / 45.67 | 42.96 / 43.75 |
| in-process two-GPU (per-expert) | 45.32 / 45.40 | 43.49 / 43.51 |
| two processes, remote expert lane (loopback) | **45.44** | **43.57** |

13,818 remote calls, mean master wait 109.6 us per call. Level with a single 3090 while half of the second pool's compute and
8.96 GiB of VRAM sit in another process. Not yet done: teacher-forced parity vs the in-process path, repeat run, real network.
Logs: `_perf_runs/20261104/q2g/remote/`.

## Parity and repeat (2026-11-08)
- Teacher-forced (same 48 tokens, `ctl1.tokens`, current ggml), vs one RTX 3090: remote lane top-1 48/48, mean KL 0.0004, max KL 0.0022;
  one-process two-GPU path 95.8%, mean KL 0.0007. Remote vs one-process two-GPU: 95.8%, mean KL 0.0007.
- Repeat (loopback): short 43.84 (43.08-45.02), mid 43.42; mean master wait per call 118.6 us (first run 109.6 us).

## Link-shim estimate (NOT a performance result: `ClusterLink::set_sim` shim on both directions; 96 tokens, 2 reps)
| shim (one-way latency, bandwidth) | short | mid | mean wait per call |
|---|---|---|---|
| none (loopback) | 45.44 / 43.84 | 43.57 / 43.42 | 110-119 us |
| 30 us, 10 Gbit/s (10 GbE-like) | 39.75 | 38.16 | 290 us |
| 150 us, 1 Gbit/s (1 GbE-like) | 31.79 | 30.65 | 675 us |
| 400 us, 1 Gbit/s (slow) | 24.90 | 24.42 | 1173 us |
The node sends and waits inside one CPU node, so the round trip sits on the critical path (GPU idle during the wait). A 10 GbE-class
link keeps ~87% of one 3090; 1 GbE ~70%. Next lever: send the routes at router time in an early node and join at the layer add
(overlap with the master's CPU lane and the next GPU segment).

## Overlapped send/recv (2026-11-08; shim rows are estimates, not performance results)
`build_send` right after the router, `build_recv` after the layer's local branches (`ZEROMOE_REMOTE_OVERLAP=0` selects the old single node).
96 tokens, 2 reps, short / mid tok/s, blocked time in recv per call:
| link | single node (before) | overlapped |
|---|---|---|
| loopback | 45.44 / 43.57 (wait 110 us) | 45.41 / 42.75 (wait 42 us) |
| 30 us, 10 Gbit/s shim | 39.75 / 38.16 (290 us) | 40.00 / 37.92 (223 us) |
| 150 us, 1 Gbit/s shim | 31.79 / 30.65 (675 us) | 31.55 / 30.39 (615 us) |
Overlap hides only the local GPU branch (~0.1 ms) behind the round trip; the next layer's router needs this layer's sum, so the
rest of the round trip stays on the critical path and throughput does not move. The loss on a slow link is a per-layer latency
(2 x one-way + worker compute) x ~24 remote layers, which only a lower latency link, fewer remote layers (`graph_gpu1_min_layer`),
or batching across layers (speculative / MTP windows) can reduce. Kept as the default because it never lost more than noise.

## Config keys (2026-11-08)
`graph_remote_experts = "host:port"` (worker endpoint) and `graph_remote_expert_set = "<path>"` (written at planning; pass to
`expert_worker --set-file`) replace the experimental env switches; the overlapped send/recv is the only form. Run through the
keys, loopback, 3 reps x 128 tokens: 45.35 short (44.96-45.40), 43.19 mid (42.94-43.23), 13,789 calls, mean recv wait 39 us.
`ZEROMOE_REMOTE_SIM` stays as a test shim (never a performance result). Setup for two hosts: start the master with the keys set,
copy `set.txt` to the worker host, run `expert_worker --model <dir> --device 0 --layers 0:48 --set-file set.txt --listen 0.0.0.0:PORT`,
set `graph_remote_experts` to that address. The real two-host measurement has not been made (no second GPU host available here).
