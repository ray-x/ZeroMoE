# Hiding the next segment's graph launch behind the CPU lane (design, not implemented)

Context: `docs/design/qwen-two-gpu.md`. Decode is host-bound: ~33 CPU-lane hand-offs per token, each leaving the GPU idle ~0.45 ms, of
which ~0.2 ms is the host in `cudaGraphLaunch` of the next GPU segment (6.9 ms/token). One 3090 and 3090 + 5060 Ti therefore run at
the same speed; more VRAM or a second card cannot shorten these gaps.

## What the code does today (read 2026-11-08)
- `ggml_backend_sched_compute_splits` (`ggml-backend.cpp`) calls `zeromoe_ggml_sched_early_cpu` for a CPU split with no inputs
  (patch `patches/ggml-host-node/0003`). The engine hook (`models/qwen/ggml_qwen4exp_graph_host_node.cpp`) runs
  `EarlyReadyLane::run()` inline on the host thread; only afterwards does the loop reach the next GPU split, copy its inputs and
  `cudaGraphLaunch` it.
- With `async_output_copy`, `run()` ends by copying the cold result to `gpu_output` on `output_stream`, recording `output_done`, and
  making the producer stream wait on it (`early_ready_lane.hpp` ~770). The next GPU segment reads `gpu_output` as an ordinary tensor.

## Why the first sketch was wrong
Enqueueing the next segment BEFORE `run()` puts it ahead of the lane's later `cudaStreamWaitEvent(producer_stream, output_done)`;
an event wait enqueued earlier than the event's record is a no-op, so the segment would read a stale `gpu_output`.

## Corrected design
1. Gate on a memory value, not an event. A 32-bit flag in mapped pinned host memory (`cudaHostAlloc(..., cudaHostAllocMapped)`,
   device pointer via `cudaHostGetDevicePointer`) holds the last released token number.
2. Scheduler (new ggml patch 0004, in the loop of `ggml_backend_sched_compute_splits`): when split k is an early-CPU split and split
   k+1 is a GPU split, (a) enqueue `cuStreamWaitValue32(producer_stream, flag, token, GEQ)` on that split's backend stream, (b) run
   split k+1's body (input copies + graph launch) now, (c) run the lane, (d) skip k+1 in the next iteration. Reached through a new
   weak hook `zeromoe_ggml_cuda_gate_next(backend, ...)` in patch 0001's CUDA side, resolved via `cudaGetDriverEntryPoint` so no
   `-lcuda` dependency is added.
3. Lane (`EarlyReadyLane::run`): after the `cudaMemcpyAsync(gpu_output, ...)` on `output_stream`, enqueue
   `cuStreamWriteValue32(output_stream, flag, token)`. Stream order guarantees the flag is written only after the copy finished.
   The existing `cudaStreamWaitEvent(producer_stream, output_done)` stays for the non-pre-launched path.
4. `token` is a monotonically increasing counter (per decode token and layer), so a stale flag from the previous token can never
   satisfy the wait; wrap-safe compare with GEQ on a 32-bit counter reset per request.

## Risks and gates
- The lane runs inside CUDA-graph-captured segments (`zeromoe_qwen4exp_cuda_host_node_enqueue`); the gate and write must be outside
  the captured region (plain stream ops around `cudaGraphLaunch`).
- The waiting segment holds no SM (stream wait is a memory-wait, not a kernel), unlike the spin-kernel alternative.
- `cuStreamWaitValue32` support: needs `CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS`; check on both the RTX 3090 and RTX 5060 Ti and
  fall back to the current order when absent.
- Acceptance: bit-identical decode logits to the current scheduler (ordering only), `scripts/build_ggml.sh` private build, matched
  benchmark vs the current build and vs the single 3090, nsys gap histogram (long gaps ~0.45 ms -> ~0.25 ms; expected ceiling ~57 tok/s).
