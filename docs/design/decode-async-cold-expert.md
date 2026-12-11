# Async cold-expert lane for the decode window (design)

> **Removed (2026-12-12, merge prep).** The async lane lost every A/B against the synchronous lane and its
> code was taken out; this page stays as the record of why. Summary and the other rejected ideas:
> `docs/experiments/qwen4-mtp-dflash2-speedups.md`. The fork export kernel that grew out of this work
> survives in `kernels/math/zm_lane_export.cu`.


Status: proposed. Mechanism validated; engine integration not implemented.

## Problem (measured)

Per verify window (S=2, current best config) the GPU work is **11.33 ms** while
the window wall is **~15.3 ms**. The difference is host serialization between
layers: 40 lane splits, `[QWEN4EXP-WINDOW-LANES] gap=5.56 ms` (139 us/layer),
plus 55 us per `cudaGraphLaunch` (nsys: 53.9 ms / 975 launches inside the gaps).

The host gap exists because every layer is: GPU split -> host lane (cold experts)
-> next GPU split, with the scheduler blocking on the lane. The idea tested here:
decouple the CPU work from the layer chain with pool workers and a device->host
doorbell, so the host enqueues ahead and the device waits only on memory.

Bound: removing the host serialization puts the window at GPU + tails
~= 13 ms -> 7.2 ms/token -> **~139 tok/s** at the current 1.81 tokens/window.

## Mechanism (validated in isolation)

`/tmp/opencode/spin_test.cu` (PASS on the 5060 Ti): a kernel spins on a flag in
pinned mapped host memory (`cudaHostAllocMapped` + `cudaHostGetDevicePointer`),
the compute thread writes the payload, `__sync_synchronize()`, then the flag; the
kernel does `__threadfence_system()` and reads the payload. 354 spins while the
host thread started; payload read correctly.

## Integration

1. `models/qwen/ggml_qwen4exp_graph_host_node.cpp:596` (`zeromoe_ggml_sched_early_cpu`):
   instead of `context->run()` inline, hand (layer, generation) to a worker pool
   and return 1 immediately.
2. The lane worker runs the CPU graph, then `cudaMemcpyAsync` its output into
   `gpu_output` on its own stream, then a tiny kernel records the epoch in the
   mapped flag (after the copy in stream order).
3. The consumer CUDA split's graph begins with `zm_wait_epoch(flag, epoch)`
   (spin + `__threadfence_system`), a new engine device-op node (the
   `CudaDeviceOpContext` mechanism already supports engine kernels inside a
   split).
4. The scheduler stops synchronizing on the CPU split (its `early_cpu` branch
   already skips the compute). Preview of the required ggml-scheduler change:
   the CPU split must be able to complete asynchronously; the current code
   assumes the lane ran.
5. Failure handling: a poison timeout in the spin (e.g. 2 s) writes an error
   flag the host reads at the next sync, so a lost wakeup cannot hang the box.

## Risks

- A missed wakeup or an epoch mismatch hangs the GPU; the poison timeout is
  mandatory.
- The lane worker must finish before the consumer of the *next* window; the
  scheduler's per-window barrier already gives that ordering.
- PDL remains off (blanket PDL measured -62%); this design does not need it.

## Protocol validation (2026-12-08)

`/tmp/opencode/spin_test.cu` — mapped host flag + payload, host thread writes,
device spins then reads after `__threadfence_system`: PASS.

`/tmp/opencode/spin_test2.cu` — the protocol that the engine needs, under graph
capture and replay: a captured graph `[wait_epoch(target, flag) -> copy
payload->out]` replayed 5 times, host updates `target` per replay, a worker sets
`flag` and the payload:

```
seq=1 out=10 ok ... seq=5 out=50 ok
replays=5 fails=0 -> PASS
```

So an epoch counter in device memory works across replays (the captured kernel
reads the current `target`/`flag`), the worker's late flag write is observed, and
no replay hangs.

## Handshake: what actually works (measured 2026-12-08)

Two failures shaped the design, both measured in isolation:

1. **A spinning kernel cannot be released by another kernel.** `spin_test3`
   (captured graph: `memset flag=0 -> spin(flag)`, released by
   `setk<<<1,1>>>` on a second non-blocking stream) hangs. `spin_test4` mode 0
   (spin launched directly, released by a kernel) also hangs. So the lane's
   release cannot be a kernel launch.
2. **A stream-ordered write-value mem op does release it.**
   `spin_test4` mode 1 (same graph, released by `cuStreamWriteValue32` from
   another stream) passes in ~350 us; mode 2 (host write to mapped memory) also
   passes.

The lane therefore releases with `cuStreamWriteValue32(output_stream, flag, 1)`
*kernels/math/zm_lane_flag.cu*, stream-ordered after the output H2D, no host
wait. `cuStreamWaitValue32` as the *consumer* wait was tried and hung (the
captured mem-op wait never observed the write); the consumer stays a bounded
spin kernel with a poison value (2) on timeout.

3. **Node placement matters.** Expanding the wait node where the MoE builder
   creates it put the spin *before* the lane's CPU marker: the first window hung
   before any lane call (no `[LANE-PROBE]` line). ggml's graph order is set by
   expansion order, so the wait node is now expanded in the block builder
   immediately after `cpu_marker`, which puts it in the consumer split (the
   split whose FFN consumes the lane output).

## Engine A/B (2026-12-11/12, MTP depth 1, S=2, RTX 5060 Ti, seed 777)

Each change below was implemented on top of the opt-in `ZEROMOE_ASYNC_LANE=1` path, gave the same text as the
synchronous lane, and was reverted because it was slower. Synchronous lane: 12.9 ms per verify window.

| Change | Window |
|---|---:|
| async lane as committed | 15.7 ms |
| + device all-hot short-circuit (the wait kernel reads `sum(mask_cpu[ids])`; zero -> write zeros, skip the wait; fires on 74% of layer visits) | 15.7 ms |
| + release through mapped host memory (payload and epoch written by the host, read by the wait kernel) | 19.7 ms |
| + one-thread kernel doorbell instead of a stream write-value | 16.5 ms |
| + one executor thread for every lane (per-lane threads each own an OpenMP team) | 22.0 ms, hangs at shutdown |
| + `OMP_WAIT_POLICY=active` | 14.2 ms |
| + run-ahead depth 8 instead of 2 | 14.3 ms |

Findings:

- Cold-expert CPU compute run from a lane worker takes 380-700 us against 127 us on the main thread. Not the mutex, not
  spin contention, not thread pinning; `OMP_WAIT_POLICY=active` brings it to 173 us, so most of it is OpenMP team wake-up.
- The 50-200 us GPU idle gaps shrink (nsys: 109 -> 26 ms per 150 tokens), but the 10-50 us gaps stay: the host still
  launches every split (`cudaGraphLaunch` ~45 us x 40 layers per window) and that chain is the critical path.
- `graph_early_ready_prelaunch = true` on the synchronous lane engages after the two capture windows but leaves the
  window at 12.9 ms, also with a host-side gate release instead of `cuStreamWriteValue32`.

Conclusion: tuning the per-layer lane cannot get the window much below the host chain. The next step is a window that
the host launches once (one graph per verify window) with the cold-expert handoff on the device.
