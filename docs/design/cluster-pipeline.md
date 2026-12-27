# Two-node pipeline-parallel cluster

Status (2026-12-27): **built and used** for DeepSeek V4.1 Flash and GLM 5.3 over 10 GbE; [how to run it](../running.md#two-pcs),
[results](../supported-models.md#two-pcs). The text below is the design of 2026-11-03 with later additions: it still speaks of a 1 GbE cable,
of phases to come and of environment variables that are gone. It supersedes the first draft ("2-Node P2P LLM Inference
Cluster"); the review changes are listed in section 12.

## 1. Goal and non-goals

Run one model across two ZeroMoE nodes over a direct 1 GbE cable. The **master** serves the API,
tokenizes, embeds and runs layers `[0, K)`. The **worker** runs layers `[K, N)`, the final norm
and the LM head, and returns the sampling result.

**Why:** capacity. Each node holds roughly half the dense weights, half the expert working set
and half the KV, so a model that is `Insufficient` on one node can be `Fits` (full graph) on
each node. Pipeline parallelism does **not** speed up one sequence: decode time per token is
`T_master + T_worker + 2 * T_hop`. The cluster should approach single-node full-fit speed minus
about 0.5 ms, never exceed it.

Non-goals (first version): more than 2 nodes, tensor/expert parallelism, node failover,
multimodal input, authentication beyond binding to the cable interface.

## 2. Hardware and network

* Target: 2 workstations (Dell Precision 5820), onboard Intel NIC, direct cable, isolated subnet
  (`10.0.0.1/30`, `10.0.0.2/30`). **The link speed is not assumed to be 1 Gb/s**: it may be
  somewhat lower or higher. Read it with `ethtool <if>` and measure it in phase 0; every budget
  in this document is a function of the measured throughput and RTT, not of a nominal 1 GbE.
* **Development has no second host.** Phases 1-4 run both nodes on this machine over loopback
  (section 11a). Real-link numbers come later and must not be extrapolated from loopback.
* MTU 9000 only if both NICs accept it (verify with `ip link set mtu 9000`). Gain is small:
  a 16 KB message is 2 jumbo frames or 11 standard frames.
* Latency tuning that matters more than the I/O API: `ethtool -C <if> rx-usecs 0 tx-usecs 0`
  (no interrupt coalescing), IRQ affinity next to the net thread, `SO_BUSY_POLL`, a pinned
  net thread.
* Wire time for a boundary message is `bytes / measured_throughput` (about 0.14 ms per 16 KB
  at a true 1 GbE). Measure
  RTT with the phase-0 ping-pong before any budget is trusted.

## 3. What crosses the boundary (DeepSeek V4.1 Flash)

Read from `models/deepseek/ggml_deepseek_v41_graph_decode.cpp`, not assumed:

| Item | Shape / dtype | Notes |
|---|---|---|
| Residual streams `res` | F32 `[D, HC, S]` (`D = hidden`, `HC = hc_mult`) | Hyper-connections: HC copies of the hidden state, **not** one vector. Payload is `D*HC*4*S` bytes per message. Read D and HC from the GGUF. |
| GPU-HC carry | F32 `[HC, 1]` (`hc_carry_in`) | The pre-mix carried between layers when `decode_gpu_hc` is on. Must cross too (or be recomputed on the worker; decide in phase 2 by A/B). |
| Token IDs and positions | int32 `[S]`, `pos_base` | The worker needs them: MoE hash routing reads `g.token`/`g.pos`, and Engram layers hash the token n-gram history (`dsv41_engram_next_pos`, `hash_batch`). |

Model facts (`docs/models/deepseek41-flash.md`): 40 layers, 384 experts, top-6, compressed MLA,
hyper-connections, Engram layers. Engram layer IDs decide where `K` may fall: the split must
keep each Engram layer's state on the node that owns the layer, and the token history must be
mirrored to both nodes.

The wire dtype is the engine's boundary dtype (F32 today). **No lossy boundary compression in v1**:
per `CLAUDE.md`, small rounding changes can flip routed experts, and the bandwidth is not the
bottleneck (section 7). INT8 or FP16 boundary requires a same-input A/B first.

### Adjustable DeepSeek split (2026-12-14)

The split no longer has to be layer 20. A compressed layer reads the compressed KV cache of its
KV source and the block selection of its index source (GGUF `kv_source_layers` [2,8,14,20],
`index_sources` [2,8,14,20,24,28,32,36]; ratios 0 for layers 0-1, 2 for 2-19, 1 for 20-39).
Layers 21-39 all read layer 20's cache, so a cut inside 20-39 used to be impossible.

`dsv41_layer_range()` (`models/deepseek/dsv41_layer_range.hpp`) now accepts a range whose KV
source lies in an earlier range when that source has ratio 1 (one committed row per token, no
pending compressor state), as long as every index source is in range. Valid cuts: 8, 14, 20,
24, 28, 32, 36. For a cut at 24-36 the earlier range sends layer 20's committed rows (compressed
key, F32 `[qk_nope + qk_rope]` = 512, plus indexer key, F32 `[128]`; 640 floats per token)
after the HC carry on every message: prefill, decode, pipelined DSpark and verify. The later range
keeps a mirror of layer 20's cache (`CompSource.mirrored`) and writes the rows through the same
`set_rows` / staging / commit path as the owner. Both hosts log `[DSV41-RANGE]` with the mirrored
or sent source.

Measured on host A (RTX 3090 + 5060 Ti) and host B (RTX 3090 + 2080 Ti), UD-IQ2_XXS: split 24 gives
99.48% of split 20's predictions (same-split noise floor 99.41%) but is slower, because host A's
cache does not hold 24 layers (`configs/bench/perf-baselines.md`, 2026-12-14). Use a later cut when
the second host is weaker, for example a single smaller GPU, so that it gets fewer layers. Host A's DDR budget must
cover the larger range (`require_full_moe_residency` with `expert_repin` keeps every expert of
the range in DDR: about 85 GB for layers 0-23).

## 3a. Phase-2 code findings (2026-11-03, read from `models/deepseek/ggml_deepseek_v41_graph_decode.cpp`)

* **The layer loop is simple to range-limit.** `build()` runs `for l in [0, n_layers)` over `DsvHcPlan::build_layer`,
  then the final HC collapse (`ggml_dsv4_hc_pre`), then `logits_node`. A range `[lo, hi)` changes the loop bounds;
  the collapse and head are built only when `hi == n_layers`. The input is the engine's `hc_stream_buf`
  (`D*HC` floats) copied into `g.input`; the output streams are `g.final_streams`.
* **Engine state that is the boundary.** `StreamingEngine::hc_stream_buf` (`D*HC` floats) and
  `hc_pending_pre_mix` (`HC` floats). Inside a token the "carry" is a graph tensor passed layer to layer
  (`DsvHcPlan::carry`), so at the split it is part of the boundary (already in STEP). `g.token` and `g.pos` feed
  the cache-MoE hash routing and the Engram layers, so both nodes need them (already in STEP).
* **Cross-token dependency (new requirement).** After a token, `hc_pending_pre_mix` is set from the last layer's
  FFN pre-gate (`dsv41_final_pre_mix`) and becomes the *next* token's first-attention carry. With a split that
  value is produced on the worker and consumed on the master, so **RESULT carries it back** (`ResultPayload::carry`,
  implemented in the wire format with tests).
* **Not yet in the graph:** `hc_carry_in` is fed from `e.hc_pending_pre_mix`; for the second range it must be fed
  from the first range's carry output instead. The decode graph is built with `decode_gpu_hc` on by default;
  the host-node variant (`ZEROMOE_DEEPSEEK_V41_DECODE_GPU_HC=0`) is out of scope for the split.
* **Blockers for two engine instances in one process.** File-scope singletons in the decode file:
  `std::unique_ptr<DecodeGraph> decode`, `runtime_engine/ram/prefetch/scratch`, `runtime_moe`,
  `cache_moe_graph_failed_engine`, and the global `v41_cache_moe_sites_*` tables (reset on every build). Engine
  startup also loads, preloads and sizes caches for **all** layers, so a half-model node does not yet save memory.
  Per-instance state (`hc_stream_buf`, Engram position) is already in `StreamingEngine`.
* **Host constraint.** The dev host has 125 GiB RAM and the model's frozen recipe needs ~92 GiB RSS, so two
  full instances cannot coexist; and other agents' benchmarks hold both GPUs. Any phase-2 run on GPU needs a
  quiet box (`nvidia-smi`, `pgrep`, `MemAvailable`).

## 4. Roles and graph structure

* A node runs a `FullGraphModel` adapter over a **layer range** `[lo, hi)` with a role flag.
  Master: embedding (DDR by default), layers `[0, K)`, ends with D2H copy of the boundary.
  Worker: starts with H2D copy of the boundary, layers `[K, N)`, final norm, LM head, sampler.
* Two CUDA graphs, one per node, cut at the boundary. The existing monolithic graph builder
  takes the layer range as input; no change to per-layer math (operation order must remain the
  llama.cpp reference sequence).
* **Memory plan is per node and per range.** Each node reports `Fits/Insufficient/Unknown/Unsupported`
  for its own range with the usual rules. A node that is `Fits` must run graph decode; a graph
  failure on either node aborts the request. The worker never falls back silently, and the
  master never falls back to local execution of the worker's layers.
* `K` is configuration (`cluster.split_layer`), chosen from measured per-layer cost and memory,
  not hardcoded at 24. `first_dense` layers stay on the master.

## 5. Transport

**v1: plain TCP, blocking, framed, busy-poll.** One persistent connection (plus an optional
second for control). Reasons: a boundary hop is two messages per token against a 25 ms budget;
io_uring `SQPOLL`/`SEND_ZC` saves microseconds and costs a core and complexity, and zero-copy
is slower for 16 KB messages. Revisit only if phase-3 phase timings show the transport above
about 5% of the token time.

Socket settings: `TCP_NODELAY`; re-arm `TCP_QUICKACK` after each recv if used; `SO_BUSY_POLL`;
send/recv buffers sized under `net.core.{w,r}mem_max`; bind to the cable interface only.

Memory: boundary buffers are `cudaMallocHost` pinned (`PinnedFloatBuffer`), double-buffered.
Path is VRAM -> pinned host -> NIC. There is no direct VRAM-to-NIC path on this hardware.

**Framing** (TCP is a stream, so every message has a header):

```
magic u32 | version u16 | type u16 | seq u64 | session u32 | flags u32 | payload_len u64 | payload
```

Receive loops handle partial reads and writes. Types:

| Type | Direction | Payload |
|---|---|---|
| `HELLO` / `HELLO_ACK` | both | build/commit hash, GGUF identity (name, size, hash of metadata), architecture, `N`, `K`, boundary dtype/shape, context size, feature flags. Mismatch => refuse to start. |
| `SESSION_BEGIN` / `SESSION_END` | M -> W | session id, sampling params, max tokens, seed |
| `PREFILL_CHUNK` | M -> W | pos_base, S, token IDs, boundary tensor (+ carry) |
| `DECODE_STEP` | M -> W | pos, token ID(s), boundary tensor (+ carry); S > 1 for MTP windows |
| `RESULT` | W -> M | token ID(s) or top-k logits (see 6), timings |
| `ROLLBACK` | M -> W | truncate KV/state to `pos` (speculation, prefix reuse) |
| `ACK` | W -> M | answers SESSION_BEGIN / SESSION_END / ROLLBACK / CANCEL: acked type, code (0 = ok), reason |
| `CANCEL` / `ERROR` / `PING` / `PONG` | both | |

### Session lifecycle (implemented in `net/cluster_session.*`)

`begin -> (prefill chunk | decode step)* [rollback | cancel]* -> end`, one session per link.

* **Position** is committed when the worker sends the RESULT. The worker rejects a step whose
  `pos_base` is not exactly its position, a step outside the active session, a second
  SESSION_BEGIN, and a rollback to a later position. A violation ends the session with an ERROR
  frame; nothing is guessed.
* **Rollback(pos)** moves both sides back (`pos <= position`); the handler restores KV/state and
  may refuse (ACK code != 0, the session stays usable).
* **Cancel** targets the step in flight (`seq` echoed). The worker's reader thread sets a flag the
  handler polls between layers; a cancelled step restores state to the position before it and
  answers ACK(CANCEL) with no RESULT, so the master's `step()` returns `Cancelled` with the
  position unchanged. If the step finishes first the master gets the RESULT and silently consumes
  the late ACK. The CANCEL is sent under the same lock as the step, so it can never overtake it.
* **PING** is answered by the worker's reader thread, so liveness is visible during a step.
* A failed handler step, a timeout, a dropped link or a protocol violation leaves the master
  session `Failed` (close the link); the worker calls `end_session()` on every exit path.

Failure handling: every receive has a timeout. A lost peer or protocol error aborts the
request with a logged reason and ends the session; the engine does not hang or degrade silently.

## 5a. Communication architecture (ACE patterns, modern C++)

The transport follows the pattern language of the ADAPTIVE Communication Environment (ACE) and
expresses it with C++20/23 instead of ACE's class hierarchies, singletons and virtual dispatch.

### ACE patterns and what they become here

| ACE pattern | Role in ZeroMoE cluster | Form |
|---|---|---|
| Wrapper Facade | OS sockets, `poll`, io_uring behind typed handles | `TcpSocket`, `TcpListener` (done) |
| Acceptor-Connector | Decouples "establish a connection" from "what the service does with it": connect/accept + HELLO produce a ready link; the session code never sees how it came to exist | `tcp_connect`, `TcpListener`, `master_handshake` / `worker_handshake` (done) |
| Service Handler | One object per peer connection holding its protocol state | `MasterSession`, `WorkerSession` (done, sync form) |
| Half-Sync/Half-Async | Async layer does I/O, a queueing layer hands work over, a sync layer runs blocking code. The sync layer here is the CUDA thread, which must call blocking CUDA APIs | network thread -> SPSC rings -> engine thread (below) |
| Active Object / Task + Message_Queue | The engine thread executes requests from a queue; callers get results back asynchronously | `WorkerHandler` driven from a ring; `SlotChannel` is the message queue (done) |
| Message_Block | Zero-copy message chains | descriptor + pinned slot; gather send of prefix + tensor (done) |
| Proactor | Initiate an operation, get a completion | coroutine awaitables over a completion backend (stage B) |
| Reactor / Timer_Queue | Readiness demux and timeouts | the poll/epoll backend and a timer wheel behind the same awaitables (stage B) |
| Strategy / Component Configurator | Pick transport at start-up (blocking TCP, io_uring, shim, later RDMA) | C++20 concepts + a config switch, not virtual base classes |
| Leader/Followers, multi-reactor pools | Scale to many connections | **not used**: one peer connection |

ACE's own lessons we keep: separate event demultiplexing from service logic; make ownership of every
object explicit; make timeouts first class; never block the demultiplexer. Lessons we avoid: a global
reactor singleton, deep inheritance, and macros. Dependencies stay at zero (raw `io_uring` syscalls as
in `memory/io_uring_backend.hpp`, not liburing).

### Layout (Half-Sync/Half-Async, shared-nothing)

```
 NIC <-> [ net thread: Proactor + coroutines ] --SPSC rings--> [ engine thread: CUDA, sync ]
              owns: socket, timers, session                          owns: GPU stream, KV, handler
              state, receive/send slots                              (WorkerHandler / master driver)
```

* **Shared-nothing between threads.** Each datum has one owner. The net thread owns the socket,
  session state machine and timers; the engine thread owns the GPU. They exchange only trivially
  copyable descriptors through `SpscRing`, and bytes through `SlotChannel` slots (pinned memory
  allocated once). No mutex on the hot path, no shared mutable object, no `shared_ptr` across the
  boundary. Cancel is an in-band descriptor, plus one atomic flag the engine polls between layers.
* **Thread-per-core, honestly sized.** The Seastar model scales by one shard per core with many
  connections; here there is one connection, so the shard count is 1 and what we take is the
  *discipline*: pinned threads, no cross-thread locks, explicit message passing. This host has 6
  cores / 12 threads, one NUMA node, and the cores are also needed by OpenMP expert kernels, the
  NVMe prefetcher and the GPU driver thread. Therefore: the net thread **sleeps** on its completion
  source by default, and **spins only while a reply is outstanding**, which is free on the master (its
  GPU is idle while the worker computes) and on the worker (idle while waiting for the boundary).
  Core placement is configuration (`cluster.net_cpu`, `cluster.engine_cpu`), unpinned by default.
* **Why not more shards.** A second net thread would only add a hand-off. Chunked prefill overlap
  comes from the slot ring (CUDA thread publishes chunk i, keeps computing chunk i+1), not from
  more network threads.

### C++20 coroutines (the "invisible" proactor)

Scope: **the net thread only.** The engine thread stays synchronous; a coroutine never `co_await`s a
CUDA call, because a blocking CUDA call on the net thread would stall every timer and receive. The
bridge is the ring: the coroutine awaits a ring descriptor, the engine thread publishes it.

* What it buys: protocol logic as straight-line code. `handshake`, `begin`, `step` and `cancel`
  become sequential `co_await`s, which removes the reader thread, the `Item` queue and the
  flag-ordering reasoning in `WorkerSession` (cancel becomes "await the first of: step done, cancel
  frame"). Time-outs are `co_await with_deadline(op, t)`.
* Awaitables: `accept`, `connect`, `recv_exact`, `send_all` (gather), `sleep_until`, `ring_pop`.
  Each completes through one `Proactor` interface; backends: poll/epoll readiness (portable
  baseline, behaves as a Proactor to callers) and raw io_uring (completion-native, `SEND_ZC`, fixed
  buffers), chosen by config. The session code is written once against the awaitables.
* Rules: coroutine frames come from a per-thread pooled allocator (promise `operator new`), because
  default frames heap-allocate and the data plane must not allocate; coroutine parameters are
  values or pointers into pools, never references to locals of a caller that may return; no
  exceptions (status codes as today), `unhandled_exception` logs and aborts the request; coroutine
  headers are included only from host `.cpp` files, never from `.cu` (CUDA C++17); the boundary to
  CUDA code is plain structs and rings.
* Cost accepted: harder debugging than a state machine, and a hand-written scheduler. Mitigation:
  a deterministic test executor (virtual clock, scripted completions) so protocol tests need no
  sockets and no sleeps.

### Data-oriented design

* **Hot/cold split.** Control plane (HELLO, SESSION_BEGIN, ERROR, ACK) may build strings and vectors:
  it runs a handful of times per request. Data plane (PREFILL_CHUNK, DECODE_STEP, RESULT, PING) must
  not allocate after warm-up. Enforced by `tests/test_cluster_alloc.cpp`, which counts every
  `operator new` over 5000 round trips (both sides, 16 KB tensor): 0. The test already paid for
  itself: `encode_header` built each header through a growing vector (6 allocations per frame).
* **Fixed layouts, in-place access.** Wire structs are fixed-offset little-endian; decoding returns a
  view into the receive buffer (`StepRef`, `ResultRef`) and encoding writes into caller storage
  (`encode_*_into`). The vector forms are layered on top for tests and the control plane.
* **Pools, not allocation.** Boundary tensors live in pinned slots allocated at start-up
  (`SlotChannel`); a slot is a descriptor `{index, len, seq, tag}` that moves between threads while the
  bytes stay put. Sizes derive from the HELLO-agreed shape (`D*HC*dtype*chunk_tokens`), so capacity
  is known before the first token.
* **Arrays of plain data.** Windowed results (MTP) are `n_tokens x k` contiguous id and logit arrays,
  not vectors of structs; per-step timing counters are a flat struct of integers appended to RESULT.
* **Measure by counters, not by feel.** Per-phase timestamps (master compute, D2H, send, wire, recv,
  H2D, worker compute, result) are stored in a preallocated ring of PODs and dumped after the run.

### Staging

* **A (done):** `SpscRing`, `SlotChannel`, in-place codecs, allocation-free data plane with a test,
  thread-safe link, sync `MasterSession`/`WorkerSession`, latency shim.
* **B (slice 1 done, 2026-11-03):** `net/coro.hpp` (`FramePool`, `Task<T>`, `detach`), `net/proactor.*`
  (single-thread epoll loop: one-shot fd readiness for read and write at once, an indexed timer heap, a
  mutex-protected `post()` and an eventfd `wake()`, ring waiters polled by the loop with an optional spin
  window), `net/async_link.*` (`AsyncLink` send/recv with the same wire format as `ClusterLink`, `async_accept`,
  `async_connect` with retry). Tests (`cluster_coro`): tasks, timers, readiness and deadlines, a 600-wait
  randomized timer-heap stress, interop in both directions with the blocking link (0 B to 5 MiB), two async ends in
  one loop, bad frames, connect/accept failures, the ring bridge with and without spin, `post()` and `stop()`
  from other threads; clean under ASan/UBSan and TSan. `cluster_alloc` now also drives a coroutine ping-pong
  (client, server and proactor on one loop): **0 allocations over 5000 steps** (frames pooled, timers removed from
  the heap when a wait completes, so it does not grow).
  **Slice 2 (worker as coroutines, done):** `net/async_worker.*` (`AsyncWorkerSession`) and `net/coro_sync.hpp`
  (`AsyncMutex`, `AsyncEvent`). Same protocol, same `WorkerHandler`, same enforcement rules as the blocking
  `WorkerSession`, built as the Half-Sync/Half-Async split: a `reader()` coroutine (frames in, checks, commands out)
  and a `completer()` coroutine (completions in, RESULT/ACK/ERROR out) on the net thread, and `engine_loop()` on the
  engine thread, joined by two SPSC rings. Step payloads are received straight into a pool of slots (no copy); the
  session state is plain data because both coroutines share one thread; `cancel` is the single atomic. The whole
  `cluster_session` suite (lifecycle, rollback, begin refusal, worker-side enforcement, cancel mid-step, cancel
  ignored by the handler, the 300-iteration cancel/complete race, handler failure, link failures, idle timeout,
  PING during a step, simulated link) now runs against **both** worker implementations and passes under
  ASan/UBSan and TSan. Bug found by the suite: a session finished by the completer (handler failure) left the
  reader parked in recv; `finish()` now shuts down the read side to wake it.
  **Slice 3 (pipelined master, done):** `MasterSession::submit()/collect()` keep up to `kWindow = 3` steps in flight
  (each starts where the previous ends; `position()` counts collected steps only; `step()` is submit+collect). The
  coroutine worker accepts the window (it checks each step against the position after all accepted steps) and answers
  in order. **Cancel covers everything outstanding:** the worker flushes steps queued behind the cancelled one without
  running them, restores the handler once to the first abandoned step's position, and sends the ACK when nothing is
  left in flight; `collect()` then returns `Cancelled`, `outstanding()` is 0 and `position()` is the last committed
  step. Rollback requires nothing outstanding. The worker rejects a fourth in-flight step. Tests (coroutine worker):
  window fill/drain, a wire-vs-compute overlap check (15 ms latency, 20 ms steps, 8 steps: serial 300 ms vs
  pipelined 193 ms), cancel with three steps outstanding (2 flushed, handler run once), and a 200-round randomized
  submit/cancel race that checks master and handler positions agree after every round; clean under ASan/UBSan and
  TSan, 5 repeat runs without a flake. The blocking `WorkerSession` still runs one step at a time.
  **Slice 4 (virtual time, in-place handler, phase trace; done):**
  * *Virtual clock* (`Proactor::use_virtual_time()`, `now()`): the clock moves only when the loop is idle and then jumps
    to the earliest timer, so a 10-minute timeout costs microseconds and event order is deterministic. All deadlines in
    the coroutine code come from `Proactor::now()`. Work owed by another thread (a command handed to the engine thread)
    is counted (`external_begin/end`, balanced by the worker session) and virtual time never jumps while any is
    outstanding, so a reply that is merely slow in real time cannot miss a deadline. `cluster_virtual`: ten virtual
    minutes of sleepers, a 30 s readiness deadline, a peer dribbling one byte per virtual second (the frame deadline
    covers the whole frame: 30 s times out, 120 s succeeds), and the coroutine worker's 10-minute idle timeout firing at
    exactly 600000.0 virtual ms with the engine thread really running; all in well under 2 s of real time.
    Rule: a virtual-time scenario must live on the loop thread apart from counted engine work.
  * *In-place handler:* `WorkerHandler::step_in_place(kind, StepRef, cancel, ResultBuf&, error)` takes the step as a view
    into the receive slot and writes the answer into a session-owned `ResultBuf` (bounded ids/logits/carry arrays); the
    worker encodes it into a fixed result slot. The default adapts to the old `step()` (and allocates); a real handler
    overrides it. `cluster_alloc` now runs the **full stack** (blocking `MasterSession` or pipelined master, coroutine
    worker, engine thread, in-place handler, tracing on): **0 allocations over 5000 steps** across the master, net and
    engine threads. This also required `MasterSession::collect()` to reuse its receive frame.
  * *Phase trace* (`net/phase_trace.*`): `PhaseRing` is a preallocated single-writer ring of 24-byte events (one per
    thread, shared-nothing), recording is a clock read plus stores. Master records submit / sent / result-received /
    cancelled; the worker's net thread records step-received / result-sent and its engine thread handler begin / end.
    `merge_rings`, `phase_duration`, `phase_report` and `write_phase_csv` summarize offline. Timestamps are per host: on
    one host (loopback) master and worker events can be compared, across hosts only the worker's own durations
    (RESULT `us_*`) are meaningful. First loopback read-out (5 ms handler, 16 KB-class steps): handler 5.16 ms, step
    total 5.35 ms, **engine end to result on the wire p50 105 us**: the engine-thread to net-thread wake-up costs about
    100 us, which a spin window on the net thread would remove (candidate for the real-link tuning pass).
  Remaining for stage B: none. Stage C (io_uring backend) stays gated on real-link timings; stage D (engine glue: pinned
  slots, CUDA-event-gated publish, a `WorkerHandler` for the DeepSeek V4.1 layer range) needs the GPU.
* **C (implemented 2026-11-04, opt-in, off by default):** `net/uring.*` is a small standalone raw-syscall ring (no
  liburing). It does not share `memory/io_uring_backend.hpp` as first planned: that ring is specialised for batched file
  reads and includes engine headers (`direct_io.hpp`, `perf_timer.hpp`), while `net/` stays dependency-free.
  `Proactor::enable_uring()` adds the ring fd to the epoll set, so timers, readiness waits, SPSC-ring waiters and
  io_uring operations share one loop. Operations: `uring_recv`, `uring_sendmsg` (optionally `SENDMSG_ZC`), and
  `AsyncLink` uses them when the loop has a ring: one `MSG_WAITALL` recv per header or payload, one gather sendmsg per
  frame, with SQEs queued during a loop turn and handed over in one `io_uring_enter`.
  **Deadlines:** a timeout submits `ASYNC_CANCEL` and the coroutine resumes only when the original operation's CQE comes
  back (`Status::Timeout` if it was cancelled), so a buffer in a coroutine frame is never written after it is gone. The
  destructor cancels what is still in flight and discards those completions without dereferencing them.
  **Tests:** the whole coroutine suite, the session suite (blocking, coroutine/epoll, coroutine/io_uring, with the
  pipelined master and both cancel races) and the allocation test now run on both backends: all pass, 0 allocations
  over 5000 steps on io_uring too; ASan/UBSan and TSan clean. io_uring-specific: timeout cancels the pending recv, bytes
  arriving after a timeout are not written into the dead request's buffer, zero-copy sends of 100 KiB and 3 MiB match,
  SQPOLL runs the same ping-pong.
  **Loopback measurements** (this host, 2026-11-04, load average 7-13 from other agents' jobs, echo of a 16 KiB frame,
  p50 over 5000 round trips, 4 rounds): blocking 22.8-24.9 us, coroutine/epoll 22.4-26.2 us, coroutine/io_uring
  22.7-25.8 us. The orderings change from round to round: **no measurable difference**. One run each at 64 KiB: 43-45 us
  (blocking, epoll), 45.6 (io_uring); at 1 MiB 447-459 us. SQPOLL was worse at small sizes (28 vs 21-24 us at 16 KiB), and
  zero-copy was worse above 64 KiB, as predicted (64 KiB: 56 us vs 44; 1 MiB: 550 vs 450). Spin windows changed nothing
  here. io_uring needs two loop turns per operation (reap, then resume): 20801 iterations vs 10401 for 5000 steps.
  **Decision rule (unchanged):** keep epoll as the default. Switch a node to io_uring only if phase-3 timings on the
  real link show the transport above about 5% of the token time AND an A/B on that link shows a gain; try SQPOLL only if
  a core can be spared and zero-copy only for payloads well above 64 KiB (prefill chunks). Loopback says nothing about
  a NIC, whose interrupt and DMA behaviour is exactly what these options change. `tools/cluster_link_test.cpp` takes
  `--io blocking|epoll|uring [--sqpoll] [--zc-kb N] [--spin-us N]` so the same A/B can be run on the cable.
  Not done: engine config keys for the I/O engine (there is no engine glue to read them yet), registered buffers and fixed
  files (they pay for many small operations, not 16 KiB messages), multishot receive.
* **D:** engine glue: pinned slots from `cudaMallocHost`, CUDA-event-gated publish of D2H copies,
  `WorkerHandler` for the DeepSeek V4.1 layer range.

Ring rules (implemented): power-of-two capacity, producer and consumer state on separate cache
lines, acquire/release only on the hot path, bounded back-pressure (a full ring blocks the producer,
never drops), a sleeping side is signalled by a semaphore only when it announced it sleeps, and a
TSan-clean stress test of 2M items plus a 200k-message slot-ownership test.

## 6. Sampling

Default: the worker returns **top-k logits** (k = 64 by default; about 512 B) and the master
samples. This keeps the API, penalties, grammar, stop conditions and
`ZEROMOE_TEACHER_FORCE_TOKEN_FILE` entirely on the master. Greedy runs may request
`RESULT = argmax token only` (4 B) via a flag. The sampler code stays in
`core/generation_loop.hpp`; no second copy on the worker.

## 7. Execution flow and budget

**Decode** (strictly serial for one sequence):

```
master: layers [0,K) -> D2H -> send        (T_m + ~20us)
wire:   boundary                           (~0.14 ms per 16 KB, scale by HC)
worker: recv -> H2D -> layers [K,N) -> head (T_w)
wire:   result                             (~50-100 us RTT-bound)
master: sample -> next token
```

Both nodes idle half the time for one sequence. Ways to fill the pipeline, in order of expected
value: (a) multi-token windows (MTP batched verify; one hop verifies a window, see
`docs/design/mtp-graph-generic.md`), (b) two or more concurrent sequences interleaved, (c)
nothing (accept the 50% idle).

**Prefill** is chunked so master and worker overlap: master computes chunk i+1 while chunk i is
on the wire and on the worker. Network cost is small (100 tok/s x boundary bytes, a few MB/s
against 117 MB/s); the real constraint is expert streaming: small chunks re-stream the same
experts from NVMe per chunk. **Chunk size is chosen by expert-load amortization**, default
`prefill_batch_tokens`, not by network limits.

**Target.** The first draft's 40 tok/s is not a design input. The frozen single-node DeepSeek
V4.1 baseline is 1.8-3.2 tok/s, SSD-read bound; the cluster's target is "each node `Fits` and
decode reaches the speed of the same model fully resident, minus hop cost". Record the real
number in `configs/bench/perf-baselines.md` once measured.

## 8. Correctness gates (mandatory, from `CLAUDE.md`)

1. Adapter whitelists the exact `general.architecture` and validates topology for the range
   before large allocation; per-node memory plan logged.
2. Teacher-forced run: identical prompt and decode tokens through llama.cpp, single-node
   ZeroMoE and the cluster. Compare the boundary hidden state (`[D, HC]` plus carry) at layer
   `K`, per-layer routed expert IDs/weights on both nodes, and final logits. The cluster must
   be **bitwise equal** to single-node ZeroMoE on the same hardware placement (no rounding is
   introduced by the transport); differences point at the split, not the model.
3. Stateful pieces (Engram history, KV, any recurrent state) compared across prefill -> decode
   handoff and after `ROLLBACK`.
4. `tools/check_full_graph_moe_run.py --full-fit` on each node's log; no layered or legacy
   expert dispatch when the plan fits.
5. Benchmark only after 1-4. Name the GPUs on each node, model file, quant, size, bpw and
   commit hash with every number; report prefill, graph build/upload, steady decode and
   end-to-end separately, plus per-phase decode timing (master compute, D2H, send, wire,
   recv, H2D, worker compute, result).
6. Do not benchmark on a busy shared host: check `nvidia-smi` and `pgrep -af` on both nodes first
   (GPU Co-existence Guard).

## 9. Configuration

```toml
# --cluster-split-layer 24 (command line only) # implemented (phase 2): in-process split check; 0 = off
# Planned for phase 3 (flat root keys, before the first [[gpus]] table, like every other engine key):
# cluster_role = "master"            # or "worker"
# cluster_peer = "10.0.0.2:7600"     # loopback dev: "127.0.0.1:7600"; worker: cluster_listen = same
# cluster_boundary_dtype = "f32"
# cluster_result_mode = "topk"       # topk | argmax
# cluster_topk = 64
```

Root keys go before the first `[[gpus]]` table. Each node has its own config, model path,
cache sizing and GPU list; the handshake checks only the model identity and split.

## 10. Code layout (proposed)

* `net/` (host-only, POSIX sockets, no CUDA/ggml/logger; on the include path):
  `cluster_protocol.{hpp,cpp}` (frame header, message codecs, HELLO compatibility check),
  `tcp_socket.{hpp,cpp}` (deadline-based send/recv, listener, connect-with-retry),
  `cluster_link.{hpp,cpp}` (framed channel, master/worker handshake, thread-safe send, the
  latency shim `LinkSim`), `cluster_session.{hpp,cpp}` (`MasterSession`, `WorkerSession`,
  `WorkerHandler` interface the engine implements), `spsc_ring.hpp` and `slot_channel.hpp`
  (header-only shared-nothing hand-off primitives), `coro.hpp`, `coro_sync.hpp`, `proactor.*`, `async_link.*`, `async_worker.*` (coroutine layer), `uring.*` (optional io_uring backend), `phase_trace.*` (timestamp ring). Built as the `zeromoe_net` static library.
  Still to come: pinned double buffers (`boundary_buffer.hpp`, needs CUDA so it will live with the
  engine glue) and the engine-side `WorkerHandler`/master driver.
* `models/graph/`: layer-range support in the `FullGraphModel` interface
  (`lo`, `hi`, `has_embedding`, `has_head`); DeepSeek V4.1 adapter is the first user.
* `core/`: master and worker entry points on the generation loop; worker has no API server.
* `tests/test_cluster_net.cpp` (CTest `cluster_net`): codecs, framing, loopback mock worker,
  partial transfers, fault injection, the latency shim. `tests/test_cluster_session.cpp` (CTest
  `cluster_session`): lifecycle, rollback, cancel (including a 300-iteration cancel/complete race),
  worker-side enforcement, failure paths. `tests/test_cluster_dod.cpp` (`cluster_dod`): ring, slot
  channel, in-place codecs. `tests/test_cluster_alloc.cpp` (`cluster_alloc`): zero allocations in the
  steady-state data plane (runs without sanitizers). Host-only; the others are clean under
  ASan/UBSan and TSan.

## 11. Phases

0. **Link test tool.** Standalone ping-pong at 16 KB, 64 KB and 1 MB. Built and run on loopback
   now (it validates the tool and gives a floor); run on the real cable when the second host
   exists: record NIC speed, RTT and throughput with and without coalescing, MTU 1500 vs 9000.
   Tool: `tools/cluster_link_test.cpp` (CMake target `cluster_link_test`):
   `cluster_link_test server --listen 0.0.0.0:7600` on the worker,
   `cluster_link_test client --peer 10.0.0.2:7600 --iface eno1 --csv link.csv` on the master.
   It reports min/p50/p99/max/mean RTT per payload size, round-trip MB/s and one-way bulk goodput.
   Loopback reference (2026-11-03, this host, 16 KB echo): p50 18.8 us, p99 33.7 us.
1. **Protocol + loopback.** Framing, handshake, session lifecycle, timeouts; mock worker; unit
   tests.
2. **Layer-range decode graph, split check in one engine** (decided 2026-11-03; the original "two engine
   instances in one process" needs the decode graph de-singletoned and layer-range-aware startup, and the
   host cannot hold two instances anyway). Implemented, compile-checked, **not yet run on hardware** (the
   GPUs were busy with another agent's benchmark):
   * `models/deepseek/ggml_deepseek_v41_graph_decode.cpp`: `DecodeGraph` has `[layer_lo, layer_hi)`. A range
     that does not end at the last layer exports `final_streams` + the last FFN pre-gate instead of building
     the collapse and head. Split-mode graphs live in `range_graphs` next to the production `decode`; the
     shared cache-MoE site table is not reset when a second range is built. Public entry points:
     `deepseek_v41_decode_range_prepare/run` (explicit buffers, `DsvRangeIO`) and
     `deepseek_v41_split_decode_prepare/run`, which compose the two ranges exactly like the unsplit run and
     leave the same end-of-token engine state (`hc_stream_buf`, `hc_pending_pre_mix`).
   * Switch: `--cluster-split-layer N`; `DeepSeekV41GraphModel`
     routes decode through the split pair when set. Default 0 = unchanged production path.
   * Gate: `scripts/check_split_decode.sh` runs the same prompt with forced tokens unsplit and split,
     with `--trace-dir`, and `tools/compare_trace_dirs.py` requires every traced tensor (per-layer input,
     hc-ffn-pre, route ids/weights, moe-out, final hidden) to be bit-identical, reporting the first
     difference in computation order. `tests/test_compare_trace_dirs.py` covers the comparator.
   * Not covered by this step: prefill still runs unsplit (so both ranges share one prefilled state); range
     startup (loading/preloading only `[lo,hi)`), the prefetch "router pilot" of the last layer in a range
     reaching into the other node's layers, and MTP.
3. **Two nodes on loopback, decode, batch 1.** Correctness, lifecycle, fault injection and
   phase timings (with the latency shim for shape only). **Deferred until a second host exists:**
   the real-link phase timings and the comparison with the phase-0 prediction.
4. **Chunked prefill**, with chunk-size sweep against expert-load amortization (expert streaming
   is host-local, so this sweep is valid on one host; overlap with wire time uses the shim).
5. **MTP windows** and optional sequence interleaving.
6. **Transport optimization** (io_uring, zero-copy) only where phase-3 timings justify it.

## 11a. Single-host (loopback) development and test

No second host is available, so the whole feature is built and verified on one machine:

* **Two processes, one host.** `zeromoe --config worker.toml` listens on `127.0.0.1:7600`;
  the master connects to it. The transport is the same TCP code as the real link; only the
  address changes. A single-process in-memory pair (phase 2) is kept as the split-correctness
  test.
* **Resource partitioning is mandatory.** Both processes see the same GPUs and RAM, and each
  computes its VRAM and DDR budgets once at startup from `cudaMemGetInfo`/`MemAvailable`. Start
  the worker first and let it finish allocation, then start the master, or (better) give each a
  disjoint GPU with `CUDA_VISIBLE_DEVICES` and explicit `host_ram_gb`, `moe_cache_gb` and
  `ram_pinned_budget_gb` caps so the two plans do not overcommit the box. Each config must
  state its cap; the per-node memory plan is logged as usual. `run.sh`'s `MemAvailable` check
  applies to the sum of both nodes.
* **Do not use loopback numbers as cluster performance.** Loopback RTT is about 10-30 us and
  bandwidth is many GB/s, and both nodes compete for the same SSD, host RAM bandwidth and CPU.
  Loopback proves **correctness, protocol, lifecycle and failure handling**. It cannot prove
  throughput. Benchmark claims wait for two hosts.
* **Network emulation (optional, to exercise timing paths).** An in-process delay shim in the
  transport (`cluster.sim_latency_us`, `cluster.sim_bandwidth_mbps`, default off) adds a fixed
  latency and serialization delay per message so that overlap logic, timeouts and the chunked
  prefill pipeline are exercised with realistic wire time. `tc netem` on `lo` is an alternative
  but needs root; the shim does not. The shim is a test aid and is reported in the log line
  whenever it is enabled; a run with the shim on is never a performance result. Implemented as
  `LinkSim` in `net/cluster_link.*`: a sender-side FIFO pipe (frames occupy it for
  `bytes*8/bandwidth`, arrive `latency` later, the sender never blocks) and exposed as
  `--sim-latency-us/--sim-bandwidth-mbps` on `cluster_link_test`. Checked against the model:
  940 Mb/s bulk goodput 885 Mb/s; timer wake-ups add about 90 us per hop on top of the modelled delay.
* **Fault injection** (loopback makes these cheap): kill the worker mid-prefill and mid-decode,
  drop the connection, truncate a message, send a bad magic/version, stall the peer past the
  timeout, wrong `split_layer` or GGUF in the handshake. Each must produce a logged abort of the
  request, not a hang or a silent local fallback.
* **Parity on one host.** Teacher-forced runs of single-node, loopback-cluster and llama.cpp
  use the same GPUs; the loopback cluster must equal single-node ZeroMoE on the same placement
  bitwise, which is the gate that matters before real hardware exists.

## 11b. Qwen layer-range split: status and measurements (2026-11-07)

Implemented for the Qwen 3.8 (qwen4exp) graph; DeepSeek V4.1 is not run yet.

* **Range graph.** `--cluster-layer-range LO:HI` builds only those layers. A non-last range exports the hyper-connection
  streams (`[D=2560, HC=4]` F32 = 40 KiB per decode token, S x 40 KiB for prefill); the last range computes the head. The
  PLE n-gram window advances on every node that owns no PLE layer too. Range mode rejects MTP, decode window != 1, expert
  promotion and usage tracking. Layers outside the range get no DDR arenas, dense weights or state (RSS 36 -> ~20 GB).
* **Three drivers, one graph** (`core/cluster_range_driver.cpp`, `core/cluster_range_net.cpp`):
  1. File transport, teacher-forced tokens: `scripts/check_split_qwen.sh` (whole, whole repeat, node A, node B; logits
     compared with `cmp`).
  2. File transport, live: `--cluster-live-steps N --cluster-token-dir DIR` (head node feeds its argmax back).
  3. TCP over `net/`: worker `--cluster-serve H:P`, master `--cluster-connect H:P` (blocking sessions, one step in flight,
     one session per worker process; no rollback, no MTP).
* **Correctness.** Same GPU and same placement: split is bit-identical to whole (UD-Q2_0, split 30, 33 of 33 logits files;
  old Q2_0 model 25 of 25). Cross GPU (3090 + 5060 Ti) or different placement is not bit-exact: top-1 agrees on most steps,
  cosine 0.94-0.998, and a free-running run diverged from the whole model at token 7 (whole margin 1.88, cosine 0.944).
  TCP and file transport produce identical token sequences, so the transport adds no error. Cross-GPU divergence is not yet
  split into "GPU kernels" and "placement".
* **Speed (UD-Q2_0, split 30, A on RTX 3090 layers 0-30, B on RTX 5060 Ti layers 30-48, loopback, 16 arbitrary prompt
  tokens, steady decode = steps >= 3):** A 15.6 ms + B 16.3 ms + link 0.15 ms = 32.0 ms/token mean (p50 29.1), 31.2 tok/s
  end to end. The whole model on the 3090 with its own hot set: 28.1 ms/token (35.6 tok/s). The split is not faster with
  these hot sets: the two nodes run one after the other, so the gain has to come from more experts resident on GPU.
  Earlier model (GSQ-RCO Q2_0, file chain, summed per-node times): single 3090 28.7 ms, split 30/18 with all experts
  resident 19.1 ms (~52 tok/s). That model file is no longer on disk, so those numbers cannot be reproduced.
* **Fully GPU-resident worker (2026-11-07, UD-Q2_0, split 32).** Giving node B more hot experts changed nothing
  (7,500 / 8,500 / 8,704 hot experts: 32.0 / 32.8 / 31.9 ms/token). The cost was not residency but the graph shape: a layer
  with any per-expert hot/cold split keeps a CPU branch, so node B's decode graph had 36 scheduler splits, about 19 graph
  launches and 22 event syncs per step, even with `cold=0` on every layer. nsys on node B: GPU kernels busy ~8 ms of a
  ~14 ms step. Fix: `graph_device_expert_layers` is now allowed on a range node when the block lies inside the range (a
  trailing block on the last node, a leading block on the first). With `graph_device_expert_layers = 16`,
  `graph_device_expert_trailing = true` and no option-B layers on node B (layers 32-47, 11.23 GiB of experts, 2 splits),
  and node A on layers 0-31 with its usual hot set: **29.2 / 26.5 / 27.2 ms/token (36.2 tok/s mean)** over TCP loopback,
  against **28.1 / 27.3 / 24.7 ms/token (37.5 tok/s mean)** for the whole model on the 3090 measured the same day. All 17
  layers of split 31 do not fit: the 16-token prefill needs 1.72 GiB of workspace and 1.54 GiB is free, so 32 is the
  smallest split that leaves the 5060 Ti without a CPU layer. Configs: `configs/cluster/qwen38_ud_q2_0_split32_{a32,b32}.toml`.
  Caveats: not a like-for-like VRAM comparison (the cluster has 24 + 16 GiB, the single card 24 GiB, so more experts are
  resident); arbitrary prompt tokens; loopback link; cross-GPU output is not bit-identical (section above); the run-to-run
  spread of the whole-model baseline is ~10%.
* **Same pair through the link shim at 1 GbE settings** (`--cluster-sim-latency-us 60 --cluster-sim-mbps 940`, both ends; a
  shim run is not a result of the real link): link 0.69 ms/token (two 40 KiB hops), total **27.2 / 26.5 / 27.0 ms/token
  (37.0 tok/s mean)**, against 26.7 ms (37.5 tok/s) for the whole model on the 3090. About 99% of single-node speed.
* **Same total resources, one process (llama.cpp / BeeLlama, `UD-Q2_0`, RTX 3090 + RTX 5060 Ti, `-ts 24/16`, tg128,
  3 repeats, `-ncmoe` 20 / 22 / 24):** 25.74 / **26.65** / 25.48 tok/s (+-0.5). That is the best single-process result
  with both cards and all the VRAM; the two-node ZeroMoE split 32 measured 37.0 tok/s through the 1 GbE shim, about 39%
  faster. Not like for like in method (llama-bench decodes random tokens, the cluster run 32 greedy steps after 16
  arbitrary prompt tokens), and ZeroMoE has no single-process two-GPU mode for the Qwen graph to compare against. Raw
  results: `ref_llama/ncmoe{20,22,24}.json` in the run directory.
* **Real-text prompt (2026-11-07, UD-Q2_0, 26 prompt tokens from `llama-tokenize`, raw text without a chat template, 64
  greedy steps).** This replaces the arbitrary-token comparison above, which flattered the cluster.
  * Whole model on the 3090, warm caches: **20.9 / 20.8 ms/token (47.9 / 48.2 tok/s)**. (The first two whole runs, 758 and
    884 ms/token, were cold/memory-bound and are not results.)
  * Split 32 through the 1 GbE shim, warm: **29.1 / 27.3 ms/token (34.4 / 36.7 tok/s)**, A 13-15 ms, B 13.2-13.4 ms, link
    0.7-0.9 ms (the first split run, 644 ms/token, was cold). So on real text the cluster is **about 72-77% of one 3090**,
    not ~99%: the real-text routes hit the 3090's hot experts, which the arbitrary tokens did not.
  * Correctness: same GPU, same placement, real prompt, split 30 vs whole: **bit-identical (17 of 17 logits files, control
    repeat 0 different)**. With node B on the 5060 Ti and everything else identical, teacher-forced logits have cosine
    0.995-0.9999 and the same top-1 on decode steps 0-5, but the first-token (prefill) top-1 flips: whole
    248046 (13.043) / 9947 (12.946) / 15666 (12.923) becomes 9947 (12.906) / 248046 (12.813). A near-tie, so a
    free-running split continues differently from the whole model (248046 ... vs 9947 ...). Compare free-running text only
    after forcing the first token.
* **FFN sharding across nodes was not built.** Per layer it adds one round trip (10 KiB each way) to each of the 48 layers:
  10 us on loopback, an estimated 0.3-0.5 ms on a 1 GbE cable (about 15-24 ms per token), while the per-step cost
  measured above was engine graph execution, not expert placement. Sharding only pays if the round trip is hidden behind
  local expert compute.
* **Not done:** real-text prompts, MTP across the link, rollback, session reset, a second host (real 1 GbE), pipelined
  window > 1, DeepSeek.

## 12. Changes from the first draft

| First draft | This design | Why |
|---|---|---|
| `io_uring` + `SQPOLL` + `SEND_ZC` from day one | plain TCP + busy-poll, io_uring later | Hop count and message size make syscall cost irrelevant; zero-copy loses at 16 KB. |
| "VRAM -> PCIe -> NIC" via pinned memory | D2H into pinned host, then NIC | `cudaHostAlloc` is host memory; no GPUDirect on this NIC. |
| "Fragmentation state machine for MTU" | Message framing + partial read/write loops | TCP is a stream; the kernel fragments to MTU. |
| Boundary 8192 x FP16 | `[D, HC]` F32 + carry + token IDs/positions | Hyper-connections and Engram/hash routing (code-verified). |
| INT8 boundary as a planned optimization | Not in v1 | Parity rules; bandwidth is not the bottleneck. |
| Master computes token N+1 while slave works | Serial for one sequence; MTP windows or sequence interleave fill the pipeline | Autoregressive dependency. |
| Slave samples | Worker returns top-k logits, master samples | API, penalties, teacher forcing stay on master. |
| 40 tok/s target | Parity with single-node full-fit minus hop cost | Single-node baseline is 1.8-3.2 tok/s; the benefit is memory, not speed. |
| No handshake, rollback, timeouts | Specified in section 5 | Needed for speculation and for failing loudly. |
| Hardcoded split at 24 | `cluster.split_layer`, Engram-aware | Balance by measured cost. |


## Two-host DeepSeek verification, 2026-11-16 (in progress)

Source baseline: ZeroMoE `ad748fa`; llama.cpp reference
`8baabd53b77d1c48c6ef8d3b620436292f3f6231`,
`src/models/deepseek4.cpp`. This upstream checkout has no separate
DeepSeek-V4.1 implementation; exact V4.1 oracle parity remains an open gate.
The existing `general.architecture=deepseek41` path resolves through
`detect_model_family`, `resolve_family_ops`, and `full_graph_model` to
`DeepseekV41GraphModel`. The adapter validates 40 layers, hidden 5120,
384 experts, top-6, four HC streams, one shared expert, and Engram topology.
This change preserves each block's existing tensor/op sequence, quantization,
norms, epsilon, scaling, activation and residual order. Range inputs/outputs
are the existing `DsvRangeIO` boundaries: F32 `[4,5120]` residual streams
and F32 `[4]` preceding FFN pre-gate. Only the last range owns collapse/head.
Compressed KV/indexer and Engram history remain on the owning host; every
prompt token and decode token must visit both ranges in order.

Verified header SHA-256 on both hosts:
`f356f198561f56df36f7ab92d7238a926646d76de992c34f15bcb939a5f529b9`.
GGUF KV sources are `[2,8,14,20]`; indexer sources are
`[2,8,14,20,24,28,32,36]`. Layers 2..19 use ratio 2, 20..39 ratio 1.
Initial ranges are `[0,20)` and `[20,40)`. Cuts crossing a source dependency
must be rejected as Unsupported before graph allocation. The first bring-up
uses the existing single-token graph for prompt ingestion; it makes no
batched-prefill performance claim and does not revive the rejected verifier.

Local host ray-arch: 128 GiB RAM, RTX 3090 + RTX 5060 Ti. Peer
`ray@cachy-2080.local`, transport `10.0.0.2`, source `/home/ray/ZeroMoE`:
128 GiB RAM, Xeon W-2255 (10 cores/20 threads), RTX 3090 + RTX 2080 Ti.
Peer model root: `/home/ray/models/DeepSeek-V4.1-Flash-1017-GSQ-RCO`.
The initial reference profile is the existing DeepSeek full-residency
profile, adjusted for each owned range and measured hardware; Qwen settings
are not the DeepSeek comparison reference. No absolute speed target was set.

Real-link diagnostic, no latency shim: 1 GbE, MTU 1500, 200 iterations plus
20 warm-up. 80 KiB median RTT 1.597 ms, one-way bulk 115.3 MB/s (922 Mb/s).
Raw artifacts: `build_mtp_results/2026-11-16-two-host-cluster-preflight/`.
These are transport measurements, not model throughput or correctness
acceptance. Required next gates are reproducible teacher-forced range traces,
reference hidden/router parity, full-graph execution evidence on both nodes,
and repeated matched performance measurements.

### Two-host DeepSeek bring-up result (2026-11-16)

The `feature/deepseek-two-host` branch at `72db70b` ran the 1017 GGUF on
ray-arch `[0,20)` and cachy-2080 `[20,40)` over the 1 GbE link. Both nodes
reported `memory_plan=fits`, 17 graph replays, 7680/7680 owned experts
resident, and zero layered or legacy expert dispatches. A split at layer 24
was rejected before expert preload because its compressed KV source is layer
20. The tested workload was five prompt tokens and twelve teacher-forced
decode tokens; the quiet repeat reached 7.49 tok/s over nine steady samples
(66.77 ms first range, 65.76 ms second range, 1.00 ms link). Prompt ingestion
runs one token at a time and reached 3.9 tok/s. These are diagnostic rates,
not a matched llama.cpp acceptance result.

The initial tail range crashed because it indexed a range-local cache-site
vector with a global layer number. Commit `4059c45` links each site to its
predecessor within the graph. Two later successful traces preserved 10,113
pre-existing tensor outputs byte for byte. A separate device-context A/B
found a near-tie argmax change from inverse-RoPE rounding; commit `72db70b`
matched 8.86 million same-input values bitwise to the unchanged host operation.
The full model then matched 11,473 saved trace tensors and all 17 logit
vectors bitwise. Tracing now observes the production device path. Raw logs,
configs, token files, manifests, comparisons, and timing boundaries are in
`build_mtp_results/2026-11-16-4cfc152-dsv41-split20-{trace,clean}/`.

Remaining acceptance work: reference-engine hidden/router parity for this
exact DeepSeek41+Engram format, repeatable matched decode performance over a
representative prompt/context, and multi-hop relay if more than two hosts are
used. The pinned upstream llama.cpp `8baabd53` cannot load `deepseek41`; the
local `ik_llama.cpp` at `91c489e` recognizes the architecture but uses a
different Engram tensor naming/topology. No 90% reference ratio is claimed.
