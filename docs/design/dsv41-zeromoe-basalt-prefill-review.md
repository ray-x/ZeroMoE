# DeepSeek V4.1 prefill in ZeroMoE and Basalt

Reviewed ZeroMoE `perf/dsv41-two-host` at `8d848aa2` with local changes,
and Basalt at `425ba188093ac12b65c25ede2ff0076887f9a801`. The current
Basalt source explains its design. The historical Basalt throughput
figures come from its release notes.

## What the numbers establish

| Run | Tokens | Prefill | Evidence |
| --- | ---: | ---: | --- |
| ZeroMoE split-20, 3,072-token chunks | 8,192 | 399.8 tok/s, 20.491 s | Local, exploratory |
| ZeroMoE split-20, 3,072-token chunks | 16,384 | 390.2 tok/s, 41.988 s | Local, exploratory |
| Basalt cold two-card DeepSeek read, v0.3.1 | 16,384 | 2,173 tok/s, about 7.54 s | Source-reported |
| Basalt before the shared peer prompt path | 16,384 | 1,980 tok/s, about 8.27 s | Source-reported |

The published 16K rates differ by about 5.6×. The Basalt release note gives
two card power limits of 400 W and 180 W. Its DeepSeek precision documentation
identifies an RTX 5090 plus RTX 5060 Ti at those limits. ZeroMoE's local run
used two RTX 3090s, one RTX 5060 Ti and one RTX 2080 Ti, split across two
hosts, with UD-IQ2_XXS GGUF expert weights. The original Basalt release
introduced a UD-IQ1_M pack. The quoted v0.3.1 line lacks the exact model
pack, flags, prompt IDs and timing boundary, so the speed ratio is
descriptive. Host B's executable manifest failed on the two ZeroMoE runs.
These are credible leads for comparing the designs, with no attribution
of the full ratio to software.

## 1. Basalt executes fewer late-layer rows

Basalt uses the known end of the prompt to stop sufficiently old rows at
layer 20's compressor. Later layers see those positions through that
compressed state and retain a trailing region large enough for the composed
128-token raw attention windows. The cutoff depends on the model layout,
tail window, prompt end and absence of later Engram layers. For the reviewed
40-layer DeepSeek layout, Basalt retains 2,668 rows for the FFNs at layers
20–39. State export and resume also honor the range of complete rows.

| Prompt | Late-layer FFN rows retained by Basalt | Share removed in layers 20–39 | Share removed over all 40 FFN layers |
| --- | ---: | ---: | ---: |
| 8,192 | 2,668 | 67.4% | 33.7% |
| 16,384 | 2,668 | 83.7% | 41.9% |

These are row counts. Attention, staging, and headroom do not scale uniformly
with them. The ZeroMoE baselines execute all rows on both hosts. The
current dirty ZeroMoE tree carries optional prompt end through the protocol
and has a tested cut calculation, but the inspected graph builder has no
caller applying that cut to the layer graph. The handoff's conservative
port runs layer 20 fully, then prunes layers 21–39. It therefore retains
more work than Basalt at layer 20.

## 2. Bigger chunks amortize expert copies with more rows per expert

ZeroMoE splits the request into chunks, and each host reruns its 20 layers
for each chunk. The routed graph classifies experts, fills size-class GPU
slots from pinned DDR, and uses `MUL_MAT_ID` in the active pool. If the
chunk exceeds the slot budget, the graph can schedule extra rounds that
consume and release slots before filling them again. Residency and prefetch
help, and the trace still shows large weight transfers as layers are
revisited in later chunks.

Basalt can use 16,384-token chunks when memory fits. Its long-prompt path
borrows VRAM from decode copies. The standard non-STQ path starts a
six-slot ring of up to 32 experts per group at 50,000 token-route pairs,
or at least 8,334 rows at top-6. It can stage groups ahead of routing and
run eligible resident weights in place through pointer tables. The short
path also starts the route-ID read on a side stream and runs the shared
expert while it transfers. On supported multi-GPU configurations,
PeerShare can use the other GPU and its PCIe link for its home experts and a
rated share of RAM experts. The historical release reports about a **9.7%**
16K gain from the shared peer prompt path alone, in its own A/B.

Both designs are chunk-major. Basalt gets reuse by feeding more routed rows
to each stage within a chunk. ZeroMoE's proposed layer-major execution
across chunks is a separate idea. Trying larger chunks in the existing
ZeroMoE design already reduced throughput. The exploratory 8K run measured
361.3 tok/s at chunk 4,096 versus 399.8 at chunk 3,072. One earlier
single-chunk 8K run measured 210.1 tok/s with a different configuration.
A longer chunk needs a suitable workspace and staging schedule to help.

### What the ZeroMoE trace shows on Host B

The 8K gate64 trace uses the worker log's step durations and the Nsight
session start to align each chunk. The table counts recorded pinned-host
to device copies, including ones CUPTI labels peer-to-peer. Times are
interval unions across both devices. This excludes startup transfers,
device-to-device transfers and mapped-host traffic performed by kernels.

| Chunk position | Rows | Worker wall | Recorded pinned DMA | Copy union | Kernel union | Copy and kernel overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 3,072 | 5.011 s | 53.0 GB | 2.957 s | 2.495 s | 1.704 s |
| 3,072 | 3,072 | 4.935 s | 42.9 GB | 2.375 s | 3.424 s | 1.883 s |
| 6,144 | 2,048 | 3.984 s | 37.6 GB | 2.152 s | 2.682 s | 1.564 s |

Host B records **133.5 GB of pinned DMA** during the three prompt steps.
The first chunk splits it about 35.4 GB to GPU0 and 17.6 GB to GPU1,
with broadly similar copy-engine busy spans. ZeroMoE already overlaps
substantial DMA with kernels. Reducing bytes or increasing rows served per
staged expert offers more leverage than adjusting enqueue timing alone.
The remaining time outside the copy/kernel union also includes graph
preparation, host work and other transfers. Kernel-free copy time is
an exposure measure. It does not by itself establish the exact step
critical path.

## 3. Basalt's FFN and attention are specialized for prefill

- **FFN:** Basalt groups routes by expert, quantizes input rows once for
  the grouped path, gathers the rows for a group, runs the combined
  gate/up product and fuses clamped SwiGLU with activation quantization
  for down projection. The final reduction follows route order. ZeroMoE
  also has a batched GPU FFN using GGML MMQ where eligible. Its cache-pool
  path builds separate routed projections and graph operations for the
  clamped activation and down projection, with extra splits for slot
  refill rounds. Trace a single matching layer to assess routing,
  duplicate activation quantization, groups, and shape-dependent kernels.
- **Attention:** Basalt's prompt path feeds selected compressed rows
  and the raw window to a specialized sparse MQA tensor-core kernel. It
  supports reading packed FP8/FP4 KV values directly. ZeroMoE builds
  chunked indexer scores and top-k, reconstructs a dense mask over raw
  and compressed positions, and passes that mask and FP16 K/V into
  GGML Flash Attention. Even where the attention kernel can skip masked
  work, the graph still constructs position-dependent score/mask
  intermediates. As it imports more compressed history on every chunk,
  both context-dependent cost and workspace pressure grow.

The 16K ZeroMoE run's 3,072-row A chunks rose from 4.63 s at position
zero to 5.85 s at position 12,288. These are whole-range times. They
motivate an attention-only and workspace profile at matching chunk
depths. They leave the individual kernel contribution open.

## 4. The two-host split sets a hard limit on what B can recover

ZeroMoE pipelines chunk k+1 on A against chunk k on B with one remote
step in flight. It sends all four FP32 hyper-connection streams and carry
across the network. The hidden payload is 80 KiB per token, or **240 MiB
per 3,072-token chunk**, before carries or mirrored rows. Basalt peer
mode keeps the layer loop local and shares expert work. Basalt's
two-card layer split uses a local peer copy when supported or pinned-host
staging. It can also borrow the partner GPU for prompt FFNs.

| ZeroMoE prompt | A range time | B range time | Pair wall | Ceiling if current A time stays fixed |
| --- | ---: | ---: | ---: | ---: |
| 8K | 12.51 s | 13.91 s | 20.49 s | 655 tok/s |
| 16K | 27.43 s | 33.55 s | 41.99 s | 597 tok/s |

The ideal serialization time for just the 80 KiB hidden rows on a
10 Gb/s link is about 0.54 s at 8K and 1.07 s at 16K. Actual boundary
overhead includes host staging, framing, and waits. The link and pipeline
matter, and the measured A range alone already exceeds the entire
8.19 s budget for 1,000 tok/s at 8K. Improving only B cannot reach that
target.

## How to isolate the gap

1. Re-establish a reproducible ZeroMoE baseline with valid executable
   and GGML library provenance on both hosts.
2. Run a same-hardware Basalt control with prompt skip on/off and then
   peer prefill on/off. Use the same checkpoint and converted GGUF
   weights, prompt IDs, context, cold cache policy and prefill wall
   boundary. Record the actual chunk size. The published 2,173 tok/s is a
   reference point until this comparison exists.
3. In ZeroMoE, validate prompt skip and measure its B-side improvement.
   In parallel measure A's expert DMA and GGML sparse indexer/attention
   path at early and late positions. Track expert IDs across chunks to
   decide between larger bounded chunks, a layer-major schedule, and
   a smaller prefill workspace. Expect reaching 1,000 tok/s to require
   reduced A compute or transfer time as well as row pruning on B.

## Copyable evidence paths

```text
/home/ray/Projects/ZeroMoE-handoff/dsv41-two-host-opportunities-2026-12-17.md
/home/ray/Projects/ZeroMoE/docs/design/full-graph-model-onboarding.md
/home/ray/Projects/basalt/docs/changelog/0.3.1.md
/home/ray/Projects/basalt/docs/models/deepseek41.md
/home/ray/Projects/basalt/docs/precision/deepseek41.md
/home/ray/Projects/basalt/src/models/deepseek41/prefill.cpp
/home/ray/Projects/basalt/src/models/deepseek41/prefill_plan.hpp
/home/ray/Projects/basalt/src/models/deepseek41/prefill_ffn.cpp
/home/ray/Projects/basalt/src/models/deepseek41/prefill_ffn_ahead.cpp
/home/ray/Projects/basalt/src/models/deepseek41/kernels/prefill_attn.cu
/home/ray/Projects/ZeroMoE/.worktrees/dsv41-two-host/core/cluster_range_net.cpp
/home/ray/Projects/ZeroMoE/.worktrees/dsv41-two-host/models/deepseek/dsv41_prompt_skip.hpp
/home/ray/Projects/ZeroMoE/.worktrees/dsv41-two-host/models/deepseek/ggml_deepseek_v41_graph.cpp
/home/ray/Projects/ZeroMoE/.worktrees/dsv41-two-host/build_mtp_results/2026-12-17-6455b529-ud-stage3/prefill-ab/p8k-gate64-dyn1400
/home/ray/Projects/ZeroMoE/.worktrees/dsv41-two-host/build_mtp_results/2026-12-17-6455b529-ud-stage3/prefill-ab/p16k-gate64-fit
/home/ray/Projects/ZeroMoE/.worktrees/dsv41-two-host/build_mtp_results/2026-12-17-6455b529-ud-stage3/prefill-ab/trace-gate64-dyn1400/worker.sqlite
```
