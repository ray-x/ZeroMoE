# Inkling 2 Loop onboarding

Status: **validated for the Mini IQ3_XXS raw-text path on RTX 3090, context 256
decode and 1024-token batched prefill**

This note tracks native ZeroMoE support for
`/llm/models/Inkling-2-Mini-UD-IQ3_XXS.gguf`. The implementation must use the
shared `GraphCore`, scheduler, arenas, placement, cache, and routed-MoE
infrastructure. It must not add a separate graph/runtime or use the legacy
layer-by-layer CUDA MoE executor.

## Decode baseline, 2026-12-13 (RTX 5060 Ti only, Inkling 2 Mini, DSpark Q8_0 draft)

| mode | conversation prompt | prose prompt |
|---|---|---|
| plain (device argmax) | ~74.7 | ~74.7 |
| DSpark, full draft head | 78-80 | 70.6-70.8 |
| DSpark, shipped 32,768-id draft vocabulary (default since `c90a45a9`) | **88.5-92.2** | 71.9-73.3 |

`configs/spec/inkling2_draft_vocab.txt` is loaded when `dspark_draft_vocab` is empty; `"none"` restores the full head.
Rejected: a chat-weighted vocabulary (no gain), batched draft inject (acceptance 58.7% -> 48-51%). Details:
`configs/bench/perf-baselines.md`.

## Frozen inputs

| Item | Value |
|---|---|
| GGUF architecture | `inkling2_loop` |
| Quantization | `IQ3_XXS` |
| Physical layers | 24 |
| Hidden size | 2304 |
| Experts / top-k | 128 / 8 |
| Loop range | `[6, 18)` |
| Loop passes | 3 |
| Controller rank | 64 |
| Short convolution width | 4 |
| ZeroMoE source | `5d33dc61b71978c95aa42c8a728d4d814e6ba0ec` |
| llama.cpp reference | `/home/ray/github/unslothai/llama.cpp`, branch `origin/inkling2-loop-offload`, commit `7b2356da0b80e133c46e5b42ade0cb4c13c2467f` |

The llama.cpp reference implementation is in `src/models/inkling2.cpp` and
`src/models/inkling2-loop.cpp`, including relative-position attention,
short-convolution state, loop controller messages, depth mixing, and sigmoid
top-k MoE.

The reference was selected because it is the user's llama.cpp checkout and
its `inkling2-loop-offload` branch contains this exact architecture. The
checkout's current HEAD is not that branch. No model-specific placement or
runtime settings have yet been established as transferable.

## Mini reference operation map

Shapes below use ggml's fastest-dimension-first layout. `D=2304`, `H=24`,
`K=8`, `d=128`, `F=1152`, `E=128`, `R=16`, `C=4`, and `T` is the
token count. F32 is used for intermediate graph activations; weights retain
their GGUF tensor types.

| Reference boundary | Sequence and tensors | Intended ZeroMoE boundary |
|---|---|---|
| `build_inputs` | Embedding `[D,T]`, RMS norm with model epsilon `1e-6` and `token_embd_norm.weight [D]`. Full-attention `tau = 1 + .1*log(max(1,(pos+1)/8192))`. | Graph input, embedding and positions |
| `inkling2-loop.cpp:graph` | Prelude 0–5, core 6–17 three times, epilogue 18–23; passes after the first restart at the prelude and read previous-pass block bank/output. Physical weights are shared; each of 48 virtual slots has independent KV and convolution state. | Shared `GraphCore` scheduler and state arena |
| `mix`, `control` | Concatenate block states and current state `[D,depth,T]`; RMS norm `1e-6`, multiply learned `[D,queries]`, softmax with `1/sqrt(D)`, then weighted normalized-state sum. Controllers concatenate RMS-normalized current/message, multiply `[2D,64]`, then gain/forget `[64,D]`, tanh, and evaluate `(cur-forget*cur)+gain*message`. Four messages control Q/K/V/FFN. | Family depth-mix and controller operations |
| `build_layer` inputs | SWA layers share `attn_norm [D]`; full layers use distinct Q/K/V RMS input norms `[D]`. Norm uses model epsilon, then learned scale. Attention residual queries are `[D]` for SWA and `[D,3]` for full attention. | Family attention input and trace boundary |
| Q/K/V/R | Q `[D,dH]`, K/V `[D,dK]`, R `[D,RH]`. K and V pass through residual short convolution; full layers add input-dependent `[D,CK]` tap projections. Clip Q and K by per-row L2 norm (Q has learned `[d,H]` scale) and clip R with `[R,H]` scale; normalize V by RMS model epsilon. Multiply Q/R by tau only in full layers. | Family projection, convolution state, and Q/K/V/R trace boundaries |
| Relative attention | Relative table `[R,1024]` is projected by R, offset by per-query sinks `[D,H]`, gathered by distance, and added to the causal/SWA mask with zero sink. Invalid/future or distance >= extent maps to the padded zero row at `extent`. If flash attention is enabled the combined per-head mask is cast to F16 before attention. Attention scale is `1/sqrt(d)`. Apply sigmoid of `attn_gate [D,dH]`, output projection `[dH,D]`, then residual short convolution `[C,D]`. | Family attention, KV state and output trace boundary |
| Attention residual | For physical layer index divisible by 6 push the input into the block bank; otherwise add input to attention output. | Family block-bank/residual boundary |
| Router | Depth mix with `ffn_res_query [D]`, optional FFN loop control, then RMS norm and scale `[D]`. F32 router `[D,E]`; sigmoid; optional bias affects selection only; top-8 uses unbiased probabilities divided by `sum + 1e-20`, then multiplied by 8. | Shared `moe_routed` router and per-layer route trace |
| Experts | Merged gate/up `[D,2F,E]` via one `mul_mat_id`, expert-specific scale, then gate/up views. SiTU is `4*tanh(gate/4)*sigmoid(gate) * 25*tanh(up/25)`. Down `[F,D,E]`, expert-specific scale, router weighting, ordered top-k sum. Mini contains mixed IQ types and NVFP4 down tensors. | Shared routed-MoE builder; add SiTU and expert-scale support without changing operation order |
| FFN residual/state | Residual short convolution `[C,D]`, then add the pre-FFN residual. Convolution stores the last `C-1` inputs per virtual slot, separately for K, V, attention output and FFN output. | Family recurrent-state and layer-output trace boundaries |
| `build_output` | Depth mix using `output_res_query [D]`, RMS norm and `output_norm [D]`, LM head `[D,201024]`, `30*tanh(logits/30)`, view first 200058 tokenizer logits. | Family output and logits boundary |

Reference `llm_graph_context::build_lora_mm_id` applies each selected expert's
scale after its projection, before gate/up splitting or down weighting.
NVFP4 sets BF16 accumulation unless overridden by reference precision policy.
The existing generic MoE block only offers SwiGLU, the existing router
defaults to an F16-minimum clamp rather than Inkling's added epsilon, and the
existing placement/offload path assumes separate gate/up tensors. These are
integration gaps, not permission to change the reference mathematics.

The metadata/topology unit test passes on synthetic inputs and this Mini GGUF.
Inkling uses a PCRE2 Unicode pretokenizer; if `libpcre2-8` development files
are absent at build time, startup rejects the model rather than approximating
its tokenization. English, punctuation, numeric, Unicode and emoji prompt
fixtures have been compared to the reference tokenizer.
Shared router epsilon, SiTU, packed expert projections/scales, clipping,
relative bias, depth mixing, loop-stack scheduling, loop control,
short-convolution primitives, a composed layer and a synthetic looped graph
have CPU GGML checks, including batched-versus-incremental KV and convolution
state handoff with mixed attention and nonzero loop controllers. Their implementations
are in `models/graph/moe_routed_ggml.hpp`,
`models/base/inkling2_graph_ops.hpp`, and `models/base/inkling2_layer.hpp`.
An initial adapter wires them through `GraphCore` and its shared scheduler.
The composed
`models/base/inkling2_attention.hpp` writes KV rows and builds relative-mask
FlashAttention; it has a CPU test for causal masking and the zero sink.
The pinned GGML CPU scale
kernel requires contiguous split gate/up views, so the prototype inserts
bit-preserving contiguous copies before SiTU. This must be checked against
the reference with same-input boundary traces before accepting parity.

The pinned GGML CUDA backend rejects per-head FlashAttention masks. Patch
`0029-ggml-cuda-per-head-attention-mask.patch` adapts the corresponding
upstream Inkling change at `5c008e00085f4d3e394f9a1be649284999de1326`;
`inkling2_fattn_test` passes on the RTX 3090 for shared, two-head and
per-head masks at one, 16 and 1024 query tokens against scalar attention.
This tests the patched kernel, not model parity.
ZeroMoE pins GGML `8baabd53b77d1c48c6ef8d3b620436292f3f6231`, while the
reference branch is a later llama.cpp revision. A performance ratio between
those unaligned builds is provisional; matched upstream base and toolchain
provenance are required before the performance gate can pass.

The CPU llama.cpp reference at `7b2356da0b80e133c46e5b42ade0cb4c13c2467f`
ran prompt token `32269`, then teacher-forced `100, 101`, with requested
context 128 (llama.cpp resolved it to 256),
8 threads and flash attention enabled. The logs and raw tensors are under
`build_inkling_results/reference-cpu-20261126/`; all 48 virtual layers have
pre-MoE, router-logit, top-k and routing-weight traces in each of the three
frames.

An isolated layer-zero CPU comparison consumed the real teacher embedding and
GGUF weights (`layer0-detailed.log`): Q/K/V/R, relative bias, and the F16
attention mask were bitwise equal; attention output was the first difference
(relative RMS `1.80e-5`). Router IDs matched; FFN output relative RMS was
`1.53e-3`. Running the same ZeroMoE layer builder against the reference
branch's GGML made every recorded layer-zero boundary bitwise equal
(`layer0-matched-ggml-original.log`). This isolates the difference to the GGML
revision/backend rather than establishing model parity. The pinned/reference
GGML CPU implementations differ in attention accumulation and quantized
matmul precision; the exact first kernel cause and CUDA behavior remain to be
resolved with matched-device traces.

On the RTX 3090, context 256 and 8 threads, the full-graph gate passed with
two prompt tokens (`32269, 150770`) and two forced decode tokens (`100, 101`).
All recorded pre-MoE states, route IDs/weights, convolution state and logits
matched the CUDA teacher bit-for-bit across 48 virtual layers and three
frames. A no-probe replay also produced identical logits. Artifacts:
`build_inkling_results/smoke-20261126/replay-final/`,
`build_inkling_results/smoke-20261126/replay-final-unprobed/` and
`build_inkling_results/reference-cuda-20261126/prefill-trace/`.

A 12-token prompt followed by the same forced tokens initially passed the
graph gate but did not match the original CUDA teacher: the first differing
boundary is the layer-0 Q6_K query projection, with identical inputs and
relative RMS `8.75e-8`; a near-tie expert route first differs in layer 2.
Logits and later routes diverge. The trace and comparison are in
`build_inkling_results/smoke-20261126/replay-longer/` and
`build_inkling_results/reference-cuda-20261126/longer-trace/`.

An experimental teacher linked against the pinned GGML base matches every
recorded boundary and logits bit-for-bit on this longer prompt
(`build_inkling_results/reference-matched-clean-20261126/`). It has
compatibility wrappers for newer llama.cpp APIs and selected backports, so it
is not identical to the original teacher build. In a separate diagnostic A/B,
disabling the newer CUDA few-column MMQ dispatch in the original teacher
made the first Q6_K projection exact, and disabling it for all types made the
first 42 execution-order slots exact; the next difference is the Q5_K query
projection of physical layer 18 (same inputs, relative RMS `0.0118`).
The diagnostic override and output are in
`build_inkling_results/reference-cuda-20261126/longer-no-few*` and
`diagnostic-disable-few.*`. These are diagnostic experiments, not a
correctness waiver or benchmark reference.

An exploratory, separately built CUDA library backports the upstream
few-column MMQ implementation (`0fb8f1577`) onto the project's patched GGML.
With that library substituted only for the test run, the graph matches the
original teacher exactly through physical layer 18. The first remaining
difference is physical layer 19's Q5_K key projection: its inputs match
bit-for-bit but the output relative RMS is `0.00794`, causing later route
changes. Backporting the Q8_1 correction sum change (`8fc037672`) to that
experimental library as well makes all recorded boundaries, route IDs,
weights, convolution states, and logits bitwise equal for the 12-token prompt
and both forced decode frames. Artifacts and the experimental library are under
`build_inkling_results/smoke-20261126/replay-longer-mmq-experimental/` and
`build_inkling_results/smoke-20261126/replay-longer-mmq-q8-experimental/`,
and `build-experimental-{inkling-mmq,mmq-check}/`. The fixes are now an
opt-in GGML backport (`0025`), selected only for Inkling
quantized graph matmuls. A clean production build matches the original CUDA
teacher bit-for-bit across all recorded boundaries, routes, convolution
states and logits for the 12-token prompt and two forced decode frames;
unprobed logits also match. Evidence:
`build_inkling_results/smoke-20261126/replay-longer-production/` and
`replay-longer-production-unprobed/`. The scoped experimental build also
reproduced the previous GGML behavior exactly for an unmarked graph.

Batched prefill initially differed at the layer-5 BF16 dynamic-convolution
projection. Backporting the teacher's small-matrix BF16 matvec dispatch
(`0023`) fixed this boundary. The output head initially differed because
ZeroMoE's GGML patch conflated F32 accumulation and F32 input precision.
The same-input A/B in `head-ab/` showed that allowing Q8 activation restored
bitwise teacher logits. Patch `0024` makes this source policy explicit while
retaining F32 accumulation; default behavior for other models is unchanged.

This Mini result used an all-experts-on-one-GPU adapter and `direct_io=false`;
it has no CPU/SSD offload path. Chat-template rendering, multimodal inputs,
other quantizations and devices were unvalidated in this Mini report. Small has
separate validation; see [Inkling 2 Small onboarding](inkling2-small.md).

## Batched prefill

A prompt is prefilled as one graph batch of its own length, capped by
`max_prefill_tokens`. The adapter takes that cap from llama.cpp's
`-ub/--ubatch-size` when the user sets one and otherwise uses 1024 tokens; a
batch whose workspace does not fit is halved by the shared prefill path. The cap
only matters for prompts longer than it, because a shorter prompt always runs as
a single batch.

The 2026-11-26 record also saved a `batch256-teacher` comparison that failed
from layer 0, so a 256-token batch was not validated either. That run used a
stale binary: its graph-build log line has no `active_kv=` field, so it predates
the adapter change that gives each graph an active KV width (the 256-token batch
had been running with the full 512-cell KV width against a 256-wide teacher
mask). Rebuilding the same probe run from the current worktree source against
the same teacher trace matches layer 0 bitwise. Batched prefill parity, with the
teacher given the same ubatch split:

| Work shape | Comparison | Result |
|---|---|---|
| 256 tokens, one batch | full boundary trace, 3 frames | bitwise equal |
| 512 tokens, one batch | full boundary trace, 3 frames, including convolution state | bitwise equal |
| 512 tokens, two 256-token chunks | every virtual slot's q/pre-MoE/router IDs/layer output, plus logits, 3 frames | bitwise equal |
| 1024 tokens, one batch | logits, 3 frames | bitwise equal |
| 1536 tokens, 1024+512 chunks (the default path for a long prompt) | logits, 3 frames | bitwise equal |

Batch shape is part of the comparison, not an implementation detail: a prompt
run as one 512-token graph and the same prompt run as two 256-token graphs give
different logits in llama.cpp itself (relative RMS 1.14e-1 on frame 0 for these
tokens, same argmax). Near-tie expert routing amplifies the rounding difference
between two work shapes, so a teacher comparison is only meaningful with the
same split. `tools/inkling2_reference_trace.cpp` therefore takes
`INKLING_TRACE_UBATCH` to force llama.cpp's ubatch size. llama.cpp's own default
is 512, so a user who wants to compare outputs with default llama.cpp settings
on a prompt longer than 512 tokens should pass the matching `-ub`.

The attention hook records `attn_bias`, `attn_mask` (the F16 per-head mask) and
`attn_raw` (the FlashAttention output before the gate, output projection and
short convolution) as extra probe boundaries. On the 256-token batch these are
bitwise equal to the teacher's `kq_b`, `kq_mask_rel_pos` and `kqv_out`, which
places the attention output comparison before the gate and convolution. The
1024-token case is logits-only: a per-head relative-bias tap at that length is
100 MB per virtual slot, above the teacher tool's default dump limit and enough
extra graph outputs to exhaust this card (`INKLING_TRACE_MAX_MIB` and
`INKLING_TRACE_SKIP_BOUNDARIES` control that). Those logits-only comparisons
use `tools/compare_inkling2_logits.py` instead of the boundary comparator.

Artifacts: `build_mtp_results/2026-11-29-inkling-batch256-attnprobe/`,
`build_mtp_results/2026-11-29-inkling-pp512-parity/`,
`build_mtp_results/2026-11-29-inkling-pp1024-parity/`,
`build_mtp_results/2026-11-29-inkling-chunk-bisect/` and
`build_mtp_results/2026-11-29-inkling-pp1536-chunks/`.

## Where prefill time goes

A CUPTI trace of one 512-token prefill request (402 ms of kernel time over 48
virtual slots, `build_mtp_results/2026-11-29-inkling-cupti/trace-pp512.log`,
ranked with `tools/cupti_kernel_breakdown.py`):

| Cost | Share | Per slot |
|---|---|---|
| routed-expert matmuls (IQ3_XXS gate/up, NVFP4/IQ2_S/IQ4_NL down) | 29.5% | 4.9 ms |
| relative-bias gather (`get_rows` over the per-head bias) | 11.2% | 1.9 ms |
| depth-mix/control/router F32 gemv | 10.4% | 1.7 ms |
| copies and F32-to-F16 casts | 10.0% | 1.7 ms |
| elementwise broadcasts | 8.3% | 1.4 ms |
| batched cuBLAS gemm (depth mix, controller) | 7.4% | 1.2 ms |
| dense projections | 4.0% | 0.7 ms |
| softmax, SiTU, sigmoid gate, top-k | 3.8% | 0.6 ms |
| concat/pad | 3.6% | 0.6 ms |
| RMS norms | 2.5% | 0.4 ms |
| flash attention | 1.8% | 0.3 ms |

Only about a third of a prefill token's cost is matmul. The rest is machinery
this architecture adds per layer and per loop pass: a dense per-head relative
bias (gathered, added to the causal mask and cast to F16, all `n_kv x n_tokens x
heads`), a depth-mix softmax over block states, four controller messages, and
four short convolutions. A standard transformer prefill has none of it, which is
why a smaller Inkling can be slower per token than a larger Qwen-family model.
The matmul share is the same kernels llama.cpp uses and is already at reference
rate; the difference is the other two thirds.

### Negative result: shrinking the relative-bias table

At a 512-token batch the trained table (1025 rows) is projected in full even
though distances ≥ 512 can only occur at positions ≥ 512. Slicing the table to
the batch's reachable rows looked free: masked entries are added to `-inf`, so
their bias value cannot reach the output. It is not free. Changing the table
height changes the `mul_mat` shape, which changes the CUDA kernel cuBLAS is
handed, and the projected rows then differ from the unreduced run by ~3e-6
relative. That is enough to flip near-tie routes: the 512-token trace diverged
from layer 0's router (`rel_rms` 1.3e-2) and the comparison failed. Reverted.

The lesson for further prefill work: keep every arithmetic op's shape and
sequence identical to the reference, and remove work by fusing copies, not by
changing what is computed.

### Long prompts

Batched prefill against llama.cpp on the same GGUF and card, same session, a
1024-token batch on both sides (`build-llama-reference-cuda/bin/llama-bench -ub
1024`):

| Prompt | ZeroMoE tok/s | llama.cpp tok/s | ratio |
|---|---|---|---|
| 1024 | 1149 | 1230 | 0.93 |
| 2048 | 956 | 1059 | 0.90 |
| 4096 | 854 | 954 | 0.90 |
| 8192 | 766 | 857 | 0.89 |

Before the sliding-window ring below, the same measurements were 1200/1249,
1057/1074, 826/967 and 567/861, i.e. ratios 0.96/0.98/0.85/0.66: the ratio fell
with prompt length, and at 8192 tokens the per-head relative-bias build was 62%
of the request (gather 44%, copies/cast 18%), the routed experts 9%.

Two things were measured separately and are worth keeping apart:

- **The reference does not window its sliding-window keys.** A dump of the
  reference's layer-0 mask (`INKLING_TRACE_ONLY=kq_mask_rel_pos`, ubatch 1024)
  is 1024, 2048, 3072 wide for the first three ubatches: `llama_kv_cache::set_input_relative_pos`
  walks every used cell and masks by distance, and the SWA cache ends up as
  long as the base cache for this model. With the ring disabled
  (an A/B override that has since been removed) a 3072-token prompt run as
  three 1024-token batches matched the reference bitwise on all three frames, so the pre-ring
  span handling was already exact.
- **Our per-kernel cost in that shared path is higher.** At 4096 tokens the
  reference and this adapter run the same kernels with the same call counts;
  `k_get_rows_float_vec` averages 2.0 ms per call there and 2.5 ms here, and the
  copy/cast kernels are 60% slower per call. That efficiency gap, not the span,
  is what still separates the two at long prompts.

### Sliding-window key window

`attention_inputs_swa` (models/base/inkling2_inputs.hpp) gives the
sliding-window slots a contiguous window of the newest
`min(GGML_PAD(n_swa + max prefill batch, 256), active span)` keys, ending at the
newest written key, and builds the mask, the relative-bias gather and the
FlashAttention view over only that range (`attention`'s `key_offset`). Keys stay
in position order and keys outside the window are never touched.

That is exactly the span the reference's rolled iswa cache holds: its
`llama_kv_cache::get_n_kv` returns `min(cells.size(), max(256, PAD(used_max_p1)))`
and `set_input_relative_pos` walks those cells, so its window is
`min(n_swa + n_ubatch, span)` keys ending at the newest token. The measured
per-call histogram of the reference's bias gather confirms it: at a 4096-token
prompt run as four 1024-token batches, 256 of its 384 gather calls are 2048 keys
wide (40 sliding-window slots x 3 ubatches) and only 16 each are 3072 and 4096
(8 full-attention slots).

Because the window keeps the reference's key set and key order, it is bitwise:
512, 2048, 3072 and 4096-token prompts, including their decode frames, are
bit-identical to the teacher. The window start is part of the graph, so it
applies to prefill batches; a one-token decode keeps the full span, whose start
would otherwise change every token and force a graph rebuild per token.

An earlier attempt kept the same key set in a *rotating* ring (`cell = pos %
ring`). It was as fast but changed the reduction order, so it diverged from the
teacher (3072 tokens: logits rel RMS 5.0e-2, same argmax) and was replaced by
the ordered window above.

Measured (same session, 1024-token batches, best of 3):

| Prompt | ZeroMoE tok/s | llama.cpp tok/s | ratio |
|---|---|---|---|
| 1024 | 1218 | 1230 | 0.99 |
| 2048 | 1037 | 1059 | 0.98 |
| 4096 | 932 | 954 | 0.98 |
| 8192 | 830 | 857 | 0.97 |

Before the window: 1200/1249, 1057/1074, 826/967, 567/861, i.e.
0.96/0.98/0.85/0.66. An 8192-token prefill dropped from 14.5 s to 9.9 s.

### Fused relative-bias mask (patch 0033)

`ggml_inkling_rel_mask` (a CUDA op added by `patches/ggml/0033-...`) replaces
four passes per virtual slot: sink subtraction, the batch-contiguous
`cont(permute)` copy, the `get_rows` gather over the projected table, and the
causal-mask add plus F16 cast. One thread computes one
(cell, query, head) output as `f16((table[position] - sink) + mask)`, the same
fp32 operations in the same order, so the result is bit-identical.

The CPU backend reports the op unsupported, so `tests/test_inkling2_attention.cpp`
keeps exercising the old four-pass path on CPU and checks it against
`mask_build_reference` (`models/base/inkling2_mask.hpp`), the element-exact
specification of the kernel.

Validated bitwise against the teacher at 512, 2048, 3072 and 4096-token prompts,
including their decode frames. Measured against llama.cpp in the same session
(1024-token batches both sides, best of 3):

| Prompt | ZeroMoE tok/s | llama.cpp tok/s | ratio | before 0033 |
|---|---|---|---|---|
| 64 | 752 | 657 | 1.14 | 711 |
| 512 | 1576 | 1259 | 1.25 | 1290 |
| 1024 | 1755 | 1230 | 1.43 | 1218 |
| 2048 | 1672 | 1059 | 1.58 | 1037 |
| 4096 | 1615 | 954 | 1.69 | 932 |
| 8192 | 1556 | 857 | 1.82 | 830 |

An 8192-token prefill takes 5.3 s instead of 9.9 s. Steady decode also gained
(mask build per slot per token): 60.69 and 61.09 tok/s against 58.69 (ratios
1.034 and 1.041), where the pre-0033 build measured 59.3.

The op is part of the recorded patch manifest, so builds without it report a
different `patch_manifest_sha256`; the `zeromoe` executable's own hash does not
change because ggml is linked as a shared library.

### Derived prefill mask descriptor (patch 0040)

For multi-token prefill, `ggml_inkling_rel_mask_derived` now returns an I64
descriptor tensor with shape `[7, 1, heads]`; it points to the F32 projected
relative table, F32 sink values and I32 query positions, and records the active
KV span, key offset, relative extent and sliding window. CUDA Flash Attention
consumes that descriptor while loading each K/V tile and derives the relative
row and causal/window visibility there. It preserves the original arithmetic
order `f16((table[row] - sink) + mask)` and the original table, query and key
ordering. It avoids allocating the full F16 `[active_kv, tokens, heads]` mask.
Decode and DSpark verify continue to use the materialized F16 mask. CPU declines
the descriptor path. When boundary probes are enabled, the graph also builds
the materialized mask for comparison.

On the RTX 5060 Ti, old and descriptor paths produced 1,317 byte-identical
boundary tensors over a 32-token trace, including every layer output and
logits. The descriptor path enabled a 15,810-token fixture prefill at context
16,384 with a 1 GiB planner workspace reserve; the graph scheduler reported
317,896,704 bytes of workspace. At 11,137 tokens it was 3.4% slower than the
compact-input path (1,745 vs 1,807 tok/s), so this is currently a VRAM and
prompt-depth improvement, not a throughput win. Full run and trace artifacts:
`build_mtp_results/2026-12-06-inkling-relmask/`.

### Prefill runs entirely as graph batches

Every prompt chunk is one `FullGraphModel` prefill run: the adapter reports
`graph_only()` and `requires_full_graph_prefill()`, the engine's
`[MOE-GRAPH-GATE]` summary counts them as `graph_prefill_runs` with
`layered_s1_forwards=0` and `legacy_s1_expert_dispatches=0`, and a 8192-token
request produces eight `built S=1024` graph lines with no
`stepping the remaining ... one token at a time` line. `-ub 1` still selects the
deliberate one-token parity path.

## Matched performance

The user set RTX 5090 goals of more than 2,000 tok/s batched prefill,
more than 90 tok/s plain decode, and more than 120 tok/s with MTP. These
are device-specific targets; the local machine has no RTX 5090, so its
RTX 3090 measurements cannot establish whether those goals are met.
The supplied Mini model and reference reject `n_layer_nextn != 0`, so there is
no in-model NextN draft. The separate DSpark draft checkpoint is supported; see
below.

### 2026-12-06: DSpark draft on the full graph

Config: `dspark_model_path = "dspark-Inkling-2-Mini-Q8_0.gguf"` (arch `dflash`:
3 blocks, 8-token block, target features from layer visits 5, 23, 41 and the
final norm, recurrent Markov head). Port of llama.cpp a105b192
`src/models/dspark.cpp` / `dflash.cpp` in `models/base/inkling2_dspark.cpp`.
The target verifies all 8 positions in one pass; accepted rows are committed to
the short-conv state and rejected KV rows are overwritten by position.

Drafting is used only for greedy requests with no repeat penalty, no prompt-cache
reuse and no teacher forcing; other requests decode plainly (they still pay the
feature injection while a draft is loaded).

Checks, RTX 3090, Mini IQ3_XXS, code (92 and 2342 tokens) and prose (32 tokens)
prompts:

- Rounds match llama.cpp exactly (accepted count and next target token) for the
  first nine rounds on the short prompts and the first eight on the 2342-token
  prompt, which is longer than the draft's 1025-token sliding window. The first
  difference seen on identical text is a single drafted token.
- Code output of the 92-token prompt (512-token limit) is identical to plain
  greedy decode. The other two depart from plain later in the output (after 126
  and 696 characters); llama.cpp also departs from our plain text. The 8-row
  verify pass is not bit-identical to one-token decode.
- Speed and acceptance: `configs/bench/perf-baselines.md`. DSpark is +40% and
  +32% on the code prompts and -35% on the prose prompt.

Not validated: sampling, other quantizations, other devices, a context that
fills during drafting.

### 2026-12-06: chat template, and what a DSpark verify pass costs

CLI and bench requests now render the model's template for one user turn (`GGUFTokenizer::inkling_chat_prompt`):
optional system message, `Thinking effort level: N` (0 with `enable_thinking = false`, else from `reasoning_effort`),
user message, and no generation prompt -- the model opens its own `<|message_model|>` blocks, which the CLI prints as
they are. `raw_prompt = true` restores bare text. The API server still has no Inkling template.

- Acceptance is a property of the draft on the text: with the same rendered prompts llama.cpp accepts about the same
  share (essay 13%, code 34%). The template did not raise it for essays.
- DSpark and plain greedy text differ. Replaying DSpark's tokens through plain decode (400 tokens, four prompts),
  plain picks another token at 21 of 1,600 positions, never by more than 0.29 logits: near-ties, no sign of a state
  error.
- A verify pass takes 2.6 times a plain step's kernel time. Routed experts are 11.2 of the extra 17.4 ms (6.2 times
  plain): every position routes to its own 8 of 128 experts. The largest kernels are the gate/up multiplies of the
  IQ3_XXS and IQ2_S layers (7.3 ms) and the NVFP4 down multiply (5.6 ms). The rest is dense multiplies, attention and
  small copy/concat/broadcast kernels that the one-token graph does not have or has fused.
- DSpark therefore pays off only above about 3 emitted tokens per round (roughly 30% acceptance). It always drafts 7
  and verifies 8; no confidence cut-off or automatic switch-off exists.

## Required gates

- [x] Detect the exact GGUF architecture.
- [x] Register and validate an Inkling full-graph adapter before large
  allocation.
- [x] Map reference block stages to ZeroMoE tensor/op boundaries.
- [x] Produce a live decode memory plan covering dense weights, expert
  placement, recurrent/convolution state, and graph workspace.
- [x] Pass the full-fit graph and full-graph prefill gates on the final
  implementation.
- [x] Teacher-force matching prompt/decode tokens and compare per-layer
  pre-MoE states, routed IDs/weights, logits and convolution state handoff for
  the two-token prompt on RTX 3090.
- [x] Resolve the 12-token prefill divergence against the original teacher and
  repeat teacher-forced routing and state comparisons.
- [x] Pass batched-prefill parity through a 1024-token batch (full boundary
  trace at 256 and 512, logits at 1024).
- [x] Pass matched llama.cpp performance at 90% or better on repeated runs.
- [x] Preserve build provenance and persistent parity/benchmark artifacts.

The scope above covers the Mini GGUF. See [Inkling 2 Small onboarding](inkling2-small.md)
for the separate non-looping GGUF and its validation status.
