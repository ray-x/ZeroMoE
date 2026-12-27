# Inkling 2 Small onboarding

Status **validated for the IQ2_XXS split GGUF on RTX 3090 + RTX 2080 Ti**.
The target is text generation from
`/llm/models/Inkling-2-Small-GGUF/Inkling-2-Small-UD-IQ2_XXS-00001-of-00005.gguf`
and its four sibling shards. Shard 1 holds only metadata. All five shards
contain 1,092 tensors, including 172.046 GiB of routed experts and 5.438 GiB
of other tensors. ZeroMoE can open either the directory or shard 1 directly.

| GGUF property | Small |
| --- | --- |
| Architecture | `inkling2` |
| Layer schedule | 48 physical layers, one visit and one state slot per layer |
| Width | 4,608 hidden, 48 Q heads, 8 KV heads, 128 channels per head |
| Attention | 40 sliding-window layers with a 1,024-token window, 8 full-attention layers, relative bias of width 16 |
| Recurrent state | Four-tap causal K, V, attention-output and FFN-output convolutions, three prior FP32 rows per channel |
| MoE | 384 routed experts per layer, top-8, 2,304 intermediate channels, no shared expert |
| Expert tensors | `ffn_gate_up_exps.weight` [4608, 4608, 384], `ffn_down_exps.weight` [2304, 4608, 384], mixed IQ2/IQ3/IQ4 |
| Embedding and LM head | [4608, 201024], exposed vocabulary 200058 |

`GGUFFile::load_header` collects the split tensors.
`detect_model_family()` identifies the Inkling family.
`resolve_family_ops()` uses graph-owned state and
`full_graph_model()` selects the registered Inkling adapter.
`configure_inkling2()` validates the exact architecture and physical tensor
shapes. The planner and builder use the same expert placement.

## Reference and operation map

The supplied repository is `/home/ray/github/unslothai/llama.cpp`. The reference
is commit `7b2356da0b80e133c46e5b42ade0cb4c13c2467f`,
`src/models/inkling2.cpp`, the same source revision used by the Mini reference.
Its `llama_model_inkling2::graph` implements Small's exact architecture.
The local llama.cpp master `b5981a2d0` lacks this model and the newer
`origin/inkling2-loop-offload` snapshot changes clipping and reorders the
depth mix. The pinned revision preserves the baseline already used by the
shared ZeroMoE layer. See [Inkling 2 Loop onboarding](inkling2-loop.md)
for the shared operation map and Mini's trace history.

| llama.cpp stage | ZeroMoE boundary and Small geometry |
| --- | --- |
| `build_inputs` | `token_input` applies the weighted FP32 RMS norm (epsilon 1e-6) to FP32 embedding rows [4608, tokens]. `position_scale` uses floor 128000 and alpha 0.1. |
| `graph`, `mix` | `build_loop_stack` visits physical layers 0 through 47 once. Depth mixing uses RMS-normalized FP32 blocks, softmax scaled by 1/sqrt(4608), and one SWA or three full-attention queries. Block size is six. |
| `build_layer`, `clip`, `convolve` | `inkling2::layer` keeps the reference order of input mixes, weighted RMS norms, Q/K/V projection, K/V causal convolution, clipping and scaling. Q uses [128, 48, tokens], K/V use [128, 8, tokens]. Q and relative clip thresholds are 22.6274166 and 8, with 1e-6 added to their row norms. Full-attention K/V add input-derived convolution taps. |
| `build_attn` | `inkling2::attention` writes the per-slot F16 K/V state, projects the relative bias table, subtracts the projected sink, and applies the causal/SWA mask. QK scaling is 1/sqrt(128). The attention output passes through the sigmoid gate, output projection, short convolution, and the reference depth-block residual update. |
| `build_moe_ffn` | `inkling2::moe` takes FP32 normed input, applies an FP32 router and sigmoid, adds selection bias for top-k, and normalizes the selected unbiased scores with epsilon 1e-20 and scale 8. Packed gate/up feeds SiTU with beta 4 and linear beta 25, then down projection, weighted top-k sum, convolution and residual. |
| `build_output` | Final depth mix, weighted RMS norm (epsilon 1e-6), padded LM head, softcap 30, then vocabulary crop. |

## Supported runtime profiles

Small uses the registered `inkling2` full-graph adapter. The default profile
uses the CPU-mapped expert path with dense weights, attention, routing, and
recurrent state on the configured CUDA device. Static expert residency is
available by setting the config key `inkling_expert_placement` to a placement TSV.
When the map assigns experts to both devices, exactly two CUDA devices must be
visible; the configured primary device owns dense work, and the secondary owns
its listed expert slices. The planner accounts for both devices independently
and rejects unsupported tensor types, placement rows, or insufficient VRAM
before weight upload. Graph build/run errors are fatal; there is no layered
fallback for this adapter.

The first-version dual-GPU map and benchmark were measured on the five-shard
IQ2_XXS model using an RTX 3090 and RTX 2080 Ti. The map placed 1,585 experts
(15.80 GB payload) on the 3090 and 1,103 (10.80 GB) on the 2080 Ti. This map was
profiled from a repeated synthetic token pattern and is a reproducible
benchmark fixture, not a general-purpose routing policy. Use a map built from
the intended workload before treating its residency or throughput as typical.
The map, profiling inputs, and generator are preserved in
`build_mtp_results/2026-11-30-inkling-small-speed-target/hot-route-placement/`.
The repo config remains independent of that host-specific placement file:
`configs/inkling2-small.toml`.

The resident CUDA projections use the CPU-reference Q8_K quantization and dot
order from GGML patch 0034. The planner accepts only IQ2_XXS, IQ3_XXS, IQ2_S,
and IQ4_XS expert projections for this path and verifies that the loaded GGML
build provides the marked operation. Other expert formats are rejected before
large allocation. Patch 0035 supplies the few-column CUDA MMQ implementation
needed by the target GGUF's small decode batches.

## Numerical parity evidence

The exact current ZeroMoE binary used for the matched benchmark
(`88416e133eeba31e06d3ae83305161e206f8110407a4842f46c61539fafe3218`) was also
used for teacher-forced parity with the same dual-GPU placement TSV. At context
256, the short prompt and three teacher-forced frames matched llama.cpp at all
captured boundaries: 2,019 tensor metrics had relative RMS and maximum
absolute error zero; all 144 router-ID comparisons had zero mismatches; all
three logits frames were bitwise equal. The per-layer trace includes the
pre-MoE hidden states, router logits/probabilities, selected IDs/weights,
FFN/layer outputs, and convolution state. Evidence is in
`build_mtp_results/2026-11-30-inkling-small-speed-target/mapped-parity-1024-map-short-host-gpu/`.

The matched speed run replayed the same 1,024 prompt IDs and forced decode
stream through both runtimes; that run measures performance and graph policy,
not logits parity. Its exact inputs and logs are under
`build_mtp_results/2026-11-30-inkling-small-speed-target/matched-benchmark-dual-gpu/fixed-context-no-fit/`.

## Performance acceptance

The user-set targets are decode >=10 tok/s and prefill >=20 tok/s, alongside
the repo's >=90% matched llama.cpp steady decode requirement. The fixed-context
comparison used a 1,024-token repeated synthetic prompt, 32 decode intervals,
context 1,280, 16 CPU threads, batch/ubatch 1,024, and both GPUs:

| Boundary | ZeroMoE | llama.cpp | Gate |
| --- | ---: | ---: | --- |
| Full-graph steady decode | 13.01 tok/s | 5.833 tok/s | 2.230x; passes >=0.90x and >=10 tok/s |
| Prefill | 50.52 tok/s median (50.34–50.70) | 22.723 tok/s mean (16.55, 25.80, 25.82) | ZeroMoE passes >=20 tok/s; one reference trial is below it |
| End to end, prompt + 32 decode intervals | 46.58 tok/s median | 23.496 tok/s | same active prompt/decode work |

The graph gate passed with 128 graph decode runs, full-graph prefill, zero
layered one-token forwards, and zero legacy per-expert dispatches. The
performance gate passed with `--minimum-tps 10`. Prefill graph construction
was logged at 0.884–0.950 ms. Decode graph setup isn't exposed separately by
the current stats (`decode_setup_ms` is null); TTFT minus prefill was 18.6–
23.1 ms, and graph retire/build log timestamps span about 30 ms. Do not treat
these setup estimates as an upload-only measurement.

The reference is llama.cpp commit
`7b2356da0b80e133c46e5b42ade0cb4c13c2467f` from the supplied repository
`/home/ray/github/unslothai/llama.cpp`; the current `b5981a2d` tree lacked Small
support. Both builds use GGML base `8baabd53b77d1c48c6ef8d3b620436292f3f6231`.
The reference includes a loader-only lazy-expert paging patch and a fixed-token
benchmark-input patch. ZeroMoE places profiled experts on GPUs while the
reference keeps all 48 MoE layers on CPU/mmap, so the throughput ratio measures
these runtime placement strategies, not kernel-identical implementations.
Reference prefill varied across its three samples; retain those samples with
any quoted comparison.

## DSpark MTP (draft checkpoint)

The official Small draft is the BF16 safetensors checkpoint
`/llm/models/inklink-small-mtp.safesensors` (5-layer block + Markov head, block
size 8). It is opt-in and does not change the target graph.

The root-level config key `spec_draft_model = "<path>"` (a .safetensors file; earlier `inkling_draft_checkpoint`) enables **exact sequential
draft-follow**: every emitted token is the one-token target argmax, so the
output is identical to plain decoding. It applies to Inkling-2-Small at
temperature 0 without repetition penalty or prompt-cache reuse, and costs the
draft only (measured 3-5% warm overhead). Each drafted block has up to 7
proposals, one block every 12 tokens. The draft and its folded Markov
correction are preloaded during prefill setup, and the memory plan reserves
4 GiB for them when the key is set.

`inkling_expert_placement = "<path to TSV>"` selects the static resident-expert
map (see "Supported runtime profiles"); the workload map improves plain decode
1.27-1.34x (the balanced map covers 57%, a larger plain-only map about 65%).

Measured limits on the recorded host: exact draft-follow is about 3-5% slower
than plain. A batched verifier was also built and measured: it was slower and
could change the output, because an 8-row verify selects 64 unique experts per
layer, so expert weights do not amortize, 39-43% of routes are cold (CPU), and
its K/V and convolution state differ from the one-token graph at near-tie
routing.

2026-12-05 cleanup: the batched verifier was removed, together with every
`ZEROMOE_INKLING_*` environment variable and `ZEROMOE_GENERATED_TOKEN_DIR`.
The two keys above replace `ZEROMOE_INKLING_DRAFT_CHECKPOINT` and
`ZEROMOE_INKLING_EXPERT_PLACEMENT`; the old variables are ignored. The removed
code is in git history at `d3f0b4fd`. Checked after the change on
Inkling-2-Mini IQ4_XS, RTX 3090: 128/128 tokens and decode logit hashes equal
to the previous binary, and both keys reach the engine. **Small itself was not
re-run** (its model files are incomplete on that host), so the draft-follow
loop and expert placement are not re-validated.

## Validation scope and artifacts

Validated scope: this exact `inkling2` split IQ2_XXS GGUF, text generation,
full-graph execution, the recorded RTX 3090 + RTX 2080 Ti host, and tested
contexts 256 (parity) and 1,280 (performance). The 2,048-context config smoke
and the single-GPU CPU-mapped profile are separate evidence. Other quants,
GPU pairs, context paths, and multimodal use are not covered by these results.

The committed parity milestone is `e686797f`; the few-column MMQ source fix is
`fbf172ef`. The matched run's ZeroMoE provenance passed for source base
`fbf172ef7876359ce81c132209bdbc3004e2d2cc`, GGML patch manifest
`de43e8d9638bd96fc5704cf2ebf8dbfb144b2f75c7f81f802617796aabb7885f`, CUDA
13.4.92, driver 620.70.06, GCC 16.2.1, and native `sm_75`/`sm_86`. The full
commands, TOML, prompt/token hashes, build manifests, raw logs, graph and
performance gates, reference binary hashes, and local reference patches are
in the persistent run directories listed above.
