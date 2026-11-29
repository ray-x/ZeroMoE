# Inkling 2 Small onboarding

Status **validated on RTX 3090**. The target is text generation from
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

## Placement and gates

Small schedules the routed expert FFN on CPU, using read-only GGUF mappings
for its packed matrices. Dense layers, router, attention,
and state allocations remain on the RTX 3090. The 2080 Ti is outside this
initial profile. The model has 172 GiB of expert weights and the host has
125 GiB total RAM, so full expert pinning and preload are disabled. The
looped Mini keeps its existing all-device profile. Both use the graph-only
adapter. The intended llama.cpp comparison uses the same mapped CPU expert
placement, physical GPU, context, CPU threads and batch sizes.

- [x] Load the actual split GGUF and validate its topology.
- [x] Repeat the live memory plan and full-graph gate on the revised expert placement.
- [x] Compare teacher-forced pre-MoE states, routing, logits and convolution state.
- [x] Pass repeated matched decode at 90% or more of llama.cpp and retain provenance.

The first graph run used a 256-token context, two exact prompt tokens, two
teacher-forced decode steps, and eight CPU threads on the RTX 3090. The
planner reported 7,532,538,624 required and 25,012,338,688 available device
bytes. The checker passed with one graph prefill, two graph decode replays,
and zero layered forwards or legacy expert dispatches. The cold traced
request took about 0.76 s to map and upload graph weights, 11 ms to build
prefill, 10 ms to build decode, 44.39 s to execute prefill, and 26.67 s for
the two decode replays. These are instrumented bring-up timings.

Artifacts are under
`build_mtp_results/2026-11-29-inkling-small-graph/` in the
`feature/inkling2-small` worktree. The build manifest passed its check,
and records ZeroMoE base `a025cfd313648a63780e4c398809d858edacaad5`, the
worktree source digest, and GGML `8baabd53b77d1c48c6ef8d3b620436292f3f6231`
(0.27.0) with the applied ZeroMoE patch manifest. The CUDA build used
GCC 16.2.1, CUDA 13.4.92, driver 620.70.06, and native `sm_86`.

The initial graph placed SiTU on CUDA between CPU expert projections.
Against llama.cpp on the same tokens, layer 0 matched through the router
and differed at FFN output (relative RMS 0.00019654). Expert ID arrays
differed from layer 4 in prefill. The comparison also checks convolution
state and logits. See `comparison-linear.log`.

A CPU boundary replay fed the captured ZeroMoE layer-0 router input and
teacher IDs into the CPU FFN. Packed gate/up, SiTU, and down projection
matched the teacher bitwise for both prompt tokens. The revised adapter
places gate/up, SiTU, and down projection together on CPU and keeps
the weighted reduction on CUDA. This split passed full-graph prefill
and two decode replays with zero legacy dispatches, and the teacher-forced
comparison passed for all 48 layers across three frames. The three logit
frames matched bitwise. Final replay evidence is under the graph artifact
directory in `recheck-9uGHiRjS`.

The matched measurement uses one prompt token plus eight generated tokens,
a 256-token active context, eight CPU threads, and microbatch two. The
reference uses all dense layers on the same RTX 3090 and all 48 expert
layers in unpinned, memory-mapped CPU buffers, with repacking and host-op
offload disabled. ZeroMoE uses the same expert storage and keeps routing
and the final weighted reduction on CUDA. The reference internally pads
its short workload's requested context, so the performance checker reads
the real context from the verbose reference log.

The RTX 3090 runs passed with no layered forwards or legacy expert
dispatches. llama-bench measured 0.259527 tok/s on the combined workload
(six samples, 0.164–0.399 tok/s). The ZeroMoE gate measures graph execution
time. The separately timed request and startup rates are below.

| ZeroMoE trial | Graph decode tok/s | Ratio to llama-bench | Prefill tok/s | End-to-end tok/s | Graph weight map/upload | Graph build |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seed 1, first process | 0.334 | 1.289 | 0.21 | 0.33 | 2.276 s | 36 ms |
| Seed 1, repeat | 3.596 | 13.855 | 2.29 | 3.30 | 0.774 s | 11 ms |
| Seed 123 | 0.666 | 2.567 | 0.36 | 0.66 | 0.772 s | 10 ms |

The seed-1 repeat benefited from reusing the same expert access pattern in
the OS page cache. The ratios describe this storage-sensitive workload
and cache history. ZeroMoE and llama-bench use their own random token
streams. The separately captured teacher-forced runs used identical
token IDs. Both binaries use the pinned GGML base, native sm_86,
GCC 16.2.1, CUDA 13.4.92, and driver 620.70.06, with their recorded
project-specific patches. The two sets of build provenance, commands,
configs, raw samples, logs, and gate results are in
`build_mtp_results/2026-11-29-inkling-small-perf/`.

The published 2,048-token profile passed a text-mode smoke test with five
prompt tokens, one full-graph prefill, and two decode replays. The planner
estimated 7,950,920,448 required device bytes against 25,012,338,688 available.
The six Inkling component tests and four CUDA component tests passed.
Teacher-forced parity and throughput were measured at context 256.

The `runtime-zero/` and `runtime-reference/` directories in the performance
artifacts contain the measured executables and project-built libraries. Set
`LD_LIBRARY_PATH` to the corresponding directory to load its archived
libraries. The commands in the run scripts use the original build locations.

The full SHA-256 digests of the exact five shards are in
`build_mtp_results/2026-11-29-inkling-small-perf/model-shards.sha256`.
Their sizes, modification times, and header digests matched the pre-run
identity record after benchmarking.

## Static expert residency experiment

Set `ZEROMOE_INKLING_EXPERT_PLACEMENT` to the selected placement TSV
to enable the experiment. The TSV assigns physical layer/expert pairs
to the dense CUDA device (the RTX 3090) or the second visible device
(the RTX 2080 Ti). Use a build with native `sm_75` and `sm_86` for both.
The existing config can still put attention and state on the 3090.
The planner checks the GPU budgets independently, with 128 MiB per
resident device for allocation padding, route tables, and decode
workspace. Invalid or duplicate entries fail before allocating weights.

The candidate assigns approximately 14 GiB and 9 GiB of packed weights
and uses full GGML graph execution on both CUDA devices and the CPU.
Single-token steps remap the existing routed IDs to each tier and skip
routes the tier does not own. CUDA receives activations and returns
per-route outputs. The graph applies the original router weights and
top-k reduction order on the 3090. Batched prefill keeps the validated
CPU expert path. The experiment is opt-in pending parity and throughput.
The reported DeepSeek 20 tok/s plain decode is the performance reference
point for the optimization, with the matched llama.cpp gate retained.

The first 3090-only run uploaded 1,500 selected experts (15,024,890,880
payload bytes) and passed the full-graph runtime gate. The prefill frame
remained bitwise identical to the teacher. The resident decode path
failed parity at physical layer 6, with later routing changes. With
identical captured inputs and expert 227's weights, the layer-6 IQ2_XXS
gate/up projection on CUDA differed from CPU by 0.007572 relative RMS
and 0.01532 maximum absolute error. The CPU kernel quantizes activations
as Q8_K, while the CUDA MMVQ kernel uses Q8_1. The opt-in path remains
experimental. See `build_mtp_results/2026-11-29-inkling-small-residency/`
for the deployment list, profile, replay logs, and projection diagnostic.

The native `sm_75;sm_86` dual-GPU run in
`build_mtp_results/2026-11-29-inkling-small-residency/dual-xHlp2e/`
loaded 1,500 experts on the RTX 3090 and 1,013 on the RTX 2080 Ti.
Peak simultaneous usage sampled by nvidia-smi was 20,604 MiB and
9,446 MiB, for 29.35 GiB of 35 GiB (83.8%). Both device memory plans
fit, and the full-graph gate passed with one batched prefill, two
decode replays and zero legacy dispatches. Prefill logits matched
bitwise. Decode first differed at the layer-2 FFN and failed the
routing/state comparison. The default path with residency unset passed
the same replay bitwise. These residency runs are correctness diagnostics.

The first dual-GPU decode difference is isolated to physical layer 2,
expert 61, owned by the RTX 2080 Ti. The full graph and CPU baseline
have bitwise-identical inputs to this expert, and match the teacher's
router IDs and weights at that layer. A standalone replay of the same
weights and activations on either CUDA device gives 0.007181 relative
RMS error for the IQ2_XXS packed gate/up projection versus CPU and
0.020523 for the IQ3_XXS down projection versus CPU. The down test uses
a common activation computed from the CPU gate/up output, so its error
is independent of the gate/up mismatch. Both projections differ before
multi-GPU scheduling, PCIe transfer, or weighted expert reduction.
The replay source and log are under `layer2-parity/` in the residency
artifacts.

### Resident decode parity fix

GGML patch 0034 adds an opt-in CUDA expert projection that reproduces the
x86 CPU Q8_K quantization and eight-lane accumulation order for IQ2_XXS,
IQ3_XXS, IQ2_S, and IQ4_XS. The marked op executes on the GPU owning the
resident weights. The planner rejects selected weights outside those four
formats and rejects GGML builds that lack the marked operation. The
`layer2-parity/integrated-q8k.log` replay verifies bitwise CPU equality for
all four formats on both NVIDIA GPUs.

Using exact CUDA matmuls alone reduced the first observed FFN difference
to roughly 4.4e-7 relative RMS at layer 2, but later layers still diverged.
The graph now schedules the SiTU activation on CPU between the two
resident CUDA projections, which preserves the CPU reference math at the
quantization boundary. The original expert weights remain on their owning
GPUs, and the original route-weight and reduction order runs on the 3090.

Final binary evidence under `build_mtp_results/2026-11-29-inkling-small-residency/`:

- `dual-FqS6JW/` passed the full-fit graph gate and matched the pinned
  llama.cpp teacher bitwise across all compared tensors, all 144 routing
  comparisons, and the logits in all three frames.
- `long-CE6A9O/` used the 2,048-token profile, eight prompt tokens, and
  four teacher-forced decode steps. The CPU-mapped baseline and resident
  path matched bitwise across 1,685 recorded tensors and all five logit
  frames. The resident decode routed 217 selections to the RTX 3090,
  105 to the RTX 2080 Ti, and 1,214 to the CPU. Both runs passed the
  full-graph gate.
- Both runs used the same verified binary, `c96876b1f1b2`, with GGML
  base `8baabd53b77d`, patch manifest `1f173b5d0a10`, and native
  `sm_75` and `sm_86`. The Inkling spec, MoE, and stack tests also passed.

The resident path remains opt-in pending a matched throughput run. The
paired parity runs use trace capture and serve as correctness evidence.
