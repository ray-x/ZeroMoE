# DSpark (DFlash) speculative-decoding draft for DeepSeek-V4.1 Flash: design and plan

> Integration status (2026-11-16): historical design and study record. The
> measured T(2), T(4), and T(6) passes all lost to plain decode even with a
> free draft. The experimental batch executor, its runtime switches, and
> batch-only kernels are excluded from master. Offline study tools remain
> available for analysis; the estimates below are historical, not accepted
> performance results. Single-token scheduler and device-context improvements
> are retained without a new runtime flag.


> Feasibility re-check (2026-11-21, plain decode now 31.1 tok/s at `903db66`): verify-pass expert misses from the
> logged decode routes (`build_mtp_results/2026-11-19-dsv41-single-host-decode/routelog/`) against the decode pin set:
> block 1/3/5 -> 240/530/767 distinct experts, 11.7/33.6/54.8 misses per pass (22.4/64.6/105.7 if the draft's 7.2 GB
> of experts take VRAM from the pins). At 0.67 ms per miss over PCIe Gen3 x16 the block-5 verify spends ~37 ms on
> uploads alone; with the offline acceptance (2.25 tokens/step at block 3, 2.73 at block 5) the best case with a free,
> off-GPU draft is ~35-39 tok/s, and ~28 tok/s with the draft on the GPU. A >40 tok/s DSpark decode is not reachable
> on the 3090 + 5060 Ti with this GGUF; it needs more VRAM (fewer misses) or a faster host link.

Status (2026-11-08): WP1 config parser and tensor-topology validator implemented and tested on the real file (`models/deepseek/dspark_config.hpp`, test `ZEROMOE_TEST_ONLY_DSPARK_CONFIG=1 build_dsv41_retry16/zeromoe_tests`); WP2 decode taps implemented (below); WP3-7 not started. Decision recorded: the draft runs on the GPU and the target's expert pins are shrunk by ~590 slots (~9 GB) to make room. File inspected:
`~/vllm-workspace/DeepSeek-V41-Flash/dspark-DeepSeek-V4.1-Flash-1017-BF16.gguf` (8,506,281,280 bytes, GGUF v3, 78 tensors, 57 KV).
Reference implementation: `~/Projects/llama.cpp` at the pinned commit `8baabd53`, `src/models/dflash.cpp`
(`llama_model_dflash::graph_dsv4`, `build_dspark_markov_head`), arch id `LLM_ARCH_DFLASH` ("dflash").

## What the file is

A **draft model** for speculative decoding of DeepSeek-V4.1 Flash, not a standalone LLM.
`general.architecture = dflash`; in llama.cpp's words "DSpark = DFlash + a semi-autoregressive Markov head and Confidence head",
with a DeepSeek-V4 backbone.

| Item | Value |
|---|---|
| Stages | 3 full DSV4 blocks (`dflash.block_count = 3`), no compressed attention (`compress_ratios = [0,0,0]`), sliding window 128 |
| Width | `embedding_length 5120`, 64 heads, 1 KV head, key/value length 512 (rope 64, base 10000), q_lora 1280, output groups 8 / lora rank 1024 |
| Hyper-connections | `count 4`, sinkhorn 20, eps 1e-6, `single_pass = True` (tensors `hc_attn_*`, `hc_ffn_*` per block) |
| MoE | 128 experts, top-3, 1 shared expert, expert FFN 2304, gating func 4 (sqrt-softplus), weights scale 1.5, normalized, swiglu clamp 10 |
| Draft block | `dflash.block_size = 5`, `sample_from_anchor = True` (slot 0 is predicted too), `has_confidence_head = True` |
| Target taps | `dflash.target_layers = [37, 38, 39]`: hidden states of those target layers feed the draft |
| Extra tensors | `fc.weight (15360 -> 5120)`, `enc.output_norm.weight`, `markov_w1/w2.weight (256 x 129280)`, `conf_proj.weight (5376 x 1)`, `output_norm.weight` |
| Not in the file | token embedding and LM head (taken from the **target** model); **`hc_head_fn/scale/base`**: llama.cpp's `graph_dsv4` calls `build_hc_head(inpL, model.hc_head_fn, model.hc_head_scale, model.hc_head_base)` and `build_hc_head` has no null handling, yet this 78-tensor file has none of them. Open question: the final 4-stream collapse probably reuses the **target's** `hc_head_*` tensors (the draft also shares the target's embedding and LM head); confirm against the target GGUF's `output_hc_*`/`hc_head_*` names before WP4 |
| Types | 9 expert tensors MXFP4 (type 39, ~7.2 GB), 27 BF16 matrices (type 30), 42 F32 vectors |

Per-block size: experts 3 x 802 MB, BF16 attention + shared expert ~140 MB. Total draft VRAM if fully resident: **~8.5 GB**.

## Algorithm (from the reference graph)

1. **Encoder / KV injection (per accepted position).** Take the target's hidden states at layers 37, 38, 39, concatenate
   (3 x 5120 = 15360), `fc` to 5120, RMS norm (`enc.output_norm`). For each draft stage: `wkv` (attn_kv) then kv norm, rope on the
   trailing 64 dims, and write the K (K == V) into that stage's sliding-window ring cache (128 positions). This gives the
   draft cheap, target-conditioned context for every committed token.
2. **Draft block.** Input is a block of `block_size = 5` tokens (the last committed token as anchor plus mask/noise slots). Embed with
   the **target's** `tok_embd`, replicate x4 for hyper-connections, run the 3 stages (HC pre, attention over the ring plus the block,
   HC post, HC pre, MoE top-3 + shared expert, HC post), collapse (`hc_head`), `output_norm`, **target LM head** -> logits.
3. **Markov head.** For block positions i = 0..4, bias the base logits with `markov_w2 . markov_w1[prev_token]` where `prev` is the argmax of
   the previous biased column (greedy chain; rank 256). This is the "semi-autoregressive" part.
4. **Confidence head.** `sigmoid(conf_proj . [pre-norm hidden(i); markov_w1[prev(i)]] + b)` per position: predicted acceptance probability,
   used to decide how many drafted tokens to verify.
5. **Verify** with the target in one batched forward over the drafted tokens; accept the longest matching prefix (greedy) plus the target's
   own next token; feed the newly committed positions' target features back to step 1.

## What ZeroMoE has and lacks

Has: the DeepSeek-V4.1 graph blocks (HC pre/post/head, MLA attention, sqrt-softplus router, cache-backed MoE), MXFP4 GPU matvec
(`launch_mxfp4_matmul`), BF16 matched-cuBLAS path, `ZEROMOE_TEACHER_FORCE_TOKEN_FILE`, a Qwen4Exp MTP pipeline for reference
(`~/Projects/ZeroMoE-handoff/qwen4exp-mtp-current.md`), GGUF split loader.
Lacks: the `dflash` architecture adapter, target-hidden-state taps at layers 37-39, the draft graph (non-causal block attention over a
128-position ring + the block), the Markov/confidence heads, and above all **multi-token verification with state rollback** in the
DeepSeek target path.

## Work packages (in dependency order)

| WP | Content | Size | Main risk |
|---|---|---|---|
| 0 | Reference capture: run the pinned llama.cpp with a `deepseek4`-capable target? Not possible: pinned llama.cpp loads `deepseek4`, our main GGUF is `deepseek41` (see handoff). So the draft cannot be validated end to end against llama.cpp; validate stage-by-stage against the CPU ZeroMoE reference and against `dflash.cpp` by reading. | small | no external oracle |
| 1 | `dflash` adapter: register arch, parse KV, validate topology and tensor shapes/types, load tensors (MXFP4 experts, BF16 matrices). Unit test on the real file (shapes, types, `hc_head_*` question). | small-medium | tensor naming (`enc.*`, `fc`, `markov_*`, `conf_proj`) |
| 2 | Target taps (definition confirmed from llama.cpp, `deepseek4.cpp` ~1238 and `common/speculative.cpp` ~1133/1230): for each id in `target_layers` (37, 38, 39) take the residual stream **entering** that target layer (`llama_set_embeddings_layer_inp`), reduced by `build_hc_mean`: the arithmetic mean over the 4 hyper-connection streams, shape `[n_embd]` per token (`x[:, 0..hc-1]` summed then scaled by 1/hc). Concatenate the three means per token (3 x n_embd = 15360) in `target_layers` order as the input of `fc`. In ZeroMoE this is the `res` tensor at the top of `build_layer(res, l)` in `ggml_deepseek_v41_graph_decode.cpp` (decode) and the equivalent in the prefill graph (`ggml_deepseek_v41_graph.cpp`); export for every position (prefill: all tokens; decode/verify: per step). | medium | graph output plumbing in prefill + decode nodes; must not change target numerics; adds 3 small GPU reductions per step |
| 3 | Draft encoder + ring KV: `fc` (BF16 15360 -> 5120) + `enc.output_norm` RMS norm + per-stage `attn_kv` (5120 -> 512) + `attn_kv_a_norm` + rope on the trailing 64 dims + write K (K == V) into the stage's 128-position ring, device resident. Rope is **plain, interleaved pairs** (llama.cpp `LLAMA_ROPE_TYPE_NORM` for the DSV4 draft; `ggml_rope_ext` with ext_factor 0, freq_scale 1, base `dflash.rope.freq_base` = 10000), applied at the committed token's position; the existing `rope_yarn_inplace` with ext_factor 0 is the matching host routine. | medium | rope offsets / ring indexing; no external oracle, so test against an independent float64 reimplementation and the structural invariants |
| 4 | Draft block forward: 3 DSV4 stages on the existing blocks; MoE with 128 x 3 MXFP4 experts; attention over ring plus the 5 block tokens (check the block mask in `dflash.cpp`/`build_attention`). | large | expert residency (below), HC `single_pass` semantics |
| 5 | Markov + confidence heads, target LM head reuse; unit tests of the chain vs a float64 reference. | small-medium | vocab 129280 x rank 256 matmuls |
| 6 | Speculative loop + **batched verify** in the target: S = 1 + drafted tokens at pos_base > 0 through the full-graph path (cache-backed MoE for S > 1, attention for S > 1 with existing KV), then commit/rollback of the DeepSeek state: SWA window slots, compressed-attention pending accumulators and indexer keys (host `Dsv41CompressedLayerState`), GPU mirrors (`dsv41_head_attention_invalidate` granularity), Engram row cache. | very large | state rollback correctness; verify cost with S=5 (up to 30 distinct experts per layer vs 6 now) |
| 7 | Acceptance policy using the confidence head, metrics (acceptance length, tokens/step), A/B vs plain decode with identical tokens; bit-exact check that spec-decode output equals plain greedy output. | medium | greedy-equality must hold exactly |

## Open decisions (need the user)

1. **Where do the draft's 3 x 128 experts live?** They are ~7.2 GB (MXFP4) and the 3090 + 5060 Ti pools are fully used by target pins
   (3,566 resident slots + dynamic reserve). Options: (a) shrink target pins by ~590 slots (~9 GB) and keep the draft fully on the GPU
   (costs target decode hit rate); (b) keep the draft experts in DDR and run its MoE on the CPU (3 layers x top-3 x MXFP4; needs an MXFP4 CPU
   kernel; DDR is also full: 101 GB used of 118.6 GB cap); (c) put the draft on the 5060 Ti only and give up that many target pins there.
2. **Scope and success bar.** Expected gain is workload dependent: decode is 76 ms/token now; a spec step costs draft (~3 DSV4 layers + heads) plus a
   batched verify that touches several times more experts than a single token. Needs a measured acceptance length before it can promise a speed-up.
   Suggested bar: bit-identical greedy output to plain decode, and a measured end-to-end tokens/s gain on the 959+64 workload.
3. **Validation reference.** llama.cpp cannot load our target (`deepseek41` vs `deepseek4`), so the greedy-equality check against plain ZeroMoE decode
   is the primary correctness oracle.


## Implementation log

- **WP1 + WP2 (decode side), 2026-11-08.** New config key `dspark_model_path` (EngineConfig). At load (`core/engine_runner_model.cpp`) the draft header is read, `parse_config` and `validate_tensors` run, and the draft width and `target_layers` are checked against the target GGUF metadata (`deepseek41.embedding_length`, `deepseek41.block_count`; `architecture_config` is not populated yet at that point). The decode graph (`ggml_deepseek_v41_graph_decode.cpp`, `DsvHcPlan::build_layer`) adds, for each target layer in `target_layers`, a GPU node that averages the HC streams of the residual entering that layer (`sum / HC`, same as llama.cpp `build_hc_mean`), and after each decoded token copies the three vectors into `StreamingEngine::dspark_features` (`3 x n_embd`, in `target_layers` order) with `dspark_features_pos`. First-token log: `[DSPARK] feature tap layer=37 pos=959 l2=164.5 finite=1` (layers 38: 179.2, 39: 191.1). Run `build_mtp_results/2026-11-08-dspark-taps-v107/` (source bf7976b, 3 requests): decode 13.06 / 13.26 / 13.17 tok/s and prefill 92.5 / 94.5 / 94.4 tok/s, i.e. no measurable cost versus v104 (13.05 / 13.22 / 13.19; 91.6 / 94.2 / 94.3); graph checker PASS. Not yet done: the prefill-side taps (all prompt positions), and any consumer of the features.
- Note: this config parser does not accept TOML single-quoted literal strings; use double quotes for paths.

## Second draft file: Lucebox-DSpark-draft-Q2K-Q4K (2026-11-08)

`~/vllm-workspace/DeepSeek-V41-Flash/Lucebox-DSpark-draft-Q2K-Q4K.dflash.sp.gguf`, 4,928,288,512 bytes (vs 8,506,281,280 for the BF16 draft: 58%). Same `dflash` architecture, same hyper-parameters (3 stages, width 5120, 128 experts top-3 + shared, block_size 5, target layers 37/38/39, Markov rank 256, vocab 129,280, 78 tensors), validated by the same loader (`ZEROMOE_TEST_ONLY_DSPARK_CONFIG=1 ZEROMOE_TEST_DSPARK_GGUF=<path>`).

| | BF16 draft | Lucebox draft |
|---|---|---|
| Experts (gate/up/down x 3 stages) | MXFP4 (type 39), ~7.2 GB | **Q2_K (type 10)**, ~4.5 GB |
| Dense matrices (attention, shared expert, `fc`) | BF16 (type 30) | **Q4_K (type 12)** |
| HC `fn`, `markov_w1/w2`, `conf_proj` | F32 / BF16 | **F16 (type 1)** |
| Router, norms, sinks, biases | F32 | F32 |
| Extra keys | none | `dflash.rope.scaling.type=yarn`, factor 16, original context 65,536, beta_fast 32, beta_slow 1; `dflash.dsv41_semantics=true`; indexer keys (head_count 32, key_length 128, top_k 512; unused, `compress_ratios=[0,0,0]`); `hash_layer_count 0`; `compress_rope_freq_base 160000` |
| Missing keys | - | `sample_from_anchor` (reference default: true), `has_confidence_head` (present iff `conf_proj.weight` exists) |

Consequences:
- **Memory.** About 4.9 GB instead of 8.5 GB: roughly 400 target expert pins to give up instead of roughly 690 (one expert slot is ~12.3 MB), so a smaller hit on the target's decode.
- **Kernels.** Q2_K and Q4_K dense/expert matvecs already exist in ZeroMoE (`kquant_matmul.cu`, Q5_K lane8 pattern, `launch_q2_K_*`, `launch_q4_K_matmul`); the BF16 draft would additionally need MXFP4 expert matvec and BF16 attention matvecs. The Lucebox draft is the cheaper one to run.
- **Rope.** This draft declares YaRN scaling (factor 16, original context 65,536), unlike the BF16 draft's plain rope; the encoder's K rope (WP3) must use `rope_yarn_inplace` with the YaRN parameters and the DSV4 `attn_factor`/mscale convention of the target, not ext_factor 0. Confirm against llama.cpp `dflash.cpp` before WP3.
- **Quality.** A Q2_K-expert / Q4_K-dense draft will be less accurate than the BF16 one; the acceptance study decides whether the smaller size costs more in acceptance length than it gains in speed.
- **Performance so far.** There is no speculative loop yet, so neither draft has a speed number. The only measurable effect today is the load check and the target feature taps, which cost nothing (v107).

## Offline acceptance study (2026-11-08) and the V4.1 reference

Tool: `tools/dspark_study/` (torch port of the draft; `study.py` replays a recorded target feature dump from the engine's `--dspark-dump`, greedy; `variants.py` probes alignment variants). Reference for V4.1 drafts: **upstream llama.cpp (ggml-org master, `src/models/dflash.cpp` `graph_dsv41` and `src/models/deepseek41.cpp`)**. The pinned `8baabd53` predates V4.1 (it needs `output_hc_*` tensors the drafts lack and has no `hyper_connection.single_pass`), so do not use it for these drafts; fetch upstream with `GIT_SSL_CAINFO=/etc/ssl/certs/ca-certificates.crt git fetch https://github.com/ggml-org/llama.cpp master` (the environment points the CA variables at a macOS bundle). vllm has a second implementation: `/home/ray/vllm/vllm/models/deepseek_v4/nvidia/dspark.py` (non-causal block via top-k indices), heads in `vllm/model_executor/models/qwen3_dspark.py`, recipe `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` (5 tokens per round, probabilistic draft sampling, block rejection sampling, adaptive verification).

Semantics of a V4.1 draft (selected by `dflash.hyper_connection.single_pass`; `dflash.dsv41_semantics` is informational):
- single-pass mHC: each stage computes its mixes from the current streams; the attention input uses the previous stage's FFN pre-gate (stage 0: copy 0 of the streams), the FFN input uses the attention gate, the final collapse uses the last FFN gate; no `hc_head`.
- **no per-head q RMS norm** (the V4 attention has one; applying it to a V4.1 draft was the bug behind the first, wrong "poor drafts" finding).
- ratio-0 layers use plain rope at theta 10000 even though the Lucebox GGUF declares YaRN keys (YaRN applies only to compressed layers).
- the whole block shares the sliding-window row of its first query (the anchor); block keys are all visible (non-causal).
- the encoder is `fc` + norm, then per stage `wkv` + `kv_norm` + rope into the ring; taps are the layer *input* reduced by the mean over the 4 streams (`build_hc_mean`), matching ZeroMoE's taps.

Measured (60 steps, record v108 dump, stride 6, ZeroMoE IQ1_M/IQ2_XXS V4.1 target features, greedy, block 5; `build_mtp_results/2026-11-08-dspark-record-v108/dspark_dump.bin`):

| draft | mean accepted of 5 | tokens per verify step | per-position match | confidence >= 0.9 |
|---|---|---|---|---|
| before the fix (both) | 0.35-0.38 | 1.35-1.38 | 0.32/0.07/0.08/0.05/0.03 | none |
| Lucebox Q2_K/Q4_K | 1.73 | 2.73 | 0.75/0.47/0.43/0.22/0.20 | 12% of steps at 94% |
| BF16 | 1.82 | 2.82 | 0.75/0.48/0.47/0.28/0.25 | 14% of steps at 95% |

The quantised Lucebox draft costs about 0.08 accepted tokens per step. One prompt, 60 steps: treat as indicative. These are draft-quality numbers, not engine speedups. Open decision for the speculation loop: the cost of a 5-token verify pass on the CPU-expert-bound target against 2.7 committed tokens per step, and whether to gate verification on the confidence head (vllm adaptive verification).

## Verify-cost probe (v112, 2026-11-08): the existing S>1 path cannot be the verifier

Run `build_mtp_results/2026-11-08-verify-cost-v112` (binary source 94d05f5, config = v104, nine short chat requests, 4 generated tokens each; the first two attempts were stopped by the memory guard during model load, the third ran). Engine `prefill_ms` for a short prompt (warm repeats): 9 tokens 823 ms, 12 tokens 990 ms, 23 tokens 1,360 ms, 44 tokens 1,815 ms, 89 tokens 2,390 ms, 170 tokens 2,970 ms, 332 tokens 4,036 ms (the first request of each size is 1.5-6 s slower: graph build). The cost is mostly fixed per pass (about 0.65 s at a handful of tokens, from per-layer expert staging and the CPU lane) and grows about 10 ms per extra token. Plain decode steps are about 77 ms (13 tok/s).

Consequence: a 5-token verify through the prefill graph costs about 0.8-1.0 s, roughly 10-13 plain decode steps, against 2.7 tokens committed per step. Speculation through that path would be several times slower than plain decode. The verifier has to be a decode-graph pass with S = 5 (resident pins and the CPU lane for misses), not the prefill path.

Back-of-envelope for that pass (not measured): decode routes miss about 4.8% of the time (22% of layer-steps see a miss, about 30 ms per token in the v63 profile). A 5-token block touches up to 30 routes per layer, so about 1.4 expected misses per layer instead of 0.3; at about 2.2 ms per CPU-lane expert that adds roughly 100 ms per step, putting an S = 5 step near 180 ms. At 2.73 committed tokens per step that is 1.17x plain decode before the draft's own cost (about 40 ms per round on a free GPU in the offline study at 0.04 s per step is not representative; the engine draft would need the pins it displaces). With confidence-gated verification (vllm adaptive verification; confidence >= 0.7 keeps about a third of the slots at 80% match) the verified block shrinks and the miss cost with it, but fewer tokens commit. Expected best case is therefore in the 10-25% range, not the 2.7x the acceptance table suggests, and it depends on a batched decode pass with state rollback that does not exist yet.

## T(5)/T(1) from recorded routes (2026-11-08): speculation breaks even at best

Method (`tools/dspark_study/verify_cost_model.py`): replay the 126 recorded decode steps of the v76 route log against a resident set of the 3,566 hottest (layer, expert) pairs of the decode usage file. That set reproduces the measured miss behaviour (4.5% of routes and 23% of layer-steps miss, against the measured 4.8% and 22%). CPU-lane work scales with distinct missed experts, so count them for a 5-token block against one token.

Result: 10.9 missed experts per token (9.0 layers with a miss). Consecutive tokens miss different experts: deduplication inside a block saves only 1-2%, so a block of 2/3/4/5/6 tokens has 1.96/2.88/3.81/4.75/5.68 times the misses of one token (27 of 40 layers see a miss at block 5, against 9 at one token).

Model: T(1) = 77 ms = 59 ms base + 18 ms miss share (the v63 profile put misses at about 24% of a token). T(5) = 59 b + 18 r c, with r = 4.75, b the growth of the non-miss base for five tokens, c the per-expert multi-token cost:

| b | c | T(5) | T(5)/T(1) |
|---|---|---|---|
| 1.0 | 1.0 | 144 ms | 1.88 |
| 1.3 | 1.0 | 162 ms | 2.11 |
| 1.3 | 1.3 | 188 ms | 2.44 |
| 1.6 | 1.3 | 205 ms | 2.67 |
| 2.0 | 1.3 | 229 ms | 2.97 |

Against 2.73 tokens committed per cycle (Lucebox, offline acceptance), and a draft round of about 40 ms (the torch study ran 0.04 s per step on a free 3090), a cycle costs 184-270 ms for 2.73 tokens: 10.1-14.8 tok/s against 13.0 plain, i.e. -22% to +14%, central estimate about 0%. Two things make it worse than this table: the draft needs about 4.9 GB (about 400 resident slots, which raises the miss rate from 4.5% to about 6.6% and the miss share by about 45%), and a rejection (about 85% of cycles at 1.73 mean accepted of 5) needs either per-token state snapshots or a replay pass of about T(2.7).

Verdict: on this placement the verify pass is dominated by CPU-lane expert misses that do not deduplicate, the same shape as the Qwen4Exp CPU-resident recipe in `docs/design/mtp-graph-generic.md`. Do not build the S=5 decode graph and the speculation loop unless the miss rate falls first (more VRAM, or a hotter pin set) or the experts the draft needs fit without displacing pins. This is a model on recorded routes, not a measurement of an S=5 pass; the unknowns are b and c, and the open question of whether V4.1's cross-token HC carry (`hc_pending_pre_mix`, seeded e0 in prefill but carried between decode steps) allows a parallel S>1 decode pass to match sequential decode at all.

## Confidence-scheduled verification, simulated (2026-11-08)

The first estimate above verified a fixed block. DSpark's actual claim (paper, vllm "adaptive verification") is to verify only the leading drafts whose confidence clears a threshold. `tools/dspark_study/schedule_sim.py` combines `study.py --steps-out` (200 steps, stride 3, Lucebox draft: mean accepted prefix 1.97, 2.97 tokens per full cycle; per-position match 0.75/0.57/0.47/0.28/0.18; confidence >= 0.9 keeps 14% of slots at 96.5% match) with the route-replay miss ratios (1 / 1.96 / 2.88 / 3.81 / 4.75 / 5.68 for 1..6 tokens). A cycle verifies the anchor plus the leading drafts above the threshold and commits 1 + the accepted prefix within them; rollback is assumed free (per-token snapshots).

Simulated decode rate (tok/s; plain decode 13.0; `th` = confidence threshold, th 0 = verify every draft):

| scenario | th 0.0 | th 0.3 | th 0.5 | th 0.7 | th 0.9 |
|---|---|---|---|---|---|
| optimistic: base x1.0, per-expert cost x1.0, draft 25 ms, pins kept | 15.9 | 17.5 | **18.8** | 17.6 | 14.4 |
| central: base x1.3, x1.0, draft 40 ms, pins kept | 13.5 | 14.6 | **15.4** | 14.5 | 12.0 |
| central, pins lost (draft's 4.9 GB displaces ~400 slots: misses x1.45) | 11.2 | 12.3 | **13.4** | 12.9 | 11.0 |
| pessimistic: base x1.6, x1.3, draft 60 ms, pins lost | 8.5 | 9.4 | **10.3** | 10.1 | 8.9 |

So scheduling is worth +2 to +5 tok/s over verifying everything, and the best threshold is about 0.5. Against plain decode the range is -21% to +45%, central +18% if the draft's weights cost no pins and +3% if they do. The 57-85% production numbers (vs MTP-1, experts resident in HBM, shared across many users) correspond to a verify cost that is nearly flat in the block size; on this placement it is not, which is why the optimistic row is the only one near them. The three assumptions that decide the outcome and are not measured: the S=k+1 decode pass cost (b, c), the engine draft round time (the 40 ms is eager torch on a free 3090), and whether the draft can live somewhere that does not take target pins.

## v113 bench: the existing multi-token path is the wrong proxy (2026-11-08)

Experiment (temporary `ZEROMOE_DSV41_PREFILL_NO_STAGE=1`, reverted): run `zeromoe bench --bench-random-pp 8/16/32 --bench-random-tg 64` with prefill staging disabled, so every expert that is not VRAM-resident goes to the batched CPU lane, to get decode-like placement for a multi-token pass. The run needed `systemd-run --user --scope -p MemorySwapMax=0` to survive model preload on this host (`vm.swappiness` is 150; the three earlier launches were stopped by the memory guard).

Result: pp8 passes took 6,029 ms (first, graph build), 2,569, 2,976 and 2,785 ms for 8 tokens, against about 0.8 s for the same size with normal staging (v112) and 77 ms for a plain decode step. The pp16 request then crashed with `GGML_ASSERT(ids_to_sorted_host.size() == size_t(ne_get_rows))` in `ggml-cuda.cu:2183` (the masked-route `MUL_MAT_ID` path under heavy CPU-lane masking); the memory-guard stop that followed was the crash's aftermath.

Conclusion: the "prefill-batched" CPU lane dequantises whole experts to float before a dense dot, which costs far more per expert than the decode lane's grouped quantised dot, so this path says nothing about how a decode-style S = k+1 pass scales. T(k+1)/T(1) can only be measured on a real S>1 decode pass (decode-mode CPU lane extended to several tokens, with the per-(token, expert) dot cost scaling with token count whether or not experts repeat). The route-replay model (`verify_cost_model.py`, `schedule_sim.py`) therefore remains the only estimate: simulated decode change -21% to +45%, central +3% to +18%. Building the measurement means building most of the verifier; decide on that cost/benefit before starting it.

## Correction: measured CPU-lane share of a decode step (v109 decode log, 2026-11-08)

Summing the `[DSV41-CACHE-MOE-CPU] mode=decode` lines of the 63 decoded tokens of request 2 (v109, 83.6 ms warm mean under nsys): the exposed CPU-lane merge wait is **11.1 ms per token** (p50 9.4, max 43), the CPU worker time 15.8 ms, `route_ms` 3.5 ms, `upload_ms` 1.0 ms; 11.7 cold experts per token (the route replay predicts 10.9, within 7%) on 9.1 layers per token. The earlier cost model assumed an 18 ms miss share from the old v63 profile; the measured share is 11.1 ms (14% of a step). The rest of a step (about 66 ms) is the GPU graph, which is latency-bound (3090 kernels busy about 21% in decode; 281 splits per token), so its growth for a 5-token pass (`b`) is probably near 1.0-1.3, not 1.6-2.0.

Rerun of `schedule_sim.py` with the measured share (tok/s, plain 13.0, Lucebox draft, 200 steps; threshold 0.5 column is the best):

| scenario | th 0.0 | th 0.3 | th 0.5 | th 0.7 | th 0.9 |
|---|---|---|---|---|---|
| optimistic (b 1.0, c 1.0, draft 25 ms, pins kept) | 19.3 | 20.5 | **21.1** | 19.0 | 15.0 |
| central (b 1.3, c 1.0, draft 40 ms, pins kept) | 15.7 | 16.5 | **16.7** | 15.3 | 12.3 |
| central, pins lost (misses x1.45) | 13.7 | 14.6 | **15.2** | 14.1 | 11.6 |
| pessimistic (b 1.6, c 1.3, draft 60 ms, pins lost) | 10.4 | 11.2 | **11.6** | 11.1 | 9.4 |

So the central estimate is now +17% (pins lost) to +28% (pins kept) over plain decode, the range -11% to +62%. The earlier "central about 0% to +18%" used the stale miss share. The result still depends on three unmeasured inputs (the S = k+1 pass cost on the GPU graph, the engine draft round time, and where the draft's 4.9 GB lives); the new information is that the CPU lane is a smaller part of the step than assumed, which favours speculation.

## Drafter interface and the one tap mechanism (2026-11-27)

The speculation code no longer names DSpark outside `models/deepseek/dspark_*`:

- `models/spec/drafter.hpp`: `Drafter` (block_size, window, n_embd, n_taps, tap_layers, inject, reset, draft, keep_warm) and `DraftBlock`
  (tokens, confidence, ms). `dspark::Draft` implements it (`DraftResult` is an alias of `DraftBlock`).
- `models/spec/drafter_factory.hpp`: `make_drafter(DrafterSpec, err)`, the only place that picks a concrete drafter (`kind = "dspark"`).
  `core/cluster_range_net.cpp` holds `std::unique_ptr<spec::Drafter>` and never includes the DSpark header.
- `models/spec/taps.hpp`: `TapRequest` (target layers to tap, prefill window) and `Taps` (decode `[taps][n_embd]` at `decode_pos`; prefill
  `[rows][taps][n_embd]` from `prefill_pos0`). `engine.spec_tap_request` is set when a drafter's metadata is loaded (DSpark: its `target_layers` and
  `swa`); the DeepSeek-V4.1 prefill and decode graphs append the requested layers' HC means and fill `engine.spec_taps`. This replaces the
  `engine.dspark_features*` / `dspark_prefill_*` fields; there is one mechanism, a further drafter or family reuses it instead of adding another.
- The loop is `models/spec/pipeline.hpp` (model-neutral hooks). The config keys (`dspark_*`) are unchanged.
- Behaviour check: the two-host DSpark pipe (best recipe, 512 tokens) gives the identical token stream and hit/miss counts before and after.

