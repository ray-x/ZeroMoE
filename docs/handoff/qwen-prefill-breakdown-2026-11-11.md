# Qwen3.8-Flash-Next prefill breakdown (2026-11-11, HEAD d1eadc0)

Measured state after the ring one-split-lookahead change. 16K context,
15,639-token prompt, RTX 3090, ring + fused-HC prefill. Same-box Speedy
(commit `1c7a0b6`): 2,142.28 tok/s / 7.22 s.

| metric | before | now |
|---|---:|---:|
| prefill | 1,727.28 tok/s | **1,849.47** (1849.16–1854.53, 3 reps) |
| prefill gap to Speedy | 1.24x | **1.16x** |
| decode | 46.18 tok/s | 45.79 tok/s (unchanged) |
| graph total (`[GGML-QWEN-FULL-TIME]`) | 8.73 s | 8.06 s |

Teacher-forced raw-logits A/B: 64/64 identical, step0 `0x29fa2818f67dee5b`.
Gate `--full-fit --require-full-graph-prefill` PASS. Provenance PASS.

## Where the prefill time goes (nsys, `2026-11-11-qwen38-prefill-breakdown/`)

Device window 7.625 s (first ring copy to last):

| component | time | duty |
|---|---:|---:|
| kernels | 6.978 s | 91.5% |
| all H2D (35.5 GiB, 218 calls) | 3.143 s | 41.2% |
| ring H2D (34.79 GiB, 144 calls) | 3.070 s | 40.3% |
| ring H2D overlapping kernels | 2.516 s | — |
| **ring H2D exposed** | **0.553 s** | — |
| device idle | 0.093 s | 1.2% |

Ceilings: kernels alone 2,241 tok/s; kernels + exposed copy 2,076 tok/s.

Request wall (`[PREFILL-DONE]` 8.63 s under nsys, 8.06 s steady) =
submit 7.37–7.91 s + sync 0.37 s (host now runs ahead) + output_get 0.026 s +
`state_cache_get` 0.29–0.30 s (KV F32 D2H into the host cache, 12 KV layers).

## Kernel breakdown (7.18 s summed, 149.6 ms/layer)

| family | ms | % | calls |
|---|---:|---:|---:|
| quantized GEMMs (`mul_mat_q`) | 3,697 | 51.5% | 1,276 |
| MoE id sort/route (`mm_ids_helper`) | 687 | 9.6% | 144 |
| attention (`flash_attn_ext_f16`) | 607 | 8.4% | 192 |
| GDN / SSM | 472 | 6.6% | 576 |
| hyper-connections (fused) | 330 | 4.6% | 1,544 |
| elementwise / broadcast | 316 | 4.4% | 8,854 |
| concat / layout | 236 | 3.3% | 625 |
| rms_norm | 231 | 3.2% | 1,856 |
| dtype convert / copy | 178 | 2.5% | 354 |
| other | 144 | 2.0% | 3,209 |
| dense bf16 GEMM (cutlass) | 116 | 1.6% | 145 |
| MoE weighted reduction | 98 | 1.4% | 48 |
| quantized matvec | 51 | 0.7% | 3,802 |
| MoE router top-k | 13 | 0.2% | 384 |
| activation quantize (q8_1) | 5 | 0.1% | 3,802 |

Top single kernels: `mul_mat_q` Q2_0 921 ms / 39 calls (23.6 ms each),
IQ2_S 703 ms / 60, `mm_ids_helper` 687 ms / 144 (4.8 ms each, exactly 3 per
layer), `flash_attn_ext_f16` 599 ms / 12 (49.9 ms each), Q8_0 407 ms / 277,
Q6_K 400 ms / 84, `gdn_single` 390 ms / 36, IQ2_XXS 369 ms / 36, Q5_K 288 ms / 36.

## Remaining gap accounting (1.16x = 0.84 s of steady prefill)

Ours 8.06 s = 6.98 s kernels + 1.08 s everything else.
Speedy 7.22 s = 5.78 s kernels + 1.44 s everything else.

Our non-kernel wall is *already better* than Speedy's (1.08 s vs 1.44 s). The
remaining gap is almost entirely **kernel time: 6.98 s vs 5.78 s (+1.20 s)**.
Note matmul is not the lever: an earlier matched window measured our
`mul_mat_q` + cutlass at 3,321 ms vs Speedy 3,652 ms.

So the 1.20 s sits in the non-GEMM kernels, in measured order:

1. `mm_ids_helper` 687 ms — 3 calls/layer (gate, up, down). Gate and up share
   the same routed ids, so one of the three sorts is redundant (~229 ms, 2.5%).
   Flagged "corruption risk" in the paused handoff; needs a correctness-first
   implementation (ids identity + freshness), not a blind cache.
2. attention 607 ms — needs the int8 KV attention kernel (Speedy's
   `prompt_attn_i8v3` equivalent). The earlier prototype was 2.2x slower than
   F16; this is a kernel-authoring project, not a tuning knob.
3. GDN/SSM 472 ms + concat/layout 236 ms — the conv-history `concat_non_cont`
   (37 calls, 6.4 ms each) copies the whole `[d_conv-1 + S, conv_dim]` history
   per layer; writing the new rows into a preallocated history buffer would
   remove ~14 GiB of GPU-side traffic and 37 launches.
4. hyper-connections 330 ms / 1,544 calls and elementwise 316 ms / 8,854 calls
   — launch-count-bound; only worth fusing if the above are done.
5. Exposed ring copy 0.553 s — the one-split lookahead removed 0.60 s of the
   1.15 s that was exposed; a two-split lookahead (4 sub-slots/shape, ~2 GiB)
   would take the rest.
6. `state_cache_get` 0.29 s — KV F32 D2H into the pageable host cache.

## What changed at d1eadc0

`patches/ggml/0021-ggml-sched-prefill-expert-ring.patch`:
- the ring stages split N+1's host expert weights while split N computes; the
  gate event recorded on the compute stream before the copy completes after the
  previous split's compute (the split that last read the overwritten sub-slot),
  and each pending copy carries its own completion event so the consumer waits
  only for the copy it reads. `GGML_SCHED_RING_NO_PREFETCH=1` restores the old
  immediate path.
- the reverse-hazard events are owned by each slot instead of the ring, so a
  copy waits for its own consumer, not an unrelated shape's compute.

Engine: `ZEROMOE_QWEN4EXP_PREFILL_CUDA_GRAPHS` (opt-in, default off). Capture
does engage (`[CUDA-GRAPH-TRACE] capture=1`) but a single-shot prefill graph is
captured on its only execution, so it measures neutral (1,708.84 tok/s).

## Reproduce

```bash
cd /home/ray/Projects/ZeroMoE/.worktrees/qwen-launch-hiding
d=build_mtp_results/2026-11-11-qwen38-prefill-ring-prefetch
CUDA_VISIBLE_DEVICES=0 GGML_SCHED_RING_COPIES=1 ZEROMOE_QWEN4EXP_HC_FUSED_PREFILL=1 \
  scripts/run_capped.sh -- /home/ray/Projects/ZeroMoE/.worktrees/_build_qkv_precision/zeromoe \
  bench --config $d/config.toml --bench-prompt $d/prompt.txt \
  --bench-ngen 64 --bench-reps 3 --bench-warmup 1 --bench-out $d/bench-final.json
python3 tools/check_full_graph_moe_run.py $d/engine.log --full-fit --require-full-graph-prefill
python3 tools/build_provenance.py check --binary /home/ray/Projects/ZeroMoE/.worktrees/_build_qkv_precision/zeromoe --repo .
```

## Matched kernel-family comparison with Speedy (same box, same pack)

Speedy profile: `/tmp/opencode/speedy-dec/p.sqlite` (nsys, commit `1c7a0b6`,
`--prefill 4096 --spec 2 --kv int8 --max-context 20000`), prefill phase
0-7.5 s of an 8.2 s window. Zero profile:
`2026-11-11-qwen38-prefill-breakdown/`. Both are the 15.6K prompt.

| kernel family | Zero (ms) | Speedy (ms) | delta |
|---|---:|---:|---:|
| GEMM (quant `mul_mat_q` + dense cutlass/bf16) | 3,522 | 3,672 | **-151** |
| elementwise / layout / other | 1,223 | 330 | **+892** |
| MoE index / combine / expert copy | 797 | 458 | +340 |
| attention | 607 | 368 | +238 |
| HC / norm+mix | 561 | 509 | +52 |
| GDN / SSM | 470 | 450 | +20 |
| **total** | **7,179** | **5,787** | **+1,392** |

Reading: our matmul is already 151 ms *faster* than Speedy's; the whole remaining
kernel gap is our 21,536 small elementwise/layout kernels (43 distinct) plus
`mm_ids_helper` and the attention type.

Inside the +892 ms bucket:

| kernel | ms | calls | us/call |
|---|---:|---:|---:|
| `k_bin_bcast<op_mul>` | 248.2 | 2,332 | 106 |
| `concat_non_cont` (GDN conv history) | 235.4 | 37 | 6,363 |
| `quantize_mmq_q8_1` (all layouts) | 290.6 | 638 | 455 |
| `convert_unary_cont_vec4<float,bfloat16>` | 129.8 | 170 | 763 |
| `unary_gated_op_kernel<silu>` | 75.7 | 96 | 789 |
| `unary_op_kernel<sigmoid>` | 44.8 | 1,064 | 42 |
| `cpy_scalar` (all types) | 48.5 | 152 | 319 |
| `k_bin_bcast<op_add>` | 44.4 | 3,820 | 12 |

Speedy has no equivalents: it folds norm/mix/activation into `gr_write_norm_rs`
(327 ms), `gr_mix_r` (178 ms) and `gdn_rec_kh` (325 ms), and pays 304 ms of
`copy16_group` for expert staging. Its attention is `prompt_attn_i8v3`
(368 ms, int8 KV) against our F16 `flash_attn_ext_f16` (607 ms).

So the ranked prefill work list by measured value is now:
1. elementwise/layout fusion (up to 892 ms; `concat_non_cont` alone is 235 ms
   and is a pure layout copy of the GDN conv history).
2. `mm_ids_helper` gate/up dedupe (687 -> ~458 ms, ~229 ms).
3. int8 KV attention (607 -> 368 ms, ~238 ms).

## Decode: per-layer device attribution (ZEROMOE_QWEN4EXP_DECODE_MARKERS=1)

Four markers per layer (`100+4*l+{0,1,2,3}`: layer input, post-attention,
MoE fork input, layer output). Event deltas read after the per-token
synchronize, sampled every 32 tokens. 16K, 64 tokens, `2026-11-11-qwen38-decode-layer-markers/`:

| segment | ms/token |
|---|---:|
| attn (layer input -> post-attention) | 6.23-7.61 |
| hc (post-attention -> MoE fork input) | 1.16-1.44 |
| **moe (fork input -> layer output)** | **12.32** |
| layer gap (layer output -> next layer input) | 0.06-0.07 |
| total marker span | 19.75 |
| token wall (p50) | 21.2-21.3 |

Answers the open question: the idle is **not** at layer boundaries (0.06 ms
total per token, i.e. ~1.3 us per layer -- the scheduler is not the problem)
and it is **not** the token boundary (LM head 0.595 + post-logits 0.85 +
logits D2H 0.175 + sync + promo 1.0 ~= 2.6 ms). It is inside the MoE span.

GPU work inside that span is small: the whole decode profile has
`zm_hc_mix` 0.205 + `zm_hc_combine` 0.160 = 0.365 ms/token, and the post-fork
hot/shared MoE previously measured 1.16-1.43 ms/token. So ~10.9 of the 12.3 ms
is device idle inside the per-layer cold-expert lane round trip
(host lane stats on the same workload: wait 9.9 ms, cpu 3.9 ms, gap 5.2 ms).

Consequence: the decode lever is the per-layer CPU cold-expert round trip,
not scheduling and not the token boundary. Ranked options:
1. Raise the decode hot set (45% of experts resident today: 11,028 of
   24,576, 15.42 GiB) so fewer layers route anything to the lane. VRAM-bound.
2. Collapse the lane's per-layer round trip: it issues up to four
   `cudaMemcpyAsync` + event pairs (input snapshot, ids, weights, position);
   packing ids/weights/position into one D2H per layer removes latency, not work.
3. Streaming cold experts to the GPU is not viable: 8 experts x 3 planes per
   layer per token is ~0.5 GiB/token of H2D.

## User-set targets (2026-11-11, authoritative)

**prefill > 2,000 tok/s and decode > 60 tok/s** on the 16K profile
(15,639-token prompt, RTX 3090, ring + fused-HC prefill). Enforce with
`--minimum-tps` in the first matched performance check and in every final check.

Progress: 1,727.28/46.18 at session start -> 1,850/46.81 now.
Shortfall: prefill +8.1%, decode +28.2%.
