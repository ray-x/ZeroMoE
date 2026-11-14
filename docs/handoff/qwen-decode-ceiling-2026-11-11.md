# Qwen decode: measured ceiling (2026-11-11, HEAD a1e8a07)

Prefill target met; decode target not met. This records the concrete ceiling
with the evidence behind it, so the next session does not re-run dead ends.

## Result vs the user's targets

| | target | measured | status |
|---|---:|---:|---|
| 16K prefill | > 2,000 | **2,024.04** (2013.50-2029.51, 3 reps) | met |
| 16K decode (plain) | > 60 | **48.37** (p50 19.72 ms) | not met, 24% short |
| 16K decode (MTP) | > 60 | **48.49** (k=2, 3 reps) | not met |

All at `a1e8a07`, teacher-forced 64/64 hashes (step0 `0x29fa2818f67dee5b`),
`--full-fit` PASS, provenance PASS `dirty=False`.

## MTP draft-length sweep (shared checkpoint, prompt_window=256)

`spec_draft_model = /home/ray/vllm-workspace/qwen3.8-flash-next/mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf`

| spec_draft_n_max | decode tok/s (3 reps) | prefill | TTFT |
|---|---:|---:|---:|
| 1 | 45.15 (45.11-46.01) | 1,981.1 | 11.82 s |
| **2** | **48.49** (48.44-48.91) | 1,971.5 | 11.86 s |
| 3 | 43.19 (41.85-43.65) | 1,969.8 | 11.86 s |

Best MTP (k=2, 48.49) is statistically identical to plain decode (48.37), and
every MTP setting costs ~50 tok/s of prefill because the draft block occupies
VRAM the hot set would otherwise use.

## Why MTP cannot carry decode here

`[MTP-PROFILE]` split (DEBUG, ~1.7x inflated): verify-window run 2499 ms over 23
windows = ~64 ms per 3.86-token window = 16.6 ms/token against 20 ms plain; the
2123 draft steps are 2048 one-time prompt catch-up + ~66 in-loop, i.e. a TTFT
cost not a throughput one.

Break-even is `2.91 tokens / cycle_ms > 1 / 20 ms`, i.e. cycle < 58.2 ms; the
verify window costs ~64 ms and only the ~9.2 ms per-layer cold-lane round trip
is amortizable — the rest (dense S=1 matvecs plus the chained single-token GDN
recurrence) scales with the window by construction. Even perfect lane
amortization lands ~55 tok/s.

Speedy gets 93.21 with MTP because its round is bottlenecked by a *per-round*
10.2 ms ring wait that batching amortizes; ours is per-token compute plus a
per-layer host round trip.

## Decode levers measured this session (all negative)

| lever | result |
|---|---|
| per-layer lane command trim (drop position D2H + D2D dependency) | 47.24 (-2.3%), reverted |
| residency 11,028 -> 12,393 experts (K=12k -> 15k) | 48.27 (0%) |
| `ZEROMOE_QWEN4EXP_FUSE_QKV` (fused q/k/v matvec, 12 layers) | 47.97 (0%) |
| dense projection batching (GDN z/alpha/beta) | not attempted: needs ~2 GiB of duplicated weights, 0.87 GiB free |
| MTP draft sweep k=1/2/3 | 45.15 / 48.49 / 43.19 |
| per-layer attribution | layer gap 0.06 ms; MoE span 10.3-11.6 ms of which GPU work ~1.4 ms |

## What would actually move it (session-scale, needs a decision)

1. **DMA-streamed experts** (Speedy's model): make the bottleneck per-round so
   batching amortizes; also enables MTP. Multi-session; prefill and parity must
   be re-established on the new path.
2. **Smaller expert footprint** (lower quant / fewer experts) so the whole set
   fits VRAM and the cold lane disappears — removes both the 9.2 ms lane and the
   MTP chaining penalty. Changes the model, not just the runtime.
3. **Accept** 48.4 tok/s decode with 2,024 prefill on this 24 GiB card.

## CORRECTION (same day): the MTP ceiling claim was wrong

The "MTP tops out near 48-55" conclusion above was measured only at the 15.6K
prompt. Our own v0.0.1 baseline (`docs/handoff/qwen4exp-mtp-current.md`, source
`ea2b200`, 3 draft tokens, Q4_K_M draft) records MTP decode **83.0 tok/s**
(palindrome, 463 generated tokens, 79.3% acceptance, 1.72x over plain 48.3),
78.3 / 79.9 / 80.7 / 74.3 / 64.1 on the other five prompts. So MTP is worth
~1.3-1.7x and can reach ~80+ tok/s -- at SHORT context.

At 15.6K it collapses to 41-48 tok/s because the verify window's attention cost
scales with context x window while the amortizable part (the ~9.2 ms per-layer
cold-lane round trip) does not. Speedy keeps 1.52x at 15.6K (61.39 -> 93.21)
because its KV cache is int8 (`--kv int8`) while ours is F16.

The like-for-like lever is therefore **int8 / Q8_0 decode KV**, not graph
restructuring. First attempt (`ZEROMOE_QWEN4EXP_DECODE_KV_Q8` -> GGML_TYPE_Q8_0)
aborts in the host->device seed: `qwen4exp_full_graph_decode_prepare` uploads
`kv_n * sizeof(float)` bytes from the F32 host cache into the device tensor, and
a Q8_0 tensor is smaller, so `ggml_backend_tensor_set` asserts "tensor write out
of bounds" (ggml-backend.cpp:500). It needs host-side Q8_0 quantisation of the
K/V rows before upload -- the same shape of work as the prefill write-back that
landed earlier (dequant there, quantise here). Reverted until that exists.

With int8 decode KV the 16K MTP window should lose most of its attention cost;
at 3.43 tokens/window (baseline acceptance) a window near 40 ms gives ~85 tok/s,
and plain decode also benefits. That is the concrete path to >60 at 16K.

## int8 decode KV: implemented, measured, REJECTED (same day)

The previous section proposed int8 decode KV as the lever to recover MTP's
short-context 1.7x at 15.6K. It was implemented (ZEROMOE_QWEN4EXP_DECODE_KV_Q8
-> GGML_TYPE_Q8_0, plus a host-side Q8_0 quantising seed in
qwen4exp_full_graph_decode_prepare so the F32 host cache uploads as 34-byte
blocks instead of overrunning the smaller device tensor) and it runs clean.

Measured at 16K, 64 tokens, 3 reps + warmup, same config as the F16 baseline:

| KV dtype | plain decode | MTP decode |
|---|---:|---:|
| F16 (default) | 48.37 (p50 19.72 ms) | 48.49 best (k=2) |
| Q8_0 (flag on) | **37.75** (p50 25.47 ms) | **20.48** |

It is 22% SLOWER for plain and 58% slower for MTP. Reason, from ggml's own
fattn dispatch (fattn.cu:520-523): `BEST_FATTN_KERNEL_MMA_F16` -- the
tensor-core path -- only exists for F16 K/V; Q8_0 is served by the *vector*
kernel. Halving KV bytes loses the MMA path and costs more than it saves. This
matches the earlier standalone int8 attention prototype note (2.2x slower than
F16, "needs a real rewrite").

Speedy keeps its 1.52x at 15.6K because it has a tensor-core int8 attention
kernel of its own (`prompt_attn_i8v3`, 368 ms for the prefill pass). Matching
that requires authoring a Q8_0 MMA flash-attention kernel in this ggml -- kernel
work, not a dtype switch.

Reverted; tree clean.
