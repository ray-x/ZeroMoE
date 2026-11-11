# Qwen decode: measured ceiling (2026-11-11, HEAD fbc0db3)

Prefill target met; decode target not met. This records the concrete ceiling
with the evidence behind it, so the next session does not re-run dead ends.

## Result vs the user's targets

| | target | measured | status |
|---|---:|---:|---|
| 16K prefill | > 2,000 | **2,024.04** (2013.50-2029.51, 3 reps) | met |
| 16K decode (plain) | > 60 | **48.37** (p50 19.72 ms) | not met, 24% short |
| 16K decode (MTP) | > 60 | **48.49** (k=2, 3 reps) | not met |

All at `fbc0db3`, teacher-forced 64/64 hashes (step0 `0x29fa2818f67dee5b`),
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
