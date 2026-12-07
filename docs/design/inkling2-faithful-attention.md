# Inkling 2 faithful grouped attention

Status: **prefill improvements implemented and accepted** (patches `0041` +
`0043`, `prefill_batch_tokens=2048`). The three-head grouped kernel itself is
not implemented; the accepted work removes the pipeline gap and skips masked
K blocks instead.

## Accepted prefill result (2026-12-07, RTX 5060 Ti)

| Build / config | Prefill tok/s | Decode tok/s | TTFT |
|---|---:|---:|---:|
| Clean reference, batch 1,024 | 1,619.86 | 47.06 | 9,821 ms |
| `0041` async, batch 1,024 | 1,781.84 | 47.08 | 8,934 ms |
| `0041+0043`, batch 1,024 | 1,851.98 | 46.95 | 8,596 ms |
| **`0041+0043`, batch 2,048** | **1,976.39** | **46.97** | **8,060 ms** |

- `0041`: Inkling-only multi-stage `cp.async` for `ncols2=1`, gated on the
  descriptor. `+10.2%`.
- `0043`: skip fully-masked K blocks using the descriptor's per-tile visible
  range. Attention kernel `2,513.8 ms -> 1,328.6 ms` (`-47%`). Bit-exact.
- `prefill_batch_tokens=2048`: `+6.7%` over 1,024 and the only fast batch that
  keeps the generated tokens equal.
- Gate: 1,280-token/32-token tokens equal, layer-0 `attn_raw`/`pre_moe`/
  `router_logits` bit-identical, router IDs 0 diff, 15,810-token tokens equal
  to the 1,024-batch reference.
- Rejected: 128-query CTA (`0042`, slower), 4x stream-k blocks (`0044`, slower
  and router-ID drift), GQA4, attention slab, layer split.

The remaining ~1.2% to 2,000 tok/s needs the grouped-head kernel or a fused
`mul_mat_id + SiTU` epilogue.

## Why

The 1,024-token prefill profile attributes 2.75 s to attention:

| Slot group | Calls | Total | Per call | Share |
|---|---:|---:|---:|---:|
| Full (8 slots: 5,11,17,23,29,35,41,47) | 128 | 1.163 s | 9.09 ms | 46.3% |
| SWA (40 slots) | 640 | 1.350 s | 2.11 ms | 53.7% |

Both paths matter. Basalt's prompt-attention kernel is 0.60 s on the same prompt,
so the gap is not confined to the four full-attention layers.

The current FATTN path selects `ncols2=1` because Inkling's mask is per query
head (`mask->ne[2] != 1`). That path also has `nstages=0` and runs the generic
`oob_check=true` loop: it has no cp.async multi-stage pipeline. Enabling
`nstages` for `ncols2=1` naively does not compile (`OOB check incompatible with
cp.async`). GQA4 (`ncols2=4`) gets the pipeline but changes the arithmetic and
was rejected.

## Reference order

The reference is the current Zero/llama.cpp Inkling path, not Basalt:

1. Q/K/V projections; K/V short convolution; Q/K L2 clip; V RMS norm.
2. Relative table `R x relative_table`, sink subtraction, gather by distance.
3. Per-head causal/window mask and relative bias added to the scores.
4. Per-head QK reduction, online softmax, V accumulation, output reshape.
5. Gate sigmoid, output projection, short convolution, residual.

Every step above, including the per-head KQ reduction order, is part of the
reference. A faster kernel may change data movement, not that order.

## Faithful grouped kernel

- One CTA per KV-head group (three query heads for Inkling).
- Load each K/V tile once with cp.async/TMA, without an OOB check (the KV cache
  is aligned and contiguously owned).
- Loop the three query heads inside the CTA. Each head uses the same
  `ncols1`, `nwarps`, `nbatch_fa` and K-block order as the `ncols2=1`
  reference.
- Load each head's relative-bias band and sink; no padding column.
- Store each head's output independently, then concatenate.
- Full slots use a deeper pipeline (16k keys); SWA slots use the same kernel
  with a smaller window/CTA shape.
- No `ncols2=4`, no padded fourth head, no changed KQ tile.

## Gate

- Same-input boundary trace: attention raw, pre-MoE hidden, router logits/IDs/
  weights, final logits.
- Routed IDs and weights must stay equal; numeric error is documented.
- Compare against the current `ncols2=1` build, not Basalt.
- Full-graph gate before any performance claim.

## Microbench order

1. [done] Add a no-OOB cp.async path for `ncols2=1` (same tile/order); measure
   one full slot and one SWA slot. This isolates the pipeline from head grouping.
2. [not done] Add the three-head loop with per-head bias/sink; re-run the trace
   gate.
3. [partly done] Tune `ncols1`, `nwarps`, `nbatch_fa`, stages on the 5060 Ti;
   each variant needs the same trace. `ncols1=128` and 4x stream-k blocks were
   rejected; `nbatch_fa` was left at 64.
4. [done via 0043] Extend to SWA-specific shapes if the full path is already
   good: the masked-K skip covers both full and SWA without a new tile shape.

Expected: pipeline + grouping 1.5-2x on attention (2.75 s -> 1.5-2.0 s),
roughly 7-10% prefill. Basalt's 0.60 s is a north star, not a parity target.
