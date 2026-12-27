# Faster RAM copies of the experts that the CPU computes

Status: in use for Qwen4Exp decode graphs (Qwen 3.8 Flash) since 2026-12-27; results at the end.

## Problem

Experts outside VRAM are computed by the CPU, and that is compute bound: the CPU is far from the memory bandwidth limit.
IQ2_XXS and IQ2_S store the magnitudes of 8 weights as an index into a codebook. Looking the 8 bytes up, one scalar load per
8 weights, is most of the cost of a dot product. A faster multiplication therefore gained only 4%
(`docs/experiments/qwen38-mtp-decode-experiments.md`).

## The copy

Every codebook entry is one of three magnitudes (8, 25, 43). A weight is one sign bit and two magnitude bits, so 256 weights
fit in three 256-bit planes plus the block's original scales: 112 bytes, 3.5 bits per weight (`backends/cpu/iq2_planes.hpp`).
AVX-512 uses the planes directly as masks, without a lookup.

The copy holds the same numbers and adds them in ggml's order, so the results are the same bit for bit. It is not a
requantisation, and the model file stays as it is.

## How it is used

* `memory/cpu_expert_copies.hpp` makes the copies in the background after loading, with threads of idle priority. The engine
  answers requests meanwhile and uses the original of every expert that has no copy yet.
* Order: the most used experts outside VRAM first, then the ones in VRAM, least used first, because those are swapped out first.
* Only the gate and up matrices get a copy. The down matrix of these files has another type.
* The originals stay in RAM: the GPU gets its experts from them.
* The copies come out of `host_ram_gb`. 6 GiB of it always stay free for prompt batches and new graphs. With automatic setup the
  RAM plan includes the copies of the experts outside VRAM.

Setting: `cpu_expert_copies_gib`, -1 (default) = as many as the RAM budget allows, 0 = none. It has no effect with other quantisations,
on CPUs without AVX-512 VNNI, or when all experts fit in VRAM.

## Tests

`iq2_planes_test` (dot products and the activation quantiser against ggml), `cold_ffn_fused_test` (experts with and without a copy in one
call), `cpu_expert_copies_test` (background filling, byte limit, stop).

## Results (2026-12-27)

Master `44892f55` against the same source with the copies. Qwen 3.8 Flash UD-Q2_0 (gate and up matrices mostly IQ2_S and IQ2_XXS),
RTX 3090 + Xeon W-2235 (6 cores), temperature 0, forced text.

Output: 200 plain steps with a fixed expert set, logits identical to the last bit.

3 drafts, 300 tokens per reply, six replies in one process. Both builds accepted the same drafts and had the same misses.

| Reply | Before | After | ms per cycle |
|---|---|---|---|
| story | 52.6 tok/s | 62.8 | 39.8 -> 33.3 |
| math | 69.8 | 85.4 | 47.6 -> 38.9 |
| btree | 57.7 | 67.5 | 42.1 -> 36.0 |
| code12k | 57.1 | 64.3 | 44.3 -> 39.4 |
| story, second time | 57.5 | 66.7 | 36.9 -> 31.8 |
| btree, second time | 61.4 | 71.0 | 39.3 -> 33.9 |

18,688 of 24,576 experts got a copy (26.8 GB of RAM). The first token of the first request came 0.6 s later (3.24 instead of 2.60 s);
later requests started as fast as before, within 0.3 s.

A file whose experts are all Q2_0 gets no copies, and its speed does not change.
