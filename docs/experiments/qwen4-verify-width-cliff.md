# Qwen4 verify windows: the 5-row cost cliff (PLE gather thread team)

Date: 2026-12-11. Branch `feat/qwen4-35b` (base `c700ef43`, uncommitted fix).
Model: Qwen4-35B-A3B UD-IQ4_NL (`/data/models/Qwen4-35B-A3B/`), RTX 5060 Ti
(CUDA_VISIBLE_DEVICES=1), build `build_mtp_mmvq` (sm_120a), conv-user fixture,
sampled T=0.6 seed 777, DFlash2 `spec_type = "dflash2"`.

## Symptom

Verify cost per window grew smoothly up to 4 rows, then jumped by 5.4 ms at
5 rows. Basalt on the same card shows no such step.

| Rows (S) | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| Zero before (ms) | 12.0 | 13.7-14.3 | 15.5-15.8 | **21.2** | 23.1 | 24.9 | 26.0-27.4 |
| Zero after (ms) | 12.0 | 13.7-14.3 | 15.6 | **17.3** | 19.4 | 20.6 | 22.1 |
| Basalt (ms) | 11.7 | 12.9 | 14.5 | 15.4 | 16.1 | 16.7 | 18.7 |

(`verify=` from the `[DFLASH2-RUN] rounds=` line, `spec_draft_n_max = S-1`,
600-1,200 generated tokens.)

## Cause

Qwen4 has a per-layer token embedding (PLE) table. Every verify row needs 16
rows of it (`ple_n_heads`). Before each window, `prepare_ple_embedding`
(`models/qwen/ggml_qwen4exp_graph_build_blocks.cpp`) gathers and dequantizes
those rows with:

```cpp
#pragma omp parallel if (unique.size() > 64)
```

- 4 verify rows need 64 rows, so the gather stays serial (~0.1 ms).
- 5 verify rows need 80, so it forks an OpenMP team.

During decode the OpenMP workers are busy with the CPU expert lane (cold
experts of the previous window) or spinning. Forking and joining the team for
a 0.1 ms gather cost ~3 ms per window on the main thread, and the GPU waited
for it.

## Why it stayed hidden

The threshold was written for MTP (its comment reasons about a 3-row window,
48 PLE rows). MTP verifies 2-3 rows and plain decode 1 row, so no production
path crossed 64 rows. The first wide windows came with DFlash2, whose fixed
K=2 default also stayed at 3 rows. The cliff showed up only once the drafter
tap fix (same day) made K >= 4 worth measuring. Wide-window costs had been
attributed to "rows are expensive on this MoE", because nobody had measured
every width one row at a time.

## How it was found

1. **Measure a ladder, one row at a time.** Run the same prompt and seed at
   `spec_draft_n_max = 1..7` and read `verify=` per round. A smooth per-row
   slope with one step points to a threshold, not to bandwidth.
2. **Separate GPU work from wall time.** nsys with CUDA-graph node tracing on
   the 4-row and 5-row configs, then compare target-stream kernel time per
   round and the idle gaps between GPU events:

   ```sh
   nsys profile -t cuda --cuda-graph-trace=node -o cliff-k4 ./build_mtp_mmvq/zeromoe bench \
     --config sampled-dflash2-k4.toml --bench-prompt conv-user.txt --bench-ngen 200 --bench-reps 1 --bench-warmup 0
   nsys export -t sqlite -o cliff-k4.sqlite cliff-k4.nsys-rep
   ```

   GPU kernels grew only 1.07 ms (9.77 -> 10.85 ms per round). One idle gap,
   before the window's H2D input upload (`S * D * 4` bytes after an 8 KB D2H),
   grew from 0.34 ms to 3.63 ms. The CUDA API calls inside that gap took a few
   microseconds, so the time was host CPU work.
3. **Time the host phases of the verify step.** `GraphWindowTarget` already
   accumulates embed/prepare/run/copy/commit in `g_profile`; printing it for
   DFlash2 (temporary) gave:

   | | embed | prepare | run | commit |
   |---|---|---|---|---|
   | S=4 | 0.029 | 0.113 | 15.48 | 0.112 |
   | S=5 | 0.033 | **3.069** | 18.02 | 0.148 |

4. **Profile the main thread.** `perf record` on the engine itself (not through
   `timeout`, which perf otherwise samples instead), then restrict the report
   to the main thread:

   ```sh
   perf record -F 499 -o perf-k4.data -- ./build_mtp_mmvq/zeromoe bench ...
   perf report -i perf-k4.data --tid <main pid> --no-children --sort dso,sym --stdio
   ```

   The only new main-thread entry at S=5 was a libgomp wait (~0.34% of
   samples, matching 3 ms x 224 windows). The only OpenMP region on the
   prepare path is the PLE gather, and its `if (unique.size() > 64)` crosses
   exactly between S=4 (64 rows) and S=5 (80).

## Fix

```cpp
#pragma omp parallel if (!g.decode_mode && unique.size() > 64)
```

Decode gathers are serial (128 rows at S=8 take ~0.2 ms); prefill batches keep
the parallel path. `prepare` is now 0.11 / 0.14 / 0.16 / 0.19 ms at S = 4..7
(0.45 ms at S=8). MTP (S<=3) and plain decode never crossed the threshold
and are unchanged.

## Lessons

- A per-row cost table at every width finds thresholds that two-point
  comparisons (S=2 vs S=8) average away.
- When wall time grows much more than GPU kernel time, look at what happens
  on the host before the GPU's next upload, not at the kernels.
- Small OpenMP regions on the decode critical path are hazardous whenever a
  CPU expert lane shares the team. Gate them on `decode_mode`, not on a
  size threshold.

## Related finding (same day): DFlash2 tap definition

The DFlash2 drafter (target layers 19/23/27/31/35) must read the HC-mixed
layer input (`attn_in`), not llama.cpp's `hc_stream_mean` of the residual
streams. Greedy K=2 on identical target text: 2.02 -> 2.28 tokens/round,
117.3 -> 133.8 tok/s; sampled 3x1,200: K=2 113.3 -> 121.0, K=3 106.4 -> 127.2.
It was found by comparing per-slot acceptance and drafter confidence against
Basalt's `draft.log`: our confidences were calibrated but systematically lower
(slot-1 mean 0.68 vs 0.79), pointing at the drafter's input rather than at the
verify side.
