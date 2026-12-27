# CPU kernels for quantized experts against stock ggml (2026-10-28)

Moved here on 2026-12-27 from an old copy of the performance baselines. The commit names, patch numbers and llama.cpp version are those of that date.

## IQ3_XXS AVX-512VL dot, promoted to `patches/ggml/0017`

Trial 25 (`configs/bench/perf-baselines.md`) found no end-to-end gain because GLM-5.3-Flash decode was disk/miss-bandwidth-bound; the kernel was never judged on a CPU-bound workload.

Kernel level: `bench/expert_cost_by_quant_bench.cpp` (ggml `MUL_MAT_ID` on the CPU backend: gate+up, SwiGLU, down) at Qwen3.6-35B-A3B's expert shape
(`BENCH_D=2048 BENCH_F=512 BENCH_NE=256 BENCH_TOPK=8`), 6 threads pinned to cores 0-5, 3 alternating runs of stock vs patched ggml: IQ3_XXS
69/69/68 -> 55/56/56 us per expert (-19%); the IQ2_XXS control is unchanged (41/41/42 vs 41/41/42 us). The dot is bit-identical
(`bench/iq3k/iq3_dot_bench.c`: 0 mismatching rows).

End to end, dense layers on the GPU and experts on the CPU, with llama.cpp's `llama-bench` (llama.cpp `8baabd53b` + ZeroMoE's 0001/0009/0013 CPU quant patches, CUDA sm_86 +
AVX-512/VNNI, RTX 3090 only, 6 threads, Qwen3.6-35B-A3B-UD-IQ2_M: IQ2_XXS gate/up, IQ3_XXS down in 37 of 40 layers, `-p 0 -n 128 -r 3`), baseline library vs the same
library with 0017, alternating, `--n-cpu-moe N` keeps the experts of the first N layers on the CPU (tok/s, two rounds each):

| experts on CPU | without 0017 | with 0017 |
|---|---|---|
| 0 layers (all on GPU) | 162.5 | not run |
| 10 layers | 84.3 / 80.7 | 85.9 / 84.5 (+3%) |
| 40 layers | 34.5 / 33.9 | 38.2 / 37.5 (+11%) |

The first rows of the 10-layer pair overlap within noise (stddev 1.6-2.5); the 40-layer rows do not. ZeroMoE's own engine cannot show this for Qwen3.6: its validated recipe keeps every
expert on the GPU (158 tok/s with and without the patch), and its memory-fallback path (3.15 tok/s) runs dense layers on the CPU with ZeroMoE's own FP32-activation dots
(`dot_iq3_xxs_f32_avx512` 3.5% of samples, `dot_iq2_xxs_f32_avx512` 5.3%, dense `matmul_q6_k_fused` 39%), not ggml's `ggml_vec_dot_iq3_xxs_q8_K`.

## Where to write our own kernel

Rule adopted: use ggml's CPU kernel unless it is clearly far from what the hardware allows. Measurements, RTX 3090 + Xeon W-2235 (6C/12T, DDR4, ~60 GB/s), llama.cpp `8baabd53b` + ZeroMoE's CPU quant patches:

* Stock ggml `MUL_MAT_ID` on the CPU backend, Qwen3.6-35B expert shape (D=2048, F=512, 256 experts, top-8), 6 threads, 8 valid slots, us per layer, 3 runs within 3%:
  Q4_K 360, IQ4_XS 389 (+8%), Q4_0 405 (+12%), IQ4_NL 431 (+20%), Q8_0 537, Q2_K 288. These are within 8-20% of Q4_K: **adopt ggml, no kernel work for IQ4_XS or IQ4_NL.**
  (The one-thread, cache-warm rate table suggested IQ4_XS was 30% slower than Q4_K; at 6 threads on expert-sized matrices it is not.)
* `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` (experts: IQ3_S gate/up in 40 layers, IQ4_XS down in 37, Q6_K down in 3; dense Q8_0), `llama-bench`, dense on the GPU, experts of the first N layers on the CPU:
  N=0 156.9 tok/s, N=10 70.9, N=40 27.1. `perf` at N=40: `ggml_vec_dot_iq3_s_q8_K` 54% of samples (about 82% of the dot time), `ggml_vec_dot_iq4_xs_q8_K` 11%,
  `ggml_vec_dot_q6_K_q8_K` 1%, thread-barrier waiting most of the rest. IQ3_S runs at 2-3 GB/s per thread against 9-12 for the 4-bit types: **it is the one type here where ggml is far from the hardware.**
* ggml's repack path (interleaved Q4_0/Q4_K/Q2_K/Q8_0/IQ4_NL weights): `llama-bench --repack 0/1` with all layers on the CPU gives 10.85 vs 10.84 tok/s on that model (only dense Q8_0 is covered; IQ3_S, IQ4_XS and Q6_K have no repack path), so no effect.
  For experts it does not fit ZeroMoE's cold path as is: its `MUL_MAT_ID` asserts `i02 >= 0` (ZeroMoE passes -1 for experts resident on the GPU; patch 0002 adds that skip only to the stock path), and the arenas are plain host buffers. An isolated expert-level repack test was not completed (a harness crash that was not debugged).

## IQ3_S dot: restructuring gives at most 1.11x, so ggml's kernel stays

`bench/iq3k/iq3s_dot_bench.c` copies ggml's AVX2 `ggml_vec_dot_iq3_s_q8_K` verbatim as the reference and times AVX-512BW/VL variants on synthetic blocks (activations include -128), 1 core,
best of 5, cache-warm (K=2048, 3.6 MB) and cold (K=8192, 57 MB). Every variant is bit-identical to the stock kernel (0 mismatching rows over 4096 and 16384 rows):

| variant | warm | cold |
|---|---|---|
| stock AVX2 | 1.00x (6.9 G weights/s) | 1.00x (6.8) |
| V1: the 32 sign bits of a group as a byte mask, one masked subtract instead of shuffle/and/cmpeq/xor/sub | 1.04-1.06x | 1.03-1.04x |
| V2: V1 + `_mm256_i32gather_epi32` for the grid lookup | 0.59x | 0.59x |
| V3: 512-bit, 64 weights per step | 0.83x | 0.85x |
| V4: V1 + scalar index math, grid loads stored to a buffer, one vector load back | 1.08-1.11x | 1.08x |

The cost is the codebook lookup (16 index extractions and 16 grid loads per 64 weights), not the sign handling, and it is not helped by gather or wider vectors on this CPU (Cascade Lake).
The IQ2_XXS/IQ3_XXS patches (0009, 0017) won because the stock kernels do scalar `keven_signs` table lookups that the mask restructuring removes; stock IQ3_S has explicit sign bits and stock IQ2_XS
already derives sign parity 16 groups at a time with a `pshufb` table, so the same trick has little to remove there. Decision: use ggml's IQ3_S kernel as is. A larger gain would need
amortising the lookup across several activation columns (a multi-column dot, useful for batched/prefill work, not batch-1 decode).
Not tested: IQ2_XS and IQ2_S on synthetic or real data (prediction only), and other CPUs (Zen 4/5, Golden Cove), where gather and 512-bit costs differ.
