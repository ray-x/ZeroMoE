# Qwen prefill int8 K/V experiment (2026-11-11)

Opt-in: `ZEROMOE_QWEN4EXP_PREFILL_KV_Q8=1`. Default OFF; the default path is
unchanged (teacher-forced hashes still 64/64, step0 `0x29fa2818f67dee5b`).

## Why this exists

Speedy's same-box reference runs `--kv int8`, and ggml's CUDA flash-attn has
native Q8_0 K/V kernels (`fattn.cu: ggml_cuda_fattn_kv_type_supported`), so an
int8 prefill attention is the like-for-like dtype. Prefill attention had no KV
*cache* to retype: it casts the projected K/V inline to F16 immediately before
`ggml_flash_attn_ext`, so the change is a quantising `ggml_cpy` into Q8_0
tensors ahead of the permute.

## Measured (16K, 15,639-token prompt, 3 reps + warmup)

| | F16 K/V (default) | Q8_0 K/V (flag on) |
|---|---:|---:|
| prefill | 1946.86 (1943.29-1951.02) | **1994.85** (1989.54-2004.51) |
| decode | 48.19 (p50 19.72 ms) | 54.73 (p50 17.89 ms) |
| teacher-forced hashes | 64/64 vs reference | **0/64** |
| sampled tokens vs reference | 64/64 | **1/64**, first divergence at step 0 |

`--full-fit --require-full-graph-prefill`: PASS with the flag on.

## Read this before enabling it

1. It is a **numerics change**, not an optimisation: 0/64 logits hashes and a
   step-0 token flip. That is expected for a quantised K/V, but it is a
   different model output and needs its own correctness decision and reference
   baseline, not the F16 one.
2. **The decode figure is not a decode result.** The flag is prefill-only, yet
   decode moved 48.19 -> 54.73 because the different prefill changes routing,
   promotion and therefore hot/cold residency. Decode throughput measured after
   a different prefill is not comparable across runs.
3. Prefill lands at 1994.85 median (max 2004.51) against the >2000 target, so
   even this does not clear it deterministically.

Artifacts: `build_mtp_results/2026-11-11-qwen38-prefill-kv-q8/`
(`bench.json`, `ref-hashes-q8.txt`, `tokens-q8.txt`, engine logs).
