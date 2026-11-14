# Requantising the Qwen3.8-Flash-Next routed experts to Q2_0 (measured win)

2026-11-12. Worktree `qwen-launch-hiding`, code `cc6bb49` (no engine changes in
this recipe — it is a model artifact + config change).

## Why

The UD-Q2_0 checkpoint does **not** use one type for its routed experts. Measured
from the GGUF headers:

| expert tensor type | count |
|---|---:|
| IQ2_S | 60 |
| Q2_0 | 39 |
| IQ2_XXS | 36 |
| IQ4_NL | 9 |

Only Q2_0 has a VNNI CPU kernel in our ggml (patch 0016); IQ2_S has a single
`__AVX2__` grid-LUT implementation. Byte-identical `ggml_vec_dot` benchmarks at
the expert shape, 12 threads:

| weight type | gate/up GMAC/s |
|---|---:|
| IQ2_S | 43.3 |
| Q2_0 | 70.2 |
| Q4_0 | 61.8 |

A full AVX-512/VNNI rewrite of the IQ2_S dot was prototyped and measured at
40.9 vs 39.3 GMAC/s (+4%): the 1024-entry grid expansion, not the MAC, is the
bottleneck. So converting the expert tensors to Q2_0 is the lever.

## Recipe

```bash
# 1. type list: every tensor at its current type, the 144 routed experts -> q2_0
python3 tools/make_expert_requant_types.py \
    --gguf-dir /path/to/UD-Q2_0 \
    --out /tmp/qwen_expert_types.txt \
    --target q2_0
# (needs libggml-base.so.0; pass --lib-dir <ggml-build>/src if not the default)

# 2. requantise (copies everything else byte-for-byte, converts only the experts)
llama-quantize --allow-requantize --keep-split \
    --tensor-type-file /tmp/qwen_expert_types.txt \
    <UD-Q2_0>/Qwen3.8-Flash-Next-UD-Q2_0-00001-of-00003.gguf \
    /data/sdb/qwen38-q2_0exps/qwen38-q2_0exps.gguf q2_k 12
```

- `--keep-split` keeps three shards, which is what the loader expects for a
  directory `model_path`.
- The positional `q2_k` is only the *default*; every tensor is listed explicitly,
  so no other tensor type changes (verified: 812 manual overrides logged, and the
  non-expert tensors are copied).
- Size: 65.7 GiB in -> **62.6 GiB** out (Q2_0 is 2.0625 bpw vs IQ2_S 2.5625).
  Build time ~21 min on 12 threads; needs ~63 GiB free at the destination.
- Nothing of the original model is modified.

## Measured result

16K, 15,639-token prompt, 64 generated, 3/5 reps + warmup, `cc6bb49`,
provenance PASS `dirty=False`:

| | UD-Q2_0 (IQ2_S experts) | Q2_0 experts | delta |
|---|---:|---:|---:|
| plain prefill | 1,999.78 | **2,082.27** (3 reps) / 2,069.54 (5 reps) | +4.1% |
| plain decode | 47.79 | **60.26** (5 reps, 59.73-60.84) | +26% |
| MTP decode | 58.26 | **74.13** (3 reps, 63.01-74.19) | +27% |
| MTP prefill | 1,985.97 | 2,048.07 | +3.1% |

Hot-set sweep on the new artifact (auto-K no longer clamps: `hot=15.45 GiB
(12000 experts) required=20.96 available=23.33`):

| K | plain | MTP |
|---|---:|---:|
| 11,000 | 59.89 | 71.33 |
| **12,000** | **60.26** | **74.13** |
| 13,500 | 57.27 | — |
| 14,500 | 57.93 | — |

12,000 is the optimum; the freed VRAM is worth more as promotion headroom than
as extra resident experts.

## Configs and numerics

- `configs/bench/qwen38-flash-q2_0exps-mtp.toml` (spec draft, K=12,000)
- `configs/bench/qwen38-flash-q2_0exps-plain.toml` (K=12,000)
- Both set `model_path = "/data/sdb/qwen38-q2_0exps"` and `context_size = 16384`;
  edit `model_path` if the artifact lives elsewhere.

**Numerics change.** This is a different checkpoint, so the old teacher-forced
reference (`step0 0x29fa2818f67dee5b`) is obsolete. New 64-step baseline on the
requantised artifact: **step0 `0x62fed2738a43c623`**, full list in
`build_mtp_results/2026-11-11-q2_0exps/hashes-q2_0exps.txt`.

Gates on the measured build: `--full-fit` PASS, `[MOE-GRAPH-GATE]
memory_plan=fits layered_s1_forwards=0 legacy_s1_expert_dispatches=0`, draft
acceptance 74.0%.
