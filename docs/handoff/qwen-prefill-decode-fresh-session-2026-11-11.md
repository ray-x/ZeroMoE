# Fresh-session brief: Qwen3.8-Flash-Next vs Speedy (2026-11-11)

Short, actionable starting point. Full evidence trail (profiles, A/B hashes, gate
outputs, every measurement and dead end) is in
[`qwen-prefill-decode-paused-2026-11-10.md`](qwen-prefill-decode-paused-2026-11-10.md).

## Where the code is

| item | value |
|---|---|
| source worktree | `/home/ray/Projects/ZeroMoE/.worktrees/qwen-launch-hiding` (branch `qwen-launch-hiding`) |
| HEAD | `d3273eb` — clean (`dirty=False`), provenance PASS |
| build tree | `/home/ray/Projects/ZeroMoE/.worktrees/_build_qkv_precision` (binary `zeromoe`) |
| ggml tree | `/home/ray/Projects/ZeroMoE/.worktrees/_ggml_qkv_precision/ggml-src`, build `.../ggml-build` |
| binary sha | `1dbb00ee9b2be765...`, `ggml_base=8baabd53b77d1c48...` |
| bench driver | `scripts/run_capped.sh -- <binary> bench --config <toml> ...` |

Rebuild after any source change (both trees):

```bash
cd /home/ray/Projects/ZeroMoE/.worktrees/_build_qkv_precision \
  && cmake . && cmake --build . -j12 --target zeromoe
```

## Verified performance at this HEAD

| workload | Zero | Speedy | gap |
|---|---:|---:|---:|
| 16K prefill | **1,727.28** tok/s | 2,142.28 | 1.24x |
| 16K decode | **46.18** tok/s (p50 20.68 ms) | 61.39 | 1.33x |
| 64K prefill | 1,621.85 | — | — |
| 64K decode | **36.63** tok/s | — | — |

Session start was 16K prefill 1,211.92 / decode 41.53 (1.77x / 1.48x), so the gap
closed on prefill from 1.77x to 1.24x; decode improved only via the F16 KV change.

## Landed, verified, bit-exact (each 64/64 identical raw-logits hashes)

| change | commit | effect |
|---|---|---|
| F16 decode KV cache | `9584e2b` | decode 41.53 -> 46.08 |
| Expert ring in the ggml scheduler (`patches/ggml/0021-...patch`) | `04f771e` | prefill 1,211.92 -> 1,423.61 (+17.5%) |
| Attention K/V + mask padded to a 256 multiple | `718c479` | 1,423.61 -> 1,632.80 (+14.7%) |
| Fused hyper-connection chain in prefill | `5441f6b` | 1,632.80 -> 1,727.28 (+5.7%) |
| Layer timing can run without the early-ready lane | `edc8e49` | unblocks per-node attribution |

Two of these are **opt-in env flags**, not defaults:

```
GGML_SCHED_RING_COPIES=1
ZEROMOE_QWEN4EXP_HC_FUSED_PREFILL=1
```

So the 1,727.28 figure above requires both flags; the attention padding is
unconditional. Consider whether the two flags should become default-on for the
Qwen adapter — that is a decision plus the usual verify cycle, and a plain run
without them has **not** been re-measured at this HEAD.

## Canonical bench commands

16K (config and prompt from the ring-scoped directory):

```bash
cd /home/ray/Projects/ZeroMoE/.worktrees/qwen-launch-hiding
d=build_mtp_results/2026-11-11-qwen38-prefill-ring-scoped
CUDA_VISIBLE_DEVICES=0 GGML_SCHED_RING_COPIES=1 ZEROMOE_QWEN4EXP_HC_FUSED_PREFILL=1 \
  scripts/run_capped.sh -- /home/ray/Projects/ZeroMoE/.worktrees/_build_qkv_precision/zeromoe \
  bench --config $d/config.toml --bench-prompt $d/prompt.txt \
  --bench-ngen 64 --bench-reps 3 --bench-warmup 1 --bench-out $d/bench-<label>.json
python3 tools/check_full_graph_moe_run.py $d/engine.log --full-fit --require-full-graph-prefill
```

64K: same command with `d=build_mtp_results/2026-11-10-qwen38-memory-plan-hotset`.

Provenance (must PASS before reporting any number):

```bash
python3 tools/build_provenance.py check \
  --binary /home/ray/Projects/ZeroMoE/.worktrees/_build_qkv_precision/zeromoe \
  --repo /home/ray/Projects/ZeroMoE/.worktrees/qwen-launch-hiding
```

Teacher-forced parity (run off, then on with the same token file):

```bash
CUDA_VISIBLE_DEVICES=0 ZEROMOE_LOG_DECODE_LOGITS=1 \
  ZEROMOE_GENERATED_TOKEN_FILE=$PWD/$d/tokens.txt ...   # produce tokens
CUDA_VISIBLE_DEVICES=0 <flags under test> ZEROMOE_LOG_DECODE_LOGITS=1 \
  ZEROMOE_TEACHER_FORCE_TOKEN_FILE=$PWD/$d/tokens.txt ...
# then diff `fnv64=0x...` per step from the two engine logs; expect 64/64
# reference step0 = 29fa2818f67dee5b
```

## Decode budget at this HEAD (per token, 20.9 ms)

```
submit        17.43   lane wait 9.93 (GPU pre-fork: attention/GDN/router, real compute)
                      lane CPU  3.87 (cold experts, partly overlapped)
                      gaps      5.04 (of which ~3.8 is the token boundary)
sync           1.64
output/state  ~1.47
sampling       0.34
```

Token boundary decomposition already measured: LM head 0.44 ms + logits D2H
0.22 ms + sync 1.64 + sampling 0.34, leaving **~1.8 ms submit-side per-token
setup**. Device argmax would recover at most ~0.4 ms (~2%) and changes sampling
semantics — do not bother.

## Next steps, in measured order

1. **Decode token boundary (~3.8 ms, ~18% of a token).** Host timestamps are
   exhausted. Add CUDA **event nodes** inside the decode builder at the LM head
   and at the logits copy, print the deltas, then A/B whatever dominates.
   Sequence: parity hash A/B -> 3-rep bench -> gate -> provenance.
2. **Applicability clause (still unmet).** The 256-padding already exists in GLM
   (`ggml_glm5next_graph_build_blocks.cpp:494`) and DeepSeek
   (`ggml_deepseek_v41_graph.cpp:521`); the scheduler ring provably cannot engage
   either (GLM uses its own offload pool, DeepSeek has no persistent host-weight
   copy path). The only way to evidence the clause is a change in the decode path
   both models execute (logits/sampling or KV update), applied and measured on one
   of them.
3. **Prefill residuals.** int8 attention kernel (prototype correct but 2.2x
   slower than F16 — needs a real rewrite, `build_mtp_results/2026-11-11-int8-attn-kernel/`);
   gate/up id-sort dedupe in `mul_mat_q` (~220 ms, 1 of 3 passes, corruption risk);
   more ring slots / deeper lookahead for the remaining copy exposure.

## Traps and invariants learned the hard way

- Ring: release it before the decode admission, or the ~2 GB residency shrinks
  the hot set (evicted 556 -> 2096, decode 46.2 -> 41.7).
- Ring: the reverse-hazard wait must use the event recorded at the **previous**
  copy (`hazard[k ^ 1]`); the two-back variant diverges at step 0.
- Ring: only contiguous host tensors may take the linear copy path.
- Attention padding: pad K/V and the mask **only**, never the token batch — the
  padded rows would advance the GDN recurrent state used by decode.
- `gqa_opt_applies` needs `K->ne[1] % 256 == 0`; missing it costs 1.73x
  (isolated: S=15639 161.55 ms vs S=15872 93.43 ms).
- The fused top-k reduction is **already running**
  (`moe_weighted_reduction_f32` 97.7 ms / 48 calls); the old "0.65 s recoverable"
  item was a mis-attribution — do not re-open it without re-reading the trace.
- Matmul is **not** a lever: ours 3,321 ms vs Speedy 3,652 ms across their
  `mul_mat_q` + `Kernel2` + bf16 GEMM.
- Eval-callback timing is per-node submission, so it is launch-latency dominated
  and unusable for 16K decode; use it only to name ops, nsys to weigh them.
- Layer timing is incompatible with the early-ready lane; the lane is now dropped
  when timing is on (`ggml_qwen4exp_graph_build_moe.cpp:992`).
