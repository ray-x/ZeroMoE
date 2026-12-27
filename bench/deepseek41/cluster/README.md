# DeepSeek V4.1 Flash, two-host cluster (split 20)

Host A (this box): RTX 3090 + RTX 5060 Ti, layers [0,20), master, DSpark draft on the 5060 Ti.
Host B (10.0.0.2): RTX 3090 + RTX 2080 Ti, layers [20,40). Control over 1 GbE (10.0.0.x), cluster traffic over 10 GbE
(10.0.1.x, driver `LINK_B`, default 10.0.1.2). PCIe 3.0.
Model: DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS (5 shards) + Engram IQ4_NL; draft Lucebox DSpark Q2K/Q4K.

Layer 20 must stay on host B: layers 20-39 read layer 20's compressed KV (kv_source_layers 2, 8, 14, 20), so the only
two-host splits are 20/20 or ones that give host B more layers.

## Setup

- Host A binary: `.worktrees/dsv41-rdma-overlap/build_dsv41/zeromoe`; host B: `/home/ray/zeromoe-dsv41-rdma/build/zeromoe`
  (same commit and a clean tree; the handshake refuses differing or dirty builds). Both link a worktree-local ggml with
  patch 0021 (`scripts/build_ggml.sh build_ggml_iq1m`, CUDA 86;120a on A, 75;86 on B). Sync host B with a git bundle and
  rebuild both after commits. Untracked files in the tree mark the build dirty: list them in `.git/info/exclude`.
- `FORCED=1` replays `forced-tokens.txt` (tracked: 1,536 decode token ids of the long document after
  `long-prompt-tokens.txt`, one per line) as the decode tokens: use it to compare cache policies
  on identical text (free-running text loops at different points and changes misses).
- Host A's configs load the model from a directory holding symlinks to shards 1-5:
  `/home/ray/vllm-workspace/gsq-model-shards/`.
- Prompts: `prompt-tokens.txt` (benchmark, 959 tokens), `long-prompt-tokens.txt` (1,338 tokens of
  docs/design/expert-promotion.md), `long2-prompt-tokens.txt` (2,406 tokens of the same document).
- Check that the GPUs on both hosts are idle first. Results go to `$OUT_ROOT/<name>` (gitignored build_mtp_results).

## Best recipes (commit 4583996)

Common: `B_GPUS=0,1 BOMP=passive`. The best-recipe configs set the eviction frequency bonus 4,096 and gradual
re-pinning, 4 swaps per pass, min 2 hits (config keys `expert_evict_freq_bonus`, `expert_repin`, `expert_repin_swaps`,
`expert_repin_min_hits`). A re-pin swap may replace a cold pin on the other GPU through an async upload from the DDR
copy between passes: forced long-document plain decode 26.7 -> 28.9 tok/s. Prefill needs no switches.

Lossless pipelined DSpark decode (fastest; same tokens as plain decode):

    CFG_A=deepseek41_split20_best_a_dspark.toml CFG_B=deepseek41_split20_best_b.toml \
    LIVE=512 <common> ./run-pair.sh <name>

The draft is `spec_draft_model` in host A's config. Host A runs it on its second GPU and tells host B at connection which
hidden states to send back, so host B's config is the same for both kinds of run.

Plain decode: `CFG_A=deepseek41_split20_best_a_plain.toml CFG_B=deepseek41_split20_best_b.toml LIVE=512 <common>`.
Long document: add `PROMPT=long-prompt-tokens.txt LIVE=1536`.
Prompts of ~2,400 tokens: `deepseek41_split20_longprompt_{a,b}.toml` (1.5 GB smaller 3090 caches, 1 GB smaller 5060 Ti
cache; single-step prefill workspace grows with the prompt and the memory plan does not count it).
UD-IQ2_XXS: `deepseek41_ud_split20_longprompt_{a,b}.toml` (also 1.4 GB smaller on host B's 2080 Ti). With the regular UD
configs a 2,406-token prompt fails on host A's 3090; the longprompt pair prefills it at 118.9 tok/s and costs about 4% of
decode speed (21.5 against 22.3 tok/s).
Alternatively keep the regular UD configs and add `graph_prefill_chunk = <about half the prompt>` (multiple of 8) to
host A's config: the prompt then goes in chunks pipelined across the hosts (2,406 tokens: 18.7 s, decode 22.7 tok/s).

| run (10 GbE) | tok/s |
|---|---:|
| pipelined DSpark, benchmark prompt, 512 tokens (6421508) | 41.51 |
| plain, benchmark prompt, 512 tokens (6421508) | 29.2-29.3 |
| plain, long document, 1,536 forced tokens (no repetition) | **28.9-29.0** (was 26.7) |
| prefill 1,338 tokens (best_* configs) | 164.6 |
| prefill 2,406 tokens (longprompt configs) | **218.8** |

The single-host DeepSeek defaults (auto/split CPU lane, 7 prefill rounds, 18 helper slots) lose on two hosts: 2026-12-14 A/B
plain 25.0 vs 29.7 tok/s, prefill 123 vs 166, DSpark 33.1 vs 41.1 (`configs/bench/perf-baselines.md`). Keep h2d.

Details, rejected experiments and raw numbers: `build_mtp_results/2026-11-23-dsv41-rdma-overlap/summary.md` and
`build_mtp_results/2026-11-21-dsv41-verify-cluster/dspark-summary.md`.
