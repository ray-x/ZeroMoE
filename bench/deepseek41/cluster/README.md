# DeepSeek V4.1 Flash, two-host cluster (split 20)

Host A (this box): RTX 3090 + RTX 5060 Ti, layers [0,20), master, DSpark draft on the 5060 Ti.
Host B (10.0.0.2): RTX 3090 + RTX 2080 Ti, layers [20,40). 1 GbE link, PCIe 3.0.
Model: DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS (5 shards) + Engram IQ4_NL; draft Lucebox DSpark Q2K/Q4K.

Layer 20 must stay on host B: layers 20-39 read layer 20's compressed KV (kv_source_layers 2, 8, 14, 20), so the only
two-host splits are 20/20 or ones that give host B more layers.

## Setup

- Host A binary: `.worktrees/dsv41-multitoken-decode/build_dsv41/zeromoe`; host B: `/home/ray/zeromoe-dsv41-verify`
  (same commit; the handshake refuses differing builds). Sync host B with a git bundle and rebuild both after commits.
- Host A's configs load the model from a directory holding symlinks to shards 1-5 only:
  `build_mtp_results/2026-11-21-dsv41-verify-cluster/dsv41-5shard/` (ln -s each
  `.../GSQ-RCO-IQ2_XXS/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-0000{1..5}-of-00006.gguf`).
- Prompts: `prompt-tokens.txt` (benchmark, 959 tokens), `long-prompt-tokens.txt` (1,338 tokens of
  docs/design/expert-promotion.md), `long2-prompt-tokens.txt` (2,406 tokens of the same document).
- Check that the GPUs on both hosts are idle first. Results go to `$OUT_ROOT/<name>` (gitignored build_mtp_results).

## Best recipes (commit 865bc7b)

Common: `B_GPUS=0,1 BOMP=passive EFB=4096 REPIN=1 RPS=4 RPH=2` (eviction frequency bonus 4,096 and gradual
re-pinning, 4 swaps per pass, min 2 hits; both are environment toggles, `ZEROMOE_EVICT_FREQ_BONUS` and `ZEROMOE_REPIN*`).

Lossless pipelined DSpark decode (fastest; same tokens as plain decode):

    CFG_A=deepseek41_split20_best_a_dspark.toml CFG_B=deepseek41_split20_best_b.toml \
    DSPARK=0.55 MDRAFT=1 PIPE=1 LIVE=512 <common> ./run-pair.sh <name>

Plain decode: `CFG_A=deepseek41_split20_best_a_plain.toml CFG_B=deepseek41_split20_best_b.toml LIVE=512 <common>`.
Long document: add `PROMPT=long-prompt-tokens.txt LIVE=1536`.
Prompts of ~2,400 tokens: `deepseek41_split20_longprompt_{a,b}.toml` (1.5 GB smaller 3090 caches, 1 GB smaller 5060 Ti
cache; single-step prefill workspace grows with the prompt and the memory plan does not count it).

| run | tok/s |
|---|---:|
| pipelined DSpark, benchmark prompt, 512 tokens | 39.28 / 40.33 / 38.88 (last: this driver and configs; control without draft chain 37.74 / 38.97) |
| pipelined DSpark, long document, 1,536 tokens | 39.00 / 39.73 (real-text windows 35.07 / 34.41, 36.03 / 35.19) |
| plain, benchmark prompt, 512 tokens | 26.4-27.7 |
| plain, long document, 1,536 tokens | 27.0 (windows 25.9 / 25.6 / 30.1 loop) |
| prefill, 1,338 tokens | 88 tok/s |
| prefill 2,406 tokens (long-prompt configs), then plain decode 512 | 104 tok/s, 23.6 tok/s |

Details, rejected experiments and raw numbers: `build_mtp_results/2026-11-21-dsv41-verify-cluster/dspark-summary.md`.
