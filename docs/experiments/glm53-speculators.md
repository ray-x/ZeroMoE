# GLM-5.3 speculators: MTP (NextN) vs DSpark vs DFlash2 (2026-11-26)

**Decision: keep MTP (the model's NextN block) for GLM-5.3.** DSpark and DFlash2 are not more accurate at the
next token, which is all the two-host pipeline uses, and they cost 1.4-2.5 GB of VRAM that would otherwise hold hot
experts. A shared Qwen3-backbone block drafter (DFlash, DFlash2, DSpark; compiled, never run) and a generic tap hook
are on branch `experiment/block-drafter`, the starting point for one speculation package with DeepSeek's DSpark
(models/deepseek/dspark_draft.*, engine.dspark_features) and the pipelined driver loop.

## Next-token acceptance (one draft per verify step)

llama.cpp 8baabd53b + a one-line glm-dsa patch that publishes layer inputs (DFlash/DSpark taps; recorded with the
host-B build as LOCAL-PATCHES.diff), GLM-5.3 UD-IQ2_M target (experts on CPU, mmapped from disk, so tok/s are not
speed results), host A RTX 3090 + RTX 5060 Ti, greedy, 160 tokens, `--spec-draft-n-max 1`.

| prompt | MTP (NextN) | DSpark Q8_0 | DFlash2 Q8_0 |
|---|---|---|---|
| compiler (chat request) | 90.4% (75/83) | 92.7% (76/82) | 88.1% (74/84) |
| p1, LRU cache (`bench/glm53/cluster/profile-prompts/p1.txt`) | 84.9% (73/86) | 79.5% (70/88) | - |
| p2 | 88.1% (74/84) | 85.9% (73/85) | - |
| p3 | 84.9% (73/86) | 87.1% (74/85) | - |
| **combined** | **87.0%** (295/339) | **86.2%** (293/340) | - |

In the two-host pipeline a miss costs one extra host-A pass, so the token time is about A's pass x (1 + miss
rate): a 2-point acceptance difference is ~2% of decode either way.

## VRAM (drafter weights + context cache, 2048 positions)

| speculator | on the GPU | notes |
|---|---|---|
| MTP (NextN) | ~0.3 GB | dense block only; its 256 experts (3.26 GiB) in host RAM on the CPU; 4.3 ms per draft |
| DSpark Q8_0 | ~1.4 GB | 3 layers (1.24 GiB) + 192 MiB cache; BF16 2.33 GiB |
| DFlash2 Q8_0 | ~2.5 GB | 6 layers (2.43 GiB) + 96 MiB cache |

All three also need the target's LM head (output.weight, 510 MB); llama.cpp shares the target's copy.

## Checkpoints and conversion

- DSpark: RedHatAI/GLM-5.3-speculator.dspark (3 Qwen3-style layers, 64 heads x 64, taps 2, 20, 39, 58, 75, block 8,
  Markov rank 256, confidence head) -> `GLM-5.3-speculator.dspark-{Q8_0,BF16}.gguf`.
- DFlash2: incoai/GLM-5.3-DFlash2 (6 layers, dynamic conv, selector top-16, taps 5, 19, 33, 47, 61, 75 as layer
  outputs) -> GGUF taps 6, 20, 34, 48, 62, 76. Removed after the test.
- `tools/convert_dflash_gguf.py` converts both: z-lab/incoai DFlash checkpoints index layer outputs
  (`hidden_states[layer_id + 1]`), so the GGUF gets id + 1 (the published GLM-5.3-Flash DFlash2 GGUF does the same);
  speculators DSpark checkpoints keep their aux layer ids; DSpark block attention is causal
  (`sliding_window_non_causal: false`).
