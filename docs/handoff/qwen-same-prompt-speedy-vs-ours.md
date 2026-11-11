# Same-prompt comparison: Speedy vs ZeroMoE, and our MTP regression

2026-11-11. Identical token ids (ours dumped via ZEROMOE_PROMPT_TOKEN_FILE),
29-token "palindrome" prompt from `bench/prompts/mtp_suite/p_palin.txt`,
463 generated tokens, greedy. Artifacts:
`build_mtp_results/2026-11-11-same-prompt-compare/`.

| engine | mode | decode tok/s | tokens/round | acceptance |
|---|---|---:|---:|---:|
| Speedy (`--spec 2`, no `--mtp`) | plain | **69.65** | 1.10 | 10.4% |
| Speedy (`--mtp .../mtp/rt`) | MTP | **93.49** | 1.70 | 69.1% |
| ZeroMoE HEAD (fbc0db3) | plain | **52.38** | — | — |
| ZeroMoE HEAD, k=3 window | MTP | **42.42** | 3.00 | 67.2% |
| ZeroMoE HEAD, k=3 stepwise | MTP | **43.66** | — | — |
| ZeroMoE v0.0.1 (`ea2b200`, 2026-10-28) | MTP | **83.0** | 3.43 | 79.3% |

## Our MTP regressed ~2x against our own baseline

Acceptance is essentially unchanged (67.2% vs 79.3%) and tokens/cycle is close
(3.00 vs 3.43), so the loss is cycle COST, not draft quality:

- v0.0.1: 463 tokens / 83.0 tok/s = 5.58 s over ~135 cycles = **41 ms/cycle**
- HEAD:   463 tokens / 42.42 tok/s = 10.9 s over 154 cycles = **71 ms/cycle**

+73% per cycle, and it is *context-independent* (the same ~68-71 ms window at a
29-token prompt and at 15.6K), so it is fixed per-window overhead in the verify
run, not attention growth. Both verify modes regress equally (window 42.42,
stepwise 43.66), so it is not the window-graph choice.

Counters from the run: `cycles=154 drafted=458 accepted=308 (67.2%)
emitted=463 batches=153 batch_tokens=611 draft_steps=565 restores=76`.

The next step is a bisect of the verify window between `ea2b200` (v0.0.1,
83 tok/s, 41 ms/cycle) and HEAD (71 ms/cycle). Candidate commits touching that
path: `650d195` F16 decode KV, `75d9f3a` GDN snapshot lifetime,
`7ab6f57`/`c60358f` decode admission + MTP draft-head reserve,
`9136757` decode admission shrink + per-token step times.

## Corrected reading of the earlier "MTP ceiling"

The earlier note that MTP tops out near 48-55 was measured only at 15.6K on a
regressed build. With the regression fixed, the historical short-context rate is
83 tok/s (1.72x over plain), and Speedy shows 93.49 on the same prompt.
At 15.6K the question is open again: Speedy keeps 1.52x (61.39 -> 93.21) while
our only 16K MTP numbers (48.49) come from the regressed build.

## Plain decode, same prompt

Speedy 69.65 vs ours 52.38 (1.33x) -- the same ratio as at 15.6K
(61.39 vs 48.37). So the plain-decode gap is context-independent; the MTP gap is
where the recoverable headroom is.
