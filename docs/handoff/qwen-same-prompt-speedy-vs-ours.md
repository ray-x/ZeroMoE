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

## Regression localisation (same day, no rebuilds)

### The window's MoE span dominates, and it is context-independent

`[QWEN4EXP-WINDOW-BREAKDOWN]` at the 29-token prompt (markers on, ~1.8x
inflated; decode 43.66 vs 42.42 without):

```
S=4  attn=9.70  hc=1.69  moe=85.23-97.14  gap=0.07  total=96.68-108.59 ms
```

At 15.6K the same line was `attn=27.7 hc=4.4 moe=58.6`. Attention grows with
context (9.7 -> 27.7); **MoE does not** (85-97 -> 59-71, i.e. the short-context
window is if anything worse). So the per-cycle cost is the MoE span, not
attention and not the verify-mode choice (window 42.42 vs stepwise 43.66).

### Part of the loss is config, not code

Running the documented v0.0.1 config (`configs/bench/qwen38-flash-q2_0-mtp.toml`:
13,000-expert hot set, `expert_promotion="on"`, `graph_mtp_prompt_window=512`,
3 drafts) with the current binary:

| config | decode | acceptance | cycles | ms/cycle |
|---|---:|---:|---:|---:|
| my earlier ad-hoc (12,000 top-K, window 256) | 42.42 | 67.2% | 154 | 71 |
| documented v0.0.1 config | **50.39** | 73.2% | 145 | 63 |
| v0.0.1 binary (`ea2b200`) | **83.0** | 79.3% | ~135 | 41 |

So ~8 tok/s is configuration (hot set size + promotion + prompt window), and
~22 ms/cycle is still code-level regression between `ea2b200` and HEAD.

### What a bisect now needs

A build of `ea2b200`-equivalent code to confirm 41 ms/cycle reproduces on this
box, then a bisect over the window/MoE path: `650d195` (F16 decode KV),
`75d9f3a` (GDN snapshot lifetime), `7ab6f57`/`c60358f` (decode admission + MTP
draft-head reserve), `9136757` (per-token step times), plus this session's
`ef2b5e8` (GDN state copies expanded inline) which is the only session commit
that touches decode-side node ordering. `restores` is 58-76 per run, so the
checkpoint/rollback path is a co-suspect with the window MoE span.

## Bisect log

| step | change | MTP decode (palin, 463) | verdict |
|---|---|---:|---|
| baseline cfg, current HEAD | — | 50.39 | reference for the bisect |
| `ef2b5e8` reverted | inline GDN state-copy expansion | **51.49** | NOT the regression (+1.1%, noise) |

Next candidates, in cost order: `650d195` (F16 decode KV), `75d9f3a` (GDN
snapshot lifetime), `9136757` (per-token step times), `7ab6f57`/`c60358f`
(decode admission + MTP draft-head reserve).

The key open question the numbers point at: the window's MoE span is ~47-54 ms
real for 4 tokens (~12-13 ms/token) against 10.6 ms for an S=1 token, i.e. it is
per-token cost wearing a window label. Either the early-ready lane is invoked
once per token inside the window (n_tok=1 x4) instead of once with n_tok=4, or
the window's MoE is built per token rather than as one [D,S] op. One log line in
the lane's window path (calls, n_tok) settles it before any further revert work.
