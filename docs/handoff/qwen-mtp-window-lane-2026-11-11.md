# Qwen4Exp MTP: the verify window was not using the early-ready lane

2026-11-11. Source `qwen-launch-hiding`, commits `eea0dd5`, `a9af1f2`,
`423c8a4`. Artifacts: `build_mtp_results/2026-11-11-bisect/`.

## Result

| workload (16K, 15,639-token prompt, 64 generated, 3 reps + warmup) | before | now |
|---|---:|---:|
| decode plain | 48.37 | 48.09 (unchanged, within noise) |
| **decode MTP (k=2)** | **48.49** | **55.78** (55.78-56.04) |
| prefill plain | 2,024.04 | 2,010.68 (2005.81-2020.07) |
| prefill with MTP resident | ~1,970 | 1,996.6 |

29-token prompt, 463 generated, k=3, 12,000 requested hot (clamped 10,345):
MTP 50.39 -> **54.78** (63.4 -> 58.3 ms/cycle), acceptance unchanged
(145 cycles / 433 drafted / 317 accepted = 73.2%).

Gates on the 3-rep 16K MTP run: `[MOE-GRAPH-GATE] policy=required
memory_plan=fits graph_decode_runs=97 layered_s1_forwards=0
legacy_s1_expert_dispatches=0`; `tools/check_full_graph_moe_run.py --full-fit`
PASS; `tools/build_provenance.py check` PASS `dirty=False` at `423c8a4`.
Teacher-forced plain-path A/B: 64/64 identical, step0 `0x29fa2818f67dee5b`.

## What was wrong

`early_requested` required `g.S == 1`, so every MTP verify window built its
cold-expert branch as an ordinary in-graph CPU node: per layer the GPU waited
for the D2H of the layer input, the entire cold FFN on the CPU, then the H2D of
the result, serialised against the hot branch. Cold MoE was 85-97 ms of a ~100 ms
window (29-token prompt) and 58.6 ms at 15.6K.

`EarlyReadyLane` is `n_tok`-aware end to end -- `prepare()` sizes the private CPU
graph `[d,1,n_tok]`, the route tables `[n_tok,k]` and the cold output, and `run()`
unions the owned experts across the token rows before the residency load -- so
only the caller gate excluded windows. Enabling it for `S <= 8` is the fix.
Window numerics are unchanged (same fused operator, same routes): the per-run
draft counters match the pre-change build exactly (145 cycles / 433 drafted /
317 accepted).

`[MOE-GRAPH-GATE]` also reported `graph_decode_runs=0` for MTP even though every
window replays the decode graph, so the onboarding gate could not see the
deploys that actually ran. Each successful window replay is now accounted like
the S=1 path (`a9af1f2`).

## Draft reserve: 3 GiB -> 2.5 GiB (`423c8a4`)

The shared Q4_K_M draft loads 2,414,401,280 B of weights plus 2 MiB state and
~1.2 MiB workspace = 2.25 GiB, so the 3 GiB budget held 0.75 GiB that is never
allocated. That reserve is charged against the trunk hot set in the planner,
auto-K and decode admission; at 16K it cost ~350 hot experts.

`[OPTION-B] global top-K reduced 12000 -> 10460` (was 10107). Gain 54.00 ->
55.78 (+3.3%). `device_budget` is a ceiling check (weights+state+workspace must
fit), not an allocation size, so 2.5 GiB is safe with a 0.25 GiB cushion.

## Measured and rejected this round

| change | 16K MTP decode | verdict |
|---|---:|---|
| `graph_early_ready_prelaunch = true` (launch-ahead, patch 0004) | 53.67 | pregate engages, but slower; keep off |
| window cold experts via the unfused ggml path | 52.10 | fused operator is 7% better; keep it |
| `spec_draft_n_max = 3` | 49.84 | acceptance drops to 65.1% at 16K |
| draft reserve 3 GiB (previous) | 54.00 | 0.75 GiB of dead reservation |

## Where the remaining 4.2 tok/s is (55.78 -> 60)

16K window split (S=3, markers): `attn=8.52 hc=1.38 moe=28.7-39.4 gap=0.07
total=38.7-49.4 ms`. Cold MoE is still ~10 ms/token -- the same as an S=1 token,
i.e. DDR-bandwidth bound at ~30 GB/s. The cycle is 47.8 ms for 2.67 tokens.

Correction to the earlier record: our v0.0.1 binary (`ea2b200`, built here
against the same ggml) measures **49.43 tok/s** on the 29-token prompt, not 83.
At a pinned hot set of 9,000 experts v0.0.1 is 61.6 ms/cycle and HEAD was 71.9
before this change / 65.9 after, so ~4.3 ms/cycle of code-level difference
remains unexplained -- a 159-commit bisect is the way to find it, and it must
patch the window-lane gate into every candidate to be homogeneous.

Other levers, in order: trim the planner's over-provisioned construction reserve
(`kConstruction` 1 GiB + `kSafety` 256 MiB, worth ~+350-700 hot experts), and
the draft step cost (1.25 ms/draft vs Speedy's 0.23 ms/draft).
