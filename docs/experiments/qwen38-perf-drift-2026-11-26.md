# Qwen 3.8 Flash 16K decode drift after an OS update (2026-11-26)

Host A (RTX 3090 + RTX 5060 Ti, Xeon W-2235 6C/12T). Model, draft, prompt and configs as in
`configs/bench/perf-baselines.md` ("Qwen 3.8 Flash Next ... 16K"). Raw logs: `build_mtp_results/2026-11-26-qwen38-mtp-regression/`,
`build_mtp_results/2026-11-26-qwen38-mtp-exact/` (untracked).

## Symptom

| 16K, one RTX 3090 | 2026-11-14 baseline (`0111db7`) | 2026-11-26 before the fix |
|---|---|---|
| plain decode, 64 tokens | 60.69 (59.22-61.01) | 25-42 per rep, both `0111db7` and master |
| MTP decode, 64 tokens | 72.99 (71.71-74.26) | 18-75 per rep, identical cycle counts in every rep |

The Nov 14 commit itself reproduced the slowdown, so no bisect was needed: it was not a code regression.

## What changed on the machine

`/var/log/pacman.log`, 2026-11-15 02:27, six hours after the baseline: NVIDIA open driver 615.78.08 -> 620.70.06, kernel
linux-cachyos-lts 6.18.55 -> 6.18.60, systemd 262.1 -> 262.2, cachyos-settings 1.4.1 -> 1.4.4 (diffed: only oomd slice
drop-ins and dirty-page ratios). The OS stays as is (policy: the engine must tolerate OS updates; never ask to pin or roll
back the kernel or driver).

## How it was tracked

1. **Same commit, same config, same command.** `0111db7` rebuilt in a worktree, run back to back with master: equal, so
   code was ruled out. Config, model, draft-vocab content and prompt content checked identical to the baseline commit.
2. **GPU vs CPU split** (nsys `-t cuda,osrt`, plain decode): GPU graph work ~13 ms/token, unchanged; the token took 33 ms
   against 16.5 at baseline. The extra time was host side.
3. **Lane counters** (`[OPTION-B-EARLY-READY]`, per layer): the CPU cold-expert work had a median of 1.1 ms/token but a
   mean of 17-31 ms/token: rare, very long calls.
4. **Kernel counters** (`/proc/vmstat` deltas): no direct reclaim, compaction or swap; 9 major faults. Memory ruled out.
5. **Per-thread scheduler stats** (`/proc/<pid>/task/*/schedstat`, `status` ctxt_switches, sampled 1 Hz during decode):
   every pinned decode worker took 2,000+ involuntary context switches per 20 s; four prefetch threads (`usleep(200)` poll
   loop, `memory/async_prefetcher.hpp`) were runnable-but-waiting 7.6 s each.
6. **Isolating causes:** `prefetch_worker_threads = 0` -> plain 41-54 tok/s; decode pool 10 instead of 12 threads
   (new key `qwen4exp_decode_cpu_threads`) -> 45-60 with prefetch, 60.5-62.2 without.
7. **MTP on identical text** (`ZEROMOE_MTP_FOLLOW_DUMP` to record, `ZEROMOE_MTP_FOLLOW_FILE` to replay, ms per cycle =
   tokens / tok/s / cycles, interleaved A/B): master and `0111db7` + fix cost the same per cycle (31.3-32.6 ms), 10 and 12
   decode threads equal, and the per-round nsys breakdown (`tools/mtp_gap_report.py` plus NVTX ranges) matched the Nov 13
   kernel budget (18.2 vs 18.0 ms GPU busy, 3,264 kernels per window).
8. **Engine flags on identical text** (experiment branch, not merged): decode pool poll 0/100, physical-core-first
   pinning, CUDA `yield` sync, reserve trim 1200/1500 MiB: all within noise (31.4-32.5 ms/cycle). Pinning with 11 threads on
   12 CPUs collapsed to 411 ms/cycle.
9. **Hot-set size:** the driver leaves slightly less VRAM, so the same config admits 12,059 experts instead of 12,082.
   Restoring 12,082 (K = 12,082, trim 900) changes the free-running text, not the cost per cycle: 400 tokens 85.7 / 87.4
   tok/s (145 cycles), 64 tokens 68.8 (29 cycles).

## Root cause

The Qwen4Exp decode graph's CPU threadpool pinned one worker to every logical CPU (since `2a8d643`, 2026-11-11, when 12
threads measured faster than 10). With no CPU left over, the decode thread (spinning on the GPU), CUDA's threads, four
prefetch workers polling every 200 us and any other process had to preempt a pinned worker, and the whole team waited at
its barrier. The OS update made those preemptions frequent; the design had no margin for them.

## What was changed (master)

| commit | change | effect (16K plain, host A) |
|---|---|---|
| `c588186` | decode CPU pool = logical CPUs - 2 by default; `qwen4exp_decode_cpu_threads = N` overrides | 25-38 -> 45-60 (prefetch on) |
| `d121d66` | idle prefetch workers block on an atomic hint sequence instead of `usleep(200)` polling | -> 54.7-60.9 (median 58.6 / 59.9) |
| `0412f49` | `zeromoe_tests` links `remote_expert_lane.cpp` and `zeromoe_net` (the native suite had not linked since 2026-11-08) | builds again |

Checks: DeepSeek V4.1 single-host gate identical tokens and 31.84 tok/s (31.76 before); CPU component suite 46/46 PASS;
`--full-fit` PASS on plain and MTP.

## Result

Plain decode is within 1.4-3.4% of the Nov 14 baseline. MTP cost per cycle matches it (31.3-32.6 against 31.16 ms); the
free-running MTP headline moves with the generated text (74.5 to 87.4 tok/s at 400 tokens on the same build), which is why
MTP is now compared on the tracked reference text `bench/qwen38/reference/p16k_s1-mtp-400.tokens`.

## If a similar drift happens again

1. Rebuild the baseline commit in a worktree and run it with the same command. Equal to master means environment, not code;
   faster than master means bisect.
2. Check `pacman.log` (or the distribution's package log) for kernel/driver/firmware updates since the baseline date.
3. Split GPU and CPU time first: nsys GPU busy per token or per verify window against the recorded budget. GPU unchanged ->
   look at the host.
4. Compare median and mean of the per-layer lane CPU time (`[OPTION-B-EARLY-READY]` lines). A large mean/median gap is a
   scheduling stall, not slower kernels.
5. Rule out memory with `/proc/vmstat` deltas over a run (`pgscan_direct`, `allocstall_*`, `compact_stall`, `pswpin`,
   `pgmajfault`).
6. Sample `/proc/<pid>/task/*/schedstat` and `nonvoluntary_ctxt_switches` during decode. Look for pinned workers being
   preempted and for threads that are runnable without doing work (poll loops).
7. Keep spare CPUs for non-pool threads; never pin a worker to every logical CPU. Make idle threads block, not poll.
8. For MTP, always compare ms per cycle on the reference text, and check the hot-set admission line
   (`[OPTION-B] decode hotset admission: selected=...`): a driver that keeps more VRAM shrinks the hot set and changes the
   free-running text.
9. Check other load first: `nvidia-smi`, `pgrep -af 'zeromoe|llama|copilot'`, `/proc/loadavg`.
