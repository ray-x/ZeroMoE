# DeepSeek V4.1 two-host next-actions review

Reviewed branch `perf/dsv41-two-host` at `8d848aa2`. This file gives
absolute paths in plain text for terminal users.

## Full-graph CUDA MoE onboarding

The onboarding and acceptance contract lives here.

```text
/home/ray/Projects/ZeroMoE/docs/design/full-graph-model-onboarding.md
```

The opportunity handoff reviewed for this note lives here.

```text
/home/ray/Projects/ZeroMoE-handoff/dsv41-two-host-opportunities-2026-12-17.md
```

## Recommended order

1. **Fix provenance and repeat the baselines.** The saved logs record
   399.8 tok/s at 8K, 390.2 tok/s at 16K, and 27.4 tok/s steady decode.
   Both hosts passed full-fit checks, and each run's Host B executable
   failed provenance. Build from a selected source snapshot, verify
   executable manifests and the resolved GGML library hashes on both
   hosts, and make the launcher stop on a provenance failure. Review the
   scheduler sync bypass separately with tests for producer completion,
   buffer reuse, and host-buffer lifetime.
2. **Measure D1 and D2 together.** The ~5 ms/pair estimate covers traced
   route boundaries, including graph launch. The trace used 20 decode steps
   and B's `cpu` miss policy. The untraced baseline used 512 steps and B's
   `auto` policy. It logged about 0.91 ms/token across both hosts in the
   route callbacks, including uploads and payload work, with about
   0.067 ms/token in routing itself. Capture a matched `auto` workload,
   identify exclusive waits, and include D3's upload and merge dependencies.
   Test individual changes in repeated untraced runs.
3. **Start P1 correctness analysis in parallel.** Derive prompt skip
   from the loaded GGUF. Basalt's cutoff depends on prompt end, layer
   count, skip layer, and window size, with guards for compression,
   Engram placement, and session resume. Validate the cutoff on both
   sides of chunk boundaries, including first decode and resume or
   rollback. Host A's measured compute alone caps prefill near 655 tok/s
   at 8K and 597 tok/s at 16K if its work stays fixed. Reaching 1,000 tok/s
   also needs a Host A improvement.
4. **Measure P3 workspace and repeated uploads before implementing P2.**
   The 16K run uses smaller B caches and fewer dynamic slots than the
   8K run. Measure peak workspace by prompt position and repeated bytes
   by layer, expert, and GPU. Estimate the remaining reuse opportunity
   after prompt skip and account for activation storage and cross-host
   pipelining. The proposed 3× figure is an ideal H2D byte reduction.
5. **Apply the full-graph acceptance gates.** Compare teacher-forced
   pre-layer hidden states and routed IDs and weights against the matched
   llama.cpp reference. Check positive device-byte estimates and run the
   full-fit gate on both hosts. On the agreed workload enforce the
   30 tok/s absolute decode target alongside the relative llama.cpp
   floor. Retain the exact configs, environment, timings, and provenance.

## Source files and tools

```text
Pair launcher
/home/ray/Projects/ZeroMoE/.worktrees/dsv41-two-host/bench/deepseek41/cluster/run-pair.sh

Build provenance checker
/home/ray/Projects/ZeroMoE/.worktrees/dsv41-two-host/tools/build_provenance.py

Full-fit graph checker
/home/ray/Projects/ZeroMoE/.worktrees/dsv41-two-host/tools/check_full_graph_moe_run.py

Matched decode performance checker
/home/ray/Projects/ZeroMoE/.worktrees/dsv41-two-host/tools/check_full_graph_moe_perf.py

Existing DeepSeek decode cache design guide
/home/ray/Projects/ZeroMoE/.worktrees/dsv41-two-host/docs/design/deepseek41-decode-cache-policy.md

Basalt prompt-skip eligibility and execution
/home/ray/Projects/basalt/src/models/deepseek41/prefill.cpp

Basalt cutoff calculation and resume rules
/home/ray/Projects/basalt/src/models/deepseek41/prefill_plan.hpp
```

## Benchmark artifacts

```text
Untraced 959-prompt / 512-decode baseline
/home/ray/Projects/ZeroMoE/.worktrees/dsv41-two-host/build_mtp_results/2026-12-17-6455b529-ud-stage3/prefill-ab/current-base512

Host A decode trace
/home/ray/Projects/ZeroMoE/.worktrees/dsv41-two-host/build_mtp_results/2026-12-17-6455b529-ud-stage3/prefill-ab/trace-dec-cpu/dec-trace/master.sqlite

Host B decode trace
/home/ray/Projects/ZeroMoE/.worktrees/dsv41-two-host/build_mtp_results/2026-12-17-6455b529-ud-stage3/prefill-ab/trace-dec-cpu/worker.sqlite

8K prefill run and Host B configuration
/home/ray/Projects/ZeroMoE/.worktrees/dsv41-two-host/build_mtp_results/2026-12-17-6455b529-ud-stage3/prefill-ab/p8k-gate64-dyn1400
/home/ray/Projects/ZeroMoE/.worktrees/dsv41-two-host/build_mtp_results/2026-12-17-6455b529-ud-stage3/prefill-ab/p8k-gate64-dyn1400/node-b.toml

16K prefill run and Host B configuration
/home/ray/Projects/ZeroMoE/.worktrees/dsv41-two-host/build_mtp_results/2026-12-17-6455b529-ud-stage3/prefill-ab/p16k-gate64-fit
/home/ray/Projects/ZeroMoE/.worktrees/dsv41-two-host/build_mtp_results/2026-12-17-6455b529-ud-stage3/prefill-ab/p16k-gate64-fit/node-b.toml

8K prefill Host B trace
/home/ray/Projects/ZeroMoE/.worktrees/dsv41-two-host/build_mtp_results/2026-12-17-6455b529-ud-stage3/prefill-ab/trace-gate64-dyn1400/worker.sqlite
```
