# GLM-5.3 on two hosts: every decode lever tried (2026-11-24 to 2026-11-26)

Goal: plain decode above 10 tok/s for GLM-5.3 on two hosts. Reached 5.0 tok/s (200.6 ms/token). This page lists each
lever, what it measured, and whether it was merged. Model-level recipe and history: `docs/models/glm53.md`.

**Setup for every number below** (unless stated): host A RTX 3090 + RTX 5060 Ti (CoreEngine), Xeon W-2235 6 cores,
DRAM 64 GB/s; host B RTX 3090 + RTX 2080 Ti (CoreEngine), Xeon W-2255 10 cores, DRAM 86 GB/s; 10 GbE between them
(ConnectX MT26448, RoCE v1). GLM-5.3 UD-IQ2_M (`glm-dsa`, 78 layers + NextN, 256 experts, top-8, 11.3 MB per expert;
gate/up IQ2_XXS, down IQ3_XXS), split at layer 40 (A owns 0-39, B 40-77). 22-token prompt, 96 decode tokens forced
from one reference run (`bench/glm53/cluster/run-pair.sh`, `--threads 10` on host B). Configs
`configs/cluster/glm53_split40_{a,b}.toml`. No expert is read from disk on either host.

## Where the code lives

- **Merged to master:** the levers marked *kept* below (squashed commit "GLM-5.3 (glm-dsa) on two hosts: layer
  ranges, auto hot sets, balanced CPU/assist split, chunked prefill").
- **Branch `experiment/glm53-two-host-levers`** (= tag `archive/glm53-two-host-full-2026-11-26`, plus this page):
  the full development history with every lever, including the *removed* ones. Build it like master; host B must be
  built at the same commit. The experiment-only switches on that branch:
  - expert helper: `graph_expert_helper_peer = "host:port"` (owner), `graph_expert_helper_port = N` (peer),
    `graph_expert_helper_share = 0.5`; RDMA is used automatically when ibverbs is found at build time
    (`models/graph/rdma_link.hpp`), else TCP;
  - MTP: master `--cluster-mtp`, head node `spec_type = "draft-mtp"` with a model folder that holds `token_embd.weight`;
    2-token steps without drafting: master `--cluster-decode-pairs`.

## Result table (cumulative, kept levers)

| lever | A ms | B ms | tok/s |
|---|---|---|---|
| start: hot set on the 3090 only | 145 | 153 | 3.35 |
| auto hot sets on all four GPUs | 131 | 148 | 3.6 |
| CPU / GPU-assist split by measured per-expert cost | 107 | 102 | 4.8 |
| prefill in 63-token chunks with sized VRAM reserves (long prompts) | 110.5 | 104.7 | 4.6 |
| phase cache on both CoreEngine GPUs, pilot N+1 prefetch on host A | 105.2 | 103.0 | 4.8 |
| OpenMP spin-wait on cluster nodes | 104.3 | 96.1 | **5.0** |

Final check after the cleanup (commit 9903b5d on both hosts): 200.64 ms/token (A 104.34 + B 96.05 + link 0.25),
5.0 tok/s. Host B per token: 55% of routed experts from VRAM, 17% prefetched to the GPU, 5% GPU assist, 23% CPU lane.

## Kept levers

- **Auto hot sets** (`graph_core_hot_gib`, `graph_gpu1_hot_gib`, both auto for GLM): the CoreEngine GPU held no
  experts before (GLM's pin preload does not run under the graph). Auto = free VRAM - dense weights - workspace
  (2.25 GiB + 1.75 GiB + 0.85 MiB per prefill-chunk token). 3.35 -> 3.6 tok/s.
- **Balanced CPU / GPU assist split:** the old fixed split sent half the cold experts over the x8 CoreEngine link
  and the lane waited ~50 ms/token. The lane now splits by a running per-expert cost of each path (CPU 0.44-0.67 ms,
  assist 1.6-2.8 ms). 3.6 -> 4.8 tok/s.
- **Chunked prefill** (`graph_prefill_chunk`, default 63 for GLM): 128- and 256-token chunks ran the 3090 out of
  memory; any prompt length now fits. Costs ~3% decode (more VRAM reserved).
- **Pilot N+1 prefetch** (`graph_pilot_copy`, stage K=2, pinned experts only, never waited for): pilot precision by
  rank 84-95% / 65-82% / 45-66%; helps host A (110.5 -> ~105 ms), costs host B (faster CPU), so only host A's config
  enables it. Unpinned experts through a bounce buffer, or K=3: 3.3-3.9 tok/s.
- **Phase cache** on both CoreEngine GPUs (decode-only extension, `graph_phase_cache_mib`).
- **OpenMP spin-wait:** a cluster node re-executes itself with `OMP_WAIT_POLICY=active` unless the caller set a
  policy: 206.4 -> 201.6 ms/token. `OMP_PROC_BIND=close OMP_PLACES=cores` on top: 203.6 ms (no gain).
- **Route tap fix:** `update_partial_routes` was never called, so the decode usage recording was dead.

## Removed levers (on the experiment branch only)

| lever | result | why it lost |
|---|---|---|
| Expert helper over TCP (both hosts compute the same layer: each layer's cold experts split by usage mass) | 4.4-4.7 tok/s at share 0.5; 4.2 with spin-wait | the peer computes ~3 experts per request in 1.6-2.0 ms (0.8 ms/expert vs 0.37 ms in a bench), plus ~0.5 ms link and wake-up; the owner still blocks ~1.2 ms. Spin-waiting lane threads compete with the helper for host A's 6 cores. mlock of the peer's share changed nothing. |
| Expert helper over RDMA (RoCE, ibverbs RC queue pairs, `rdma_link.hpp`) | 3.6 tok/s (OpenMP passive) | link round trip 143.6 us at 24 KB vs 191.5 us TCP (`ibv_rc_pingpong`: 131.6 us, 8 us at 64 B); peer compute 2.2-3.2 ms per request dominates. The link is never the bottleneck (~0.25 ms/token at the layer boundary). |
| 2-token decode steps (decode graph, CPU lane and GPU assist at S = 2; the MTP verify shape) | 361 ms per step = 1.80x a 1-token step; 88/96 predictions equal | cold experts are CPU-bound and grow with the union of both tokens' routes. Through the prompt graph a 2-token step was 2.1x. |
| NextN drafting on host B (layered `glm_mtp_forward` after each step) | 58.3% acceptance on forced tokens, 132-185 ms per draft | the layered NextN block runs its experts outside the graph. |
| Full MTP loop ([token, draft] verified as one 2-token step, accept/reject on host B, KV row rewritten on reject) | 67.2% accepted, 1.67 tokens/step, 3.62 tok/s | step 1.8x + draft ~185 ms. Best case with llama.cpp's 90.4% acceptance and a ~5 ms in-graph NextN block: (361 + 5) / 1.9 = 193 ms/token, ~3.5%. |
| Gather-based IQ2_XXS CPU dot (one AVX-512 `vpgatherqq` per 64 weights) | bit-identical, 2.7x slower (1.44 vs 3.87 GB/s per core) | not built into the engine. ggml's AVX-512 paths are already bound by the 256-entry grid lookups (no VBMI on Cascade Lake); bench 18-21 GB/s on host A, 30-33 GB/s on host B. |
| Usage profile from ~3,000 greedy tokens (6 prompts x 512) | held-out prompt 4.2 vs 4.6 tok/s, VRAM share 41% vs 49% | greedy generations loop and skew the counts; the configs keep the ~59-token profile. |

Reference: llama.cpp 8baabd53b NextN acceptance (`--spec-type draft-mtp --spec-draft-n-max 1`, held-out compiler
prompt, greedy, 160 tokens): 90.4% (75/83), 1.90 tokens per verify step.

## What limits decode

Only ~55% of each token's routed experts fit in the four GPUs' VRAM (~75 GB total); the rest run on CPUs that are
at their grid-lookup limit or cross PCIe (12.3 GB/s on a 3090, 6.2-6.9 GB/s on the 5060 Ti / 2080 Ti). The cross-host
link costs ~0.25 ms/token. Levers that would move the number: more VRAM, or a CPU with VBMI (in-register grid
lookups). MTP becomes worth revisiting only with an in-graph NextN block and a 2-token step well below 1.8x.
