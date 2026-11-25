# GLM-5.3 decode baseline (3090 + 5060 Ti, SSD-offloaded experts)

Full results, hardware, memory use and method: `docs/GLM5.3-baseline.md`.

Files:
- `glm53_dsa_core5060_retarget.toml` -- the baseline config (5060 Ti core + 3090 expert vault, `host_ram_gb = 100`).
- `run_dsa_graph2gpu.sh` -- launches one request (env recipe, strict full graph, O_DIRECT, offload store).
- `run_ab.sh <tag> [KEY=VALUE ...]` -- one benchmark run with the pilot defaults; the log is copied to `logs/split_ab_<tag>.{log,stdout}`. Overrides apply after the defaults.
- `preflight.sh` -- refuses to start when another engine or GPU user is running, and drops the page cache of the model files.

Recipe: every setting is in the TOML (the old `ZEROMOE_GLM5NEXT_*` variables are not read any more; the mapping
is in `docs/models/glm53.md`). Single host, short prompt:

    systemd-run --user --scope -p MemorySwapMax=0 env GLM_MODEL=<shard dir> GLM_MIRROR=<mirror dir> \
      bench/glm53/run_ab.sh peak            # extra settings: run_ab.sh <tag> gpu1-hot-gib=18 offload-ddr-gib=64

Two hosts: `cluster/run-pair.sh` with `configs/cluster/glm53_split40_{a,b}.toml`.
Needs ZEROMOE_BIN (default `./build/zeromoe`) built Release with the ggml tree that carries patches 0006/0007.
Set `GLM_MODEL` to the model file or shard directory (optionally `GLM_STORE`, `GLM_MIRROR`) before running;
the TOML and scripts use tracked usage profiles by default. Keep model weights and generated stores outside the repository.

Earlier-iteration scripts and configs (the `*_426.sh` runners, survey/route-trace scripts, `ab_pilot.sh`, `check/`, the first `glm53_dsa_graph*.toml`) are archived in
`obsolete/glm53-logs-scripts/`. They use the old `MOESTREAM_*` env vars and `./build/moestream`, and are kept as the record behind `configs/bench/perf-baselines.md`.
