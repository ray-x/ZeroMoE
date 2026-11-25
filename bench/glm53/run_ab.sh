#!/bin/bash
# usage: run_ab.sh <tag> [key=value ...] -- one benchmark run of the TOML recipe; each key=value becomes
# --graph-<key> <value> (e.g. gpu1-hot-gib=18 offload-ddr-gib=64). Environment variables do not configure the graph.
cd "$(dirname "$0")/../.." && mkdir -p logs
tag=$1; shift
args=""
for kv in "$@"; do args+=" --graph-${kv%%=*} ${kv#*=}"; done
export GLM_ARGS="${GLM_ARGS:-}$args" NGEN=${NGEN:-80}
export PROMPT_TEXT="${PROMPT_TEXT:-Explain in detail how a transformer language model generates text, step by step.}"
rm -f logs/glm53_dsa_graph2gpu_tke.log
rc=0
./bench/glm53/run_dsa_graph2gpu.sh > logs/split_ab_$tag.out 2>&1 || rc=$?
test -f logs/glm53_dsa_graph2gpu_tke.log && cp logs/glm53_dsa_graph2gpu_tke.log logs/split_ab_$tag.log
test -f logs/glm53_dsa_graph2gpu_tke.stdout && cp logs/glm53_dsa_graph2gpu_tke.stdout logs/split_ab_$tag.stdout
exit "$rc"
