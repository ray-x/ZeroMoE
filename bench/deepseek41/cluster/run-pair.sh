#!/usr/bin/env bash
# WDRAFT=1: draft on the worker (2080 Ti); MDRAFT=1: draft on the master (5060 Ti), worker sends taps.
# Usage: VERIFY_N=<0|2..8> VERIFY_ACCEPT=<greedy|all|cycle> run-pair.sh <name>
# Two-host DeepSeek V4.1 split 20: 959 prompt IDs + 64 forced decode IDs. VERIFY_N=0 (default): plain decode steps.
# Host A = this box (RTX 3090 + 5060 Ti), layers [0,20); host B (RTX 3090 + 2080 Ti), layers [20,40).
# Control (ssh, scp) over 10.0.0.2 (1 GbE); cluster traffic over LINK_B (default 10.0.1.2, 10 GbE).
set -euo pipefail
# B_GOMP_SPINCOUNT=1000000 bounds idle libgomp spinning on Host B.
# The value is interpolated into the remote shell command below.
if [[ -n ${B_GOMP_SPINCOUNT:-} && ! $B_GOMP_SPINCOUNT =~ ^[0-9]+$ ]]; then
  echo "B_GOMP_SPINCOUNT must be a nonnegative decimal integer" >&2
  exit 2
fi
NAME="$1"
HERE="$(cd "$(dirname "$0")" && pwd)"
# Configs and prompt files: a name in this directory, configs/cluster/<name>, or a path. Results go under OUT_ROOT
# (default: the gitignored build_mtp_results/<date>-dsv41-cluster of the main checkout).
REPO_ROOT="$(cd "$HERE/../../.." && pwd)"
OUT_ROOT="${OUT_ROOT:-/home/ray/Projects/ZeroMoE/build_mtp_results/2026-11-23-dsv41-rdma-overlap}"
resolve() { for c in "$HERE/$1" "$REPO_ROOT/configs/cluster/$1" "$1"; do [ -f "$c" ] && { echo "$c"; return; }; done; echo "missing: $1" >&2; exit 1; }
REPO_A="${REPO_A:-$REPO_ROOT}"
BIN_A=$REPO_A/build_dsv41/zeromoe
REPO_B="${REPO_B:-/home/ray/zeromoe-dsv41-rdma}"
BIN_B=$REPO_B/build/zeromoe
OUT="$OUT_ROOT/$NAME"; OUT_B="$REPO_B/build_mtp_results/2026-11-21-dsv41-verify-cluster/$NAME"
SSH="ssh -F /dev/null -o BatchMode=yes -o ConnectTimeout=8 ray@10.0.0.2"
mkdir -p "$OUT"; CFG_B="${CFG_B:-node-b.toml}"
CFG_A="${CFG_A:-node-a.toml}"
CFG_A="$(resolve "$CFG_A")"; CFG_B="$(resolve "$CFG_B")"
cp "$CFG_A" "$OUT/node-a.toml"; cp "$CFG_B" "$OUT/node-b.toml"
# DSpark speculation settings are config keys (core/engine_config.hpp), written as root keys at the top of each node config.
add_lines() {  # <lines> <toml>: a key already in the config is replaced
  [ -n "$1" ] || return 0
  local k; for k in $(printf '%s\n' "$1" | sed -n 's/^\([a-z0-9_]*\) *=.*/\1/p'); do sed -i "/^$k *=/d" "$2"; done
  printf '%s\n' "$1" | cat - "$2" > "$2.tmp" && mv "$2.tmp" "$2"
}
DRAFT_B="${DRAFT_B:-/home/ray/models/Lucebox-DSpark-draft-Q2K-Q4K.dflash.sp.gguf}"
TARGET_B="${TARGET_B:-/home/ray/models/DeepSeek-V4.1-Flash-1017-GSQ-RCO/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00002-of-00006.gguf}"
DRAFT_A="${DRAFT_A:-/home/ray/vllm-workspace/DeepSeek-V41-Flash/Lucebox-DSpark-draft-Q2K-Q4K.dflash.sp.gguf}"
TARGET_A="${TARGET_A:-/home/ray/vllm-workspace/DeepSeek-V41-Flash/GSQ-RCO-IQ2_XXS/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00002-of-00006.gguf}"
LINES_B=""; LINES_A=""
[ -n "${WDRAFT:-}" ] && LINES_B+=$'dspark_draft = "'$DRAFT_B$'"\ndspark_target = "'$TARGET_B$'"\ndspark_device = '${MDEV:-1}$'\n'
[ -n "${MDRAFT:-}" ] && LINES_B+=$'dspark_send_taps = true\n'
[ -n "${MDRAFT:-}" ] && LINES_A+=$'dspark_master_draft = "'$DRAFT_A$'"\ndspark_target = "'$TARGET_A$'"\ndspark_device = '${MDEV:-1}$'\n'
[ -n "${PIPE:-}" ] && LINES_A+=$'dspark_pipe = true\n'
[ -n "${RESX:-}" ] && LINES_A+=$'dspark_resident_experts = "'$RESX$'"\n'
[ -n "${COST:-}" ] && LINES_A+=$'dspark_cost = "'$COST$'"\n'
[ -n "${DSPARK:-}" ] && LINES_A+=$'dspark_threshold = '$DSPARK$'\n'
[ -n "${MAXD:-}" ] && LINES_A+=$'dspark_max_drafts = '$MAXD$'\n'
add_lines "$LINES_A" "$OUT/node-a.toml"; add_lines "$LINES_B" "$OUT/node-b.toml"
$SSH "mkdir -p $OUT_B"; scp -F /dev/null -q -o BatchMode=yes "$OUT/node-b.toml" ray@10.0.0.2:"$OUT_B/node-b.toml"
{
  date -Is; echo "VERIFY_N=${VERIFY_N:-0} VERIFY_ACCEPT=${VERIFY_ACCEPT:-greedy}"
  echo "B_GOMP_SPINCOUNT=${B_GOMP_SPINCOUNT:-default} BOMP=${BOMP:-default}"
  echo "A binary: $BIN_A"; sha256sum "$BIN_A"; git -C "$REPO_A" rev-parse HEAD; git -C "$REPO_A" status --short | grep -v '^??' || true
  nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader
  grep MemAvailable /proc/meminfo; pgrep -af 'zeromoe|llama|ollama|vllm|bel-server' | grep -v pgrep || true
  echo "--- host B"; $SSH "sha256sum $BIN_B; git -C $REPO_B rev-parse HEAD; git -C $REPO_B status --short | grep -v '^??' || true; nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader; grep MemAvailable /proc/meminfo; pgrep -af 'zeromoe|llama|bel-server' | grep -v pgrep || true"
} > "$OUT/environment.txt" 2>&1
python3 "$REPO_A/tools/build_provenance.py" check --binary "$BIN_A" --repo "$REPO_A" > "$OUT/provenance-a.log" 2>&1 || true
$SSH "cd $REPO_B && python3 tools/build_provenance.py check --binary $BIN_B --repo ." > "$OUT/provenance-b.log" 2>&1 || true

if $SSH "pgrep -x zeromoe >/dev/null"; then echo "a zeromoe process is already running on host B; not starting" | tee -a "$OUT/master-stdout.log" >&2; exit 1; fi
$SSH "cd $REPO_B && ulimit -c 0 && CUDA_VISIBLE_DEVICES=${B_GPUS:-0} ${NOGRAPH:+GGML_CUDA_DISABLE_GRAPHS=1} ${BOMP:+OMP_WAIT_POLICY=$BOMP} ${B_GOMP_SPINCOUNT:+GOMP_SPINCOUNT=$B_GOMP_SPINCOUNT} ${WARM:+ZEROMOE_GPU_KEEP_WARM_US=$WARM} NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=10 scripts/run_capped.sh --limit-gb ${B_LIMIT_GB:-100} -- ${NSYS_B:+$NSYS_B profile -t cuda,osrt --cuda-graph-trace=node -s none --cpuctxsw=none -o $OUT_B/worker --force-overwrite true} $BIN_B --config $OUT_B/node-b.toml --cluster-serve ${LINK_B:-10.0.1.2}:17601 --log-file $OUT_B/worker-engine.log > $OUT_B/worker-stdout.log 2>&1" &
worker=$!
until $SSH 'ss -lnt 2>/dev/null | grep -q ":17601"'; do
  kill -0 $worker 2>/dev/null || { echo "worker exited before listening (see $OUT_B/worker-engine.log on host B)" | tee -a "$OUT/master-stdout.log" >&2; exit 1; }
  sleep 3
done
cd "$REPO_A"
ulimit -c 0
env ${WARM:+ZEROMOE_GPU_KEEP_WARM_US=$WARM} ${NOGRAPH:+GGML_CUDA_DISABLE_GRAPHS=1} ${VERIFY_N:+ZEROMOE_DSV41_VERIFY_N=$VERIFY_N} ${VERIFY_ACCEPT:+ZEROMOE_DSV41_VERIFY_ACCEPT=$VERIFY_ACCEPT} \
  CUDA_VISIBLE_DEVICES=0,1 ${AOMP:+OMP_WAIT_POLICY=$AOMP} NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=10 scripts/run_capped.sh --limit-gb ${A_LIMIT_GB:-100} -- ${NSYS:+nsys profile -t cuda,osrt --cuda-graph-trace=${NSYS_GRAPH:-node} ${NSYS_EXTRA:--s none} --cpuctxsw=none -o "$OUT/master" --force-overwrite true} "$BIN_A" \
  --config "$OUT/node-a.toml" --cluster-connect ${LINK_B:-10.0.1.2}:17601 \
  --cluster-prompt-tokens "$(resolve "${PROMPT:-prompt-tokens.txt}")" ${FORCED:+--cluster-decode-tokens "$HERE/forced-tokens.txt"} \
  --cluster-live-steps ${LIVE:-64} --cluster-boundary-out "$OUT/boundary-host-a" ${TRACE:+--trace-dir "$OUT/trace" --trace-pos $TRACE} \
  --log-file "$OUT/master-engine.log" > "$OUT/master-stdout.log" 2>&1 || echo "master exit=$?" >> "$OUT/master-stdout.log"
for i in $(seq 1 40); do kill -0 $worker 2>/dev/null || break; sleep 3; done
if kill -0 $worker 2>/dev/null; then
  # The master failed before it could shut the worker down (e.g. at startup). Stop this run's worker only: match its
  # node-b.toml path, never the process name, so another session's zeromoe is left alone.
  echo "WORKER STILL RUNNING after master exit; stopping it" >> "$OUT/master-stdout.log"
  $SSH "pkill -TERM -f -- '[-]-config $OUT_B/node-b.toml'; sleep 15; pkill -KILL -f -- '[-]-config $OUT_B/node-b.toml'" || true  # [-] keeps pkill from matching this shell's own command line
fi
scp -F /dev/null -q -o BatchMode=yes ray@10.0.0.2:"$OUT_B/worker-engine.log" ray@10.0.0.2:"$OUT_B/worker-stdout.log" "$OUT/" || true
# Every summary tag; `|| true` because pipefail would end the script on a run without one, before the gate checks.
grep -h "NET-SUMMARY\|NET-VERIFY-SUMMARY\|NET-DSPARK-SUMMARY\|NET-DSPARK-PIPE-SUMMARY" "$OUT/master-engine.log" | tail -2 | cut -c1-500 || true
python3 $REPO_A/tools/check_full_graph_moe_run.py "$OUT/master-engine.log" --full-fit | tail -1
python3 $REPO_A/tools/check_full_graph_moe_run.py "$OUT/worker-engine.log" --full-fit | tail -1
