#!/usr/bin/env bash
# GLM-5.3 UD-IQ2_M on two hosts, split 40: host A (this host, RTX 3090 + RTX 5060 Ti) runs layers [0, 40) and the
# embedding; host B (RTX 3090 + RTX 2080 Ti) runs [40, 78) and the LM head. Every setting is in
# configs/cluster/glm53_split40_{a,b}.toml; this script only copies them per run and sets the log paths.
# CFG_BASE=glm53_split39 uses the split-39 configs (default glm53_split40).
# Usage: [CFG_BASE=glm53_split40] [VARIANT=name] [EXTRA_A="key = value"] [EXTRA_B=...] [THREADS_A=6] [THREADS_B=6] [LIVE=32] [FORCED=<token-id file>] [PROMPT=<token-id file>] [OUT_ROOT=dir] [EXTRA="VAR=1 ..."] run-pair.sh <name>
#   PROMPT: one prompt token id per line (default: the 22-token GLM chat prompt next to this script).
#   FORCED: decode input ids (teacher forcing) to compare predictions across placements.
# Host B: repository at REPO_B, built at the same commit (the handshake refuses a different or dirty build);
# its model folder holds shards 00001, 00004-00006 and a GGUF with output.weight/output_norm.weight.
set -uo pipefail
NAME=$1; LIVE=${LIVE:-32}
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO_A="$(cd "$HERE/../../.." && pwd)"
REPO_B=${REPO_B:-/home/ray/zeromoe-glm53}; LINK_B=${LINK_B:-10.0.1.2}; CTL_B=${CTL_B:-10.0.0.2}
OUT_ROOT=${OUT_ROOT:-$REPO_A/logs/glm53-cluster}; OUT=$OUT_ROOT/$NAME; OUT_B=$REPO_B/runs/$NAME
PROMPT=${PROMPT:-$HERE/prompt-tokens.txt}
SSH="ssh -o BatchMode=yes $CTL_B"
mkdir -p "$OUT"
sed "s#^log_path = .*#log_path = \"$OUT/master-engine.log\"#" "$REPO_A/configs/cluster/${CFG_BASE:-glm53_split40}${VARIANT:+_$VARIANT}_a.toml" > "$OUT/node-a.toml"
sed "s#^log_path = .*#log_path = \"$OUT_B/worker-engine.log\"#" "$REPO_A/configs/cluster/${CFG_BASE:-glm53_split40}${VARIANT:+_$VARIANT}_b.toml" > "$OUT/node-b.toml"
# EXTRA_A / EXTRA_B: extra or replacement root config lines ("key = value", newline-separated) for one run, placed before [[gpus]].
# A key already in the config is replaced.
add_lines() {  # <extra lines> <toml>
  [ -n "$1" ] || return 0
  local keys; keys=$(printf '%s\n' "$1" | sed -n 's/^\([a-z0-9_]*\) *=.*/\1/p')
  for k in $keys; do sed -i "/^$k *=/d" "$2"; done
  printf '%s\n' "$1" | cat - "$2" > "$2.tmp" && mv "$2.tmp" "$2"
}
add_lines "${EXTRA_A:-}" "$OUT/node-a.toml"
add_lines "${EXTRA_B:-}" "$OUT/node-b.toml"
$SSH "mkdir -p $OUT_B" && scp -q "$OUT/node-b.toml" "$CTL_B:$OUT_B/node-b.toml"
{ date -Is; git -C "$REPO_A" rev-parse HEAD; git -C "$REPO_A" status --short; sha256sum "$REPO_A/build/zeromoe"
  $SSH "git -C $REPO_B rev-parse HEAD; git -C $REPO_B status --short; sha256sum $REPO_B/build/zeromoe"
  nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader
  $SSH "nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader"
  echo "LIVE=$LIVE FORCED=${FORCED:-} PROMPT=$PROMPT EXTRA=${EXTRA:-}"; } > "$OUT/environment.txt" 2>&1
$SSH "cd $REPO_B && ulimit -c 0 && env NVIDIA_TF32_OVERRIDE=0 ${EXTRA:-} CUDA_VISIBLE_DEVICES=0,1 scripts/run_capped.sh -- build/zeromoe \
  --config $OUT_B/node-b.toml --threads ${THREADS_B:-6} --cluster-serve $LINK_B:17601 > $OUT_B/worker-stdout.log 2>&1" &
worker=$!
sleep 5
cd "$REPO_A"
env NVIDIA_TF32_OVERRIDE=0 ${EXTRA:-} CUDA_VISIBLE_DEVICES=0,1 timeout 3600 scripts/run_capped.sh -- build/zeromoe \
  --config "$OUT/node-a.toml" --threads ${THREADS_A:-6} --cluster-connect $LINK_B:17601 --cluster-prompt-tokens "$PROMPT" \
  ${FORCED:+--cluster-decode-tokens "$FORCED"} --cluster-live-steps $LIVE --cluster-boundary-out "$OUT/boundary-host-a" \
  > "$OUT/master-stdout.log" 2>&1 || echo "master exit=$? (GLM's teardown CUDA error after the summary is benign)" >> "$OUT/master-stdout.log"
for i in $(seq 1 40); do kill -0 $worker 2>/dev/null || break; sleep 3; done
kill -0 $worker 2>/dev/null && echo "WORKER STILL RUNNING after master exit" >> "$OUT/master-stdout.log"
scp -q "$CTL_B:$OUT_B/worker-engine.log" "$CTL_B:$OUT_B/worker-stdout.log" "$OUT/" || true
grep -h "NET-SUMMARY" "$OUT/master-engine.log" | tail -1 | cut -c1-400
grep -h "OFFLOAD\] shutdown:" "$OUT/master-engine.log" "$OUT/worker-engine.log" 2>/dev/null | cut -c1-160
