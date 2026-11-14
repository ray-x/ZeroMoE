#!/usr/bin/env bash
# check_split_decode.sh -- the layer-split correctness gate for the two-node pipeline
# (docs/design/cluster-pipeline.md, phase 2).
#
# Runs the SAME prompt with the SAME teacher-forced tokens twice, with --trace-dir:
#   1. unsplit: one decode graph over all layers (production path)
#   2. split:   --cluster-split-layer N, decode graph run as layers [0,N) then [N,end), handing the
#               hyper-connection streams and carry between the two graphs through explicit buffers
# and requires every traced tensor (per-layer inputs, hc-ffn-pre, route ids/weights, moe-out, final hidden)
# to be bit-for-bit equal. The first differing tensor in computation order is where to start debugging.
#
# STATUS: written against the code paths read in the DeepSeek-V4.1 decode graph and compile-checked; NOT yet run
# on hardware (the GPUs were busy with another agent's benchmark when this was written). Run it on a quiet box.
#
# USAGE:
#   scripts/check_split_decode.sh --binary ./build/zeromoe --config configs/deepseek41-flash.toml \
#       --prompt-file prompt.txt --tokens-file forced_tokens.txt --split 20 [--predict 16] [--out DIR]
#
#   --tokens-file  whitespace-separated token ids consumed as the decode continuation (ZEROMOE_TEACHER_FORCE_TOKEN_FILE)
#   --split N      first layer of the second range (0 < N < n_layers)
#   --predict M    decode steps (default 16); keep the token file at least this long
#   --out DIR      results directory (default: split_check_<timestamp> in the current directory)
#   --control      also repeat the UNSPLIT run and require it to match the first one bit for bit. If the baseline is not
#                  reproducible (dynamic expert placement, timing-dependent CPU/GPU routing), a split mismatch proves nothing.
#
# Needs the box to itself: refuses to start if any GPU compute process or another zeromoe/llama/ollama/vllm is running.
set -euo pipefail

BIN="" CFG="" PROMPT="" TOKENS="" SPLIT="" PREDICT=16 OUT="" CONTROL=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --binary) BIN="$2"; shift 2 ;;
    --config) CFG="$2"; shift 2 ;;
    --prompt-file) PROMPT="$2"; shift 2 ;;
    --tokens-file) TOKENS="$2"; shift 2 ;;
    --split) SPLIT="$2"; shift 2 ;;
    --predict) PREDICT="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --control) CONTROL=1; shift ;;
    -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ -n "$BIN" ]] || { echo "missing --binary" >&2; exit 2; }
[[ -n "$CFG" ]] || { echo "missing --config" >&2; exit 2; }
[[ -n "$PROMPT" ]] || { echo "missing --prompt-file" >&2; exit 2; }
[[ -n "$TOKENS" ]] || { echo "missing --tokens-file" >&2; exit 2; }
[[ -n "$SPLIT" ]] || { echo "missing --split" >&2; exit 2; }
for f in "$BIN" "$CFG" "$PROMPT" "$TOKENS"; do [[ -e "$f" ]] || { echo "not found: $f" >&2; exit 2; }; done
[[ "$SPLIT" =~ ^[0-9]+$ && "$SPLIT" -gt 0 ]] || { echo "--split must be a positive integer" >&2; exit 2; }

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${OUT:-split_check_$(date +%Y%m%d_%H%M%S)}"

# --- quiet-box guard (CLAUDE.md: GPU co-existence guard) ---------------------------------------------------------
busy=0
if command -v nvidia-smi >/dev/null 2>&1; then
  apps="$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null || true)"
  if [[ -n "$apps" ]]; then echo "GPU compute processes are running:" >&2; echo "$apps" >&2; busy=1; fi
fi
others="$(pgrep -af 'zeromoe|llama-bench|llama-server|llama-cli|ollama|vllm' | grep -v "check_split_decode" || true)"
if [[ -n "$others" ]]; then echo "other inference processes are running:" >&2; echo "$others" | cut -c1-200 >&2; busy=1; fi
if [[ $busy -ne 0 ]]; then echo "refusing to run on a busy box (budgets are computed once from free VRAM/RAM at startup)" >&2; exit 3; fi

mkdir -p "$OUT/unsplit" "$OUT/split"
[[ $CONTROL -eq 1 ]] && mkdir -p "$OUT/unsplit_repeat"
{
  echo "date: $(date -Is)"
  echo "binary: $BIN ($(sha256sum "$BIN" | cut -c1-16))"
  echo "source: $(git -C "$HERE" rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "config: $CFG  split: $SPLIT  predict: $PREDICT"
  echo "prompt: $PROMPT  tokens: $TOKENS"
} | tee "$OUT/provenance.txt"

run_one() {  # $1 = label, remaining = extra zeromoe args
  local label="$1"; shift
  echo "== run: $label"
  ZEROMOE_TEACHER_FORCE_TOKEN_FILE="$TOKENS" \
    "$HERE/scripts/run_capped.sh" -- "$BIN" --config "$CFG" --temp 0 --predict "$PREDICT" --force-start \
      --trace-dir "$OUT/$label" "$@" < "$PROMPT" > "$OUT/$label.log" 2>&1 || {
        echo "run '$label' failed; tail of $OUT/$label.log:" >&2; tail -20 "$OUT/$label.log" >&2; exit 4; }
}
run_one unsplit
if [[ $CONTROL -eq 1 ]]; then run_one unsplit_repeat; fi
run_one split --cluster-split-layer "$SPLIT"

# --- the split run must really have used two range graphs, and neither run may have left the graph path ---------
fail=0
first_ok="$(grep -c 'built layer range \[0,'"$SPLIT"')' "$OUT/split.log" || true)"
last_ok="$(grep -c 'layer range \['"$SPLIT"',.*last range' "$OUT/split.log" || true)"
if [[ "$first_ok" -ne 1 || "$last_ok" -ne 1 ]]; then
  echo "FAIL: split log must show exactly one graph for [0,$SPLIT) and one for [$SPLIT,end) (got $first_ok and $last_ok)" >&2; fail=1; fi
if grep -q 'range \[' "$OUT/unsplit.log"; then
  echo "FAIL: the unsplit run built a layer-range graph" >&2; fail=1; fi
for label in unsplit split; do
  if grep -qiE 'layered|legacy per-expert|decode graph compute failed|graph build failed' "$OUT/$label.log"; then
    echo "FAIL: $label log mentions layered/legacy execution or a graph failure" >&2; fail=1; fi
done

if [[ $CONTROL -eq 1 ]]; then
  echo "== control: unsplit vs unsplit (is the baseline reproducible?)"
  if python3 "$HERE/tools/compare_trace_dirs.py" "$OUT/unsplit" "$OUT/unsplit_repeat" | tee "$OUT/compare_control.txt"; then
    echo "control: baseline is bit-reproducible"
  else
    echo "control FAILED: two unsplit runs differ, so a bit-exact split gate is not meaningful on this configuration" >&2
    echo "(see $OUT/compare_control.txt; compare split against the control's noise level instead)" >&2
    CONTROL_FAILED=1
  fi
fi
echo "== split vs unsplit"
python3 "$HERE/tools/compare_trace_dirs.py" "$OUT/unsplit" "$OUT/split" --ignore-extra boundary | tee "$OUT/compare.txt" || fail=1
[[ ${CONTROL_FAILED:-0} -eq 1 ]] && { echo "INCONCLUSIVE: the unsplit baseline is not reproducible"; [[ $fail -eq 0 ]] && exit 0; exit 5; }
[[ $fail -eq 0 ]] && echo "PASS: split at layer $SPLIT is bit-identical to the unsplit decode graph" \
                  || echo "FAIL: see $OUT/compare.txt and the logs in $OUT"
exit $fail
