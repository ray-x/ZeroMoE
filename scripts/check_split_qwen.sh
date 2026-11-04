#!/usr/bin/env bash
# check_split_qwen.sh -- file-transport split gate for Qwen 3.8 (qwen4exp), docs/design/cluster-pipeline.md.
#
# Three runs through the SAME range driver (core/cluster_range_driver.cpp), same token files:
#   whole  : no layer range           -> logits files (the reference)
#   node A : --cluster-layer-range 0:S    -> boundary files
#   node B : --cluster-layer-range S:N    <- node A's boundary files -> logits files
# PASS = every logits file of node B is byte-identical to the whole-model run. --control repeats the whole run and
# requires it to match the first: if the reference is not reproducible, a split mismatch proves nothing.
#
# The three configs must give every layer the SAME placement (hot/cold experts, CPU layers): a CPU/GPU placement change alters
# the numerics by itself. Node configs are the whole config with the placement keys restricted to the node's layers; the
# script checks only that the keys named in --same-keys agree, it cannot prove placement equality for you.
#
#   scripts/check_split_qwen.sh --binary B --whole-config W.toml --a-config A.toml --b-config B.toml \
#       [--env-whole/--env-a/--env-b "VAR=val ..."]   (e.g. --env-b CUDA_VISIBLE_DEVICES=1 puts node B on the second card)
#       --prompt-tokens P.txt --decode-tokens T.txt --split 24 [--out DIR] [--control]
#
# Run on a quiet box: refuses to start if a GPU compute process or another inference process is running. Node A and node B
# run one after the other (A must finish before B reads its files), so each can use the whole machine.
set -euo pipefail
ENV_whole="" ENV_whole_repeat="" ENV_node_a="" ENV_node_b=""
BIN="" WHOLE="" ACFG="" BCFG="" PROMPT="" DECODE="" SPLIT="" OUT="" CONTROL=0 NL=48
while [[ $# -gt 0 ]]; do
  case "$1" in
    --binary) BIN="$2"; shift 2 ;; --whole-config) WHOLE="$2"; shift 2 ;; --a-config) ACFG="$2"; shift 2 ;;
    --b-config) BCFG="$2"; shift 2 ;; --prompt-tokens) PROMPT="$2"; shift 2 ;; --decode-tokens) DECODE="$2"; shift 2 ;;
    --split) SPLIT="$2"; shift 2 ;; --layers) NL="$2"; shift 2 ;; --out) OUT="$2"; shift 2 ;; --control) CONTROL=1; shift ;;
    --env-whole) ENV_whole="$2"; ENV_whole_repeat="$2"; shift 2 ;; --env-a) ENV_node_a="$2"; shift 2 ;; --env-b) ENV_node_b="$2"; shift 2 ;;
    -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
for v in BIN WHOLE ACFG BCFG PROMPT DECODE SPLIT; do [[ -n "${!v}" ]] || { echo "missing --$(echo "$v" | tr 'A-Z_' 'a-z-')" >&2; exit 2; }; done
for f in "$BIN" "$WHOLE" "$ACFG" "$BCFG" "$PROMPT" "$DECODE"; do [[ -e "$f" ]] || { echo "not found: $f" >&2; exit 2; }; done
[[ "$SPLIT" =~ ^[0-9]+$ && "$SPLIT" -gt 0 && "$SPLIT" -lt "$NL" ]] || { echo "--split must be in (0, $NL)" >&2; exit 2; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${OUT:-split_qwen_$(date +%Y%m%d_%H%M%S)}"

busy=0
if command -v nvidia-smi >/dev/null 2>&1; then
  apps="$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null || true)"
  [[ -n "$apps" ]] && { echo "GPU compute processes are running:" >&2; echo "$apps" >&2; busy=1; }
fi
# Match the executable name, not the command line: a shell that merely mentions "zeromoe" in its text is not an inference run.
others="$(pgrep -l -x 'zeromoe|llama-bench|llama-server|llama-cli|ollama|vllm' || true)"
[[ -n "$others" ]] && { echo "other inference processes are running:" >&2; echo "$others" | cut -c1-200 >&2; busy=1; }
[[ $busy -eq 0 ]] || { echo "refusing to run on a busy box" >&2; exit 3; }

mkdir -p "$OUT"
{ echo "date: $(date -Is)"; echo "binary: $BIN ($(sha256sum "$BIN" | cut -c1-16))"
  echo "source: $(git -C "$HERE" rev-parse HEAD 2>/dev/null || echo unknown)"; echo "split: $SPLIT of $NL"
  echo "prompt: $PROMPT ($(wc -w < "$PROMPT") tokens)  decode: $DECODE ($(wc -w < "$DECODE") tokens)"; } | tee "$OUT/provenance.txt"

run_node() {  # label config extra-args...
  local label="$1" cfg="$2"; shift 2
  local ev="ENV_$label"; local -a envp=(); [[ -n "${!ev:-}" ]] && envp=(env ${!ev})   # e.g. --env-b CUDA_VISIBLE_DEVICES=1
  echo "== run: $label"
  "$HERE/scripts/run_capped.sh" -- "${envp[@]}" "$BIN" --config "$cfg" --temp 0 --force-start \
      --cluster-prompt-tokens "$PROMPT" --cluster-decode-tokens "$DECODE" "$@" > "$OUT/$label.log" 2>&1 || {
        echo "run '$label' failed; tail of $OUT/$label.log:" >&2; tail -20 "$OUT/$label.log" >&2; exit 4; }
  grep -qiE 'layered|legacy per-expert' "$OUT/$label.log" && { echo "FAIL: $label fell into layered/legacy execution" >&2; exit 5; }
  return 0
}
run_node whole   "$WHOLE" --cluster-boundary-out "$OUT/whole"
[[ $CONTROL -eq 1 ]] && run_node whole_repeat "$WHOLE" --cluster-boundary-out "$OUT/whole_repeat"
run_node node_a  "$ACFG"  --cluster-layer-range "0:$SPLIT"        --cluster-boundary-out "$OUT/a"
run_node node_b  "$BCFG"  --cluster-layer-range "$SPLIT:$NL"      --cluster-boundary-in "$OUT/a" --cluster-boundary-out "$OUT/b"

cfg_log() { sed -n 's/^log_path *= *"\(.*\)"/\1/p' "$1" | head -1; }   # the engine logs to the config's log_path
saw_range() {  # label config pattern: the console log or the config's log file must show the range line
  grep -q "$3" "$OUT/$1.log" 2>/dev/null && return 0
  local lf; lf="$(cfg_log "$2")"; [[ -n "$lf" && -f "$lf" ]] && grep -q "$3" "$lf"
}
saw_range node_a "$ACFG" "QWEN-RANGE\] graph covers layers \[0,$SPLIT)" || { echo "FAIL: node A did not report its layer range" >&2; exit 5; }
saw_range node_b "$BCFG" "QWEN-RANGE\] graph covers layers \[$SPLIT,$NL)" || { echo "FAIL: node B did not report its layer range" >&2; exit 5; }

compare() {  # dirA dirB label
  local a="$1" b="$2" label="$3" n=0 bad=0 first=""
  for f in "$a"/logits_*.f32; do
    [[ -e "$f" ]] || continue
    n=$((n+1)); local g="$b/$(basename "$f")"
    if [[ ! -e "$g" ]]; then bad=$((bad+1)); first="${first:-missing $(basename "$f")}"; continue; fi
    cmp -s "$f" "$g" || { bad=$((bad+1)); first="${first:-$(basename "$f") differs}"; }
  done
  echo "$label: $n logits files compared, $bad different${first:+ (first: $first)}"
  [[ $n -gt 0 && $bad -eq 0 ]]
}
fail=0 inconclusive=0
if [[ $CONTROL -eq 1 ]]; then compare "$OUT/whole" "$OUT/whole_repeat" "control (whole vs whole)" | tee "$OUT/control.txt" || inconclusive=1; fi
compare "$OUT/whole" "$OUT/b" "split vs whole" | tee "$OUT/compare.txt" || fail=1
if [[ $inconclusive -eq 1 ]]; then echo "INCONCLUSIVE: the whole-model reference is not bit-reproducible"; exit 6; fi
if [[ $fail -eq 0 ]]; then echo "PASS: split at layer $SPLIT is bit-identical to the whole-model run"; exit 0; fi
echo "FAIL: see $OUT/compare.txt and the logs in $OUT"; exit 1
