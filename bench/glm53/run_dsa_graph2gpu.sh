#!/bin/bash
# One GLM-5.3 request on one host. The recipe (hot set, CPU lane, pilot, DDR pool, ...) is in the TOML
# (configs/bench/glm53/glm53_dsa_core5060_retarget.toml); this script only supplies paths and the prompt.
# Required: GLM_MODEL (model file or shard directory). Optional: GLM_STORE (expert store file), GLM_MIRROR
# (second-drive mirror directory), GLM_ARGS (extra --graph-* arguments), NGEN, PROMPT_TEXT, TOML.
cd "$(dirname "$0")/../.." && mkdir -p logs
root=$PWD
export GLM_MODEL=${GLM_MODEL:?set GLM_MODEL to the model file or shard directory}
usage_file=${GLM_USAGE:-$root/.zeromoe_usage_glm53_ud_iq2m}
./bench/glm53/preflight.sh || exit 1
P=${PROMPT_TEXT:-$(python3 -c "print(' '.join(['The history of computing spans mechanical calculators, vacuum tube machines, transistors, integrated circuits and modern GPUs; summarize the key turning points and why each mattered for software.']*12))")}
config=${TOML:-configs/bench/glm53/glm53_dsa_core5060_retarget.toml}
run_config=$(mktemp "${TMPDIR:-/tmp}/zeromoe-glm53.XXXXXX.toml")
trap 'rm -f "$run_config"' EXIT
python3 - "$config" "$run_config" "$GLM_MODEL" <<'PY'
import json
import re
import sys
from pathlib import Path

text = Path(sys.argv[1]).read_text()
text, count = re.subn(r"^model_path = .*$",
                      f"model_path = {json.dumps(sys.argv[3])}",
                      text, count=1, flags=re.M)
if count != 1:
    raise SystemExit("config must contain exactly one model_path")
text = re.sub(r"^mirror_model_path = .*\n", "", text, flags=re.M)
Path(sys.argv[2]).write_text(text)
PY
(printf "%s\n:q\n" "$P" | timeout 1500 "${ZEROMOE_BIN:-./build/zeromoe}" \
  --threads 6 --config "$run_config" --graph-offload-model "$GLM_MODEL" --graph-offload-usage-file "$usage_file" \
  ${GLM_STORE:+--graph-offload-store "$GLM_STORE"} ${GLM_MIRROR:+--graph-offload-mirror "$GLM_MIRROR"} ${GLM_ARGS:-} \
  --predict "${NGEN:-48}" --temp 0 > logs/glm53_dsa_graph2gpu_tke.stdout 2>&1)
engine_rc=$?
grep -E "Rates:|OFFLOAD\] shutdown|WARN|ERROR" logs/glm53_dsa_graph2gpu_tke.log | cut -c1-220 | head -40 || true
exit "$engine_rc"
