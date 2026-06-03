#!/bin/bash
# Drain a JSONL manifest of ablation/amp conditions on a single GPU.
#
# Each line is fed to run_one_condition.py as its --spec stdin. Each condition
# runs as a fresh subprocess so vLLM's GPU state is fully released between
# conditions (otherwise we'd hit cudaErrorDevicesUnavailable on the second
# LLM() instantiation in the same process).
#
# Required env:
#   MANIFEST_PATH    path to a JSONL manifest chunk
#   CUDA_VISIBLE_DEVICES  must be set by caller (single GPU index)
#
# Optional env:
#   OUTPUT_DIR_OVERRIDE   if set, all condition specs are rewritten to use
#                         this output_dir before execution. Useful when the
#                         manifest was generated against a different abs path.
#   STOP_ON_FAIL=1        abort on first condition failure (default: keep going)

set -uo pipefail

: "${MANIFEST_PATH:?must set MANIFEST_PATH}"
: "${CUDA_VISIBLE_DEVICES:?must set CUDA_VISIBLE_DEVICES (single GPU index)}"

PROJECT_DIR=/cluster/projects/nn12068k/haaklau/llm-training-experiments
RUNNER="$PROJECT_DIR/scripts/reasoning_head_analysis/ablation_round1/run_one_condition.py"

if [ ! -f "$MANIFEST_PATH" ]; then
    echo "ERROR: manifest not found: $MANIFEST_PATH" >&2
    exit 1
fi

n_total=$(wc -l < "$MANIFEST_PATH")
echo "draining $n_total conditions from $MANIFEST_PATH on GPU $CUDA_VISIBLE_DEVICES"

i=0
n_fail=0
while IFS= read -r line; do
    i=$((i+1))
    label=$(echo "$line" | python -c "import json,sys; print(json.loads(sys.stdin.read())['label'])")
    echo ""
    echo "================================================================"
    echo "[$i/$n_total]  label=$label  gpu=$CUDA_VISIBLE_DEVICES"
    echo "================================================================"

    if [ -n "${OUTPUT_DIR_OVERRIDE:-}" ]; then
        line=$(echo "$line" | python -c "
import json,sys,os
s = json.loads(sys.stdin.read())
s['output_dir'] = os.environ['OUTPUT_DIR_OVERRIDE']
print(json.dumps(s))
")
    fi

    if ! echo "$line" | python "$RUNNER" --spec - ; then
        n_fail=$((n_fail+1))
        echo "FAILED condition $label (continuing)" >&2
        [ "${STOP_ON_FAIL:-0}" = "1" ] && exit 1
    fi
done < "$MANIFEST_PATH"

echo ""
echo "================================================================"
echo "GPU $CUDA_VISIBLE_DEVICES drained $n_total conditions, $n_fail failed"
echo "================================================================"
exit 0
