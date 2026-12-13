#!/usr/bin/env bash
# Download and validate the outputs of the FIRST real Kaggle T4 x2 run. Downloads and checks only:
# nothing is uploaded, built or deployed (tools/deploy_initial.sh does that, reusing this folder).
#   bash tools/fetch_outputs.sh [kernel-id]
# Run it as soon as the kernel is COMPLETE and before any Jenkins retrain: `kaggle kernels output` only
# returns the latest kernel version, so a later push would make this run's model impossible to download.
set -euo pipefail
KERNEL="${1:-mahnoorfatimaaa/pdc-a2-train-fa23-bcs-043}"
OUT="kaggle_output/initial-$(echo "$KERNEL" | cut -d/ -f2)"      # same folder deploy_initial.sh reads

ST="$(kaggle kernels status "$KERNEL" 2>&1)"
echo "$ST"
echo "$ST" | grep -qi complete || { echo "kernel is not COMPLETE yet - nothing downloaded"; exit 1; }

if [ -f "$OUT/metrics.json" ] && [ -f "$OUT/model.pt" ]; then
    echo "$OUT already holds model.pt + metrics.json - not downloading again"
else
    mkdir -p "$OUT"
    kaggle kernels output "$KERNEL" -p "$OUT"
fi
[ -f "$OUT/model.pt" ] && [ -f "$OUT/metrics.json" ] || { echo "model.pt / metrics.json missing in $OUT"; ls -la "$OUT"; exit 1; }

# a second copy outside the working tree, in case kaggle_output/ is cleaned
BK="$HOME/pdc-a2-model-backup/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$BK" && cp "$OUT"/* "$BK/" && echo "backup copy: $BK"

echo "--- files"; ls -la "$OUT"
sha256sum "$OUT/model.pt" "$OUT/metrics.json"
echo "--- kernel log (GPU count, epoch times, final accuracy)"
grep -ohE 'GPU count: [0-9]+[^"\\]*|epoch [0-9]+ done in [^"\\]*|GPU-only benchmark[^"\\]*|FINAL test top-1[^"\\]*' "$OUT"/*.log 2>/dev/null || echo "(no .log in the output)"
echo "--- /accuracy fields"
python -c "import json,sys; m=json.load(open(sys.argv[1])); print(json.dumps({k: m.get(k) for k in ('accuracy','model_version','trained_on_batch','gpus','train_minutes','student_id')}))" "$OUT/metrics.json"
echo "--- assignment checks"
python tools/verify_outputs.py "$OUT"
