#!/bin/bash
# Archived over-p waiter. It submitted the ISIC-scaler p=50 draws now under
# results/gt_edit/over_p/panderm_dscope_dscope/. New runs are sbatch lines in ../ .
# Poll scalers.yaml every hour. Once panderm_cls__sbert__dscope appears,
# submit the two gt_edit jobs and exit.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
YAML="$ROOT/edit_vlm/reasonedit/auto_scaler/scalers.yaml"
KEY="panderm_cls__sbert__dscope"
JOB_DIR="$ROOT/run/jobs/gt_edit"

while true; do
    if grep -q "$KEY" "$YAML" 2>/dev/null; then
        echo "$(date): $KEY found in scalers.yaml — submitting jobs"
        cd "$JOB_DIR"
        sbatch run_hartvigsen.sbatch medgemma 50 --scaler-dataset dscope
        sbatch run_cama.sbatch dermatollama 50 --scaler-dataset dscope
        echo "$(date): done"
        exit 0
    fi
    echo "$(date): $KEY not ready, sleeping 1h"
    sleep 3600
done
