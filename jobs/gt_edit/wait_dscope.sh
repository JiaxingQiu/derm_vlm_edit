#!/bin/bash
# Poll scalers.yaml every hour. Once panderm_cls__sbert__dscope appears,
# submit the two gt_edit jobs and exit.
set -euo pipefail

YAML="/scratch/jq2uw/MME/derm_vlm_edit/reasonedit/auto_scaler/scalers.yaml"
KEY="panderm_cls__sbert__dscope"
JOB_DIR="/scratch/jq2uw/MME/derm_vlm_edit/jobs/gt_edit"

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
