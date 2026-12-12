#!/bin/bash
# Archived random-split ablation. Results live under results/gt_edit/random_split/.
# New runs are sbatch lines in ../ . This file only calls sbatch.
#
#   bash random_split/submit_ymid.sh

set -euo pipefail
cd "$(dirname "$0")/.."

P_VALUES=(10 25 50 75 90)

submit() {
    local script=$1
    local model=$2
    local p=$3
    shift 3
    # The archived ablation used three draws. The live default is one.
    sbatch "$script" "$model" "$p" --n-draws 3 "$@"
}

for p in "${P_VALUES[@]}"; do
    # Rows pin the knobs that wrote each folder. A bare run.py is now
    # DermFM, image-only, YOLO crop, and the auto gate retuned every 25 edits.
    # 0 baseline: PanDerm, raw dscope, dual embedding, fixed gate
    submit run_hartvigsen.sbatch medgemma "$p" \
        --image-encoder panderm --lang-scaler 1 --crop none --reject-mode fixed --split random
    submit run_cama.sbatch dermatollama "$p" \
        --image-encoder panderm --lang-scaler 1 --crop none --reject-mode fixed --split random

    # 1 image-only
    submit run_hartvigsen.sbatch medgemma "$p" \
        --image-encoder panderm --lang-scaler 0 --crop none --reject-mode fixed --split random
    submit run_cama.sbatch dermatollama "$p" \
        --image-encoder panderm --lang-scaler 0 --crop none --reject-mode fixed --split random

    # 2 DermFM, dual text
    submit run_hartvigsen.sbatch medgemma "$p" \
        --image-encoder dermfm --lang-scaler 1 --crop none --reject-mode fixed --split random
    submit run_cama.sbatch dermatollama "$p" \
        --image-encoder dermfm --lang-scaler 1 --crop none --reject-mode fixed --split random

    # 3 lesion crop, one job per detector
    submit run_hartvigsen.sbatch medgemma "$p" \
        --image-encoder panderm --lang-scaler 1 --crop yolo_lesion --reject-mode fixed --split random
    submit run_cama.sbatch dermatollama "$p" \
        --image-encoder panderm --lang-scaler 1 --crop yolo_lesion --reject-mode fixed --split random
    submit run_hartvigsen.sbatch medgemma "$p" \
        --image-encoder panderm --lang-scaler 1 --crop malvil --reject-mode fixed --split random
    submit run_cama.sbatch dermatollama "$p" \
        --image-encoder panderm --lang-scaler 1 --crop malvil --reject-mode fixed --split random

    # 4 one-shot auto gate. The live default retunes every 25 edits.
    submit run_hartvigsen.sbatch medgemma "$p" \
        --image-encoder panderm --lang-scaler 1 --crop none --reject-mode auto --tune-reject-every 0 --split random
    submit run_cama.sbatch dermatollama "$p" \
        --image-encoder panderm --lang-scaler 1 --crop none --reject-mode auto --tune-reject-every 0 --split random

    # 5 image-only + DermFM + YOLO crop + one-shot auto gate
    submit run_hartvigsen.sbatch medgemma "$p" \
        --lang-scaler 0 --image-encoder dermfm --crop yolo_lesion --reject-mode auto --tune-reject-every 0 --split random
    submit run_cama.sbatch dermatollama "$p" \
        --lang-scaler 0 --image-encoder dermfm --crop yolo_lesion --reject-mode auto --tune-reject-every 0 --split random
done
