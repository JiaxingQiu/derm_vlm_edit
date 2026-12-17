#!/bin/bash
#SBATCH --job-name=hu_inter
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -C "a100|a40|a6000"
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH -t 1-12:00:00
#SBATCH -A hartvigsen_lab
#SBATCH --export=NONE
#SBATCH --output=log/slurm-%x-%j.out
#SBATCH --error=log/slurm-%x-%j.err

# Pooled annotators, one VLM, stratified-temporal split, y_mid.
# Finished draws are skipped on resubmit.
#
#   sbatch inter_hartvigsen.sbatch medgemma 50
#   sbatch inter_hartvigsen.sbatch medgemma 50 y3

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "usage: sbatch inter_hartvigsen.sbatch medgemma|dermatollama P [y16|y_mid|y3]" >&2
    exit 2
fi
MODEL=$1
P=$2
RESOLUTION=${3:-y_mid}
case "$MODEL" in
    medgemma|dermatollama) ;;
    *) echo "model must be medgemma or dermatollama, got ${MODEL}" >&2; exit 2 ;;
esac
case "$RESOLUTION" in
    y16|y_mid|y3) ;;
    *) echo "resolution must be y16, y_mid, or y3, got ${RESOLUTION}" >&2; exit 2 ;;
esac

scontrol update JobId="$SLURM_JOB_ID" JobName="hu_inter_${MODEL}_p${P}_${RESOLUTION}" 2>/dev/null || true

module purge
module load cuda/12.8.0
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate dermedit

echo "Node: $(hostname)"
nvidia-smi || true
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}

cd /scratch/jq2uw/MME/derm_vlm_edit/edit_vlm/edit/human/inter
python run.py --model "$MODEL" --p "$P" --split stratified --resolution "$RESOLUTION"
