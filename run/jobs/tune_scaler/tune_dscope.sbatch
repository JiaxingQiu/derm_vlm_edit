#!/bin/bash
#SBATCH --job-name=tune_dscope
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -C "a100|a40|a6000"
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH -t 20:00:00
#SBATCH -A hartvigsen_lab
#SBATCH --export=NONE
#SBATCH --output=log/slurm-%x-%j.out
#SBATCH --error=log/slurm-%x-%j.err

# Record the dermoscopy balancing weight for one encoder combo.
# Downloads 50 public ISIC dermoscopic images on the first run.
# An existing entry is left alone unless --overwrite is passed.
#
#   sbatch tune_dscope.sbatch panderm sbert

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "usage: sbatch tune_dscope.sbatch IMAGE_ENCODER TEXT_ENCODER [auto_scaler args]" >&2
    exit 2
fi
IMAGE_ENCODER=$1
TEXT_ENCODER=$2
shift 2

module purge
module load cuda/12.8.0
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate dermedit

echo "Node: $(hostname)"
nvidia-smi || true
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}

cd /scratch/jq2uw/MME/derm_vlm_edit

echo "===== dataset=dscope image=${IMAGE_ENCODER} text=${TEXT_ENCODER} ====="
python -m edit_vlm.reasonedit.run.auto_scaler \
    --image_encoder "$IMAGE_ENCODER" \
    --text_encoder "$TEXT_ENCODER" \
    --dataset dscope \
    "$@"
