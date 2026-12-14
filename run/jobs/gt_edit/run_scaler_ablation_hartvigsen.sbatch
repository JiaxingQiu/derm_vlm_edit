#!/bin/bash
#SBATCH --job-name=scaler_abl
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -C "a100|a40|a6000"
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH -t 2:00:00
#SBATCH -A hartvigsen_lab
#SBATCH --export=NONE
#SBATCH --output=log/slurm-%x-%j.out
#SBATCH --error=log/slurm-%x-%j.err

# Scaler ablation: p=10, 1 draw. Reliability, text generality, and strong
# image generality. Default scalers are 0 1 3 5 7. A finished metric is kept.
#
#   sbatch run_scaler_ablation_hartvigsen.sbatch medgemma

set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "usage: sbatch run_scaler_ablation_hartvigsen.sbatch MODEL [run args]" >&2
    exit 2
fi
MODEL=$1
shift

scontrol update JobId="$SLURM_JOB_ID" JobName="scaler_abl_${MODEL}" 2>/dev/null || true

module purge
module load cuda/12.8.0
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate dermedit

echo "Node: $(hostname)"
nvidia-smi || true
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}

cd /scratch/jq2uw/MME/derm_vlm_edit/edit_vlm/edit/gt_edit
python run_scaler_ablation.py --model "$MODEL" "$@"
