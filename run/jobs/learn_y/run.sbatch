#!/bin/bash
#SBATCH --job-name=learn_y
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH -t 4:00:00
#SBATCH -A hartvigsen_lab
#SBATCH --export=NONE
#SBATCH --output=log/slurm-%x-%j.out
#SBATCH --error=log/slurm-%x-%j.err

# Train a diagnosis-supervised encoder edit and cache embeddings for the viz.
#
#   cd jobs/learn_y && mkdir -p log
#   sbatch run.sbatch                         # linear (default)
#   sbatch run.sbatch --method infonce        # LoRA
#   sbatch run.sbatch --encoder dinov2

set -euo pipefail

_ENC="panderm"
_ARGS=("$@")
for (( i=0; i<${#_ARGS[@]}; i++ )); do
    case "${_ARGS[i]}" in
        --encoder) _ENC="${_ARGS[i+1]}" ;;
    esac
done
scontrol update JobId="$SLURM_JOB_ID" JobName="learn_y_${_ENC}" 2>/dev/null || true

module purge
module load cuda/12.8.0
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate dermedit

echo "Node: $(hostname)"
nvidia-smi || true
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}

cd /scratch/jq2uw/MME/derm_vlm_edit
python -m edit_encoder.edit.learn_y.run "$@"
