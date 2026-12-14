#!/bin/bash
#SBATCH --job-name=unlearn
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH -t 4:00:00
#SBATCH -A hartvigsen_lab
#SBATCH --export=NONE
#SBATCH --output=log/slurm-%x-%j.out
#SBATCH --error=log/slurm-%x-%j.err

# Train an UnpredEmb LoRA adapter and evaluate kNN diagnosis consistency.
#
#   cd jobs/unpredemb
#   sbatch run.sbatch
#   sbatch run.sbatch --encoder dinov2
#   sbatch run.sbatch --encoder biomedclip --n-views 30 --epochs 30

set -euo pipefail

# Parse --encoder from args for the job name
_ENC="panderm"; _OBJ="byol"
_ARGS=("$@")
for (( i=0; i<${#_ARGS[@]}; i++ )); do
    case "${_ARGS[i]}" in
        --encoder)   _ENC="${_ARGS[i+1]}" ;;
        --objective) _OBJ="${_ARGS[i+1]}" ;;
    esac
done
scontrol update JobId="$SLURM_JOB_ID" JobName="unpredemb_${_ENC}_${_OBJ}" 2>/dev/null || true

module purge
module load cuda/12.8.0
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate dermedit

echo "Node: $(hostname)"
nvidia-smi || true
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}

cd /scratch/jq2uw/MME/derm_vlm_edit
python -m edit_encoder.edit.unlearn.run "$@"
