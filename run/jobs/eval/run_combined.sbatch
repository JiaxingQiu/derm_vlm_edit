#!/bin/bash
#SBATCH --job-name=eval_combined
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH -t 10:00:00
#SBATCH -A hartvigsen_lab
#SBATCH --export=NONE
#SBATCH --output=log/slurm-%x-%j.out
#SBATCH --error=log/slurm-%x-%j.err

#   sbatch run_combined.sbatch
#   sbatch run_combined.sbatch --image-encoder panderm
#   sbatch run_combined.sbatch --image-encoder panderm --scaler-dataset derm

set -euo pipefail

_ENC="dinov2"; _DS="coco"
for (( i=1; i<=$#; i++ )); do
    case "${!i}" in
        --image-encoder) j=$((i+1)); _ENC="${!j}" ;;
        --scaler-dataset) j=$((i+1)); _DS="${!j}" ;;
    esac
done
_JNAME="eval_${_ENC}_combined"
[[ "$_DS" != "coco" ]] && _JNAME="${_JNAME}_${_DS}"
scontrol update JobId="$SLURM_JOB_ID" JobName="$_JNAME" 2>/dev/null || true

module purge
module load cuda/12.8.0
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate dermedit

echo "Node: $(hostname)"
nvidia-smi || true
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}

cd /scratch/jq2uw/MME/derm_vlm_edit/edit_vlm/eval
python run.py combined "$@"
