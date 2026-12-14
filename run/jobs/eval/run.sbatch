#!/bin/bash
#SBATCH --job-name=eval
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH -t 10:00:00
#SBATCH -A hartvigsen_lab
#SBATCH --export=NONE
#SBATCH --output=log/slurm-%x-%j.out
#SBATCH --error=log/slurm-%x-%j.err

# One configuration: one retrieval image, one encoder, both models, all eight metrics.
# Percentile 10 and standalone_dual are the defaults. dinov2 keeps the current folders.
# Submit from this directory.
#
#   sbatch run.sbatch combined
#   sbatch run.sbatch photo
#   sbatch run.sbatch dscope
#   sbatch run.sbatch photo --image-encoder panderm --scaler-dataset derm

set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "usage: sbatch run.sbatch combined|photo|dscope [--image-encoder NAME] [--scaler-dataset NAME] [run.py args]" >&2
    exit 2
fi
KEY=$1
shift
if [[ "$KEY" != "combined" && "$KEY" != "photo" && "$KEY" != "dscope" ]]; then
    echo "retrieval image must be combined, photo, or dscope, got ${KEY}" >&2
    exit 2
fi

# Build a descriptive job name: eval_{encoder}_{image}_{dataset}
# Defaults match run.py so the name stays short when flags are omitted.
_ENC="dinov2"; _DS="coco"
_ARGS=("$@")
for (( i=0; i<${#_ARGS[@]}; i++ )); do
    case "${_ARGS[i]}" in
        --image-encoder) _ENC="${_ARGS[i+1]}" ;;
        --scaler-dataset) _DS="${_ARGS[i+1]}" ;;
    esac
done
_JNAME="eval_${_ENC}_${KEY}"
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
python run.py "$KEY" "$@"
