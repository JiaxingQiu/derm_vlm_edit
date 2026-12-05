#!/bin/bash
#SBATCH --job-name=gt_edit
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

# One model, one p, three bootstrap draws (default). Finished draws are skipped on resubmit.
#
#   sbatch run_hartvigsen.sbatch medgemma 10
#   sbatch run_hartvigsen.sbatch medgemma 50 --n-draws 10

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "usage: sbatch run_hartvigsen.sbatch medgemma|dermatollama 10|25|50|75|90 [run.py args]" >&2
    exit 2
fi
MODEL=$1
P=$2
shift 2
case "$MODEL" in
    medgemma|dermatollama) ;;
    *) echo "model must be medgemma or dermatollama, got ${MODEL}" >&2; exit 2 ;;
esac
case "$P" in
    10|25|50|75|90) ;;
    *) echo "p must be 10, 25, 50, 75, or 90, got ${P}" >&2; exit 2 ;;
esac

scontrol update JobId="$SLURM_JOB_ID" JobName="gt_${MODEL}_p${P}" 2>/dev/null || true

module purge
module load cuda/12.8.0
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate dermedit

echo "Node: $(hostname)"
nvidia-smi || true
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}

cd /scratch/jq2uw/MME/derm_vlm_edit/editing/gt_edit
python run.py --model "$MODEL" --p "$P" "$@"
