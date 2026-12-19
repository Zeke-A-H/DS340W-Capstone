#!/bin/bash
#SBATCH --job-name=img2cad-specialist-isolated
#SBATCH --account=open
#SBATCH --partition=standard
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --array=0-11%2
#SBATCH --output=logs/specialist-isolated-%A_%a.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
specialist_count=$((SLURM_ARRAY_TASK_ID / 3 + 1))
specialist_categories=(chair table storagefurniture)
specialist_category="${specialist_categories[$((SLURM_ARRAY_TASK_ID % 3))]}"
exec bash tools/run-linux.sh tools/run_shared_baseline.py "$specialist_category" --object_count "$specialist_count"
