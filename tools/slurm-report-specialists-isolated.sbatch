#!/bin/bash
#SBATCH --job-name=img2cad-specialist-report
#SBATCH --account=open
#SBATCH --partition=standard
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=logs/specialist-isolated-report-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec data/env-linux/bin/python tools/report_specialist_isolated.py
