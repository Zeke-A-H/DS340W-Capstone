#!/bin/bash
#SBATCH --job-name=img2cad-original-scenes
#SBATCH --account=open
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/original-scenes-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MPLCONFIGDIR="$PWD/data/.cache/matplotlib"
"$PWD/data/env-linux/bin/python" SceneAssembler/assemble.py --prediction_mode original
"$PWD/data/env-linux/bin/python" SceneAssembler/eval.py --output_dir data/output/scene_assemblies/original/test
"$PWD/data/env-linux/bin/python" tools/report_results.py --output_dir data/output/comparisons_updated_2026-11-27
