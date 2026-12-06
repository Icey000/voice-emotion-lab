#!/bin/bash
#SBATCH --job-name=ser-v2-results
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --partition=preemptable
#SBATCH --qos=preemptable
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
python="${VENV_DIR:-$HOME/tp6_env}/bin/python"
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
exec flock -Fn "$3/.evaluate.lock" "$python" -u -m ser.evaluate_runs "$1" \
    --data-dir "$2" --runs-dir "$3" --threads 6
