#!/bin/bash
#SBATCH --job-name=ser-v2
#SBATCH --array=0-7%8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --partition=preemptable
#SBATCH --qos=preemptable
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
phase="$1"
series="$2"
data_dir="$3"
out_root="$4"
python="${VENV_DIR:-$HOME/tp6_env}/bin/python"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1

# CONFIGS is ordered to match the Slurm array. CREMA-D uses its two fixed configurations.
config="$("$python" -c '
import sys
from ser.experiments import CONFIGS, CREMA_CONFIGS
choices = CREMA_CONFIGS if sys.argv[1] == "crema" else tuple(CONFIGS)
print(choices[int(sys.argv[2])])
' "$series" "$SLURM_ARRAY_TASK_ID")"

extra=()
if [[ "$phase" == smoke ]]; then
    extra+=(--smoke)
    out_root="$out_root/${SLURM_ARRAY_JOB_ID}_${SLURM_RESTART_COUNT:-0}"
fi

pids=()
seeds=(42 43 44)
stop_children() {
    if (( ${#pids[@]} > 0 )); then
        kill "${pids[@]}" 2>/dev/null || true
        wait "${pids[@]}" 2>/dev/null || true
    fi
    exit 143
}
trap stop_children TERM INT

for seed in "${seeds[@]}"; do
    run="$out_root/${config}_seed${seed}"
    mkdir -p "$run"
    flock -Fn "$run/.train.lock" "$python" -u -m ser.train_full \
        --config "$config" --seed "$seed" --data-dir "$data_dir" --out-dir "$run" \
        --device cuda --threads 2 --purpose "${series}_v2_${phase}" "${extra[@]}" \
        >> "$run/train.log" 2>&1 &
    pids+=("$!")
done

status=0
for index in "${!pids[@]}"; do
    if wait "${pids[$index]}"; then
        echo "$config seed ${seeds[$index]} passed"
    else
        rc=$?
        echo "$config seed ${seeds[$index]} failed (exit $rc); see $out_root/${config}_seed${seeds[$index]}/train.log" >&2
        status=1
    fi
done
exit "$status"
