#!/bin/bash
# Submit from the Albator login node. The GPU jobs and final evaluation are dependent jobs.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
project="$PWD"
data_dir="${DATA_DIR:-$HOME/cache_five_class_v2_balanced_epochs}"
crema_dir="${CREMA_DATA_DIR:-$HOME/cache_crema_d_five}"
python="${VENV_DIR:-$HOME/tp6_env}/bin/python"

case "${1:-}" in
    "") mode=auto ;;
    --main-only) mode=main ;;
    --crema-only) mode=crema ;;
    *) echo "Usage: bash slurm/submit_all.sh [--main-only|--crema-only]" >&2; exit 2 ;;
esac
if (( $# > 1 )); then
    echo "Expected at most one mode argument." >&2
    exit 2
fi
mkdir -p logs

cache_ready() {
    local directory="$1" split filename
    for split in val test train/epoch_{01..08}; do
        for filename in X.npy y.npy valid_mask.npy; do
            if [[ ! -s "$directory/$split/$filename" ]]; then
                echo "Missing cache file: $directory/$split/$filename" >&2
                return 1
            fi
        done
    done
}

run_main=false
run_crema=false
if [[ "$mode" != crema ]]; then
    run_main=true
    [[ -s "$data_dir/stats.json" && -s results/full_evaluation.json ]] || {
        echo "Missing main cache metadata or results/full_evaluation.json." >&2; exit 1;
    }
    cache_ready "$data_dir"
fi
if [[ "$mode" != main && -s "$crema_dir/stats.json" ]]; then
    if cache_ready "$crema_dir"; then
        run_crema=true
    elif [[ "$mode" == crema ]]; then
        exit 1
    else
        echo "CREMA-D cache upload is incomplete; submitting the main experiment." >&2
    fi
elif [[ "$mode" == crema ]]; then
    echo "CREMA-D cache is missing: $crema_dir" >&2
    exit 1
fi

# Fail on missing or corrupt uploads before reserving any compute resources.
"$python" - <<'PY'
from ser.train_full import PRETRAINED, verify_pretrained
for model in PRETRAINED:
    verify_pretrained(model)
PY

account=()
if [[ -n "${SLURM_ACCOUNT:-}" ]]; then
    account+=(--account="$SLURM_ACCOUNT")
fi

submit_series() {
    local series="$1" data="$2" array="$3" out_root="$4" eval_mode="$5"
    local smoke full evaluation
    smoke="$(sbatch --parsable "${account[@]}" --job-name="ser-$series-smoke" \
        --time=00:20:00 --array="$array" slurm/train_ser_v2.sbatch smoke "$series" "$data" "$project/logs/smoke_$series")"
    smoke="${smoke%%;*}"
    echo "$series smoke array: $smoke"
    full="$(sbatch --parsable "${account[@]}" --job-name="ser-$series-full" \
        --dependency="afterok:$smoke" --kill-on-invalid-dep=yes \
        --array="$array" slurm/train_ser_v2.sbatch full "$series" "$data" "$out_root")"
    full="${full%%;*}"
    echo "$series formal array: $full (afterok:$smoke)"
    evaluation="$(sbatch --parsable "${account[@]}" --job-name="ser-$series-results" \
        --dependency="afterok:$full" --kill-on-invalid-dep=yes \
        slurm/evaluate_ser_v2.sbatch "$eval_mode" "$data" "$out_root")"
    echo "$series evaluation: ${evaluation%%;*} (afterok:$full)"
}

if "$run_main"; then
    submit_series m3ed "$data_dir" 0-7%8 "$project/runs_v2" --v2
fi
if "$run_crema"; then
    submit_series crema "$crema_dir" 0-1%2 "$project/runs_crema_v2" --crema
fi
