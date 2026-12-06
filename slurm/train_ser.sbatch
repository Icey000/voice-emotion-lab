#!/bin/bash
#SBATCH --job-name=ser-full
#SBATCH --array=0-5%2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --partition=preemptable
#SBATCH --qos=preemptable
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
## Confirm your CSC 7217 Slurm account first (e.g. via: sacctmgr show assoc user=$USER format=Account,Partition,QOS)
## Then either uncomment the line below or pass: sbatch --account=<ACCOUNT> slurm/train_ser.sbatch
##SBATCH --account=REPLACE_WITH_ACCOUNT

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$SLURM_SUBMIT_DIR}"
DATA_DIR="${DATA_DIR:-$HOME/cache_five_class_v2_balanced_epochs}"
OUT_ROOT="${OUT_ROOT:-$PROJECT_DIR/runs}"
PRETRAINED_PATH="${PRETRAINED_PATH:-$PROJECT_DIR/.local-cache/resnet18-f37072fd.pth}"
BATCH_SIZE="${BATCH_SIZE:-32}"
if [[ -z "${VENV_DIR:-}" && -z "${CONDA_ENV:-}" && -d "${HOME}/tp6_env" ]]; then
    VENV_DIR="${HOME}/tp6_env"
fi

# Optional environment activation (pass via --export=ALL,VENV_DIR=/path/to/venv or CONDA_ENV=myenv)
if [[ -n "${VENV_DIR:-}" ]]; then
    # shellcheck disable=SC1091
    source "${VENV_DIR}/bin/activate"
elif [[ -n "${CONDA_ENV:-}" ]]; then
    if command -v conda >/dev/null 2>&1; then
        eval "$(conda shell.bash hook)"
        conda activate "${CONDA_ENV}"
    else
        echo "ERROR: CONDA_ENV=${CONDA_ENV} specified, but conda is not on PATH." >&2
        exit 1
    fi
fi

cd "$PROJECT_DIR"
mkdir -p logs "$OUT_ROOT"

MODELS=(scratch scratch scratch resnet18 resnet18 resnet18)
SEEDS=(42 43 44 42 43 44)

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]] || (( SLURM_ARRAY_TASK_ID < 0 || SLURM_ARRAY_TASK_ID >= ${#MODELS[@]} )); then
    echo "ERROR: Invalid SLURM_ARRAY_TASK_ID='${SLURM_ARRAY_TASK_ID:-}'" >&2
    exit 1
fi

MODEL="${MODELS[$SLURM_ARRAY_TASK_ID]}"
SEED="${SEEDS[$SLURM_ARRAY_TASK_ID]}"
RUN_DIR="${OUT_ROOT}/${MODEL}_seed${SEED}"

echo "============================================================"
echo "Job ID       : ${SLURM_JOB_ID:-N/A} (array ${SLURM_ARRAY_JOB_ID:-N/A}_${SLURM_ARRAY_TASK_ID})"
echo "Host         : $(hostname)"
echo "Model / Seed : ${MODEL} / ${SEED}"
echo "Data dir     : ${DATA_DIR}"
echo "Output dir   : ${RUN_DIR}"
echo "CUDA visible : ${CUDA_VISIBLE_DEVICES:-unset}"
echo "Start time   : $(date -Is)"
echo "============================================================"

if [[ ! -f "${DATA_DIR}/stats.json" || ! -f "${DATA_DIR}/train/epoch_08/X.npy" || ! -f "${DATA_DIR}/val/X.npy" ]]; then
    echo "ERROR: Unpacked dataset incomplete in ${DATA_DIR}" >&2
    exit 1
fi

if [[ "$MODEL" == "resnet18" && ! -f "$PRETRAINED_PATH" ]]; then
    echo "ERROR: Missing pretrained ResNet18 weights at ${PRETRAINED_PATH}" >&2
    exit 1
fi

command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
python3 -c "import torch; print('PyTorch:', torch.__version__, 'CUDA available:', torch.cuda.is_available(), 'Device count:', torch.cuda.device_count())"

python3 -u -m ser.train_full \
    --model "$MODEL" \
    --seed "$SEED" \
    --data-dir "$DATA_DIR" \
    --out-dir "$RUN_DIR" \
    --pretrained "$PRETRAINED_PATH" \
    --batch-size "$BATCH_SIZE" \
    --resume

echo "Finished ${MODEL} seed=${SEED} at $(date -Is)"
