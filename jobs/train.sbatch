#!/bin/bash
#SBATCH --job-name=sqtp-rebuild-train
#SBATCH --time=02:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/train_%j.out

# One-shot rebuild & train job (reuses cached history.csv):
#   pytest -> build-replay -> optional enrich-replay -> label-live
#   -> update-rolling-waits -> train_mvp
# Submit with: sbatch --account="$SLURMQP_ACCOUNT" jobs/train.sbatch

set -euo pipefail
ENV_FILE="${SLURMQP_ENV_FILE:-$HOME/.config/slurm-queue-time-pred/site.env}"
[ -f "$ENV_FILE" ] && source "$ENV_FILE"

REPO_DIR="${SLURMQP_REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
DATA_DIR="${SLURMQP_DATA_DIR:-$REPO_DIR/data/sqtp}"
mkdir -p "$DATA_DIR/logs"

module --force purge
module load StdEnv/2023 python/3.12.4
source "${SLURMQP_VENV:-$SCRATCH/venvs/sqtp}/bin/activate"

export SLURMQP_DATA_DIR="$DATA_DIR"
export SLURMQP_CLUSTER="${SLURMQP_CLUSTER:-${CC_CLUSTER:-default}}"
cd "$REPO_DIR"

python -m pytest tests/ -v
python -m slurm_queue_time_pred.collect.cli build-replay --ordering priority --workers 4
if [ -n "${SLURMQP_THANOS_URL:-}" ]; then
    python -m slurm_queue_time_pred.collect.cli enrich-replay
fi
python -m slurm_queue_time_pred.collect.cli label-live --min-age-hours 2 --max-age-days 7 --max-chunks 15 || true
python -m slurm_queue_time_pred.collect.cli update-rolling-waits || true
python -m slurm_queue_time_pred.train_mvp --threads 4 --with-mlp
echo "rebuild+train done"
