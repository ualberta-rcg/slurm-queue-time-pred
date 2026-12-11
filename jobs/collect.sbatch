#!/bin/bash
#SBATCH --job-name=sqtp-collect
#SBATCH --time=02:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=2
#SBATCH --output=logs/collect_%j.out

# One-shot historical sacct pull (incremental, paced) + replay build + live capture.
# Submit with: sbatch --account="$SLURMQP_ACCOUNT" jobs/collect.sbatch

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

months="${SLURMQP_MONTHS:-6}"
python -m slurm_queue_time_pred.collect.cli pull-history --months "$months"
python -m slurm_queue_time_pred.collect.cli build-replay --ordering priority --workers 2
python -m slurm_queue_time_pred.collect.cli capture-live
echo "collect done"
