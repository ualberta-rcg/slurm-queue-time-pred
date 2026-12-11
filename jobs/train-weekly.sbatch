#!/bin/bash
#SBATCH --job-name=sqtp-weekly
#SBATCH --time=03:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/weekly_%j.out

# Weekly self-resubmitting training pipeline:
#   pytest -> incremental pull-history -> build-replay -> optional enrich-replay
#   -> multi-day label-live -> update-rolling-waits -> train_mvp
# Submit with: sbatch --account="$SLURMQP_ACCOUNT" jobs/train-weekly.sbatch
# Stop cleanly: scancel -u "$USER" -n sqtp-weekly

set -euo pipefail
ENV_FILE="${SLURMQP_ENV_FILE:-$HOME/.config/slurm-queue-time-pred/site.env}"
[ -f "$ENV_FILE" ] && source "$ENV_FILE"

REPO_DIR="${SLURMQP_REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
DATA_DIR="${SLURMQP_DATA_DIR:-$REPO_DIR/data/sqtp}"
ACCT="${SLURMQP_ACCOUNT:-${SLURM_JOB_ACCOUNT:-}}"
LOG_DIR="$DATA_DIR/logs"
mkdir -p "$LOG_DIR"

CANCELLED=0
trap 'CANCELLED=1; exit 143' TERM INT
reschedule() {
    if [ "$CANCELLED" -eq 0 ]; then
        if ! squeue -u "$USER" -n "${SLURM_JOB_NAME:-sqtp-weekly}" -t PD -h | grep -q .; then
            sbatch ${ACCT:+--account="$ACCT"} \
                --output="$LOG_DIR/weekly_%j.out" \
                --begin=now+7days "$REPO_DIR/jobs/train-weekly.sbatch" \
                || echo "[warn] reschedule failed"
        fi
    fi
}
trap reschedule EXIT

module --force purge
module load StdEnv/2023 python/3.12.4
source "${SLURMQP_VENV:-$SCRATCH/venvs/sqtp}/bin/activate"

export SLURMQP_DATA_DIR="$DATA_DIR"
export SLURMQP_CLUSTER="${SLURMQP_CLUSTER:-${CC_CLUSTER:-default}}"
cd "$REPO_DIR"

python -m pytest tests/ -v
python -m slurm_queue_time_pred.collect.cli pull-history --months 6 || echo "[warn] pull-history skipped"
python -m slurm_queue_time_pred.collect.cli build-replay --ordering priority --workers 4
if [ -n "${SLURMQP_THANOS_URL:-}" ]; then
    python -m slurm_queue_time_pred.collect.cli enrich-replay || echo "[warn] enrich-replay skipped"
fi
python -m slurm_queue_time_pred.collect.cli label-live --min-age-hours 2 --max-age-days 7 --max-chunks 30 || true
python -m slurm_queue_time_pred.collect.cli update-rolling-waits || true
python -m slurm_queue_time_pred.train_mvp --threads 4 --with-mlp
echo "weekly pipeline done"
