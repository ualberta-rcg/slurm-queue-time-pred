#!/bin/bash
#SBATCH --job-name=sqtp-live
#SBATCH --time=00:15:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1
#SBATCH --output=logs/live_%j.out

# Hourly live queue capture + multi-day labeling + local rolling waits baker.
# Submit with: sbatch --account="$SLURMQP_ACCOUNT" jobs/capture-hourly.sbatch
# Stop cleanly: scancel -u "$USER" -n sqtp-live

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
        if ! squeue -u "$USER" -n "${SLURM_JOB_NAME:-sqtp-live}" -t PD -h | grep -q .; then
            sbatch ${ACCT:+--account="$ACCT"} \
                --output="$LOG_DIR/live_%j.out" \
                --begin=now+55minutes "$REPO_DIR/jobs/capture-hourly.sbatch" \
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

python -m slurm_queue_time_pred.collect.cli capture-live || echo "[warn] capture-live failed"
python -m slurm_queue_time_pred.collect.cli label-live --min-age-hours 2 --max-age-days 7 --max-chunks 15 || echo "[warn] label-live failed"
python -m slurm_queue_time_pred.collect.cli update-rolling-waits || echo "[warn] rolling-waits failed"
