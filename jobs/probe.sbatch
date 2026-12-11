#!/bin/bash
#SBATCH --job-name=sqtp-probe
#SBATCH --time=00:20:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1
#SBATCH --output=logs/probe_%j.out

# Estimator probe loop: 1-CPU flash job (real ground-truth wait) + large GPU
# request that stays PENDING while sampling estimators, then cancels (never runs).
# Submit with: sbatch --account="$SLURMQP_ACCOUNT" jobs/probe.sbatch
# Stop cleanly: scancel -u "$USER" -n sqtp-probe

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
        if ! squeue -u "$USER" -n "${SLURM_JOB_NAME:-sqtp-probe}" -t PD -h | grep -q .; then
            sbatch ${ACCT:+--account="$ACCT"} \
                --output="$LOG_DIR/probe_%j.out" \
                --begin=now+110minutes "$REPO_DIR/jobs/probe.sbatch" \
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
export SLURMQP_ACCOUNT="$ACCT"
cd "$REPO_DIR"

python -m slurm_queue_time_pred.collect.probe
