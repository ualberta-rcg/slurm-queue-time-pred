#!/bin/bash
#SBATCH --job-name=sqtp-live
#SBATCH --account=aip-rahimk
#SBATCH --time=00:10:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1
#SBATCH --output=/project/aip-rahimk/cluv_working/data/sqtp/logs/live_%j.out

# Hourly live queue capture via self-rescheduling (no cron, no sleep loops).
# Cancel with: scancel -n sqtp-live   (and any queued copy: scancel -n sqtp-live --states=PENDING)

set -euo pipefail
module --force purge
module load StdEnv/2023 python/3.12.4
source "$SCRATCH/venvs/sqtp/bin/activate"

export SLURMQP_DATA_DIR=/project/aip-rahimk/cluv_working/data/sqtp
export SLURMQP_CLUSTER=vulcan
cd /project/aip-rahimk/cluv_working/repos/slurm-queue-time-pred

python -m slurm_queue_time_pred.collect.cli capture-live

# label any live captures that are now old enough for their jobs to have started
python -m slurm_queue_time_pred.collect.cli label-live --min-age-days 1 || true

# reschedule ourselves one hour from now (stop the chain by cancelling this job name)
sbatch --begin=now+55minutes jobs/capture-hourly.sbatch
