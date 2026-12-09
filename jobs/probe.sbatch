#!/bin/bash
#SBATCH --job-name=sqtp-probe
#SBATCH --account=aip-rahimk
#SBATCH --time=00:20:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1
#SBATCH --output=/project/aip-rahimk/cluv_working/data/sqtp/logs/probe_%j.out

# Estimator probe loop (Vulcan only): tiny flash job (real ground truth,
# runs < 1 s) + a 4x L40S request that stays PENDING and is cancelled after
# sampling every estimator. Never does real work. Self-resubmits ~2-hourly.
# Stop with: scancel -n sqtp-probe

set -euo pipefail
module --force purge
module load StdEnv/2023 python/3.12.4
source "$SCRATCH/venvs/sqtp/bin/activate"

export SLURMQP_DATA_DIR=/project/aip-rahimk/cluv_working/data/sqtp
export SLURMQP_CLUSTER=vulcan
cd /project/aip-rahimk/cluv_working/repos/slurm-queue-time-pred

python -m slurm_queue_time_pred.collect.probe

sbatch --begin=now+110minutes jobs/probe.sbatch
