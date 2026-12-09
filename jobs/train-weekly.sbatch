#!/bin/bash
#SBATCH --job-name=sqtp-weekly
#SBATCH --account=aip-rahimk
#SBATCH --time=03:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --output=/project/aip-rahimk/cluv_working/data/sqtp/logs/weekly_%j.out

# Weekly self-resubmitting pipeline: incremental collect -> enrich ->
# tests -> retrain (incl. live-labeled rows + ablation). Models land in
# models/vulcan/<date>/. Stop with: scancel -n sqtp-weekly

set -euo pipefail
mkdir -p /project/aip-rahimk/cluv_working/data/sqtp/logs
module --force purge
module load StdEnv/2023 python/3.12.4
source "$SCRATCH/venvs/sqtp/bin/activate"

export SLURMQP_DATA_DIR=/project/aip-rahimk/cluv_working/data/sqtp
export SLURMQP_CLUSTER=vulcan
cd /project/aip-rahimk/cluv_working/repos/slurm-queue-time-pred

python -m slurm_queue_time_pred.collect.cli pull-history --months 6 || true
python -m slurm_queue_time_pred.collect.cli build-snapshots --ordering fifo
python -m slurm_queue_time_pred.collect.cli enrich || echo "enrich skipped"
python -m slurm_queue_time_pred.collect.cli label-live --min-age-days 1 || true
python -m pytest tests/ -q
python -m slurm_queue_time_pred.train_mvp

sbatch --begin=now+7days jobs/train-weekly.sbatch
