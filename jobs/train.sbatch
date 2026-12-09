#!/bin/bash
#SBATCH --job-name=sqtp-train
#SBATCH --account=aip-rahimk
#SBATCH --time=01:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --output=/project/aip-rahimk/cluv_working/data/sqtp/logs/train_%j.out

# Train LightGBM quantile + MLP baseline on the collected snapshots.

set -euo pipefail
mkdir -p /project/aip-rahimk/cluv_working/data/sqtp/logs

module --force purge
module load StdEnv/2023 python/3.12.4
source "$SCRATCH/venvs/sqtp/bin/activate"

export SLURMQP_DATA_DIR=/project/aip-rahimk/cluv_working/data/sqtp
export SLURMQP_CLUSTER=vulcan
cd /project/aip-rahimk/cluv_working/repos/slurm-queue-time-pred

python -m pytest tests/ -q
python -m slurm_queue_time_pred.train_mvp
echo "train done"
