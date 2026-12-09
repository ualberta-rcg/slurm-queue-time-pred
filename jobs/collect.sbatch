#!/bin/bash
#SBATCH --job-name=sqtp-collect
#SBATCH --account=aip-rahimk
#SBATCH --time=02:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=2
#SBATCH --output=/project/aip-rahimk/cluv_working/data/sqtp/logs/collect_%j.out

# One-shot data build: sacct history -> reconstructed daily snapshots + a live capture.
# Re-run whenever fresher training data is wanted.

set -euo pipefail
mkdir -p /project/aip-rahimk/cluv_working/data/sqtp/logs

module --force purge
module load StdEnv/2023 python/3.12.4
source "$SCRATCH/venvs/sqtp/bin/activate"

export SLURMQP_DATA_DIR=/project/aip-rahimk/cluv_working/data/sqtp
export SLURMQP_CLUSTER=vulcan
cd /project/aip-rahimk/cluv_working/repos/slurm-queue-time-pred

months="${SLURMQP_MONTHS:-6}"
python -m slurm_queue_time_pred.collect.cli pull-history --months "$months"
python -m slurm_queue_time_pred.collect.cli build-snapshots --ordering fifo
python -m slurm_queue_time_pred.collect.cli capture-live

echo "=== PII check: snapshot CSVs must contain no plaintext users ==="
if grep -rlE "(^[a-z][a-z0-9]{2,7}$|@)" "$SLURMQP_DATA_DIR/vulcan/snapshots/" >/dev/null 2>&1; then
    echo "WARNING: possible plaintext identifiers found"; exit 1
fi
echo "collect done"
