# Vulcan reconstructed snapshots

Daily-noon queue snapshots of the Vulcan cluster, reconstructed from slurmdbd
accounting history (see `slurm_queue_time_pred/collect/reconstruct.py`),
spanning roughly 2026-06 to 2026-12-08. 187 files, ~180k labeled pending-job
rows in the same column contract as the original cedar/graham data (plus
`source`, `reason_code` columns).

## Privacy

- Users are not collected; accounts are HMAC-SHA256 hashes (salt kept on the
  cluster, never published) encoded as integers in `account_id`.
- Job names, working directories, stdout/stderr paths are never collected.
- `reason_code` is truncated to the Slurm reason code (free text removed).

## Known bias

Queue order is approximated FIFO (historical priorities and backfill decisions
are not recoverable), so the `q_*_above` features are approximate. Models
trained on this data alone will look unrealistically good — treat these
snapshots as bootstrap data; live-collected data is the honest evaluation.
