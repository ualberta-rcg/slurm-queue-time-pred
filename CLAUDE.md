# CLAUDE.md — `slurm-queue-time-pred`

Fork of [`mila-iqia/slurm-queue-time-pred`](https://github.com/mila-iqia/slurm-queue-time-pred) maintained by `ualberta-rcg`. Always preserve upstream attribution (`README.md`, `CITATION.cff`, `docs/`).

## Hard Rules (Public Repo)

- **No PII anywhere**: never query, store, or print usernames (`User`/`UserName`, `sshare -a`, `squeue -o %u`), job names, working directories, stdout/stderr paths, or emails. Accounts are HMAC-SHA256 hashed (`collect/anonymize.py`) with a local salt file outside the repo.
- **No cluster data in git**: all CSV/parquet/JSON runtime data (`data/<cluster>/`, `replay/`, `live/`, `probes.csv`, `rolling_waits.json`) stays on cluster storage under `$SLURMQP_DATA_DIR` (gitignored). Only code, docs, tests, and trained model artifacts (`models/<cluster>/<YYYY-MM-DD>/`) may be committed.
- **No hostnames, internal URLs, or personal accounts in code or scripts**: configure site-specific values via environment variables (`SLURMQP_CLUSTER`, `SLURMQP_ACCOUNT`, `SLURMQP_DATA_DIR`, `SLURMQP_THANOS_URL`, `SLURMQP_MOTD_PATH`, `SLURMQP_VENV`) loaded from `~/.config/slurm-queue-time-pred/site.env` (see `jobs/site.env.example`).
- **Be light on `slurmdbd`**: historical `sacct` pulls are incremental + paced; live capture uses `squeue`; rolling wait stats are baked from local labeled live CSVs (zero `sacct` queries); live labeling uses capped 500-ID chunks (`--max-chunks`).
- **No Thanos at serve time**: `predict_mvp.py` must use only user-visible Slurm commands (`sinfo`, `scontrol`, `squeue`, `sshare -l`, optional `sbatch --test-only`) and optional local MOTD / `rolling_waits.json`.

## Architecture Overview

| Module | Role |
|---|---|
| `collect/parsing.py` | Pure Slurm parsers (`parse_timelimit_sec` tolerates `INVALID`, non-double-counted `parse_tres` for GPUs & shards, `parse_mem_total_mb`, `parse_squeue_tres`, `account_class_code`) |
| `collect/topology.py` | Nested partition pools (`b1..b5`, `interac`, `cpu`, `shard`) and `bin_overlap_weight()` |
| `collect/features.py` | Canonical feature schema (`TIER_A_FEATURES` Privacy-Mode safe, `TIER_B_FEATURES` queue-visibility, `FORBIDDEN_COLUMNS`), `job_shape_dict/frame`, nested-partition competition & running freeing schedules |
| `collect/user_view.py` | Serve-time user-visible features: MOTD fast-path, `sinfo`/`scontrol` usable GPUs, `sshare -l` + `sshare2` math, single-call `test_only_probe()` (`stdout + stderr`), `read_rolling_waits()` |
| `collect/thanos.py` | Training-time-only Thanos client (every query scoped to `cluster="$SLURMQP_CLUSTER"`) |
| `collect/reconstruct.py` | 5-minute quantized sweep-line `build_replay()` (submission-time + 4×/day mid-wait, preserves `wait == 0`, pending-cancelled occupancy & censoring, de-aged priority ordering) |
| `collect/enrich.py` | Vectorized `pd.merge_asof` Thanos backfill (`enrich_replay()`) with properly lagged 1h/6h deltas |
| `collect/live.py` | `squeue -O` live capture, multi-day `label_live_captures()`, local `update_rolling_waits()`, and `live_feature_row()` |
| `train_mvp.py` | Target `log10(wait + 1)`, chronological 4-way split, LightGBM quantiles + Mondrian CQR, Platt-calibrated `15m/2h/24h` classifiers, Tier-A Privacy-Mode fallback models, fixed MLP baseline |
| `predict_mvp.py` | Shared `predict_spec()` + CLI (`slurmqp-predict`), single `--test-only` or `--no-test-only` fast mode, auto Privacy-Mode switch |
| `collect/probe.py` | Small (1-CPU flash) + big (pending-then-cancelled) estimator probes using shared `predict_spec()` |
| `jobs/*.sbatch` | Site-agnostic Slurm scripts sourcing `~/.config/slurm-queue-time-pred/site.env`, with `SIGTERM`-aware `EXIT` reschedule traps |
| `tests/` | Unit & parity tests (`pytest tests/ -v`) — run on a compute node on HPC clusters |

## Testing & Verification

Always run `pytest tests/ -v` inside a compute allocation / Slurm job (never heavy Python on an HPC login node). Verify before any commit:
- Zero usernames, account names, hostnames, or site-specific paths in `git diff`.
- Zero `data/<cluster>/` CSVs tracked in `git status`.
