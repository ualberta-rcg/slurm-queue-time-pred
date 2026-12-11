"""End-to-end tests for sweep-line replay causality, CQR calibration, PII, and parity."""

from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

from slurm_queue_time_pred.collect.features import ALL_MODEL_FEATURES, FORBIDDEN_COLUMNS
from slurm_queue_time_pred.collect.reconstruct import SACCT_FIELDS, build_replay
from slurm_queue_time_pred.train_mvp import apply_mondrian_cqr, fit_mondrian_cqr


def test_cqr_mondrian_achieves_target_coverage():
    rng = np.random.RandomState(7)
    n = 4000
    is_gpu = (rng.rand(n) > 0.5).astype(int)
    noise = np.where(is_gpu == 1, rng.normal(0, 0.8, n), rng.normal(0, 0.2, n))
    y = np.clip(2.0 + noise, 0.0, 6.0)
    # Deliberately too-narrow raw quantiles
    q50 = np.full(n, 2.0)
    q10 = q50 - 0.1
    q90 = q50 + 0.1

    calib = fit_mondrian_cqr(q10[:2000], q90[:2000], y[:2000], is_gpu[:2000], target_coverage=0.80)
    # GPU stratum must get a wider delta than CPU stratum
    assert calib["delta_by_is_gpu"]["1"] > calib["delta_by_is_gpu"]["0"]

    lo, mid, hi = apply_mondrian_cqr(q10[2000:], q50[2000:], q90[2000:], is_gpu[2000:], calib)
    cov_cpu = np.mean((lo[is_gpu[2000:] == 0] <= y[2000:][is_gpu[2000:] == 0]) & (y[2000:][is_gpu[2000:] == 0] <= hi[is_gpu[2000:] == 0]))
    cov_gpu = np.mean((lo[is_gpu[2000:] == 1] <= y[2000:][is_gpu[2000:] == 1]) & (y[2000:][is_gpu[2000:] == 1] <= hi[is_gpu[2000:] == 1]))
    assert 0.75 <= cov_cpu <= 0.86
    assert 0.75 <= cov_gpu <= 0.86


def test_forbidden_columns_disjoint_from_model_features():
    assert set(ALL_MODEL_FEATURES).isdisjoint(FORBIDDEN_COLUMNS)
    for bad in ("submit_time", "eligible_time", "poll_time", "user_id", "account_id", "priority_y"):
        assert bad not in ALL_MODEL_FEATURES
    for required in ("req_gpus", "req_shards", "time_limit_sec", "walltime_bin", "q_compat_gpus_above", "r_pool_gpus_free_1h"):
        assert required in ALL_MODEL_FEATURES


def test_sweep_line_replay_preserves_instant_starts_censored_and_no_pii(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURMQP_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SLURMQP_CLUSTER", "vulcan")
    monkeypatch.setenv("SLURMQP_SALT_PATH", str(tmp_path / "test.salt"))

    # Build 120 synthetic jobs across 2026-07-01..2026-07-05:
    # mix of instant starts (wait=0s), GPU waits, and pending-cancelled jobs.
    rows = []
    jid = 1000
    for day in range(1, 6):
        for h in range(0, 24, 1):
            jid += 1
            sub = f"2026-07-0{day}T{h:02d}:00:00"
            if h % 5 == 0:
                # Instant start (wait = 0s!)
                st = sub
                end = f"2026-07-0{day}T{h:02d}:10:00"
                state = "COMPLETED"
                tres = "cpu=1,mem=1000M,node=1"
                part = "cpubase_bycore_b1"
                tl = "00:30:00"
            elif h % 7 == 0:
                # Pending-cancelled after 2 hours
                st = "Unknown"
                end_h = min(h + 2, 23)
                end = f"2026-07-0{day}T{end_h:02d}:30:00"
                state = "CANCELLED"
                tres = "cpu=8,gres/gpu:l40s=4,gres/gpu=4,mem=64G,node=1"
                part = "gpubase_bygpu_b3"
                tl = "1-00:00:00"
            else:
                st = f"2026-07-0{day}T{h:02d}:30:00"
                end = f"2026-07-0{day}T{h:02d}:55:00"
                state = "COMPLETED"
                tres = "cpu=8,gres/gpu:l40s=2,gres/gpu=2,mem=32G,node=1"
                part = "gpubase_bygpu_b2"
                tl = "12:00:00"
            rows.append([
                str(jid), f"aip-secretacct{h%3}", part,
                sub, sub, st, end, state, tres, tl, "2800000", "32G", "8", "1", "Resources",
            ])

    hist = pd.DataFrame(rows, columns=SACCT_FIELDS.split(","))
    n_written = build_replay(ordering="priority", workers=1, history_df=hist)
    assert n_written >= 100

    out_files = sorted(glob.glob(os.path.join(tmp_path, "vulcan", "replay", "*.csv.gz")))
    assert len(out_files) == 1
    assert os.path.basename(out_files[0]) == "replay_vulcan_2026-07.csv.gz"
    df = pd.read_csv(out_files[0])
    assert df["poll_time"].str.startswith("2026-07-").all()

    # Instant starts preserved (wait == 0)
    assert (df["poll_wait_sec"] == 0.0).any()
    # Censored pending-cancelled jobs emitted cleanly
    assert (df["label_status"] == "censored_cancelled").any()
    # GPUs not double-counted (max 4, never 8!)
    assert df["req_gpus"].max() == 4.0
    # Zero PII: no user_id column, no plaintext account names anywhere
    assert "user_id" not in df.columns
    raw_text = df.to_csv(index=False)
    assert "secretacct" not in raw_text
