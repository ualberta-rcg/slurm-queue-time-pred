"""Hand-computed toy queue verifying the 'above' aggregate engine.

Setup (T = 2026-01-01 12:00, all jobs partition 'cpu'):

Pending, ranked (priority DESC, eligible ASC, id ASC) -> order j2, j3, j1:
  j1: acct a1, prio 10, eligible 11:00, 2 cpus, 2000 MB, 0 gpus, 1h limit
  j2: acct a1, prio 20, eligible 11:30, 4 cpus, 4000 MB, 1 gpu,  2h limit
  j3: acct a2, prio 10, eligible 10:00, 1 cpu,  1000 MB, 0 gpus, 30m limit

Running (both at/past limit -> 1h floor on remaining):
  r1: acct a1, start 10:00, 2h limit, 8 cpus, 16000 MB, 0 gpus
  r2: acct a2, start 11:00, 1h limit, 2 cpus,  4000 MB, 2 gpus
"""

from datetime import datetime

import pandas as pd

from slurm_queue_time_pred.collect.features import compute_augmented_features

T = datetime(2026, 1, 1, 12, 0, 0)


def _pending():
    return pd.DataFrame(
        {
            "job_id": [1, 2, 3],
            "partition": ["cpu", "cpu", "cpu"],
            "account": ["a1", "a1", "a2"],
            "cpus": [2.0, 4.0, 1.0],
            "mem_mb": [2000.0, 4000.0, 1000.0],
            "gpus": [0.0, 1.0, 0.0],
            "timelimit_sec": [3600.0, 7200.0, 1800.0],
            "priority": [10.0, 20.0, 10.0],
            "eligible": pd.to_datetime(["2026-01-01 11:00", "2026-01-01 11:30", "2026-01-01 10:00"]),
            "submit": pd.to_datetime(["2026-01-01 11:00", "2026-01-01 11:30", "2026-01-01 10:00"]),
        },
        index=[10, 11, 12],  # j1, j2, j3
    )


def _running():
    return pd.DataFrame(
        {
            "job_id": [91, 92],
            "partition": ["cpu", "cpu"],
            "account": ["a1", "a2"],
            "cpus": [8.0, 2.0],
            "mem_mb": [16000.0, 4000.0],
            "gpus": [0.0, 2.0],
            "timelimit_sec": [7200.0, 3600.0],
            "priority": [0.0, 0.0],
            "eligible": pd.to_datetime(["2026-01-01 09:00", "2026-01-01 10:30"]),
            "submit": pd.to_datetime(["2026-01-01 09:00", "2026-01-01 10:30"]),
            "start": pd.to_datetime(["2026-01-01 10:00", "2026-01-01 11:00"]),
        },
        index=[0, 1],
    )


def test_pending_global_aggregates():
    out = compute_augmented_features(_pending(), _running(), T)
    # order j2(idx 11), j3(12), j1(10)
    assert out.loc[11, "q_jobs_above"] == 0
    assert out.loc[12, "q_jobs_above"] == 1
    assert out.loc[10, "q_jobs_above"] == 2
    assert out.loc[12, "q_cores_above"] == 4.0
    assert out.loc[10, "q_cores_above"] == 5.0
    assert out.loc[10, "q_core_hours_above"] == 4 * 2 + 1 * 0.5  # 8.5
    assert out.loc[12, "q_gpu_hours_above"] == 1 * 2.0
    assert out.loc[10, "q_gpus_above"] == 1.0


def test_pending_scoped_aggregates():
    out = compute_augmented_features(_pending(), _running(), T)
    # account a1: only j2 ahead of j1
    assert out.loc[10, "q_a_jobs_above"] == 1.0
    assert out.loc[10, "q_a_cores_above"] == 4.0
    assert out.loc[11, "q_a_jobs_above"] == 0.0
    assert out.loc[12, "q_a_jobs_above"] == 0.0  # a2 alone in queue
    # partition scope == global here (one partition)
    assert out.loc[10, "q_p_jobs_above"] == out.loc[10, "q_jobs_above"]
    assert out.loc[10, "q_p_a_jobs_above"] == 1.0


def test_running_global_aggregates():
    out = compute_augmented_features(_pending(), _running(), T)
    # both running jobs at/past limit -> 1h floor each
    assert out.loc[10, "r_jobs_above"] == 2.0
    assert out.loc[10, "r_cores_above"] == 10.0
    assert out.loc[10, "r_mem_above"] == 20000.0
    assert out.loc[10, "r_core_hours_above"] == 8 * 1 + 2 * 1
    assert out.loc[10, "r_gpus_above"] == 2.0
    assert out.loc[10, "r_gpu_hours_above"] == 2.0


def test_running_scoped_aggregates():
    out = compute_augmented_features(_pending(), _running(), T)
    assert out.loc[10, "r_a_jobs_above"] == 1.0  # j1 in a1: only r1
    assert out.loc[10, "r_a_cores_above"] == 8.0
    assert out.loc[12, "r_a_jobs_above"] == 1.0  # j3 in a2: only r2
    assert out.loc[12, "r_a_gpus_above"] == 2.0


def test_running_remaining_hours_not_elapsed():
    running = _running()
    # give r1 a long remaining future instead: start 11:30, 4h limit -> 3.5h left
    running.loc[0, "start"] = pd.Timestamp("2026-01-01 11:30")
    running.loc[0, "timelimit_sec"] = 4 * 3600.0
    out = compute_augmented_features(_pending(), running, T)
    # r1: 8 cpus * 3.5h = 28; r2: 2 * 1h floor = 2
    assert out.loc[10, "r_core_hours_above"] == 28.0 + 2.0


def test_fifo_ordering_ignores_priority():
    out = compute_augmented_features(_pending(), _running(), T, ordering="fifo")
    # fifo by eligible: j3 (10:00), j1 (11:00), j2 (11:30)
    assert out.loc[12, "q_jobs_above"] == 0
    assert out.loc[10, "q_jobs_above"] == 1
    assert out.loc[11, "q_jobs_above"] == 2


def test_empty_running():
    out = compute_augmented_features(_pending(), pd.DataFrame(columns=_running().columns), T)
    assert out.loc[10, "r_jobs_above"] == 0.0
    assert out.loc[10, "r_cores_above"] == 0.0


def test_leaky_columns_nan_and_row_order_preserved():
    pending = _pending()
    out = compute_augmented_features(pending, _running(), T)
    assert list(out.index) == list(pending.index)
    assert out["q_core_run_hours"].isna().all()
    assert out["q_gpu_run_hours"].isna().all()
