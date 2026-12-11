"""Hand-computed toy queue verifying scoped & nested-partition aggregates."""

from datetime import datetime

import pandas as pd

from slurm_queue_time_pred.collect.features import compute_augmented_features
from slurm_queue_time_pred.collect.topology import POOL_GPU, bin_overlap_weight

T = datetime(2026, 1, 1, 12, 0, 0)


def _pending():
    return pd.DataFrame(
        {
            "job_id": [1, 2, 3],
            "partition": ["cpubase_bycore_b1", "cpubase_bycore_b1", "cpubase_bycore_b1"],
            "account": ["a1", "a1", "a2"],
            "cpus": [2.0, 4.0, 1.0],
            "mem_mb": [2000.0, 4000.0, 1000.0],
            "gpus": [0.0, 1.0, 0.0],
            "shards": [0.0, 0.0, 0.0],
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
            "partition": ["cpubase_bycore_b1", "cpubase_bycore_b1"],
            "account": ["a1", "a2"],
            "cpus": [8.0, 2.0],
            "mem_mb": [16000.0, 4000.0],
            "gpus": [0.0, 2.0],
            "shards": [0.0, 0.0],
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
    assert out.loc[11, "q_jobs_above"] == 0
    assert out.loc[12, "q_jobs_above"] == 1
    assert out.loc[10, "q_jobs_above"] == 2
    assert out.loc[12, "q_cores_above"] == 4.0
    assert out.loc[10, "q_cores_above"] == 5.0
    assert out.loc[10, "q_core_hours_above"] == 4 * 2 + 1 * 0.5
    assert out.loc[12, "q_gpu_hours_above"] == 1 * 2.0
    assert out.loc[10, "q_gpus_above"] == 1.0


def test_pending_scoped_aggregates():
    out = compute_augmented_features(_pending(), _running(), T)
    assert out.loc[10, "q_a_jobs_above"] == 1.0
    assert out.loc[10, "q_a_cores_above"] == 4.0
    assert out.loc[11, "q_a_jobs_above"] == 0.0
    assert out.loc[12, "q_a_jobs_above"] == 0.0
    assert out.loc[10, "q_p_jobs_above"] == out.loc[10, "q_jobs_above"]
    assert out.loc[10, "q_p_a_jobs_above"] == 1.0


def test_running_remaining_hours_and_freeing_schedule():
    running = _running()
    # r1: start 11:30, 4h limit -> 3.5h left (between 3h and 12h)
    # r2: start 11:00, 1h limit -> 0s left -> clamped to 60s floor (<= 1h)
    running.loc[0, "start"] = pd.Timestamp("2026-01-01 11:30")
    running.loc[0, "timelimit_sec"] = 4 * 3600.0
    out = compute_augmented_features(_pending(), running, T)
    # r1: 8*3.5=28h, r2: 2*(60/3600)=1/30h
    assert abs(out.loc[10, "r_core_hours_above"] - (28.0 + 2.0 / 60.0)) < 1e-6
    # r2 is a GPU job (2 GPUs) freeing within 1h; j2 is a GPU job so check j2's pool
    assert out.loc[11, "r_pool_gpus_free_1h"] == 2.0
    assert out.loc[10, "r_pool_cores_free_1h"] == 0.0  # r1 (CPU) has 3.5h left
    assert out.loc[10, "r_pool_cores_free_12h"] == 8.0


def test_nested_partition_overlap_competition():
    # j_b1 (priority 100, b1, 230 nodes, 4 GPUs) sits ahead of j_b5 (priority 50, b5, 30 nodes, 4 GPUs)
    # All 30 nodes of b5 are inside b1 -> overlap weight = 1.0!
    pend = pd.DataFrame(
        {
            "job_id": [1, 2],
            "partition": ["gpubase_bygpu_b1", "gpubase_bygpu_b5"],
            "account": ["a1", "a2"],
            "cpus": [8.0, 8.0],
            "mem_mb": [64000.0, 64000.0],
            "gpus": [4.0, 4.0],
            "shards": [0.0, 0.0],
            "timelimit_sec": [3 * 3600.0, 7 * 86400.0],
            "priority": [100.0, 50.0],
            "eligible": pd.to_datetime(["2026-01-01 11:00", "2026-01-01 11:05"]),
            "submit": pd.to_datetime(["2026-01-01 11:00", "2026-01-01 11:05"]),
        },
        index=[0, 1],
    )
    out = compute_augmented_features(pend, pd.DataFrame(columns=_running().columns), T)
    assert out.loc[1, "q_p_gpus_above"] == 0.0  # different partition string!
    assert out.loc[1, "q_pool_gpus_above"] == 4.0  # same GPU pool!
    assert out.loc[1, "q_compat_gpus_above"] == 4.0  # b1 overlaps 100% of b5!
    assert abs(bin_overlap_weight(1, 5, pool=POOL_GPU) - (30.0 / 230.0)) < 1e-6


def test_fifo_ordering_ignores_priority():
    out = compute_augmented_features(_pending(), _running(), T, ordering="fifo")
    assert out.loc[12, "q_jobs_above"] == 0
    assert out.loc[10, "q_jobs_above"] == 1
    assert out.loc[11, "q_jobs_above"] == 2
