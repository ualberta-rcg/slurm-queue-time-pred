"""The shared feature engine: queue snapshot -> the original 'above' aggregates.

This module is pure (DataFrame in, DataFrame out) and is used by BOTH the
historical reconstruction and the live predictor, so training features and
inference features can never drift apart.

Definitions (the original 2021 augmentation code was never published; these
are principled reconstructions documented here):

- Pending jobs are ranked within each scope by
    (priority DESC, eligible ASC, job_id ASC)
  giving a total order approximating Slurm's queue order (the real order is
  backfill-optimized; this is the known bias of reconstruction).

- For a pending job i, ``q_<scope>_<resource>_above(i)`` = sum of that
  resource over pending jobs j in the same scope with rank(j) < rank(i)
  ("the work queued ahead of me").

- Running jobs do not have a queue rank; they occupy the capacity job i is
  waiting for. ``r_<scope>_<resource>_above(i)`` = sum over ALL running jobs
  j in the same scope ("the work currently holding the resources"), with
  core/gpu-hours counted as REMAINING time: cpus * max(0, start + timelimit
  - T) / 3600 (1-hour floor for jobs already past their limit).

Scopes: global (whole cluster), ``p`` (same partition), ``a`` (same
account), ``p_a`` (same partition AND account).
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

# Input columns required on both `pending` and `running` frames:
#   job_id (numeric), partition (str), account (str),
#   cpus (float), mem_mb (float), gpus (float), timelimit_sec (float),
#   priority (float), eligible (datetime), submit (datetime)
# `running` additionally needs: start (datetime)

PENDING_VALUE_FNS = {
    "jobs": lambda df: np.ones(len(df)),
    "cores": lambda df: df["cpus"].to_numpy(dtype=float),
    "mem": lambda df: df["mem_mb"].to_numpy(dtype=float),
    "core_hours": lambda df: df["cpus"].to_numpy() * df["timelimit_sec"].to_numpy() / 3600.0,
    "gpus": lambda df: df["gpus"].to_numpy(dtype=float),
    "gpu_hours": lambda df: df["gpus"].to_numpy() * df["timelimit_sec"].to_numpy() / 3600.0,
}


def _remaining_sec(running: pd.DataFrame, T: datetime) -> np.ndarray:
    start = pd.to_datetime(running["start"])
    tl = pd.to_timedelta(running["timelimit_sec"], unit="s")
    remaining = (start + tl) - pd.Timestamp(T)
    return np.maximum(remaining.dt.total_seconds().to_numpy(), 3600.0)


def _running_value_fns(T: datetime):
    return {
        "jobs": lambda df: np.ones(len(df)),
        "cores": lambda df: df["cpus"].to_numpy(dtype=float),
        "mem": lambda df: df["mem_mb"].to_numpy(dtype=float),
        "core_hours": lambda df: df["cpus"].to_numpy() * _remaining_sec(df, T) / 3600.0,
        "gpus": lambda df: df["gpus"].to_numpy(dtype=float),
        "gpu_hours": lambda df: df["gpus"].to_numpy() * _remaining_sec(df, T) / 3600.0,
    }


_SCOPES = {
    "": [],
    "p_": ["partition"],
    "a_": ["account"],
    "p_a_": ["partition", "account"],
}

Q_COLUMNS = [
    f"q_{prefix}{res}_above" for prefix in ("", "p_", "a_", "p_a_") for res in
    ("jobs", "cores", "mem", "core_hours")
] + [
    "q_core_run_hours", "q_p_core_run_hours", "q_a_core_run_hours", "q_p_a_core_run_hours",
    "q_gpus_above", "q_p_gpus_above", "q_a_gpus_above", "q_p_a_gpus_above",
    "q_gpu_hours_above", "q_p_gpu_hours_above", "q_a_gpu_hours_above", "q_p_a_gpu_hours_above",
    "q_gpu_run_hours", "q_p_gpu_run_hours", "q_a_gpu_run_hours", "q_p_a_gpu_run_hours",
]
R_COLUMNS = [
    f"r_{prefix}{res}_above" for prefix in ("", "p_", "a_", "p_a_") for res in
    ("jobs", "cores", "mem", "core_hours")
] + [
    "r_gpus_above", "r_p_gpus_above", "r_a_gpus_above", "r_p_a_gpus_above",
    "r_gpu_hours_above", "r_p_gpu_hours_above", "r_a_gpu_hours_above", "r_p_a_gpu_hours_above",
]
# The original schema's leaky 'run_hours' columns: emitted as all-NaN so the
# original drop-list in wait_time_prediction/datasets.py keeps working.
PLACEHOLDER_NAN_COLUMNS = [c for c in Q_COLUMNS + R_COLUMNS if "run_hours" in c]

SSHARE_COLUMNS = [
    "raw_share_poll", "norm_share_poll", "raw_use_poll", "effect_use_poll",
    "level_fs_poll", "norm_use_poll", "norm_use_log_poll",
]


def compute_augmented_features(
    pending: pd.DataFrame,
    running: pd.DataFrame,
    T: datetime,
    ordering: str = "priority",
) -> pd.DataFrame:
    """Return a frame indexed like `pending` (same row order) with all q_*/r_* columns.

    ``ordering='fifo'`` ranks by eligible time only (historical priority
    unavailable); ``ordering='priority'`` uses the priority column first.
    """
    elig_rank = pd.to_datetime(pending["eligible"]).rank(method="first")
    if ordering == "priority":
        sort_cols, ascending = ["_prio", "_elig", "_job_id"], [False, True, True]
        order_df = pd.DataFrame(
            {"_prio": pending["priority"].astype(float), "_elig": elig_rank,
             "_job_id": pending["job_id"]}
        )
    else:
        sort_cols, ascending = ["_elig", "_job_id"], [True, True]
        order_df = pd.DataFrame({"_elig": elig_rank, "_job_id": pending["job_id"]})
    ordered = order_df.sort_values(sort_cols, ascending=ascending, kind="mergesort").index

    out = pd.DataFrame(index=pending.index)

    # --- pending ("queued ahead of me") aggregates ------------------------
    vals = pd.DataFrame(index=ordered)
    for res, fn in PENDING_VALUE_FNS.items():
        vals[res] = fn(pending.loc[ordered])

    for prefix, keys in _SCOPES.items():
        if keys:
            grouped = vals.groupby(
                [pending.loc[ordered, k].astype(str).to_numpy() for k in keys], sort=False
            )
        else:
            grouped = vals.groupby(np.zeros(len(vals), dtype=int), sort=False)
        ahead = grouped.cumsum() - vals  # exclusive: strictly-ahead jobs only
        for res in PENDING_VALUE_FNS:
            out.loc[ordered, f"q_{prefix}{res}_above"] = ahead[res].to_numpy()

    # --- running ("capacity currently occupied") aggregates ---------------
    if len(running):
        rvals = pd.DataFrame(index=running.index)
        for res, fn in _running_value_fns(T).items():
            rvals[res] = fn(running)
        for prefix, keys in _SCOPES.items():
            if keys:
                table = rvals.groupby(
                    [running[k].astype(str).to_numpy() for k in keys], sort=False
                ).sum()
                if len(keys) == 1:
                    key_tuples = [(ix,) for ix in table.index]
                else:
                    key_tuples = list(table.index)
                lookup = {k: row for k, row in zip(key_tuples, table.to_dict("records"))}
                pending_keys = list(zip(*[pending[k].astype(str) for k in keys]))
                out[f"r_{prefix}jobs_above"] = [
                    lookup.get(k, {}).get("jobs", 0.0) for k in pending_keys
                ]
                for res in PENDING_VALUE_FNS:
                    if res == "jobs":
                        continue
                    out[f"r_{prefix}{res}_above"] = [
                        lookup.get(k, {}).get(res, 0.0) for k in pending_keys
                    ]
            else:
                totals = rvals.sum()
                for res in PENDING_VALUE_FNS:
                    out[f"r_{prefix}{res}_above"] = float(totals[res])
    else:
        for prefix, _keys in _SCOPES.items():
            for res in PENDING_VALUE_FNS:
                out[f"r_{prefix}{res}_above"] = 0.0

    for col in PLACEHOLDER_NAN_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan

    return out.reindex(columns=Q_COLUMNS + R_COLUMNS)
