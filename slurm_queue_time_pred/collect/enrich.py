"""Join measured Thanos history onto the reconstructed snapshots.

Adds, per snapshot time T:
- measured_<metric> cluster context columns (real queue depth, utilization,
  node states — vs our reconstructed r_* estimates)
- fairshare columns (levelfs / normusage for each job's account at T),
  written into the original sshare_* column names where the schema has them,
  else as measured_levelfs / measured_normusage.

Account labels are hashed to account_id BEFORE persisting — plaintext
account names never touch disk here.
"""

from __future__ import annotations

import glob
import os
import re
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from slurm_queue_time_pred.collect.anonymize import Anonymizer
from slurm_queue_time_pred.collect.thanos import (
    ACCOUNT_METRICS,
    CLUSTER_METRICS,
    query_range,
    query_range_raw,
)

CLUSTER = os.environ.get("SLURMQP_CLUSTER", "vulcan")


def data_dir() -> str:
    return os.environ.get(
        "SLURMQP_DATA_DIR", "/project/aip-rahimk/cluv_working/data/sqtp"
    )


# Thanos metric -> user-visible feature name (parity with collect/user_view.py).
# Architecture rule: every training feature must be computable at serve time
# from user-visible commands; Thanos only backfills history for these names.
UV_RENAME = {
    "slurm_cpus_alloc": "uv_cpus_alloc",
    "slurm_cpus_idle": "uv_cpus_idle",
    "slurm_cpus_total": "uv_cpus_total",
    "slurm_gpus_alloc": "uv_gpus_alloc",
    "slurm_gpus_idle": "uv_gpus_idle",
    "slurm_gpus_total": "uv_gpus_total",
    "slurm_nodes_alloc": "uv_nodes_alloc",
    "slurm_nodes_mix": "uv_nodes_mix",
    "slurm_nodes_idle": "uv_nodes_idle",
    "slurm_nodes_drain": "uv_nodes_drain",
    "slurm_nodes_down": "uv_nodes_down",
    "slurm_queue_pending": "uv_queue_pending",
    "slurm_queue_running": "uv_queue_running",
    "slurm_account_levelfs": "uv_account_levelfs",
    "slurm_account_normusage": "uv_account_normusage",
}
# dropped on purpose: no user-visible serve-time equivalent
# (slurm_scheduler_cycle_per_minute, backfill stats, queue churn counters)


def enrich_snapshots() -> str:
    src = os.path.join(data_dir(), CLUSTER, "snapshots")
    dst = os.path.join(data_dir(), CLUSTER, "snapshots_enriched")
    os.makedirs(dst, exist_ok=True)
    files = sorted(glob.glob(os.path.join(src, "*.csv")))
    if not files:
        raise SystemExit(f"no snapshots in {src}")

    times, day_of = [], {}
    for f in files:
        m = re.search(r"_(\d{4}-\d{2}-\d{2})\.csv$", f)
        if not m:
            continue
        t = datetime.fromisoformat(m.group(1)).replace(hour=12)
        times.append(t)
        day_of[f] = t

    start, end = min(times) - timedelta(hours=2), max(times) + timedelta(hours=1)
    print(f"[enrich] {len(files)} snapshots, {start:%Y-%m-%d} .. {end:%Y-%m-%d}")

    # --- cluster-level measured context (uv_* names) -----------------------
    cluster_vals: dict[str, dict[datetime, float | None]] = {}
    deltas: dict[str, pd.Series] = {}
    for metric in CLUSTER_METRICS:
        if metric not in UV_RENAME:
            continue
        s = query_range(metric, start, end, step="1h")
        print(f"[enrich] {metric}: {len(s)} points")
        per_t = {}
        for t in times:
            eligible = s[(s.index <= pd.Timestamp(t))
                         & (s.index >= pd.Timestamp(t) - timedelta(hours=2))]
            per_t[t] = float(eligible.iloc[-1]) if len(eligible) else None
        cluster_vals[UV_RENAME[metric]] = per_t
        if metric in ("slurm_queue_pending", "slurm_queue_running",
                      "slurm_gpus_idle", "slurm_cpus_idle"):
            deltas[UV_RENAME[metric]] = s

    # --- per-account fairshare (hashed immediately) ------------------------
    anon = Anonymizer()
    acct_frames = {}
    for metric in ACCOUNT_METRICS:
        # fairshare drifts slowly; 6-hourly step keeps the response small
        wide = query_range_raw(metric, start, end, step="6h", label_key="account")
        print(f"[enrich] {metric}: {wide.shape[0]} times x {wide.shape[1]} accounts")
        acct_frames[UV_RENAME[metric]] = wide.rename(
            columns={a: anon.account_id_int(a) for a in wide.columns}
        )

    # --- per-user usage history (hashed before anything else) --------------
    user_frames = {}
    for metric, uv_name in (
        ("slurm_job:used_core:sum_user_account", "uv_user_used_cores"),
        ("slurm_job:used_gpu:sum_user_account", "uv_user_used_gpus"),
        ("slurm_job:allocated_memory:sum_user_account", "uv_user_used_mem"),
    ):
        wide = query_range_raw(metric, start, end, step="6h", label_key="user")
        print(f"[enrich] {metric}: {wide.shape[0]} times x {wide.shape[1]} users")
        user_frames[uv_name] = wide.rename(
            columns={u: anon.user_id_int(u) for u in wide.columns}
        )

    # --- join and write -----------------------------------------------------
    n_ok = 0
    for f in files:
        t = day_of[f]
        df = pd.read_csv(f, low_memory=False)
        for uv_name, per_t in cluster_vals.items():
            df[uv_name] = per_t.get(t)
        for uv_name, wide in acct_frames.items():
            eligible = wide[(wide.index <= pd.Timestamp(t))
                            & (wide.index >= pd.Timestamp(t) - timedelta(hours=6))]
            if not len(eligible):
                df[uv_name] = np.nan
            else:
                row = eligible.iloc[-1]
                df[uv_name] = df["account_id"].map(
                    lambda aid: row.get(aid, np.nan)
                )
        # submitter's own usage at T (hashed user join)
        for uv_name, wide in user_frames.items():
            eligible = wide[(wide.index <= pd.Timestamp(t))
                            & (wide.index >= pd.Timestamp(t) - timedelta(hours=6))]
            if not len(eligible) or "user_id" not in df.columns:
                df[uv_name] = np.nan
            else:
                row = eligible.iloc[-1]
                df[uv_name] = df["user_id"].map(
                    lambda uid: row.get(uid, np.nan)
                )
        # fairshare ingredient: user's usage share of the cluster's busy CPUs
        # at T (same normalization live: uv_user_used_cores / uv_cpus_alloc)
        if "uv_user_used_cores" in df and "uv_cpus_alloc" in df:
            df["uv_user_usage_share"] = df["uv_user_used_cores"] / df["uv_cpus_alloc"]
        else:
            df["uv_user_usage_share"] = np.nan
        # trend deltas (user-visible concept: change over the last N hours)
        for uv_name, s in deltas.items():
            cur = df[uv_name].iloc[0] if uv_name in df else None
            for label, hours in (("1h", 1), ("6h", 6)):
                past = s[(s.index >= pd.Timestamp(t) - timedelta(hours=hours + 1))
                         & (s.index <= pd.Timestamp(t) - timedelta(hours=hours - 1))]
                if len(past) and cur is not None and not pd.isna(cur):
                    df[f"{uv_name}_delta_{label}"] = float(cur) - float(past.iloc[-1])
                else:
                    df[f"{uv_name}_delta_{label}"] = np.nan
        # cyclical time features (same as user_view.time_features at serve)
        hod = t.hour + t.minute / 60.0
        dow = t.weekday()
        df["uv_hour_sin"] = np.sin(2 * np.pi * hod / 24.0)
        df["uv_hour_cos"] = np.cos(2 * np.pi * hod / 24.0)
        df["uv_dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
        df["uv_dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
        if "uv_queue_pending" in df and df["uv_queue_pending"].notna().any():
            n_ok += 1
        df.to_csv(os.path.join(dst, os.path.basename(f)), index=False)

    print(f"[enrich] {n_ok}/{len(files)} snapshots have uv_* context -> {dst}")
    return dst
