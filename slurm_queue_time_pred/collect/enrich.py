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

    # --- cluster-level measured context -----------------------------------
    cluster_vals: dict[str, dict[datetime, float | None]] = {}
    for metric in CLUSTER_METRICS:
        s = query_range(metric, start, end, step="1h")
        print(f"[enrich] {metric}: {len(s)} points")
        per_t = {}
        for t in times:
            eligible = s[(s.index <= pd.Timestamp(t))
                         & (s.index >= pd.Timestamp(t) - timedelta(hours=2))]
            per_t[t] = float(eligible.iloc[-1]) if len(eligible) else None
        cluster_vals[metric] = per_t

    # --- per-account fairshare (hashed immediately) ------------------------
    anon = Anonymizer()
    acct_frames = {}
    for metric in ACCOUNT_METRICS:
        # fairshare drifts slowly; 6-hourly step keeps the response small
        wide = query_range_raw(metric, start, end, step="6h", label_key="account")
        print(f"[enrich] {metric}: {wide.shape[0]} times x {wide.shape[1]} accounts")
        acct_frames[metric] = wide.rename(
            columns={a: anon.account_id_int(a) for a in wide.columns}
        )

    # --- join and write -----------------------------------------------------
    n_ok = 0
    for f in files:
        t = day_of[f]
        df = pd.read_csv(f)
        for metric, per_t in cluster_vals.items():
            df[f"measured_{metric}"] = per_t.get(t)
        for metric, wide in acct_frames.items():
            eligible = wide[(wide.index <= pd.Timestamp(t))
                            & (wide.index >= pd.Timestamp(t) - timedelta(hours=6))]
            if not len(eligible):
                df[f"measured_{metric}"] = np.nan
            else:
                row = eligible.iloc[-1]
                df[f"measured_{metric}"] = df["account_id"].map(
                    lambda aid: row.get(aid, np.nan)
                )
        if df.get("measured_slurm_queue_pending") is not None and \
                df["measured_slurm_queue_pending"].notna().any():
            n_ok += 1
        df.to_csv(os.path.join(dst, os.path.basename(f)), index=False)

    print(f"[enrich] {n_ok}/{len(files)} snapshots have measured context -> {dst}")
    return dst
