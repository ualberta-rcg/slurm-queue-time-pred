"""Join Vulcan-only measured Thanos history onto replay/snapshot CSVs.

Fixes over v1:
- All Thanos queries strictly filtered by `cluster="vulcan"` (via thanos.py) —
  zero cross-cluster Narval/Beluga contamination.
- Fixed delta window: `[t - h - 0.75h, t - h + 0.25h]` so `*_delta_1h` is NO
  LONGER identically 0.0!
- Adds `slurm_account_normshares` and `uv_account_log_levelfs` (1-to-1 parity
  with live `sshare -l` in user_view.py).
- Adds vectorized `enrich_replay()` using `pd.merge_asof` for arbitrary
  submission-time / mid-wait timestamps across monthly gzipped replay files.

Account labels are hashed to `account_id` in memory BEFORE persisting —
plaintext account names never touch disk.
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

CLUSTER = os.environ.get("SLURMQP_CLUSTER") or os.environ.get("CC_CLUSTER", "default")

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
    "slurm_account_normshares": "uv_account_normshares",
    "slurm_account_normusage": "uv_account_normusage",
}

DELTA_METRICS = (
    "uv_queue_pending",
    "uv_queue_running",
    "uv_gpus_idle",
    "uv_cpus_idle",
)


def data_dir() -> str:
    return os.environ.get("SLURMQP_DATA_DIR", os.path.join(".", "data", "sqtp"))


def _fetch_cluster_table(start: datetime, end: datetime) -> pd.DataFrame:
    """Fetch hourly Vulcan-only cluster metrics + properly lagged 1h/6h deltas."""
    series_dict: dict[str, pd.Series] = {}
    for metric in CLUSTER_METRICS:
        if metric not in UV_RENAME:
            continue
        uv_name = UV_RENAME[metric]
        s = query_range(metric, start - timedelta(hours=8), end + timedelta(hours=1), step="1h")
        print(f"[enrich] {metric} ({CLUSTER}): {len(s)} pts")
        if len(s):
            s = s[~s.index.duplicated(keep="last")]
            series_dict[uv_name] = s

    if not series_dict:
        return pd.DataFrame()

    tbl = pd.DataFrame(series_dict).sort_index()
    # Derived utilizations (parity with user_view.cluster_state)
    if "uv_cpus_alloc" in tbl and "uv_cpus_total" in tbl:
        tbl["uv_cpu_util"] = tbl["uv_cpus_alloc"] / tbl["uv_cpus_total"].replace(0, np.nan)
    if "uv_gpus_alloc" in tbl and "uv_gpus_total" in tbl:
        tbl["uv_gpu_util"] = tbl["uv_gpus_alloc"] / tbl["uv_gpus_total"].replace(0, np.nan)
    # Historical proxy for uv_gpus_usable: NaN (trees learn live uv_gpus_usable cleanly;
    # uv_gpus_idle is already present as its own feature)
    tbl["uv_gpus_usable"] = np.nan

    # Properly lagged 1h and 6h deltas (on regular 1h index, shift(1) / shift(6)
    # using reindexed hourly grid so missing hours become NaN instead of 0.0!)
    hourly = tbl.reindex(pd.date_range(tbl.index.min().floor("h"), tbl.index.max().ceil("h"), freq="1h"))
    for col in DELTA_METRICS:
        if col in hourly.columns:
            hourly[f"{col}_delta_1h"] = hourly[col] - hourly[col].shift(1)
            hourly[f"{col}_delta_6h"] = hourly[col] - hourly[col].shift(6)
        else:
            hourly[f"{col}_delta_1h"] = np.nan
            hourly[f"{col}_delta_6h"] = np.nan

    return hourly.dropna(how="all").reset_index().rename(columns={"index": "_ts"}).assign(
        _ts=lambda d: d["_ts"].astype("datetime64[s]")
    )


def _fetch_account_frames(start: datetime, end: datetime) -> dict[str, pd.DataFrame]:
    """Fetch 6-hourly Vulcan-only per-account fairshare frames, hashed immediately."""
    anon = Anonymizer()
    acct_frames: dict[str, pd.DataFrame] = {}
    for metric in ACCOUNT_METRICS:
        uv_name = UV_RENAME[metric]
        wide = query_range_raw(
            metric,
            start - timedelta(hours=12),
            end + timedelta(hours=1),
            step="6h",
            label_key="account",
        )
        print(f"[enrich] {metric} ({CLUSTER}): {wide.shape[0]} times x {wide.shape[1]} accounts")
        if wide.empty:
            continue
        hashed_cols = {a: anon.account_id_int(a) for a in wide.columns}
        # Deduplicate if two names ever hash-collide (keep max)
        wide_h = wide.rename(columns=hashed_cols)
        wide_h = wide_h.T.groupby(level=0).max().T.sort_index()
        acct_frames[uv_name] = wide_h
    return acct_frames


def _join_account_wide(df: pd.DataFrame, ts_col: pd.Series, wide: pd.DataFrame, col_name: str) -> np.ndarray:
    """Vectorized as-of join of wide (time x account_id) fairshare frame onto arbitrary timestamps."""
    out = np.full(len(df), np.nan, dtype=float)
    if wide.empty or "account_id" not in df.columns:
        return out
    w_ts = wide.index.astype("datetime64[s]").astype("int64").to_numpy()
    ts_dt = pd.to_datetime(ts_col, errors="coerce")
    valid_dt = ts_dt.notna().to_numpy()
    row_ts = np.zeros(len(df), dtype=np.int64)
    row_ts[valid_dt] = ts_dt[valid_dt].astype("datetime64[s]").astype("int64").to_numpy()
    pos = np.searchsorted(w_ts, row_ts, side="right") - 1
    valid_t = valid_dt & (pos >= 0) & ((row_ts - w_ts[np.maximum(pos, 0)]) <= 12 * 3600)

    col_to_idx = {int(c): j for j, c in enumerate(wide.columns)}
    mat = wide.to_numpy(dtype=float)
    aids = pd.to_numeric(df["account_id"], errors="coerce").to_numpy()
    for i in np.where(valid_t)[0]:
        aid = aids[i]
        if np.isnan(aid):
            continue
        j = col_to_idx.get(int(aid))
        if j is not None:
            out[i] = mat[pos[i], j]
    return out


def enrich_replay() -> str:
    """Enrich monthly submission-time replay files (`replay/*.csv.gz`) with Vulcan Thanos history."""
    src = os.path.join(data_dir(), CLUSTER, "replay")
    dst = os.path.join(data_dir(), CLUSTER, "replay_enriched")
    os.makedirs(dst, exist_ok=True)
    files = sorted(glob.glob(os.path.join(src, "*.csv.gz")))
    if not files:
        raise SystemExit(f"no replay files in {src} — run build-replay first")

    # Find global time span across replay files
    min_ts, max_ts = None, None
    for f in files:
        ts_s = pd.to_datetime(pd.read_csv(f, usecols=["poll_time"])["poll_time"], errors="coerce").dropna()
        if len(ts_s):
            lo, hi = ts_s.min().to_pydatetime(), ts_s.max().to_pydatetime()
            min_ts = lo if min_ts is None or lo < min_ts else min_ts
            max_ts = hi if max_ts is None or hi > max_ts else max_ts

    if min_ts is None or max_ts is None:
        raise SystemExit("replay files contain no valid poll_time")

    print(f"[enrich-replay] {len(files)} files, {min_ts:%Y-%m-%d} .. {max_ts:%Y-%m-%d}")
    cluster_tbl = _fetch_cluster_table(min_ts, max_ts)
    acct_frames = _fetch_account_frames(min_ts, max_ts)

    for f in files:
        df = pd.read_csv(f, low_memory=False)
        df["_ts"] = pd.to_datetime(df["poll_time"], errors="coerce").astype("datetime64[s]")
        df = df.sort_values("_ts", kind="mergesort").reset_index(drop=True)

        # Drop any old uv_ cluster/account columns before re-merging cleanly
        drop_old = [c for c in cluster_tbl.columns if c != "_ts" and c in df.columns]
        if drop_old:
            df = df.drop(columns=drop_old)

        if not cluster_tbl.empty:
            df = pd.merge_asof(
                df,
                cluster_tbl.sort_values("_ts"),
                on="_ts",
                direction="backward",
                tolerance=pd.Timedelta(hours=2),
            )

        for uv_name, wide in acct_frames.items():
            vals = _join_account_wide(df, df["_ts"], wide, uv_name)
            if uv_name == "uv_account_levelfs":
                vals = np.where(np.isinf(vals), 1e4, vals)
                df[uv_name] = vals
                df["uv_account_log_levelfs"] = np.where(
                    np.isfinite(vals),
                    np.log10(np.clip(vals, 1e-4, 1e4)),
                    np.nan,
                )
            else:
                df[uv_name] = vals

        # Update user_usage_share using measured uv_cpus_alloc
        if "uv_user_used_cores" in df.columns and "uv_cpus_alloc" in df.columns:
            df["uv_user_usage_share"] = df["uv_user_used_cores"] / df["uv_cpus_alloc"].clip(lower=1.0)

        # Cyclical calendar features from actual poll_time (not fixed 12:00!)
        hod = df["_ts"].dt.hour + df["_ts"].dt.minute / 60.0
        dow = df["_ts"].dt.weekday
        df["uv_hour_sin"] = np.sin(2 * np.pi * hod / 24.0)
        df["uv_hour_cos"] = np.cos(2 * np.pi * hod / 24.0)
        df["uv_dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
        df["uv_dow_cos"] = np.cos(2 * np.pi * dow / 7.0)

        # Ensure live-only fairshare columns exist as NaN for schema consistency
        for col in ("uv_account_scaled_levelfs", "uv_account_percent_use", "uv_user_fairshare"):
            if col not in df.columns:
                df[col] = np.nan

        df = df.drop(columns=["_ts"])
        out_path = os.path.join(dst, os.path.basename(f))
        tmp_path = out_path + ".tmp.gz"
        df.to_csv(tmp_path, index=False, compression="gzip")
        os.replace(tmp_path, out_path)
        cov = df["uv_queue_pending"].notna().mean() if "uv_queue_pending" in df else 0.0
        print(f"[enrich-replay] {os.path.basename(f)}: {len(df)} rows, thanos cov {cov:.1%}")

    print(f"[enrich-replay] done -> {dst}")
    return dst


def enrich_snapshots() -> str:
    """Back-compat: enrich daily snapshots using the fixed Vulcan-only cluster & delta logic."""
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

    cluster_tbl = _fetch_cluster_table(min(times), max(times))
    acct_frames = _fetch_account_frames(min(times), max(times))

    n_ok = 0
    for f in files:
        t = day_of[f]
        df = pd.read_csv(f, low_memory=False)
        df["_ts"] = pd.Series(pd.Timestamp(t), index=df.index).astype("datetime64[s]")
        if not cluster_tbl.empty:
            drop_old = [c for c in cluster_tbl.columns if c != "_ts" and c in df.columns]
            if drop_old:
                df = df.drop(columns=drop_old)
            df = pd.merge_asof(
                df, cluster_tbl.sort_values("_ts"), on="_ts",
                direction="backward", tolerance=pd.Timedelta(hours=2),
            )
        for uv_name, wide in acct_frames.items():
            vals = _join_account_wide(df, df["_ts"], wide, uv_name)
            if uv_name == "uv_account_levelfs":
                vals = np.where(np.isinf(vals), 1e4, vals)
                df[uv_name] = vals
                df["uv_account_log_levelfs"] = np.where(
                    np.isfinite(vals), np.log10(np.clip(vals, 1e-4, 1e4)), np.nan
                )
            else:
                df[uv_name] = vals
        hod = t.hour + t.minute / 60.0
        dow = t.weekday()
        df["uv_hour_sin"] = np.sin(2 * np.pi * hod / 24.0)
        df["uv_hour_cos"] = np.cos(2 * np.pi * hod / 24.0)
        df["uv_dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
        df["uv_dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
        df = df.drop(columns=["_ts"])
        if "uv_queue_pending" in df and df["uv_queue_pending"].notna().any():
            n_ok += 1
        df.to_csv(os.path.join(dst, os.path.basename(f)), index=False)

    print(f"[enrich] {n_ok}/{len(files)} snapshots have Vulcan uv_* context -> {dst}")
    return dst
