"""Reconstruct historical queue snapshots from slurmdbd/sacct history.

For each noon T over the lookback:
  pending-at-T  = started jobs with submit<=T, eligible<=T, start>T
                  (jobs cancelled while pending are dropped: unknowable wait)
  running-at-T  = started jobs with start<=T and (end>T or still running,
                  where a missing end is estimated as start+timelimit)
Features come from collect.features (ordering='fifo' by default — historical
priority in accounting is the at-scheduling value, a mild leak), and the
label is exactly start - T.

Known bias (documented in notes/): real queue order is backfill-optimized;
FIFO misestimates q_*_above for the jobs backfill helps most.
"""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from slurm_queue_time_pred.collect.anonymize import Anonymizer
from slurm_queue_time_pred.collect.features import (
    Q_COLUMNS,
    R_COLUMNS,
    SSHARE_COLUMNS,
    compute_augmented_features,
)
from slurm_queue_time_pred.collect.parsing import (
    parse_mem_mb,
    parse_slurm_dt,
    parse_timelimit_sec,
    parse_tres,
    reason_code,
)

SACCT_FIELDS = (
    "JobIDRaw,User,Account,Partition,Submit,Eligible,Start,End,State,"
    "ReqTRES,Timelimit,Priority,ReqMem,ReqCPUS,ReqNodes,Reason"
)

CLUSTER = os.environ.get("SLURMQP_CLUSTER", "vulcan")


def data_dir() -> str:
    return os.environ.get(
        "SLURMQP_DATA_DIR", "/project/aip-rahimk/cluv_working/data/sqtp"
    )


def pull_history(months: int = 6, pause_sec: float = 10.0) -> pd.DataFrame:
    """Pull cluster-wide sacct history, month-chunked, cache to CSV.

    Be light on slurmdbd:
    - INCREMENTAL: an existing cache is extended forward only — old months
      are never re-queried.
    - sequential month chunks with a pause between them, -X (allocations
      only), minimal field list.
    Re-run soon after a previous pull and it only fetches the gap.
    """
    import time

    cache = os.path.join(data_dir(), CLUSTER, "history.csv")
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    now = datetime.now()
    cached = None
    if os.path.exists(cache):
        cached = pd.read_csv(cache, dtype=str, keep_default_na=False)
        cached["_start_dt"] = pd.to_datetime(
            cached["Submit"], format="mixed", errors="coerce"
        )
        start = cached["_start_dt"].max() - timedelta(days=1)  # 1-day overlap, deduped below
        print(f"[pull] incremental from cache: {len(cached)} records, "
              f"fetching only since {start:%Y-%m-%d}")
    else:
        start = now - timedelta(days=30 * months)

    chunks = []
    cursor = start
    while cursor < now:
        nxt = min(cursor + timedelta(days=31), now)
        cmd = [
            "sacct", "-S", cursor.strftime("%Y-%m-%dT%H:%M:%S"),
            "-E", nxt.strftime("%Y-%m-%dT%H:%M:%S"),
            "-X", "--allusers", "--parsable2", "--noheader",
            "-o", SACCT_FIELDS,
        ]
        print(f"[pull] {cursor:%Y-%m-%d} .. {nxt:%Y-%m-%d}", flush=True)
        out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
        rows = [ln.split("|") for ln in out.splitlines() if ln.strip()]
        chunks.append(pd.DataFrame(rows, columns=SACCT_FIELDS.split(",")))
        cursor = nxt
        if cursor < now and pause_sec > 0:
            time.sleep(pause_sec)  # pacing: don't hammer slurmdbd back-to-back

    if cached is not None:
        cached = cached.drop(columns=["_start_dt"])
        all_chunks = [cached] + chunks
    else:
        all_chunks = chunks
    df = pd.concat(all_chunks, ignore_index=True) if all_chunks else pd.DataFrame(
        columns=SACCT_FIELDS.split(",")
    )
    df = df.drop_duplicates(subset=["JobIDRaw", "State"], keep="last")
    df.to_csv(cache, index=False)
    print(f"[pull] cached {len(df)} allocation records -> {cache}")
    return df


def load_history() -> pd.DataFrame:
    cache = os.path.join(data_dir(), CLUSTER, "history.csv")
    return pd.read_csv(cache, dtype=str, keep_default_na=False)


def prepare(history: pd.DataFrame) -> pd.DataFrame:
    """Parse raw sacct strings into typed columns; drop non-started jobs."""
    df = history.copy()
    df = df.rename(columns={"Submit": "submit", "Eligible": "eligible",
                            "Start": "start", "End": "end",
                            "Partition": "partition"})
    for col in ("submit", "eligible", "start", "end"):
        df[col] = df[col].map(parse_slurm_dt)
    df = df[df["start"].notna()].copy()  # pending-cancelled: unknowable wait

    tres = df["ReqTRES"].map(parse_tres)
    df["gpus"] = tres.map(lambda t: t.get("gres/gpu", 0.0))
    df["cpus"] = pd.to_numeric(df["ReqCPUS"], errors="coerce").fillna(1.0)
    df["timelimit_sec"] = df["Timelimit"].map(parse_timelimit_sec)
    # ReqMem: 'c' suffix = per-CPU, else per-node/total
    per_cpu = df["ReqMem"].str.endswith("c", na=False)
    mem_mb = df["ReqMem"].map(parse_mem_mb)
    df["mem_mb"] = np.where(per_cpu, mem_mb * df["cpus"], mem_mb)
    df["nodes"] = pd.to_numeric(df["ReqNodes"], errors="coerce").fillna(1.0)
    df["priority"] = pd.to_numeric(df["Priority"], errors="coerce").fillna(0.0)
    df["job_id"] = pd.to_numeric(df["JobIDRaw"], errors="coerce")
    df = df[df["job_id"].notna()]
    # account strings become per-site stable hashes
    anon = Anonymizer()
    df["account"] = df["Account"].map(anon.account)
    df["account_id"] = df["Account"].map(anon.account_id_int)
    df["user_id"] = df["User"].map(anon.user_id_int)
    df["reason_code"] = df["Reason"].map(reason_code)
    # still-running jobs: estimate end as start + timelimit
    no_end = df["end"].isna() & (df["timelimit_sec"] > 0)
    df.loc[no_end, "end"] = df.loc[no_end, "start"] + pd.to_timedelta(
        df.loc[no_end, "timelimit_sec"], unit="s"
    )
    df["timelimit_h"] = df["timelimit_sec"] / 3600.0
    return df


def _snap_frame(sub: pd.DataFrame) -> pd.DataFrame:
    """Rename engine inputs to the original CSV's base columns."""
    out = pd.DataFrame(index=sub.index)
    out["job_unique_id"] = sub["job_id"].astype(np.int64)
    out["cluster_id"] = 1
    out["submit_time"] = sub["submit"].dt.strftime("%Y-%m-%d %H:%M:%S")
    out["partition"] = sub["partition"]
    codes, _ = sub["partition"].factorize()
    out["partition_id_x"] = codes
    out["partition_id_y"] = codes
    out["account_id"] = sub["account_id"]
    out["user_id"] = sub["user_id"]
    out["req_cpus"] = sub["cpus"]
    out["req_mem_total"] = sub["mem_mb"]
    out["req_mem_per_cpu"] = sub["mem_mb"] / sub["cpus"]
    out["req_tres"] = sub["ReqTRES"]
    out["alloc_nodes"] = sub["nodes"]
    out["state"] = sub["State"]
    out["priority_x"] = sub["priority"]
    out["priority_y"] = sub["priority"]
    out["eligible_time"] = sub["eligible"].dt.strftime("%Y-%m-%d %H:%M:%S")
    out["start_time"] = sub["start"].dt.strftime("%Y-%m-%d %H:%M:%S")
    out["elapsed_sec"] = (sub["end"] - sub["start"]).dt.total_seconds()
    out["end_time"] = sub["end"].dt.strftime("%Y-%m-%d %H:%M:%S")
    out["time_limit"] = sub["Timelimit"]
    out["time_limit_sec"] = sub["timelimit_sec"]
    out["submit_wait_sec"] = (sub["start"] - sub["submit"]).dt.total_seconds()
    out["eligible_wait_sec"] = (sub["start"] - sub["eligible"]).dt.total_seconds()
    return out


def build_snapshots(ordering: str = "fifo", hour: int = 12) -> int:
    """Write one labeled CSV per noon snapshot; returns number of files."""
    df = prepare(load_history())
    out_dir = os.path.join(data_dir(), CLUSTER, "snapshots")
    os.makedirs(out_dir, exist_ok=True)

    days = pd.date_range(
        df["submit"].min().normalize() + timedelta(days=1),
        datetime.now() - timedelta(days=1),
        freq="D",
    )
    seen: set[int] = set()  # dedup: first noon-snapshot in which a job was pending
    n_written = 0
    for day in days:
        T = day + timedelta(hours=hour)
        pending_mask = (
            (df["submit"] <= T) & (df["eligible"] <= T) & (df["start"] > T)
            & ~df["job_id"].isin(seen)
        )
        running_mask = (df["start"] <= T) & (df["end"] > T)
        pending = df[pending_mask]
        if not len(pending):
            continue
        running = df[running_mask]

        feats = compute_augmented_features(pending, running, T, ordering=ordering)
        base = _snap_frame(pending)
        base["poll_time"] = T.strftime("%Y-%m-%d %H:%M:%S")
        base["poll_wait_sec"] = (pending["start"] - T).dt.total_seconds()
        base["reason_code"] = pending["reason_code"]
        base["source"] = "reconstructed"
        for col in SSHARE_COLUMNS:
            base[col] = np.nan

        snap = pd.concat([base, feats], axis=1)
        path = os.path.join(out_dir, f"jobs_{CLUSTER}_{T:%Y-%m-%d}.csv")
        snap.to_csv(path, index=False)
        seen.update(pending["job_id"].astype(np.int64).tolist())
        n_written += 1
        print(f"[snap] {T:%Y-%m-%d}: {len(snap)} pending rows -> {os.path.basename(path)}")

    print(f"[done] {n_written} snapshots in {out_dir}")
    return n_written
