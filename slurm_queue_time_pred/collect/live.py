"""Live queue capture and per-job feature building for prediction.

`capture_live` snapshots the current queue (pending + running), computes the
same augmented features as training (ordering='priority'), and stores
Slurm's own start-time estimate (%S) as the baseline column.
`live_feature_row` builds the feature vector for a hypothetical job spec
against the current queue — this is what predict uses.
"""

from __future__ import annotations

import glob
import gzip
import os
import re
import subprocess
from datetime import datetime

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
    reason_code,
)

SQUEUE_FIELDS = ["jobid", "account", "partition", "user", "state", "submit",
                 "est_start", "reason", "priority", "timelimit", "cpus", "mem",
                 "nodes", "gres"]

_SQUEUE_FMT = "%i|%A|%P|%u|%T|%V|%S|%R|%Q|%L|%C|%m|%D|%b"

CLUSTER = os.environ.get("SLURMQP_CLUSTER", "vulcan")


def data_dir() -> str:
    return os.environ.get(
        "SLURMQP_DATA_DIR", "/project/aip-rahimk/cluv_working/data/sqtp"
    )


def _run_squeue() -> pd.DataFrame:
    out = subprocess.run(
        ["squeue", "-h", "-t", "PD,R", "-o", _SQUEUE_FMT],
        capture_output=True, text=True, check=True,
    ).stdout
    rows = [ln.split("|") for ln in out.splitlines() if ln.strip()]
    df = pd.DataFrame(rows, columns=SQUEUE_FIELDS)
    # %T prints full state names; normalize to sacct-style short codes
    _SHORT = {"PENDING": "PD", "RUNNING": "R", "SUSPENDED": "S",
              "COMPLETING": "CG", "CONFIGURING": "CF"}
    df["state"] = df["state"].map(lambda s: _SHORT.get(s, s[:2].upper()))
    df["job_id"] = pd.to_numeric(
        df["jobid"].str.split(r"[._]", regex=True).str[0], errors="coerce"
    )
    df = df[df["job_id"].notna()].copy()
    df["submit"] = df["submit"].map(parse_slurm_dt)
    df["eligible"] = df["submit"]  # best available proxy for live pending jobs
    df["est_start"] = df["est_start"].map(parse_slurm_dt)
    df["cpus"] = pd.to_numeric(df["cpus"], errors="coerce").fillna(1.0)
    df["mem_mb"] = df["mem"].map(parse_mem_mb)
    df["gpus"] = df["gres"].map(_gres_count)
    df["timelimit_sec"] = df["timelimit"].map(parse_timelimit_sec)
    df["nodes"] = pd.to_numeric(df["nodes"], errors="coerce").fillna(1.0)
    df["priority"] = pd.to_numeric(df["priority"], errors="coerce").fillna(0.0)
    df["reason_code"] = df["reason"].map(reason_code)
    anon = Anonymizer()
    df["account"] = df["account"].map(anon.account)
    df["account_id"] = df["account"].map(lambda a: int(a.split("_")[-1], 16))
    return df


def _gres_count(gres: str | None) -> float:
    """'gpu:l40s:2' or 'gpu:l40s:2(S:0)' -> 2.0"""
    if not gres or gres in ("", "(null)", "N/A"):
        return 0.0
    total = 0.0
    for part in gres.split(","):
        bits = part.strip().rstrip(")").split("(")[0].split(":")
        if bits and bits[0] == "gpu":
            try:
                total += float(bits[-1])
            except ValueError:
                pass
    return total


def capture_live() -> str:
    """Snapshot the current queue; returns the CSV path written."""
    df = _run_squeue()
    T = datetime.now()
    raw_dir = os.path.join(data_dir(), CLUSTER, "live_raw")
    os.makedirs(raw_dir, exist_ok=True)
    with gzip.open(os.path.join(raw_dir, f"squeue_{T:%Y%m%dT%H%M%S}.gz"), "wt") as fh:
        fh.write(df.to_csv(index=False))

    pending = df[df["state"] == "PD"].copy()
    running = df[df["state"] == "R"].copy()
    # squeue %S is the actual start time for running jobs
    running["start"] = running["est_start"].fillna(pd.Timestamp(T))

    # user-visible serving block (same feature space predict uses)
    from slurm_queue_time_pred.collect import user_view

    uv = user_view.snapshot()
    sshare = user_view.sshare_table()
    uv_by_user: dict[str, dict] = {}
    for (_acct, usr), vals in sshare.items():
        # keep the first row per user that actually has a FairShare value
        if usr not in uv_by_user or uv_by_user[usr].get("fairshare") != uv_by_user[usr].get("fairshare"):
            uv_by_user[usr] = vals
    # trend features from our own recent captures (user-visible data we kept)
    uv.update(_trend_features(uv))
    out_path = ""
    if len(pending):
        feats = compute_augmented_features(pending, running, T, ordering="priority")
        base = pd.DataFrame(index=pending.index)
        base["job_unique_id"] = pending["job_id"].astype(np.int64)
        base["cluster_id"] = 1
        base["submit_time"] = pending["submit"].dt.strftime("%Y-%m-%d %H:%M:%S")
        codes, _ = pending["partition"].factorize()
        base["partition_id_x"] = codes
        base["partition_id_y"] = codes
        base["partition"] = pending["partition"]
        base["account_id"] = pending["account_id"]
        base["req_cpus"] = pending["cpus"]
        base["req_mem_total"] = pending["mem_mb"]
        base["req_mem_per_cpu"] = pending["mem_mb"] / pending["cpus"]
        base["alloc_nodes"] = pending["nodes"]
        base["state"] = pending["state"]
        base["priority_x"] = pending["priority"]
        base["priority_y"] = pending["priority"]
        base["eligible_time"] = base["submit_time"]
        base["timelimit_sec"] = pending["timelimit_sec"]
        base["poll_time"] = T.strftime("%Y-%m-%d %H:%M:%S")
        base["poll_wait_sec"] = np.nan  # labeled later, once jobs start
        base["slurm_estimate_wait_sec"] = (
            (pending["est_start"] - pd.Timestamp(T)).dt.total_seconds()
        )
        base["reason_code"] = pending["reason_code"]
        base["source"] = "live"
        for col in SSHARE_COLUMNS:
            base[col] = np.nan
        # global uv_* block + per-row user fairshare (hashed key join)
        for k, v in uv.items():
            base[k] = v
        # submitter's own running usage at capture time (parity with enrich)
        try:
            from slurm_queue_time_pred.collect.user_view import user_running_usage

            run_usage = user_running_usage()
            base["uv_user_used_cores"] = pending["user"].map(
                lambda u: run_usage.get(u, {}).get("cores", np.nan))
            base["uv_user_used_gpus"] = pending["user"].map(
                lambda u: run_usage.get(u, {}).get("gpus", np.nan))
            base["uv_user_usage_share"] = base["uv_user_used_cores"] / uv.get(
                "uv_cpus_alloc", np.nan)
        except Exception:
            base["uv_user_used_cores"] = np.nan
            base["uv_user_used_gpus"] = np.nan
            base["uv_user_usage_share"] = np.nan
        anon_users = Anonymizer()
        base["uv_user_fairshare"] = pending["user"].map(
            lambda u: uv_by_user.get(u, {}).get("fairshare", np.nan))
        base["uv_user_effectvusage"] = pending["user"].map(
            lambda u: uv_by_user.get(u, {}).get("effectvusage", np.nan))
        base["uv_user_rawusage"] = pending["user"].map(
            lambda u: uv_by_user.get(u, {}).get("rawusage", np.nan))
        snap = pd.concat([base, feats], axis=1)
        out_dir = os.path.join(data_dir(), CLUSTER, "live")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"jobs_{CLUSTER}_live_{T:%Y%m%dT%H%M%S}.csv")
        snap.to_csv(out_path, index=False)
        print(f"[live] {len(snap)} pending rows -> {out_path}")
    else:
        print("[live] no pending jobs right now")
    return out_path


def live_feature_row(
    partition: str,
    account_plain: str,
    cpus: float,
    mem_mb: float,
    gpus: float,
    timelimit_sec: float,
    priority: float | None = None,
    nodes: float = 1.0,
) -> tuple[pd.Series, pd.DataFrame]:
    """Feature vector for a hypothetical job against the current queue.

    Returns (feature_row, full_snapshot) — the row includes all q_*/r_*
    columns plus the base columns the model expects. `gpus`/`cpus`/`mem_mb`
    are TOTALS across `nodes` nodes.
    """
    df = _run_squeue()
    T = datetime.now()
    pending = df[df["state"] == "PD"].copy()
    running = df[df["state"] == "R"].copy()
    running["start"] = running["est_start"].fillna(pd.Timestamp(T))

    spec = pd.DataFrame(
        [{
            "job_id": 10**12,  # sorts last on ties
            "partition": partition,
            "account": Anonymizer().account(account_plain),
            "cpus": float(cpus),
            "mem_mb": float(mem_mb),
            "gpus": float(gpus),
            "timelimit_sec": float(timelimit_sec),
            "priority": float(priority if priority is not None else _median_priority(pending)),
            "eligible": T,
            "submit": T,
            "state": "PD",
        }]
    )
    combined = pd.concat([pending, spec], ignore_index=True)
    feats = compute_augmented_features(combined, running, T, ordering="priority")
    row = feats.iloc[-1]

    base = pd.Series(dtype=object)
    base["partition"] = partition
    base["req_cpus"] = float(cpus)
    base["req_mem_total"] = float(mem_mb)
    base["req_mem_per_cpu"] = float(mem_mb) / float(cpus)
    base["alloc_nodes"] = float(nodes)
    base["priority_x"] = spec["priority"].iloc[0]
    base["priority_y"] = spec["priority"].iloc[0]
    base["timelimit_sec"] = float(timelimit_sec)
    base["poll_time"] = T.strftime("%Y-%m-%d %H:%M:%S")
    base["submit_time"] = T.strftime("%Y-%m-%d %H:%M:%S")
    base["eligible_time"] = T.strftime("%Y-%m-%d %H:%M:%S")
    codes, _ = combined["partition"].factorize()
    base["partition_id_x"] = codes[-1]
    base["partition_id_y"] = codes[-1]
    return pd.concat([base, row]), combined


def label_live_captures(min_age_days: float = 1.0) -> int:
    """Fill poll_wait_sec on live captures whose jobs have since started.

    One batched sacct call per capture file (paced — be light on slurmdbd).
    Jobs still pending at label time are left NaN and retried next pass;
    cancelled-while-pending are marked censored and excluded by training.
    """
    import time

    from slurm_queue_time_pred.collect.parsing import parse_slurm_dt as pdt

    live_dir = os.path.join(data_dir(), CLUSTER, "live")
    if not os.path.isdir(live_dir):
        return 0
    cutoff = datetime.now() - pd.Timedelta(days=min_age_days)
    labeled = 0
    for path in sorted(glob.glob(os.path.join(live_dir, "*.csv"))):
        df = pd.read_csv(path)
        if "poll_wait_sec" in df.columns and df["poll_wait_sec"].notna().any():
            continue  # already labeled
        m = re.search(r"_(\d{8}T\d{6})\.csv$", os.path.basename(path))
        if not m:
            continue
        captured = datetime.strptime(m.group(1), "%Y%m%dT%H%M%S")
        if captured > cutoff:
            continue  # too fresh; jobs may not have started yet
        ids = df["job_unique_id"].astype(int).tolist()
        wait = {}
        for i in range(0, len(ids), 1000):
            chunk = ",".join(map(str, ids[i:i + 1000]))
            out = subprocess.run(
                ["sacct", "-j", chunk, "-X", "--parsable2", "--noheader",
                 "-o", "JobIDRaw,Start,State"],
                capture_output=True, text=True, check=True,
            ).stdout
            for ln in out.splitlines():
                if not ln.strip():
                    continue
                jid, start_s, state = ln.split("|")[:3]
                start = pdt(start_s)
                if start is not None:
                    wait[int(float(jid))] = (start - captured).total_seconds()
            time.sleep(2)  # pacing between chunks
        df["poll_wait_sec"] = df["job_unique_id"].astype(int).map(wait)
        df.loc[df["poll_wait_sec"] < 0, "poll_wait_sec"] = np.nan
        df.to_csv(path, index=False)
        n = int(df["poll_wait_sec"].notna().sum())
        labeled += n
        print(f"[label] {os.path.basename(path)}: {n}/{len(df)} jobs labeled")
    return labeled


def _trend_features(current: dict) -> dict:
    """1h/6h deltas of queue/cluster state from our own past captures."""
    import glob as _glob

    live_dir = os.path.join(data_dir(), CLUSTER, "live")
    files = sorted(_glob.glob(os.path.join(live_dir, "*.csv")))[-8:]
    history: list[tuple[datetime, dict]] = []
    for f in files:
        try:
            m = re.search(r"_(\d{8}T\d{6})\.csv$", os.path.basename(f))
            if not m:
                continue
            ts = datetime.strptime(m.group(1), "%Y%m%dT%H%M%S")
            head = pd.read_csv(f, nrows=1)
            row = {c: head[c].iloc[0] for c in head.columns
                   if c.startswith("uv_") and not c.startswith("uv_user")
                   and not c.startswith("uv_hour") and not c.startswith("uv_dow")}
            history.append((ts, row))
        except Exception:
            continue
    out: dict = {}
    now = datetime.now()
    for label, hours in (("1h", 1), ("6h", 6)):
        for ts, row in reversed(history):
            age = (now - ts).total_seconds() / 3600.0
            if hours - 1.5 < age <= hours + 1.5:
                for k, v in row.items():
                    if isinstance(v, (int, float)) and k in current:
                        out[f"{k}_delta_{label}"] = float(current[k]) - float(v)
                break
    return out


def _median_priority(pending: pd.DataFrame) -> float:
    if not len(pending):
        return 1.0
    return float(pending["priority"].median())
