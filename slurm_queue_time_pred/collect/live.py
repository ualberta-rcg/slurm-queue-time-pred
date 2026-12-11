"""Live queue capture, multi-day labeling, hourly rolling-wait baking, and serving feature builder.

Fixes over v1:
- Uses `squeue -O` extended format: real Account (was %A=JobID!), real TimeLimit
  (was %L=TimeLeft!), real TimeLeft, EligibleTime, ArrayJobID, and exact TRES.
- Zero PII on disk: plaintext User/Account are hashed/dropped BEFORE writing
  `live_raw/squeue_*.gz` or `live/*.csv`.
- Multi-day `label_live_captures()`: revisits captures aged 2h..7d querying only
  still-unlabeled job IDs in paced 500-ID chunks, tracking `label_status` and
  `censored_wait_sec` (fixes the <24h truncation bias).
- `update_rolling_waits()`: one lightweight 24h `sacct` query (no PII columns)
  baking `rolling_waits.json` for fast serve-time lookup.
"""

from __future__ import annotations

import glob
import gzip
import json
import os
import re
import subprocess
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from slurm_queue_time_pred.collect.anonymize import Anonymizer
from slurm_queue_time_pred.collect.features import (
    SSHARE_COLUMNS,
    compute_augmented_features,
    job_shape_dict,
    job_shape_frame,
)
from slurm_queue_time_pred.collect.parsing import (
    account_class_code,
    parse_mem_total_mb,
    parse_slurm_dt,
    parse_squeue_tres,
    parse_timelimit_sec,
    parse_tres,
    reason_code,
)
from slurm_queue_time_pred.collect.topology import parse_partition_meta

CLUSTER = os.environ.get("SLURMQP_CLUSTER") or os.environ.get("CC_CLUSTER", "default")

# Extended squeue -O format (verified on Vulcan Slurm 26.05.4).
# Pipe-delimited with no width truncation.
_SQUEUE_O_SPEC = (
    "JobID:|,ArrayJobID:|,Account:|,Partition:|,StateCompact:|,"
    "SubmitTime:|,EligibleTime:|,StartTime:|,Reason:|,PriorityLong:|,"
    "TimeLimit:|,TimeLeft:|,NumCPUs:|,MinMemory:|,NumNodes:|,"
    "tres-alloc:|,tres-per-node:|,tres-per-job:|,tres-per-task:|,QOS"
)
SQUEUE_FIELDS = [
    "jobid", "array_jobid", "account_raw", "partition", "state",
    "submit", "eligible", "est_start", "reason", "priority",
    "timelimit", "timeleft", "cpus", "mem", "nodes",
    "tres_alloc", "tres_per_node", "tres_per_job", "tres_per_task", "qos",
]


def data_dir() -> str:
    return os.environ.get("SLURMQP_DATA_DIR", os.path.join(".", "data", "sqtp"))


def _run_squeue() -> pd.DataFrame:
    out = subprocess.run(
        ["squeue", "-h", "-t", "PD,R", "-O", _SQUEUE_O_SPEC],
        capture_output=True, text=True, timeout=60.0, check=True,
    ).stdout
    n_cols = len(SQUEUE_FIELDS)
    rows = []
    for ln in out.splitlines():
        if not ln.strip():
            continue
        parts = [p.strip() for p in ln.split("|")]
        if len(parts) < n_cols:
            parts.extend([""] * (n_cols - len(parts)))
        elif len(parts) > n_cols:
            parts = parts[:n_cols]
        rows.append(parts)
    df = pd.DataFrame(rows, columns=SQUEUE_FIELDS)
    if not len(df):
        return df

    # JobID can be '2961234' or '2961234_12' -> keep numeric base for tiebreak
    df["is_array_job"] = (
        df["jobid"].str.contains("_", na=False)
        | (df["array_jobid"].ne("") & df["array_jobid"].ne("N/A") & df["array_jobid"].ne("0"))
    ).astype(int)
    df["job_id"] = pd.to_numeric(
        df["jobid"].str.split(r"[._]", regex=True).str[0], errors="coerce"
    )
    df = df[df["job_id"].notna()].copy()

    _SHORT = {"PENDING": "PD", "RUNNING": "R", "PD": "PD", "R": "R",
              "SUSPENDED": "S", "COMPLETING": "CG", "CONFIGURING": "CF"}
    df["state"] = df["state"].map(lambda s: _SHORT.get(s.upper(), s[:2].upper()))

    df["submit"] = df["submit"].map(parse_slurm_dt)
    df["eligible"] = df["eligible"].map(parse_slurm_dt)
    df["eligible"] = df["eligible"].fillna(df["submit"])
    df["est_start"] = df["est_start"].map(parse_slurm_dt)
    df["cpus"] = pd.to_numeric(df["cpus"], errors="coerce").fillna(1.0)
    df["nodes"] = pd.to_numeric(df["nodes"], errors="coerce").fillna(1.0)
    df["timelimit_sec"] = df["timelimit"].map(parse_timelimit_sec)
    df["time_left_sec"] = df["timeleft"].map(parse_timelimit_sec)
    df["priority"] = pd.to_numeric(df["priority"], errors="coerce").fillna(0.0)
    df["reason_code"] = df["reason"].map(reason_code)

    # Exact GPUs, shards, and total memory
    gpus_list, shards_list, mem_list = [], [], []
    for ta, tn, tj, tt, mem_s, c, nd in zip(
        df["tres_alloc"], df["tres_per_node"], df["tres_per_job"],
        df["tres_per_task"], df["mem"], df["cpus"], df["nodes"],
    ):
        g, sh = parse_squeue_tres(ta, tn, tj, tt, nodes=nd, cpus=c)
        gpus_list.append(g)
        shards_list.append(sh)
        t_alloc = parse_tres(ta)
        mem_list.append(parse_mem_total_mb(mem_s, cpus=c, nodes=nd, tres=t_alloc))
    df["gpus"] = gpus_list
    df["shards"] = shards_list
    df["mem_mb"] = mem_list

    # Derive account_class before hashing; keep plaintext only in memory
    df["account_class"] = df["account_raw"].map(account_class_code)
    anon = Anonymizer()
    df["account"] = df["account_raw"].map(anon.account)
    df["account_id"] = df["account_raw"].map(anon.account_id_int)
    return df


def _trend_features(current: dict[str, float]) -> dict[str, float]:
    """1h/6h deltas of queue/cluster state from our own recent live captures."""
    live_dir = os.path.join(data_dir(), CLUSTER, "live")
    files = sorted(glob.glob(os.path.join(live_dir, "*.csv")))[-12:]
    history: list[tuple[datetime, dict[str, float]]] = []
    delta_keys = ("uv_queue_pending", "uv_queue_running", "uv_gpus_idle", "uv_cpus_idle")
    for f in files:
        try:
            m = re.search(r"_(\d{8}T\d{6})\.csv$", os.path.basename(f))
            if not m:
                continue
            ts = datetime.strptime(m.group(1), "%Y%m%dT%H%M%S")
            head = pd.read_csv(f, nrows=1)
            row = {k: float(head[k].iloc[0]) for k in delta_keys if k in head.columns}
            if row:
                history.append((ts, row))
        except Exception:
            continue
    out: dict[str, float] = {f"{k}_delta_{lbl}": np.nan for k in delta_keys for lbl in ("1h", "6h")}
    now = datetime.now()
    for label, hours in (("1h", 1.0), ("6h", 6.0)):
        # Window: [hours - 0.5h, hours + 1.5h] ago so 1h delta never compares to itself
        for ts, row in reversed(history):
            age_h = (now - ts).total_seconds() / 3600.0
            if (hours - 0.5) <= age_h <= (hours + 1.5):
                for k in delta_keys:
                    if k in row and k in current and np.isfinite(row[k]) and np.isfinite(current[k]):
                        out[f"{k}_delta_{label}"] = float(current[k]) - float(row[k])
                break
    return out


def capture_live() -> str:
    """Snapshot the current queue with full unified uv_* + pool features (zero PII)."""
    df = _run_squeue()
    T = datetime.now()
    if not len(df):
        print("[live] squeue returned empty")
        return ""

    # Write anonymized raw dump (drop plaintext account_raw first; usernames never queried!)
    raw_dir = os.path.join(data_dir(), CLUSTER, "live_raw")
    os.makedirs(raw_dir, exist_ok=True)
    safe_raw = df.drop(columns=["account_raw"], errors="ignore")
    with gzip.open(os.path.join(raw_dir, f"squeue_{T:%Y%m%dT%H%M%S}.gz"), "wt") as fh:
        fh.write(safe_raw.to_csv(index=False))

    pending = df[df["state"] == "PD"].copy()
    running = df[df["state"] == "R"].copy()
    running["start"] = running["est_start"].fillna(pd.Timestamp(T))

    if not len(pending):
        print("[live] no pending jobs right now")
        return ""

    from slurm_queue_time_pred.collect import user_view

    uv = user_view.snapshot()
    uv.update(_trend_features(uv))
    acct_table, _user_table = user_view.sshare_long_tables()

    feats = compute_augmented_features(pending, running, T, ordering="priority")
    shape = job_shape_frame(pending)

    base = pd.DataFrame(index=pending.index)
    base["job_unique_id"] = pending["job_id"].astype(np.int64)
    base["partition"] = pending["partition"]
    base["account_id"] = pending["account_id"]
    base["state"] = pending["state"]
    base["submit_time"] = pending["submit"].dt.strftime("%Y-%m-%d %H:%M:%S")
    base["eligible_time"] = pending["eligible"].dt.strftime("%Y-%m-%d %H:%M:%S")
    base["poll_time"] = T.strftime("%Y-%m-%d %H:%M:%S")
    base["queue_age_sec"] = (pd.Timestamp(T) - pending["submit"]).dt.total_seconds().clip(lower=0.0)
    base["eligible_age_sec"] = (pd.Timestamp(T) - pending["eligible"]).dt.total_seconds().clip(lower=0.0)
    base["poll_wait_sec"] = np.nan
    base["label_status"] = "pending"
    base["censored_wait_sec"] = np.nan

    est_wait = (pending["est_start"] - pd.Timestamp(T)).dt.total_seconds()
    est_wait = est_wait.where(est_wait >= 0.0, np.nan)
    base["slurm_estimate_wait_sec"] = est_wait
    base["slurm_estimate_log10"] = np.log10(est_wait + 1.0)
    base["reason_code"] = pending["reason_code"]
    base["source"] = "live"

    # Global cluster uv_* block + trends + calendar
    for k, v in uv.items():
        base[k] = v

    # Per-row account fairshare (joined in memory via account_raw -> zero PII written)
    for col in (
        "uv_account_levelfs", "uv_account_log_levelfs", "uv_account_normshares",
        "uv_account_normusage", "uv_account_scaled_levelfs", "uv_account_percent_use",
    ):
        base[col] = pending["account_raw"].map(lambda a: acct_table.get(a, {}).get(col, np.nan))

    # Account-level running usage proxy (parity with replay; zero usernames!)
    base["uv_user_fairshare"] = np.nan
    base["uv_user_used_cores"] = feats["r_a_cores_above"].to_numpy()
    base["uv_user_used_gpus"] = feats["r_a_gpus_above"].to_numpy()
    base["uv_user_usage_share"] = base["uv_user_used_cores"] / max(uv.get("uv_cpus_alloc", 1.0), 1.0)

    # Rolling recent actual waits (read from hourly-baked rolling_waits.json)
    roll_rows = [
        user_view.read_rolling_waits(int(ig), int(wb), int(wn))
        for ig, wb, wn in zip(shape["is_gpu"], shape["walltime_bin"], shape["is_whole_node"])
    ]
    roll_df = pd.DataFrame(roll_rows, index=pending.index)

    for col in SSHARE_COLUMNS:
        base[col] = np.nan

    snap = pd.concat([base, shape, roll_df, feats], axis=1)
    # Remove duplicate columns if any (keeping first)
    snap = snap.loc[:, ~snap.columns.duplicated()]

    out_dir = os.path.join(data_dir(), CLUSTER, "live")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"jobs_{CLUSTER}_live_{T:%Y%m%dT%H%M%S}.csv")
    tmp_path = out_path + ".tmp"
    snap.to_csv(tmp_path, index=False)
    os.replace(tmp_path, out_path)
    print(f"[live] {len(snap)} pending rows ({len(snap.columns)} cols) -> {out_path}")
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
    shards: float = 0.0,
    is_array_job: int = 0,
) -> tuple[pd.Series, pd.DataFrame]:
    """Unified feature vector for a hypothetical job against the live queue.

    Returns (feature_row, combined_pending_df) with job_shape + pool + scoped
    features matching replay and live captures 1-to-1.
    """
    df = _run_squeue()
    T = datetime.now()
    pending = df[df["state"] == "PD"].copy() if len(df) else pd.DataFrame(
        columns=["job_id", "partition", "account", "cpus", "mem_mb", "gpus",
                 "shards", "timelimit_sec", "priority", "eligible", "submit", "state"]
    )
    running = df[df["state"] == "R"].copy() if len(df) else pd.DataFrame(
        columns=["job_id", "partition", "account", "cpus", "mem_mb", "gpus",
                 "shards", "timelimit_sec", "time_left_sec", "priority", "eligible",
                 "submit", "start", "state"]
    )
    if len(running):
        running["start"] = running["est_start"].fillna(pd.Timestamp(T))

    anon = Anonymizer()
    acct_hash = anon.account(account_plain)
    acct_cls = account_class_code(account_plain)

    spec_prio = float(priority) if priority is not None else _estimated_priority(pending, acct_hash)
    spec = pd.DataFrame(
        [{
            "job_id": 10**12,
            "partition": partition,
            "account": acct_hash,
            "cpus": float(cpus),
            "mem_mb": float(mem_mb),
            "gpus": float(gpus),
            "shards": float(shards),
            "nodes": float(nodes),
            "timelimit_sec": float(timelimit_sec),
            "priority": spec_prio,
            "eligible": pd.Timestamp(T),
            "submit": pd.Timestamp(T),
            "state": "PD",
        }]
    )
    combined = pd.concat([pending, spec], ignore_index=True)
    feats = compute_augmented_features(combined, running, T, ordering="priority")
    row_q = feats.iloc[-1]

    shape = job_shape_dict(
        partition=partition,
        cpus=cpus,
        mem_mb=mem_mb,
        gpus=gpus,
        shards=shards,
        nodes=nodes,
        timelimit_sec=timelimit_sec,
        is_array_job=is_array_job,
        account_class=acct_cls,
    )
    base = pd.Series(shape, dtype=object)
    base["partition"] = partition
    base["queue_age_sec"] = 0.0
    base["eligible_age_sec"] = 0.0
    base["poll_time"] = T.strftime("%Y-%m-%d %H:%M:%S")
    base["submit_time"] = T.strftime("%Y-%m-%d %H:%M:%S")
    base["eligible_time"] = T.strftime("%Y-%m-%d %H:%M:%S")
    base["_visible_pending_count"] = float(len(pending))
    return pd.concat([base, row_q]), combined


def _estimated_priority(pending: pd.DataFrame, acct_hash: str) -> float:
    """Estimate a new job's live priority: prefer same account's pending median, else cluster median."""
    if not len(pending):
        return 1.0
    same_acct = pending.loc[pending["account"] == acct_hash, "priority"]
    if len(same_acct) and same_acct.notna().any():
        return float(same_acct.median())
    return float(pending["priority"].median())


def label_live_captures(
    min_age_hours: float = 2.0,
    max_age_days: float = 7.0,
    max_chunks_per_run: int = 15,
) -> int:
    """Multi-day incremental labeling of live captures (fixes <24h truncation bias).

    Revisits captures aged [min_age_hours .. max_age_days] querying ONLY rows
    still in `label_status == 'pending'`. Marks cancelled/failed-while-pending
    jobs as `censored_cancelled` with `censored_wait_sec`, and jobs still
    unstarted past `max_age_days` as `censored_expired`.

    Gentle on slurmdbd: 500-ID chunks, 2s sleep, capped at `max_chunks_per_run`.
    """
    live_dir = os.path.join(data_dir(), CLUSTER, "live")
    if not os.path.isdir(live_dir):
        return 0
    now = datetime.now()
    min_cutoff = now - timedelta(hours=min_age_hours)
    max_cutoff = now - timedelta(days=max_age_days)

    chunks_used = 0
    total_newly_labeled = 0
    terminal_no_start = ("CANCELLED", "FAILED", "NODE_FAIL", "DEADLINE", "OUT_OF_MEMORY", "TIMEOUT")

    for path in sorted(glob.glob(os.path.join(live_dir, "*.csv"))):
        if chunks_used >= max_chunks_per_run:
            break
        m = re.search(r"_(\d{8}T\d{6})\.csv$", os.path.basename(path))
        if not m:
            continue
        captured = datetime.strptime(m.group(1), "%Y%m%dT%H%M%S")
        if captured > min_cutoff:
            continue  # too fresh

        df = pd.read_csv(path, low_memory=False)
        if "label_status" not in df.columns:
            # Upgrade legacy live CSVs in place
            df["label_status"] = np.where(df["poll_wait_sec"].notna(), "started", "pending")
        if "censored_wait_sec" not in df.columns:
            df["censored_wait_sec"] = np.nan

        pending_mask = df["label_status"].isin(["pending", ""]) | df["label_status"].isna()
        if not pending_mask.any():
            continue

        # Expire files older than max_age_days after one final pass (or mark expired)
        is_expired = captured < max_cutoff
        pending_ids = df.loc[pending_mask, "job_unique_id"].dropna().astype(int).unique().tolist()
        if not pending_ids:
            continue

        started_wait: dict[int, float] = {}
        censored_wait: dict[int, float] = {}

        for i in range(0, len(pending_ids), 500):
            if chunks_used >= max_chunks_per_run:
                break
            chunk = ",".join(map(str, pending_ids[i:i + 500]))
            try:
                out = subprocess.run(
                    [
                        "sacct", "-j", chunk, "-X", "--parsable2", "--noheader",
                        "-o", "JobIDRaw,Start,End,State",
                    ],
                    capture_output=True, text=True, timeout=60.0, check=True,
                ).stdout
            except subprocess.CalledProcessError as exc:
                print(f"[label] sacct chunk failed on {os.path.basename(path)}: {exc}")
                break
            chunks_used += 1
            for ln in out.splitlines():
                if not ln.strip():
                    continue
                parts = ln.split("|")
                if len(parts) < 4:
                    continue
                jid_s, start_s, end_s, state = parts[0], parts[1], parts[2], parts[3]
                try:
                    jid = int(float(jid_s))
                except ValueError:
                    continue
                start_dt = parse_slurm_dt(start_s)
                if start_dt is not None:
                    delta = (start_dt - captured).total_seconds()
                    if delta >= -60.0:  # tolerate small clock/second truncation
                        started_wait[jid] = max(delta, 0.0)
                else:
                    st_up = state.strip().upper()
                    if any(st_up.startswith(t) for t in terminal_no_start):
                        end_dt = parse_slurm_dt(end_s)
                        cwait = max((end_dt - captured).total_seconds(), 0.0) if end_dt else np.nan
                        censored_wait[jid] = cwait
            time.sleep(2.0)

        changed = False
        new_started = 0
        new_censored = 0
        for idx in df.index[pending_mask]:
            jid = int(df.at[idx, "job_unique_id"])
            if jid in started_wait:
                df.at[idx, "poll_wait_sec"] = started_wait[jid]
                df.at[idx, "label_status"] = "started"
                new_started += 1
                changed = True
            elif jid in censored_wait:
                df.at[idx, "censored_wait_sec"] = censored_wait[jid]
                df.at[idx, "label_status"] = "censored_cancelled"
                new_censored += 1
                changed = True
            elif is_expired:
                df.at[idx, "censored_wait_sec"] = max((now - captured).total_seconds(), 0.0)
                df.at[idx, "label_status"] = "censored_expired"
                changed = True

        if changed:
            tmp_path = path + ".tmp"
            df.to_csv(tmp_path, index=False)
            os.replace(tmp_path, path)
            total_newly_labeled += new_started
            n_done = int((df["label_status"] == "started").sum())
            n_cens = int(df["label_status"].isin(["censored_cancelled", "censored_expired"]).sum())
            print(
                f"[label] {os.path.basename(path)}: +{new_started} started, +{new_censored} censored "
                f"(total {n_done} started / {n_cens} censored / {len(df)} rows)"
            )

    print(f"[label] pass complete: {total_newly_labeled} newly labeled ({chunks_used} sacct chunks)")
    return total_newly_labeled


def update_rolling_waits() -> str:
    """Bake trailing 6h/24h empirical actual wait stats into rolling_waits.json.

    Reads ONLY our own locally cached, already-labeled `live/*.csv` files
    (ZERO slurmdbd / sacct queries, zero PII), bucketed by
    `(is_gpu, walltime_bin, is_whole_node)`.
    """
    now = datetime.now()
    live_dir = os.path.join(data_dir(), CLUSTER, "live")
    files = sorted(glob.glob(os.path.join(live_dir, "*.csv")))[-48:] if os.path.isdir(live_dir) else []

    cutoff_24h = now - timedelta(hours=24)
    cutoff_6h = now - timedelta(hours=6)
    records = []
    seen_jids: set[int] = set()

    for path in reversed(files):
        m = re.search(r"_(\d{8}T\d{6})\.csv$", os.path.basename(path))
        if not m:
            continue
        captured = datetime.strptime(m.group(1), "%Y%m%dT%H%M%S")
        if captured < now - timedelta(hours=48):
            break
        try:
            df = pd.read_csv(path, low_memory=False)
        except Exception:
            continue
        if "poll_wait_sec" not in df.columns:
            continue
        sub = df[df["poll_wait_sec"].notna() & (df["poll_wait_sec"] >= 0)]
        if not len(sub):
            continue
        for _, r in sub.iterrows():
            jid = int(r["job_unique_id"])
            if jid in seen_jids:
                continue
            seen_jids.add(jid)
            wait = float(r["poll_wait_sec"])
            started_approx = captured + timedelta(seconds=wait)
            if started_approx < cutoff_24h or started_approx > now:
                continue
            ig = int(r["is_gpu"]) if "is_gpu" in r and pd.notna(r["is_gpu"]) else (
                1 if "gpu" in str(r.get("partition", "")).lower() else 0
            )
            wb = int(r["walltime_bin"]) if "walltime_bin" in r and pd.notna(r["walltime_bin"]) else 1
            wn = int(r["is_whole_node"]) if "is_whole_node" in r and pd.notna(r["is_whole_node"]) else 0
            records.append((ig, wb, wn, wait, started_approx >= cutoff_6h))

    buckets: dict[str, dict[str, float]] = {}
    if records:
        rdf = pd.DataFrame(records, columns=["is_gpu", "wbin", "is_wn", "wait", "in_6h"])
        rdf["log_w"] = np.log10(rdf["wait"] + 1.0)

        def _summarize(sub: pd.DataFrame) -> dict[str, float]:
            sub6 = sub[sub["in_6h"]]
            return {
                "roll_wait_6h_p50_log10": float(np.median(sub6["log_w"])) if len(sub6) >= 3 else float("nan"),
                "roll_wait_6h_p75_log10": float(np.percentile(sub6["log_w"], 75)) if len(sub6) >= 3 else float("nan"),
                "roll_wait_6h_n": float(len(sub6)),
                "roll_wait_24h_p50_log10": float(np.median(sub["log_w"])) if len(sub) >= 3 else float("nan"),
                "roll_wait_24h_p75_log10": float(np.percentile(sub["log_w"], 75)) if len(sub) >= 3 else float("nan"),
                "roll_wait_24h_n": float(len(sub)),
                "roll_wait_24h_pct_instant": float((sub["wait"] <= 60.0).mean()),
                "roll_wait_24h_pct_gt2h": float((sub["wait"] > 7200.0).mean()),
            }

        buckets["all"] = _summarize(rdf)
        for ig, gdf in rdf.groupby("is_gpu"):
            buckets[f"{int(ig)}"] = _summarize(gdf)
        for (ig, wb), gdf in rdf.groupby(["is_gpu", "wbin"]):
            if len(gdf) >= 5:
                buckets[f"{int(ig)}_{int(wb)}"] = _summarize(gdf)
        for (ig, wb, wn), gdf in rdf.groupby(["is_gpu", "wbin", "is_wn"]):
            if len(gdf) >= 5:
                buckets[f"{int(ig)}_{int(wb)}_{int(wn)}"] = _summarize(gdf)

    out_path = os.path.join(data_dir(), CLUSTER, "rolling_waits.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "w") as fh:
        json.dump(
            {
                "cluster": CLUSTER,
                "updated": now.isoformat(timespec="seconds"),
                "updated_epoch": time.time(),
                "n_started_24h": len(records),
                "buckets": buckets,
            },
            fh,
            indent=2,
        )
    os.replace(tmp_path, out_path)
    print(f"[rolling] baked {len(records)} local starts across {len(buckets)} buckets -> {out_path}")
    return out_path
