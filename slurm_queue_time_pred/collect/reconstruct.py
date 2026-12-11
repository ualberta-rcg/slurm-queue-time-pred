"""Historical data reconstruction from slurmdbd/sacct history.

Two builders:
1. `build_replay()` (PRIMARY): 5-minute quantized sweep-line replay over ALL
   ~3.4M jobs in cached `history.csv`:
   - Eliminates noon-only survivorship bias: evaluates ~300k-400k jobs at
     submission/eligibility time (preserving wait == 0 instant starts!) plus
     ~50k 4x/day mid-wait snapshots (`eligible_age_sec > 0`).
   - Keeps ALL jobs (including pending-cancelled jobs!) in `active_pending`
     occupancy, and emits sampled pending-cancelled jobs with
     `label_status="censored_cancelled"` for threshold classifiers.
   - Uses de-aged `sacct Priority` for queue ranking (Age is at most 0.05% of
     FairShare weight on Vulcan), with `ordering="fifo"` toggle for ablation.
   - Computes exact nested-partition competition (`q_pool_*`, `q_compat_*`),
     running freeing schedule (`r_pool_*_free_{1h,3h,12h,24h}`, `rem_p10/25/50`),
     instantaneous `uv_user_used_cores/gpus` from active running jobs, and
     strictly-causal trailing 6h/24h `roll_wait_*` stats.
   - Zero PII written: `user_id` is ephemeral in memory only.
2. `build_snapshots()` (LEGACY): daily-noon snapshot builder kept for back-compat.
"""

from __future__ import annotations

import os
import subprocess
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from slurm_queue_time_pred.collect.anonymize import Anonymizer
from slurm_queue_time_pred.collect.features import (
    POOL_QUEUE_FEATURES,
    POOL_RUNNING_FEATURES,
    ROLLING_WAIT_FEATURES,
    SCOPED_QUEUE_FEATURES,
    SSHARE_COLUMNS,
    compute_augmented_features,
    job_shape_frame,
)
from slurm_queue_time_pred.collect.parsing import (
    account_class_code,
    parse_mem_total_mb,
    parse_slurm_dt,
    parse_timelimit_sec,
    parse_tres,
    reason_code,
)
from slurm_queue_time_pred.collect.topology import (
    CPUS_PER_GPU_NODE,
    GPUS_PER_NODE,
    POOL_CPU,
    POOL_GPU,
    POOL_SHARD,
    bin_overlap_weight,
    parse_partition_meta,
)

SACCT_FIELDS = (
    "JobIDRaw,Account,Partition,Submit,Eligible,Start,End,State,"
    "ReqTRES,Timelimit,Priority,ReqMem,ReqCPUS,ReqNodes,Reason"
)

CLUSTER = os.environ.get("SLURMQP_CLUSTER") or os.environ.get("CC_CLUSTER", "default")

# Slurm PriorityWeightAge / PriorityMaxAge defaults (override via env if needed)
_AGE_WEIGHT = float(os.environ.get("SLURMQP_AGE_WEIGHT", "2500.0"))
_MAX_AGE_SEC = float(os.environ.get("SLURMQP_MAX_AGE_SEC", "604800.0"))


def data_dir() -> str:
    return os.environ.get("SLURMQP_DATA_DIR", os.path.join(".", "data", "sqtp"))


def pull_history(months: int = 6, pause_sec: float = 10.0) -> pd.DataFrame:
    """Pull cluster-wide sacct history incrementally, month-chunked, paced."""
    cache = os.path.join(data_dir(), CLUSTER, "history.csv")
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    now = datetime.now()
    cached = None
    if os.path.exists(cache):
        cached = pd.read_csv(cache, dtype=str, keep_default_na=False)
        sub_dt = pd.to_datetime(cached["Submit"], format="mixed", errors="coerce")
        start = sub_dt.max().to_pydatetime() - timedelta(days=1)
        print(
            f"[pull] incremental from cache: {len(cached)} records, "
            f"fetching only since {start:%Y-%m-%d}"
        )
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
            time.sleep(pause_sec)

    all_chunks = ([cached] + chunks) if cached is not None else chunks
    df = (
        pd.concat(all_chunks, ignore_index=True)
        if all_chunks
        else pd.DataFrame(columns=SACCT_FIELDS.split(","))
    )
    df = df.drop_duplicates(subset=["JobIDRaw", "State"], keep="last")
    tmp = cache + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, cache)
    print(f"[pull] cached {len(df)} allocation records -> {cache}")
    return df


def load_history() -> pd.DataFrame:
    cache = os.path.join(data_dir(), CLUSTER, "history.csv")
    # Never load plaintext User column even if present in legacy cache files
    return pd.read_csv(
        cache,
        dtype=str,
        keep_default_na=False,
        usecols=lambda c: c != "User",
    )


# ---------------------------------------------------------------------------
# Vectorized history preparation (keeps BOTH started and pending-cancelled)
# ---------------------------------------------------------------------------

def _parse_ts_col(series: pd.Series) -> np.ndarray:
    """Fast vectorized parse of Slurm ISO timestamps -> int64 Unix seconds (-1 if invalid).

    Explicitly casts to `datetime64[s]` so pandas 2.x (ns) and pandas 3.x (us)
    produce identical Unix seconds.
    """
    cleaned = series.replace({"": None, "Unknown": None, "N/A": None, "None": None, "INVALID": None})
    dt = pd.to_datetime(cleaned, format="mixed", errors="coerce")
    valid = dt.notna().to_numpy()
    sec = np.full(len(series), -1, dtype=np.int64)
    if valid.any():
        sec[valid] = dt[valid].astype("datetime64[s]").astype("int64").to_numpy()
    return sec


def prepare_all_jobs(history: pd.DataFrame) -> pd.DataFrame:
    """Parse raw sacct strings into compact typed columns; keeps started AND pending-cancelled."""
    t0 = time.time()
    df = pd.DataFrame(index=history.index)
    df["job_id"] = pd.to_numeric(history["JobIDRaw"], errors="coerce")
    df["submit_ts"] = _parse_ts_col(history["Submit"])
    df["eligible_ts"] = _parse_ts_col(history["Eligible"])
    df["start_ts"] = _parse_ts_col(history["Start"])
    df["end_ts"] = _parse_ts_col(history["End"])

    # Fall back eligible_ts -> submit_ts when missing
    elig_missing = df["eligible_ts"] < 0
    df.loc[elig_missing, "eligible_ts"] = df.loc[elig_missing, "submit_ts"]

    # Keep rows with valid job_id and eligible_ts, and either started OR pending-cancelled with end_ts
    valid = df["job_id"].notna() & (df["eligible_ts"] > 0) & (
        (df["start_ts"] > 0) | (df["end_ts"] > df["eligible_ts"])
    )
    h = history.loc[valid].reset_index(drop=True)
    df = df.loc[valid].reset_index(drop=True)
    df["job_id"] = df["job_id"].astype(np.int64)

    # Deduplicate by job_id keeping row with start_ts > 0 or latest end_ts
    df["_has_start"] = (df["start_ts"] > 0).astype(np.int8)
    order = df.sort_values(["job_id", "_has_start", "end_ts"], kind="mergesort").index
    keep_mask = ~df.loc[order, "job_id"].duplicated(keep="last")
    keep_idx = order[keep_mask]
    df = df.loc[keep_idx].drop(columns=["_has_start"]).reset_index(drop=True)
    h = h.loc[keep_idx].reset_index(drop=True)

    # Parse numeric/TRES fields
    cpus = pd.to_numeric(h["ReqCPUS"], errors="coerce").fillna(1.0).clip(lower=1.0).to_numpy(dtype=np.float64)
    nodes = pd.to_numeric(h["ReqNodes"], errors="coerce").fillna(1.0).clip(lower=1.0).to_numpy(dtype=np.float64)
    priority = pd.to_numeric(h["Priority"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    tl_sec = np.fromiter((parse_timelimit_sec(v) for v in h["Timelimit"]), dtype=np.float64, count=len(h))

    gpus = np.zeros(len(h), dtype=np.float64)
    shards = np.zeros(len(h), dtype=np.float64)
    mem_mb = np.zeros(len(h), dtype=np.float64)
    for i, (tr_s, rm_s) in enumerate(zip(h["ReqTRES"], h["ReqMem"])):
        t = parse_tres(tr_s)
        gpus[i] = t.get("gres/gpu", 0.0)
        shards[i] = t.get("gres/shard", 0.0)
        mem_mb[i] = parse_mem_total_mb(rm_s, cpus=cpus[i], nodes=nodes[i], tres=t)

    df["cpus"] = cpus
    df["nodes"] = nodes
    df["gpus"] = gpus
    df["shards"] = shards
    df["mem_mb"] = mem_mb
    df["timelimit_sec"] = tl_sec
    df["priority"] = priority
    df["partition"] = h["Partition"].astype(str)
    df["state"] = h["State"].astype(str)
    df["reason_code"] = [reason_code(r) for r in h["Reason"]]

    # Estimate missing end_ts for still-running jobs
    started = df["start_ts"].to_numpy() > 0
    end_ts = df["end_ts"].to_numpy().copy()
    no_end = started & (end_ts <= 0)
    est_dur = np.where(tl_sec > 0, tl_sec, 3600.0).astype(np.int64)
    end_ts[no_end] = df["start_ts"].to_numpy()[no_end] + est_dur[no_end]
    df["end_ts"] = end_ts

    # Partition topology codes (cached by unique (partition, has_gpu, has_shard, wbin))
    pool_ids = np.zeros(len(df), dtype=np.int8)
    wbins = np.zeros(len(df), dtype=np.int8)
    is_interac = np.zeros(len(df), dtype=np.int8)
    is_bynode = np.zeros(len(df), dtype=np.int8)
    elig_nodes = np.zeros(len(df), dtype=np.float64)
    elig_gpus = np.zeros(len(df), dtype=np.float64)
    elig_cpus = np.zeros(len(df), dtype=np.float64)
    meta_cache: dict[tuple, object] = {}
    for i, (p, g, sh, tl) in enumerate(zip(df["partition"], gpus, shards, tl_sec)):
        key = (p, g > 0, sh > 0, int(tl // 3600) if tl > 0 else 0)
        info = meta_cache.get(key)
        if info is None:
            info = parse_partition_meta(p, req_gpus=g, req_shards=sh, timelimit_sec=tl)
            meta_cache[key] = info
        pool_ids[i] = info.pool
        wbins[i] = info.walltime_bin
        is_interac[i] = info.is_interac
        is_bynode[i] = info.is_bynode
        elig_nodes[i] = info.elig_nodes
        elig_gpus[i] = info.elig_gpus
        elig_cpus[i] = info.elig_cpus

    df["pool_id"] = pool_ids
    df["walltime_bin"] = wbins
    df["is_interac"] = is_interac
    df["is_bynode"] = is_bynode
    df["elig_nodes"] = elig_nodes
    df["elig_gpus"] = elig_gpus
    df["elig_cpus"] = elig_cpus
    df["is_gpu"] = ((gpus > 0) | (shards > 0) | (pool_ids != POOL_CPU)).astype(np.int8)
    df["is_whole_node"] = (
        (is_bynode == 1)
        | (nodes > 1.0)
        | ((gpus / nodes) >= GPUS_PER_NODE)
        | ((cpus / nodes) >= CPUS_PER_GPU_NODE)
    ).astype(np.int8)

    # Account class before hashing, then HMAC hash accounts (zero usernames touched)
    anon = Anonymizer()
    acct_vals = h["Account"].to_numpy()
    uniq_accts = pd.unique(acct_vals)
    acct_cls_map = {a: account_class_code(a) for a in uniq_accts}
    acct_id_map = {a: anon.account_id_int(a) for a in uniq_accts}

    df["account_class"] = np.fromiter((acct_cls_map[a] for a in acct_vals), dtype=np.int8, count=len(h))
    df["account_id"] = np.fromiter((acct_id_map[a] for a in acct_vals), dtype=np.int64, count=len(h))

    # Factorize partition/account to dense ints for O(1) array indexing in sweep-line
    df["part_code"] = pd.factorize(df["partition"])[0].astype(np.int32)
    df["acct_code"] = pd.factorize(df["account_id"])[0].astype(np.int32)

    # Array-job detection: Reason == JobArrayTaskLimit OR burst count >= 2
    burst_key = (
        df["acct_code"].astype(np.int64) * 10**11
        + (df["submit_ts"] // 5) * 100
        + df["part_code"].astype(np.int64)
    )
    burst_counts = pd.Series(burst_key).map(pd.Series(burst_key).value_counts()).to_numpy()
    df["is_array_job"] = (
        (df["reason_code"] == "JobArrayTaskLimit").to_numpy() | (burst_counts >= 2)
    ).astype(np.int8)
    df["burst_key"] = burst_key

    print(
        f"[prepare] {len(df):,} unique jobs ({started.sum():,} started, "
        f"{(~started).sum():,} pending-cancelled) in {time.time() - t0:.1f}s",
        flush=True,
    )
    return df


# ---------------------------------------------------------------------------
# Sweep-line replay engine (one month slice with 14-day warm-up)
# ---------------------------------------------------------------------------

def _compute_rolling_stats(
    buckets_6h: dict[tuple, list[float]],
    buckets_24h: dict[tuple, list[float]],
    is_gpu: int,
    wbin: int,
    is_wn: int,
) -> tuple[float, float, float, float, float, float, float, float]:
    """Hierarchical lookup of strictly-causal trailing 6h/24h wait stats."""
    for key in ((is_gpu, wbin, is_wn), (is_gpu, wbin), (is_gpu,), ("all",)):
        w24 = buckets_24h.get(key)
        if w24 and len(w24) >= 5:
            arr24 = np.asarray(w24, dtype=np.float64)
            log24 = np.log10(arr24 + 1.0)
            w6 = buckets_6h.get(key)
            if w6 and len(w6) >= 3:
                log6 = np.log10(np.asarray(w6, dtype=np.float64) + 1.0)
                p50_6 = float(np.median(log6))
                p75_6 = float(np.percentile(log6, 75))
                n6 = float(len(log6))
            else:
                p50_6, p75_6, n6 = np.nan, np.nan, float(len(w6) if w6 else 0)
            return (
                p50_6,
                p75_6,
                n6,
                float(np.median(log24)),
                float(np.percentile(log24, 75)),
                float(len(log24)),
                float((arr24 <= 60.0).mean()),
                float((arr24 > 7200.0).mean()),
            )
    return (np.nan, np.nan, 0.0, np.nan, np.nan, 0.0, np.nan, np.nan)


def _replay_month_worker(args: tuple) -> tuple[str, int, str]:
    """Process one calendar month in a 5-minute sweep-line with 14-day warm-up."""
    (
        month_label,
        month_start_ts,
        month_end_ts,
        sub_df,
        ordering,
        out_path,
        burst_cap,
        seed,
    ) = args

    t0 = time.time()
    rng = np.random.RandomState(seed)

    # Extract compact numpy arrays for O(1) access inside tick loop
    n = len(sub_df)
    job_id = sub_df["job_id"].to_numpy(dtype=np.int64)
    submit_ts = sub_df["submit_ts"].to_numpy(dtype=np.int64)
    eligible_ts = sub_df["eligible_ts"].to_numpy(dtype=np.int64)
    start_ts = sub_df["start_ts"].to_numpy(dtype=np.int64)
    end_ts = sub_df["end_ts"].to_numpy(dtype=np.int64)
    cpus = sub_df["cpus"].to_numpy(dtype=np.float64)
    nodes = sub_df["nodes"].to_numpy(dtype=np.float64)
    gpus = sub_df["gpus"].to_numpy(dtype=np.float64)
    shards = sub_df["shards"].to_numpy(dtype=np.float64)
    g_equiv = gpus + 0.25 * shards
    mem_mb = sub_df["mem_mb"].to_numpy(dtype=np.float64)
    tl_sec = sub_df["timelimit_sec"].to_numpy(dtype=np.float64)
    tl_h = tl_sec / 3600.0
    core_h = cpus * tl_h
    gpu_h = g_equiv * tl_h
    prio_raw = sub_df["priority"].to_numpy(dtype=np.float64)
    pool_id = sub_df["pool_id"].to_numpy(dtype=np.int8)
    wbin = sub_df["walltime_bin"].to_numpy(dtype=np.int8)
    is_gpu = sub_df["is_gpu"].to_numpy(dtype=np.int8)
    is_wn = sub_df["is_whole_node"].to_numpy(dtype=np.int8)
    is_interac = sub_df["is_interac"].to_numpy(dtype=np.int8)
    is_arr = sub_df["is_array_job"].to_numpy(dtype=np.int8)
    acct_cls = sub_df["account_class"].to_numpy(dtype=np.int8)
    acct_id = sub_df["account_id"].to_numpy(dtype=np.int64)
    elig_nodes = sub_df["elig_nodes"].to_numpy(dtype=np.float64)
    elig_gpus = sub_df["elig_gpus"].to_numpy(dtype=np.float64)
    elig_cpus = sub_df["elig_cpus"].to_numpy(dtype=np.float64)
    part_code = sub_df["part_code"].to_numpy(dtype=np.int32)
    acct_code = sub_df["acct_code"].to_numpy(dtype=np.int32)
    burst_key = sub_df["burst_key"].to_numpy(dtype=np.int64)

    has_start = start_ts > 0
    # Pending exit time: start_ts if started, else end_ts if pending-cancelled
    pend_exit_ts = np.where(has_start, start_ts, end_ts)

    # Pre-compute base de-aged priority: remove Age accumulated between eligible and start
    # For jobs without priority (e.g. pending-cancelled with priority==0), use median by account_class
    cls_med_prio = {}
    for c in range(7):
        m = (acct_cls == c) & (prio_raw > 0)
        cls_med_prio[c] = float(np.median(prio_raw[m])) if m.any() else 0.0
    fallback_prio = np.fromiter((cls_med_prio[int(c)] for c in acct_cls), dtype=np.float64, count=n)
    age_at_start = np.where(
        has_start,
        _AGE_WEIGHT * np.clip((start_ts - eligible_ts) / _MAX_AGE_SEC, 0.0, 1.0),
        0.0,
    )
    base_prio = np.where(prio_raw > 0, np.maximum(prio_raw - age_at_start, 0.0), fallback_prio)

    # --- Select target submission-time jobs inside [month_start_ts, month_end_ts) ---
    in_month = (eligible_ts >= month_start_ts) & (eligible_ts < month_end_ts)
    cand_idx = np.where(in_month)[0]
    # Cap giant array bursts at `burst_cap` random tasks per burst_key; keep 100% of single jobs
    # and all GPU/shard/multi-node non-burst jobs.
    selected_submit_mask = np.zeros(n, dtype=bool)
    sample_weights = np.ones(n, dtype=np.float64)
    if len(cand_idx):
        bk_series = pd.Series(burst_key[cand_idx], index=cand_idx)
        for _bk, grp in bk_series.groupby(bk_series, sort=False):
            idxs = grp.index.to_numpy()
            if len(idxs) <= burst_cap:
                selected_submit_mask[idxs] = True
            else:
                chosen = rng.choice(idxs, size=burst_cap, replace=False)
                selected_submit_mask[chosen] = True
                # Keep burst weight bounded so a 5000-task array doesn't dominate loss
                sample_weights[chosen] = min(len(idxs) / float(burst_cap), 5.0)

    # Sort indices for O(1) amortized pointer sweeps
    elig_order = np.argsort(eligible_ts, kind="mergesort")
    pend_exit_order = np.argsort(pend_exit_ts, kind="mergesort")
    started_indices = np.where(has_start)[0]
    start_order = started_indices[np.argsort(start_ts[started_indices], kind="mergesort")]
    end_order = started_indices[np.argsort(end_ts[started_indices], kind="mergesort")]

    active_pending: set[int] = set()
    active_running: set[int] = set()
    midwait_seen: set[int] = set()

    # Rolling strictly-causal starts deque: entries (start_ts, is_gpu, wbin, is_wn, wait_sec)
    rolling_24h: deque[tuple[int, int, int, int, float]] = deque()

    p_elig = 0
    p_pexit = 0
    p_start = 0
    p_end = 0

    step = 300  # 5-minute ticks
    warmup_start = month_start_ts - 14 * 86400
    tick_start = (warmup_start // step) * step

    # Pre-group selected submission targets by their 5-min floor tick
    sub_targets_by_tick: dict[int, list[int]] = {}
    for idx in np.where(selected_submit_mask)[0]:
        tk = int((eligible_ts[idx] // step) * step)
        sub_targets_by_tick.setdefault(tk, []).append(int(idx))

    # Overlap weight matrix: 3 pools x 6 target_bins x 6 other_bins
    overlap_w = np.ones((3, 6, 6), dtype=np.float64)
    for pl in (POOL_CPU, POOL_GPU, POOL_SHARD):
        for tb in range(6):
            for ob in range(6):
                overlap_w[pl, tb, ob] = bin_overlap_weight(tb, ob, pool=pl)

    out_rows: list[dict] = []
    n_parts = int(part_code.max()) + 1 if n else 1
    n_accts = int(acct_code.max()) + 1 if n else 1

    for T in range(tick_start, month_end_ts, step):
        # 1. Advance pointers up to T (strictly causal: events <= T)
        while p_elig < n and eligible_ts[elig_order[p_elig]] <= T:
            active_pending.add(int(elig_order[p_elig]))
            p_elig += 1
        while p_pexit < n and pend_exit_ts[pend_exit_order[p_pexit]] <= T:
            active_pending.discard(int(pend_exit_order[p_pexit]))
            p_pexit += 1
        while p_start < len(start_order) and start_ts[start_order[p_start]] <= T:
            j = int(start_order[p_start])
            active_running.add(j)
            w = float(max(start_ts[j] - eligible_ts[j], 0))
            rolling_24h.append((int(start_ts[j]), int(is_gpu[j]), int(wbin[j]), int(is_wn[j]), w))
            p_start += 1
        while p_end < len(end_order) and end_ts[end_order[p_end]] <= T:
            active_running.discard(int(end_order[p_end]))
            p_end += 1

        # Evict >24h starts from rolling deque
        cut24 = T - 86400
        while rolling_24h and rolling_24h[0][0] < cut24:
            rolling_24h.popleft()

        if T < month_start_ts:
            continue

        # Collect target jobs at this tick: (job_idx, is_midwait)
        targets: list[tuple[int, bool]] = []
        sub_list = sub_targets_by_tick.get(T)
        if sub_list:
            for j in sub_list:
                targets.append((j, False))

        # Mid-wait snapshots at 00:00, 06:00, 12:00, 18:00 (max 60 pending jobs per tick, unseen)
        if (T % 21600) == 0 and active_pending:
            elig_mid = [
                j for j in active_pending
                if j not in midwait_seen and (T - eligible_ts[j]) >= 300
            ]
            if elig_mid:
                if len(elig_mid) > 60:
                    chosen_mid = rng.choice(elig_mid, size=60, replace=False)
                else:
                    chosen_mid = elig_mid
                for j in chosen_mid:
                    ji = int(j)
                    midwait_seen.add(ji)
                    targets.append((ji, True))

        if not targets:
            continue

        # 2. Vectorized running-pool summary (computed ONCE for this tick)
        r_arr = np.fromiter(active_running, dtype=np.int64, count=len(active_running))
        r_pool_sum: dict[int, dict[str, float]] = {}
        zero_r = {c: 0.0 for c in POOL_RUNNING_FEATURES}
        if len(r_arr):
            r_cpus = cpus[r_arr]
            r_gpus_e = g_equiv[r_arr]
            r_shards = shards[r_arr]
            r_mem = mem_mb[r_arr]
            r_rem_s = np.maximum((start_ts[r_arr] + tl_sec[r_arr]) - T, 60.0)
            r_rem_h = r_rem_s / 3600.0
            r_ch_rem = r_cpus * r_rem_h
            r_gh_rem = r_gpus_e * r_rem_h
            r_pools = pool_id[r_arr]
            r_parts = part_code[r_arr]
            r_accts = acct_code[r_arr]

            # Global & scoped running totals via bincount
            r_tot_j = float(len(r_arr))
            r_tot_c = float(r_cpus.sum())
            r_tot_m = float(r_mem.sum())
            r_tot_ch = float(r_ch_rem.sum())
            r_tot_g = float(r_gpus_e.sum())
            r_tot_gh = float(r_gh_rem.sum())

            r_p_j = np.bincount(r_parts, minlength=n_parts)
            r_p_c = np.bincount(r_parts, weights=r_cpus, minlength=n_parts)
            r_p_m = np.bincount(r_parts, weights=r_mem, minlength=n_parts)
            r_p_ch = np.bincount(r_parts, weights=r_ch_rem, minlength=n_parts)
            r_p_g = np.bincount(r_parts, weights=r_gpus_e, minlength=n_parts)
            r_p_gh = np.bincount(r_parts, weights=r_gh_rem, minlength=n_parts)

            r_a_j = np.bincount(r_accts, minlength=n_accts)
            r_a_c = np.bincount(r_accts, weights=r_cpus, minlength=n_accts)
            r_a_m = np.bincount(r_accts, weights=r_mem, minlength=n_accts)
            r_a_ch = np.bincount(r_accts, weights=r_ch_rem, minlength=n_accts)
            r_a_g = np.bincount(r_accts, weights=r_gpus_e, minlength=n_accts)
            r_a_gh = np.bincount(r_accts, weights=r_gh_rem, minlength=n_accts)

            # (part, acct) running sums via dict for exact scoped features
            r_pa: dict[tuple[int, int], list[float]] = {}
            for ri in range(len(r_arr)):
                k = (int(r_parts[ri]), int(r_accts[ri]))
                acc = r_pa.get(k)
                if acc is None:
                    r_pa[k] = [1.0, r_cpus[ri], r_mem[ri], r_ch_rem[ri], r_gpus_e[ri], r_gh_rem[ri]]
                else:
                    acc[0] += 1.0
                    acc[1] += r_cpus[ri]
                    acc[2] += r_mem[ri]
                    acc[3] += r_ch_rem[ri]
                    acc[4] += r_gpus_e[ri]
                    acc[5] += r_gh_rem[ri]

            for pl in (POOL_CPU, POOL_GPU, POOL_SHARD):
                pm = (r_pools == pl) if pl != POOL_GPU else ((r_pools == POOL_GPU) | (r_pools == POOL_SHARD))
                if not pm.any():
                    r_pool_sum[pl] = dict(zero_r)
                    continue
                pc, pg, psh, prh, prs = r_cpus[pm], r_gpus_e[pm], r_shards[pm], r_rem_h[pm], r_rem_s[pm]
                cap_g = 976.0 if pl == POOL_GPU else (64.0 if pl == POOL_SHARD else 0.0)
                cap_c = 15616.0 if pl == POOL_GPU else (256.0 if pl == POOL_SHARD else 128.0)
                r_pool_sum[pl] = {
                    "r_pool_jobs": float(pm.sum()),
                    "r_pool_cores": float(pc.sum()),
                    "r_pool_gpus": float(pg.sum()),
                    "r_pool_shards": float(psh.sum()),
                    "r_pool_core_hours_rem": float((pc * prh).sum()),
                    "r_pool_gpu_hours_rem": float((pg * prh).sum()),
                    "r_pool_gpu_util": float(pg.sum() / cap_g) if cap_g > 0 else 0.0,
                    "r_pool_cpu_util": float(pc.sum() / cap_c) if cap_c > 0 else 0.0,
                    "r_pool_gpus_free_1h": float(pg[prs <= 3600].sum()),
                    "r_pool_gpus_free_3h": float(pg[prs <= 10800].sum()),
                    "r_pool_gpus_free_12h": float(pg[prs <= 43200].sum()),
                    "r_pool_gpus_free_24h": float(pg[prs <= 86400].sum()),
                    "r_pool_cores_free_1h": float(pc[prs <= 3600].sum()),
                    "r_pool_cores_free_3h": float(pc[prs <= 10800].sum()),
                    "r_pool_cores_free_12h": float(pc[prs <= 43200].sum()),
                    "r_pool_cores_free_24h": float(pc[prs <= 86400].sum()),
                    "r_pool_rem_p10_h": float(np.percentile(prh, 10)),
                    "r_pool_rem_p25_h": float(np.percentile(prh, 25)),
                    "r_pool_rem_p50_h": float(np.percentile(prh, 50)),
                }
        else:
            r_tot_j = r_tot_c = r_tot_m = r_tot_ch = r_tot_g = r_tot_gh = 0.0
            r_p_j = r_p_c = r_p_m = r_p_ch = r_p_g = r_p_gh = None
            r_a_j = r_a_c = r_a_m = r_a_ch = r_a_g = r_a_gh = None
            r_pa = {}
            for pl in (POOL_CPU, POOL_GPU, POOL_SHARD):
                r_pool_sum[pl] = dict(zero_r)

        # 3. Build active_pending sorted ranking ONCE for this tick
        p_arr = np.fromiter(active_pending, dtype=np.int64, count=len(active_pending))
        if len(p_arr):
            if ordering == "priority":
                age_t = _AGE_WEIGHT * np.clip((T - eligible_ts[p_arr]) / _MAX_AGE_SEC, 0.0, 1.0)
                p_rank_key = -(base_prio[p_arr] + age_t)
                ord_p = np.lexsort((job_id[p_arr], eligible_ts[p_arr], p_rank_key))
            else:
                p_rank_key = eligible_ts[p_arr].astype(np.float64)
                ord_p = np.lexsort((job_id[p_arr], eligible_ts[p_arr]))
            p_arr = p_arr[ord_p]
            p_rk_sorted = p_rank_key[ord_p]
            p_elig_sorted = eligible_ts[p_arr]
            p_jid_sorted = job_id[p_arr]

            # Global prefix sums
            p_c = cpus[p_arr]
            p_m = mem_mb[p_arr]
            p_ch = core_h[p_arr]
            p_g = g_equiv[p_arr]
            p_sh = shards[p_arr]
            p_gh = gpu_h[p_arr]
            p_pl = pool_id[p_arr]
            p_wb = wbin[p_arr]
            p_pt = part_code[p_arr]
            p_ac = acct_code[p_arr]

            cs_j = np.arange(len(p_arr) + 1, dtype=np.float64)
            cs_c = np.concatenate(([0.0], np.cumsum(p_c)))
            cs_m = np.concatenate(([0.0], np.cumsum(p_m)))
            cs_ch = np.concatenate(([0.0], np.cumsum(p_ch)))
            cs_g = np.concatenate(([0.0], np.cumsum(p_g)))
            cs_gh = np.concatenate(([0.0], np.cumsum(p_gh)))

            # Per (pool, bin) prefix sums (at most 18 tiny arrays)
            pb_cs: dict[tuple[int, int], tuple[np.ndarray, ...]] = {}
            for pl in (POOL_CPU, POOL_GPU, POOL_SHARD):
                pl_m = (p_pl == pl)
                if not pl_m.any():
                    continue
                for wb in range(6):
                    m = (pl_m & (p_wb == wb)).astype(np.float64)
                    if not m.any():
                        continue
                    pb_cs[(pl, wb)] = (
                        np.concatenate(([0.0], np.cumsum(m))),
                        np.concatenate(([0.0], np.cumsum(p_c * m))),
                        np.concatenate(([0.0], np.cumsum(p_g * m))),
                        np.concatenate(([0.0], np.cumsum(p_sh * m))),
                        np.concatenate(([0.0], np.cumsum(p_gh * m))),
                        np.concatenate(([0.0], np.cumsum(p_ch * m))),
                    )
        else:
            p_rk_sorted = np.empty(0, dtype=np.float64)

        # 4. Build rolling wait lookup dict ONCE for this tick (only if targets exist)
        cut6 = T - 21600
        b6: dict[tuple, list[float]] = {}
        b24: dict[tuple, list[float]] = {}
        for st_ts, ig_s, wb_s, wn_s, w_s in rolling_24h:
            keys = ((ig_s, wb_s, wn_s), (ig_s, wb_s), (ig_s,), ("all",))
            for k in keys:
                b24.setdefault(k, []).append(w_s)
            if st_ts >= cut6:
                for k in keys:
                    b6.setdefault(k, []).append(w_s)

        # 5. Emit one feature row per target job at this tick (naive UTC round-trip)
        T_dt = datetime.fromtimestamp(T, tz=timezone.utc).replace(tzinfo=None)
        T_str = T_dt.strftime("%Y-%m-%d %H:%M:%S")
        hod = T_dt.hour + T_dt.minute / 60.0
        dow = T_dt.weekday()
        h_sin = float(np.sin(2 * np.pi * hod / 24.0))
        h_cos = float(np.cos(2 * np.pi * hod / 24.0))
        d_sin = float(np.sin(2 * np.pi * dow / 7.0))
        d_cos = float(np.cos(2 * np.pi * dow / 7.0))

        for j, is_mid in targets:
            # Determine target label & status
            if has_start[j]:
                if is_mid:
                    wait_s = float(start_ts[j] - T)
                    if wait_s < 0:
                        continue
                else:
                    wait_s = float(max(start_ts[j] - eligible_ts[j], 0))
                lbl_status = "started"
                cens_wait = np.nan
            else:
                wait_s = np.nan
                lbl_status = "censored_cancelled"
                cens_wait = float(max(end_ts[j] - (T if is_mid else eligible_ts[j]), 0))

            # Find rank position `pos` in active_pending (number of jobs strictly ahead)
            if len(p_arr):
                if ordering == "priority":
                    age_j = _AGE_WEIGHT * min(max((T - eligible_ts[j]) / _MAX_AGE_SEC, 0.0), 1.0)
                    rk_j = -(base_prio[j] + age_j)
                    pos = int(np.searchsorted(p_rk_sorted, rk_j, side="left"))
                    # Tie-break within equal rank key by eligible_ts, then job_id
                    while pos < len(p_arr) and p_rk_sorted[pos] == rk_j:
                        if (p_elig_sorted[pos], p_jid_sorted[pos]) < (eligible_ts[j], job_id[j]):
                            pos += 1
                        else:
                            break
                else:
                    pos = int(np.searchsorted(p_rk_sorted, float(eligible_ts[j]), side="left"))
                    while pos < len(p_arr) and p_elig_sorted[pos] == eligible_ts[j] and p_jid_sorted[pos] < job_id[j]:
                        pos += 1

                # Global ahead
                qj, qc, qm, qch, qg, qgh = cs_j[pos], cs_c[pos], cs_m[pos], cs_ch[pos], cs_g[pos], cs_gh[pos]

                # Scoped ahead (slice [:pos] — typically small; fast numpy boolean mask)
                if pos > 0:
                    sl_pt = p_pt[:pos]
                    sl_ac = p_ac[:pos]
                    mp = (sl_pt == part_code[j])
                    ma = (sl_ac == acct_code[j])
                    mpa = mp & ma
                    qp_j = float(mp.sum())
                    qp_c = float(p_c[:pos][mp].sum()) if qp_j else 0.0
                    qp_m = float(p_m[:pos][mp].sum()) if qp_j else 0.0
                    qp_ch = float(p_ch[:pos][mp].sum()) if qp_j else 0.0
                    qp_g = float(p_g[:pos][mp].sum()) if qp_j else 0.0
                    qp_gh = float(p_gh[:pos][mp].sum()) if qp_j else 0.0

                    qa_j = float(ma.sum())
                    qa_c = float(p_c[:pos][ma].sum()) if qa_j else 0.0
                    qa_m = float(p_m[:pos][ma].sum()) if qa_j else 0.0
                    qa_ch = float(p_ch[:pos][ma].sum()) if qa_j else 0.0
                    qa_g = float(p_g[:pos][ma].sum()) if qa_j else 0.0
                    qa_gh = float(p_gh[:pos][ma].sum()) if qa_j else 0.0

                    qpa_j = float(mpa.sum())
                    qpa_c = float(p_c[:pos][mpa].sum()) if qpa_j else 0.0
                    qpa_m = float(p_m[:pos][mpa].sum()) if qpa_j else 0.0
                    qpa_ch = float(p_ch[:pos][mpa].sum()) if qpa_j else 0.0
                    qpa_g = float(p_g[:pos][mpa].sum()) if qpa_j else 0.0
                    qpa_gh = float(p_gh[:pos][mpa].sum()) if qpa_j else 0.0
                else:
                    qp_j = qp_c = qp_m = qp_ch = qp_g = qp_gh = 0.0
                    qa_j = qa_c = qa_m = qa_ch = qa_g = qa_gh = 0.0
                    qpa_j = qpa_c = qpa_m = qpa_ch = qpa_g = qpa_gh = 0.0

                # Pool & nested-bin weighted ahead using O(1) prefix lookups
                pl_j = int(pool_id[j])
                wb_j = int(wbin[j])
                q_pool_j = q_pool_c = q_pool_g = q_pool_sh = q_pool_gh = q_pool_ch = 0.0
                q_cmp_j = q_cmp_g = q_cmp_gh = q_cmp_c = q_cmp_ch = 0.0
                for ob in range(6):
                    tup = pb_cs.get((pl_j, ob))
                    if tup is None:
                        continue
                    bj, bc, bg, bsh, bgh, bch = (
                        tup[0][pos], tup[1][pos], tup[2][pos], tup[3][pos], tup[4][pos], tup[5][pos]
                    )
                    q_pool_j += bj
                    q_pool_c += bc
                    q_pool_g += bg
                    q_pool_sh += bsh
                    q_pool_gh += bgh
                    q_pool_ch += bch
                    w = overlap_w[pl_j, wb_j, ob]
                    if w > 0:
                        q_cmp_j += w * bj
                        q_cmp_g += w * bg
                        q_cmp_gh += w * bgh
                        q_cmp_c += w * bc
                        q_cmp_ch += w * bch
            else:
                qj = qc = qm = qch = qg = qgh = 0.0
                qp_j = qp_c = qp_m = qp_ch = qp_g = qp_gh = 0.0
                qa_j = qa_c = qa_m = qa_ch = qa_g = qa_gh = 0.0
                qpa_j = qpa_c = qpa_m = qpa_ch = qpa_g = qpa_gh = 0.0
                q_pool_j = q_pool_c = q_pool_g = q_pool_sh = q_pool_gh = q_pool_ch = 0.0
                q_cmp_j = q_cmp_g = q_cmp_gh = q_cmp_c = q_cmp_ch = 0.0

            # Scoped running totals
            pt_j = int(part_code[j])
            ac_j = int(acct_code[j])
            if r_p_j is not None:
                rp_j, rp_c, rp_m, rp_ch, rp_g, rp_gh = (
                    float(r_p_j[pt_j]), float(r_p_c[pt_j]), float(r_p_m[pt_j]),
                    float(r_p_ch[pt_j]), float(r_p_g[pt_j]), float(r_p_gh[pt_j]),
                )
                ra_j, ra_c, ra_m, ra_ch, ra_g, ra_gh = (
                    float(r_a_j[ac_j]), float(r_a_c[ac_j]), float(r_a_m[ac_j]),
                    float(r_a_ch[ac_j]), float(r_a_g[ac_j]), float(r_a_gh[ac_j]),
                )
                rpa = r_pa.get((pt_j, ac_j))
                rpa_j, rpa_c, rpa_m, rpa_ch, rpa_g, rpa_gh = tuple(rpa) if rpa else (0.0,) * 6
            else:
                rp_j = rp_c = rp_m = rp_ch = rp_g = rp_gh = 0.0
                ra_j = ra_c = ra_m = ra_ch = ra_g = ra_gh = 0.0
                rpa_j = rpa_c = rpa_m = rpa_ch = rpa_g = rpa_gh = 0.0

            r_pl = r_pool_sum[int(pool_id[j])]
            eg = elig_gpus[j]
            ec = elig_cpus[j]
            en = elig_nodes[j]
            rw = _compute_rolling_stats(b6, b24, int(is_gpu[j]), int(wbin[j]), int(is_wn[j]))

            eval_ts = T if is_mid else int(eligible_ts[j])
            q_age = float(max(eval_ts - submit_ts[j], 0))
            e_age = float(max(eval_ts - eligible_ts[j], 0))

            row = {
                "job_unique_id": int(job_id[j]),
                "account_id": int(acct_id[j]),
                "poll_time": T_str,
                "poll_wait_sec": wait_s,
                "label_status": lbl_status,
                "censored_wait_sec": cens_wait,
                "sample_weight": float(sample_weights[j]) if not is_mid else 1.0,
                "source": "replay_midwait" if is_mid else "replay_submit",
                # Job shape (Tier A)
                "req_cpus": cpus[j],
                "req_mem_total": mem_mb[j],
                "req_mem_per_cpu": mem_mb[j] / cpus[j],
                "alloc_nodes": nodes[j],
                "req_gpus": gpus[j],
                "req_shards": shards[j],
                "req_gpu_equiv": g_equiv[j],
                "gpus_per_node": gpus[j] / nodes[j],
                "cpus_per_node": cpus[j] / nodes[j],
                "mem_per_node": mem_mb[j] / nodes[j],
                "time_limit_sec": tl_sec[j],
                "req_gpu_hours": gpu_h[j],
                "req_core_hours": core_h[j],
                "walltime_bin": float(wbin[j]),
                "pool_id": float(pool_id[j]),
                "is_gpu": float(is_gpu[j]),
                "is_shard": float(1 if shards[j] > 0 else 0),
                "is_whole_node": float(is_wn[j]),
                "is_interac": float(is_interac[j]),
                "is_array_job": float(is_arr[j]),
                "account_class": float(acct_cls[j]),
                "eligible_nodes_in_partition": en,
                "eligible_gpus_in_partition": eg,
                "req_frac_of_elig_gpus": (g_equiv[j] / eg) if eg > 0 else 0.0,
                "req_frac_of_elig_nodes": (nodes[j] / en) if en > 0 else 0.0,
                # Relative time & calendar (Tier A)
                "queue_age_sec": q_age,
                "eligible_age_sec": e_age,
                "uv_hour_sin": h_sin,
                "uv_hour_cos": h_cos,
                "uv_dow_sin": d_sin,
                "uv_dow_cos": d_cos,
                # Account running usage share (zero-PII proxy; user overrides at serve)
                "uv_user_used_cores": ra_c,
                "uv_user_used_gpus": ra_g,
                "uv_user_usage_share": ra_c / max(r_tot_c, 1.0),
                # Optional estimator (NaN in replay; populated in live)
                "slurm_estimate_wait_sec": np.nan,
                "slurm_estimate_log10": np.nan,
                # Nested-partition & pool pending (Tier B)
                "q_pool_jobs_above": q_pool_j,
                "q_pool_cores_above": q_pool_c,
                "q_pool_gpus_above": q_pool_g,
                "q_pool_shards_above": q_pool_sh,
                "q_pool_gpu_hours_above": q_pool_gh,
                "q_pool_core_hours_above": q_pool_ch,
                "q_compat_jobs_above": q_cmp_j,
                "q_compat_gpus_above": q_cmp_g,
                "q_compat_gpu_hours_above": q_cmp_gh,
                "q_compat_cores_above": q_cmp_c,
                "q_compat_core_hours_above": q_cmp_ch,
                "q_compat_gpus_per_elig_gpu": (q_cmp_g / eg) if eg > 0 else 0.0,
                "q_compat_gpu_hours_per_elig_gpu": (q_cmp_gh / eg) if eg > 0 else 0.0,
                "q_compat_core_hours_per_elig_cpu": (q_cmp_ch / ec) if ec > 0 else 0.0,
                # Classic scoped pending & running (Tier B)
                "q_jobs_above": qj, "q_cores_above": qc, "q_mem_above": qm,
                "q_core_hours_above": qch, "q_gpus_above": qg, "q_gpu_hours_above": qgh,
                "q_p_jobs_above": qp_j, "q_p_cores_above": qp_c, "q_p_mem_above": qp_m,
                "q_p_core_hours_above": qp_ch, "q_p_gpus_above": qp_g, "q_p_gpu_hours_above": qp_gh,
                "q_a_jobs_above": qa_j, "q_a_cores_above": qa_c, "q_a_mem_above": qa_m,
                "q_a_core_hours_above": qa_ch, "q_a_gpus_above": qa_g, "q_a_gpu_hours_above": qa_gh,
                "q_p_a_jobs_above": qpa_j, "q_p_a_cores_above": qpa_c, "q_p_a_mem_above": qpa_m,
                "q_p_a_core_hours_above": qpa_ch, "q_p_a_gpus_above": qpa_g, "q_p_a_gpu_hours_above": qpa_gh,
                "r_jobs_above": r_tot_j, "r_cores_above": r_tot_c, "r_mem_above": r_tot_m,
                "r_core_hours_above": r_tot_ch, "r_gpus_above": r_tot_g, "r_gpu_hours_above": r_tot_gh,
                "r_p_jobs_above": rp_j, "r_p_cores_above": rp_c, "r_p_mem_above": rp_m,
                "r_p_core_hours_above": rp_ch, "r_p_gpus_above": rp_g, "r_p_gpu_hours_above": rp_gh,
                "r_a_jobs_above": ra_j, "r_a_cores_above": ra_c, "r_a_mem_above": ra_m,
                "r_a_core_hours_above": ra_ch, "r_a_gpus_above": ra_g, "r_a_gpu_hours_above": ra_gh,
                "r_p_a_jobs_above": rpa_j, "r_p_a_cores_above": rpa_c, "r_p_a_mem_above": rpa_m,
                "r_p_a_core_hours_above": rpa_ch, "r_p_a_gpus_above": rpa_g, "r_p_a_gpu_hours_above": rpa_gh,
                # Rolling causal wait stats (Tier B)
                "roll_wait_6h_p50_log10": rw[0],
                "roll_wait_6h_p75_log10": rw[1],
                "roll_wait_6h_n": rw[2],
                "roll_wait_24h_p50_log10": rw[3],
                "roll_wait_24h_p75_log10": rw[4],
                "roll_wait_24h_n": rw[5],
                "roll_wait_24h_pct_instant": rw[6],
                "roll_wait_24h_pct_gt2h": rw[7],
            }
            row.update(r_pl)
            out_rows.append(row)

    out_df = pd.DataFrame(out_rows)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp_path = out_path + ".tmp.gz"
    out_df.to_csv(tmp_path, index=False, compression="gzip")
    os.replace(tmp_path, out_path)
    return month_label, len(out_df), f"{time.time() - t0:.1f}s"


def build_replay(
    ordering: str = "priority",
    burst_cap: int = 5,
    workers: int = 4,
    history_df: pd.DataFrame | None = None,
) -> int:
    """Build monthly submission-time + mid-wait replay datasets from history.csv.

    Parallelizes across calendar months using `workers` processes.
    Returns total rows written.
    """
    df = prepare_all_jobs(history_df if history_df is not None else load_history())
    out_dir = os.path.join(data_dir(), CLUSTER, "replay")
    os.makedirs(out_dir, exist_ok=True)

    # Determine full calendar months covered (skip sparse pre-window tail)
    min_dt = pd.to_datetime(int(np.percentile(df["eligible_ts"], 0.1)), unit="s").normalize()
    max_dt = pd.to_datetime(int(df["eligible_ts"].max()), unit="s").normalize() + timedelta(days=1)

    month_edges = pd.date_range(min_dt.replace(day=1), max_dt + timedelta(days=31), freq="MS")
    tasks = []
    for i in range(len(month_edges) - 1):
        ms = int(month_edges[i].timestamp())
        me = int(min(month_edges[i + 1].timestamp(), max_dt.timestamp()))
        if me <= ms:
            continue
        label = month_edges[i].strftime("%Y-%m")
        # Slice jobs that could be active during [ms - 14d, me)
        warm = ms - 14 * 86400
        m_mask = (df["eligible_ts"] < me) & (
            (df["end_ts"] >= warm) | ((df["start_ts"] <= 0) & (df["eligible_ts"] >= warm))
        )
        sub = df.loc[m_mask].reset_index(drop=True)
        in_m = ((sub["eligible_ts"] >= ms) & (sub["eligible_ts"] < me)).sum()
        if in_m < 100:
            continue
        out_path = os.path.join(out_dir, f"replay_{CLUSTER}_{label}.csv.gz")
        tasks.append((label, ms, me, sub, ordering, out_path, burst_cap, 42 + i))

    print(f"[replay] {len(tasks)} months, ordering={ordering}, burst_cap={burst_cap}, workers={workers}", flush=True)
    total_rows = 0
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            for label, n_rows, elapsed in pool.map(_replay_month_worker, tasks):
                total_rows += n_rows
                print(f"[replay] {label}: {n_rows:,} rows ({elapsed})", flush=True)
    else:
        for task in tasks:
            label, n_rows, elapsed = _replay_month_worker(task)
            total_rows += n_rows
            print(f"[replay] {label}: {n_rows:,} rows ({elapsed})", flush=True)

    print(f"[replay] done: {total_rows:,} total rows -> {out_dir}")
    return total_rows


# ---------------------------------------------------------------------------
# Legacy noon-only builder (kept for backward compatibility)
# ---------------------------------------------------------------------------

def prepare(history: pd.DataFrame) -> pd.DataFrame:
    """Legacy preparation helper (started jobs only)."""
    df = prepare_all_jobs(history)
    df = df[df["start_ts"] > 0].copy()
    df["submit"] = pd.to_datetime(df["submit_ts"], unit="s")
    df["eligible"] = pd.to_datetime(df["eligible_ts"], unit="s")
    df["start"] = pd.to_datetime(df["start_ts"], unit="s")
    df["end"] = pd.to_datetime(df["end_ts"], unit="s")
    df["account"] = df["account_id"].astype(str)
    return df


def build_snapshots(ordering: str = "fifo", hour: int = 12) -> int:
    """Legacy noon-only snapshot builder (updated with req_gpus & job_shape)."""
    df = prepare(load_history())
    out_dir = os.path.join(data_dir(), CLUSTER, "snapshots")
    os.makedirs(out_dir, exist_ok=True)
    days = pd.date_range(
        df["submit"].min().normalize() + timedelta(days=1),
        datetime.now() - timedelta(days=1),
        freq="D",
    )
    seen: set[int] = set()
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
        shape = job_shape_frame(pending)
        base = pd.DataFrame(index=pending.index)
        base["job_unique_id"] = pending["job_id"].astype(np.int64)
        base["account_id"] = pending["account_id"]
        base["partition"] = pending["partition"]
        base["poll_time"] = T.strftime("%Y-%m-%d %H:%M:%S")
        base["poll_wait_sec"] = (pending["start"] - T).dt.total_seconds()
        base["queue_age_sec"] = (pd.Timestamp(T) - pending["submit"]).dt.total_seconds().clip(lower=0.0)
        base["eligible_age_sec"] = (pd.Timestamp(T) - pending["eligible"]).dt.total_seconds().clip(lower=0.0)
        base["label_status"] = "started"
        base["source"] = "reconstructed"
        for col in SSHARE_COLUMNS:
            base[col] = np.nan
        snap = pd.concat([base, shape, feats], axis=1)
        snap = snap.loc[:, ~snap.columns.duplicated()]
        path = os.path.join(out_dir, f"jobs_{CLUSTER}_{T:%Y-%m-%d}.csv")
        snap.to_csv(path, index=False)
        seen.update(pending["job_id"].astype(np.int64).tolist())
        n_written += 1
    print(f"[done] {n_written} snapshots in {out_dir}")
    return n_written
