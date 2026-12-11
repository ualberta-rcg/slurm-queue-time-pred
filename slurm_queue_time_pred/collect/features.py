"""The unified, pure feature engine shared across replay, live capture, and serve.

Every feature emitted here has ONE canonical name and ONE computation path so
training and inference can never drift apart.

Features are explicitly grouped into:
- TIER_A_FEATURES (Privacy-Mode safe, always user-visible):
    job request shape, relative queue age, calendar sin/cos, sshare2/account
    fairshare, user's own running usage, cluster-level state & trends, and
    optional Slurm simulator estimate.
- TIER_B_FEATURES (Queue-visibility features, available when PrivateData=none):
    physical-pool & overlapping-nested-partition queue demand ahead, running
    pool load & remaining-time freeing schedule (backfill physics), account &
    partition scoped aggregates, and strictly-causal rolling recent waits.
- FORBIDDEN_COLUMNS:
    raw Unix timestamps, random hashed IDs (user_id, account_id, job_unique_id),
    ground-truth/leaky columns, and raw strings.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from slurm_queue_time_pred.collect.topology import (
    CPUS_PER_GPU_NODE,
    GPUS_PER_NODE,
    POOL_CPU,
    POOL_GPU,
    POOL_SHARD,
    bin_overlap_weight,
    parse_partition_meta,
)

# ---------------------------------------------------------------------------
# Canonical feature schema (Tier A = Privacy-Mode safe; Tier B = Queue view)
# ---------------------------------------------------------------------------

JOB_SHAPE_FEATURES = [
    "req_cpus",
    "req_mem_total",
    "req_mem_per_cpu",
    "alloc_nodes",
    "req_gpus",
    "req_shards",
    "req_gpu_equiv",
    "gpus_per_node",
    "cpus_per_node",
    "mem_per_node",
    "time_limit_sec",
    "req_gpu_hours",
    "req_core_hours",
    "walltime_bin",
    "pool_id",
    "is_gpu",
    "is_shard",
    "is_whole_node",
    "is_interac",
    "is_array_job",
    "account_class",
    "eligible_nodes_in_partition",
    "eligible_gpus_in_partition",
    "req_frac_of_elig_gpus",
    "req_frac_of_elig_nodes",
]

RELATIVE_TIME_FEATURES = [
    "queue_age_sec",
    "eligible_age_sec",
    "uv_hour_sin",
    "uv_hour_cos",
    "uv_dow_sin",
    "uv_dow_cos",
]

FAIRSHARE_FEATURES = [
    "uv_account_levelfs",
    "uv_account_log_levelfs",
    "uv_account_normshares",
    "uv_account_normusage",
    "uv_account_scaled_levelfs",
    "uv_account_percent_use",
    "uv_user_fairshare",
    "uv_user_used_cores",
    "uv_user_used_gpus",
    "uv_user_usage_share",
]

CLUSTER_STATE_FEATURES = [
    "uv_cpus_alloc",
    "uv_cpus_idle",
    "uv_cpus_total",
    "uv_cpu_util",
    "uv_gpus_alloc",
    "uv_gpus_idle",
    "uv_gpus_total",
    "uv_gpus_usable",
    "uv_gpu_util",
    "uv_nodes_alloc",
    "uv_nodes_mix",
    "uv_nodes_idle",
    "uv_nodes_drain",
    "uv_nodes_down",
    "uv_queue_pending",
    "uv_queue_running",
    "uv_queue_pending_delta_1h",
    "uv_queue_pending_delta_6h",
    "uv_gpus_idle_delta_1h",
    "uv_gpus_idle_delta_6h",
    "uv_cpus_idle_delta_1h",
    "uv_cpus_idle_delta_6h",
]

ESTIMATOR_FEATURES = [
    "slurm_estimate_wait_sec",
    "slurm_estimate_log10",
]

TIER_A_NO_ESTIMATOR = (
    JOB_SHAPE_FEATURES
    + RELATIVE_TIME_FEATURES
    + FAIRSHARE_FEATURES
    + CLUSTER_STATE_FEATURES
)
TIER_A_FEATURES = TIER_A_NO_ESTIMATOR + ESTIMATOR_FEATURES

POOL_QUEUE_FEATURES = [
    "q_pool_jobs_above",
    "q_pool_cores_above",
    "q_pool_gpus_above",
    "q_pool_shards_above",
    "q_pool_gpu_hours_above",
    "q_pool_core_hours_above",
    "q_compat_jobs_above",
    "q_compat_gpus_above",
    "q_compat_gpu_hours_above",
    "q_compat_cores_above",
    "q_compat_core_hours_above",
    "q_compat_gpus_per_elig_gpu",
    "q_compat_gpu_hours_per_elig_gpu",
    "q_compat_core_hours_per_elig_cpu",
]

POOL_RUNNING_FEATURES = [
    "r_pool_jobs",
    "r_pool_cores",
    "r_pool_gpus",
    "r_pool_shards",
    "r_pool_core_hours_rem",
    "r_pool_gpu_hours_rem",
    "r_pool_gpu_util",
    "r_pool_cpu_util",
    "r_pool_gpus_free_1h",
    "r_pool_gpus_free_3h",
    "r_pool_gpus_free_12h",
    "r_pool_gpus_free_24h",
    "r_pool_cores_free_1h",
    "r_pool_cores_free_3h",
    "r_pool_cores_free_12h",
    "r_pool_cores_free_24h",
    "r_pool_rem_p10_h",
    "r_pool_rem_p25_h",
    "r_pool_rem_p50_h",
]

SCOPED_QUEUE_FEATURES = [
    "q_jobs_above",
    "q_cores_above",
    "q_mem_above",
    "q_core_hours_above",
    "q_gpus_above",
    "q_gpu_hours_above",
    "q_p_jobs_above",
    "q_p_cores_above",
    "q_p_mem_above",
    "q_p_core_hours_above",
    "q_p_gpus_above",
    "q_p_gpu_hours_above",
    "q_a_jobs_above",
    "q_a_cores_above",
    "q_a_mem_above",
    "q_a_core_hours_above",
    "q_a_gpus_above",
    "q_a_gpu_hours_above",
    "q_p_a_jobs_above",
    "q_p_a_cores_above",
    "q_p_a_mem_above",
    "q_p_a_core_hours_above",
    "q_p_a_gpus_above",
    "q_p_a_gpu_hours_above",
    "r_jobs_above",
    "r_cores_above",
    "r_mem_above",
    "r_core_hours_above",
    "r_gpus_above",
    "r_gpu_hours_above",
    "r_p_jobs_above",
    "r_p_cores_above",
    "r_p_mem_above",
    "r_p_core_hours_above",
    "r_p_gpus_above",
    "r_p_gpu_hours_above",
    "r_a_jobs_above",
    "r_a_cores_above",
    "r_a_mem_above",
    "r_a_core_hours_above",
    "r_a_gpus_above",
    "r_a_gpu_hours_above",
    "r_p_a_jobs_above",
    "r_p_a_cores_above",
    "r_p_a_mem_above",
    "r_p_a_core_hours_above",
    "r_p_a_gpus_above",
    "r_p_a_gpu_hours_above",
]

ROLLING_WAIT_FEATURES = [
    "roll_wait_6h_p50_log10",
    "roll_wait_6h_p75_log10",
    "roll_wait_6h_n",
    "roll_wait_24h_p50_log10",
    "roll_wait_24h_p75_log10",
    "roll_wait_24h_n",
    "roll_wait_24h_pct_instant",
    "roll_wait_24h_pct_gt2h",
]

TIER_B_FEATURES = (
    POOL_QUEUE_FEATURES
    + POOL_RUNNING_FEATURES
    + SCOPED_QUEUE_FEATURES
    + ROLLING_WAIT_FEATURES
)

ALL_MODEL_FEATURES = TIER_A_FEATURES + TIER_B_FEATURES

# Never allowed as model inputs (raw epoch timestamps, random hashes, leaks).
FORBIDDEN_COLUMNS = {
    "submit_time", "eligible_time", "poll_time", "start_time", "end_time",
    "job_unique_id", "user_id", "account_id", "partition_id_x", "partition_id_y",
    "pending_id", "running_id", "sshare_id", "cluster", "cluster_id", "partition",
    "account", "priority_x", "priority_y", "state", "reason_code", "source",
    "req_tres", "time_limit", "elapsed_sec", "submit_wait", "submit_wait_sec",
    "eligible_wait", "eligible_wait_sec", "run_time", "run_time_sec",
    "poll_wait", "poll_wait_sec", "y", "label_status", "censored_wait_sec",
    "sample_weight", "job_augment_id", "job_summary_id",
}

# Back-compat column lists (kept for existing tests/legacy callers)
Q_COLUMNS = [
    f"q_{prefix}{res}_above"
    for prefix in ("", "p_", "a_", "p_a_")
    for res in ("jobs", "cores", "mem", "core_hours")
] + [
    "q_core_run_hours", "q_p_core_run_hours", "q_a_core_run_hours", "q_p_a_core_run_hours",
    "q_gpus_above", "q_p_gpus_above", "q_a_gpus_above", "q_p_a_gpus_above",
    "q_gpu_hours_above", "q_p_gpu_hours_above", "q_a_gpu_hours_above", "q_p_a_gpu_hours_above",
    "q_gpu_run_hours", "q_p_gpu_run_hours", "q_a_gpu_run_hours", "q_p_a_gpu_run_hours",
]
R_COLUMNS = [
    f"r_{prefix}{res}_above"
    for prefix in ("", "p_", "a_", "p_a_")
    for res in ("jobs", "cores", "mem", "core_hours")
] + [
    "r_gpus_above", "r_p_gpus_above", "r_a_gpus_above", "r_p_a_gpus_above",
    "r_gpu_hours_above", "r_p_gpu_hours_above", "r_a_gpu_hours_above", "r_p_a_gpu_hours_above",
]
PLACEHOLDER_NAN_COLUMNS = [c for c in Q_COLUMNS + R_COLUMNS if "run_hours" in c]
SSHARE_COLUMNS = [
    "raw_share_poll", "norm_share_poll", "raw_use_poll", "effect_use_poll",
    "level_fs_poll", "norm_use_poll", "norm_use_log_poll",
]

# ---------------------------------------------------------------------------
# Job shape features (shared identically across replay, live, serve)
# ---------------------------------------------------------------------------

def job_shape_dict(
    partition: str | None,
    cpus: float,
    mem_mb: float,
    gpus: float,
    shards: float,
    nodes: float,
    timelimit_sec: float,
    is_array_job: int = 0,
    account_class: int = 6,
) -> dict[str, float]:
    """Compute canonical job-shape features for one job."""
    n = max(float(nodes), 1.0)
    c = max(float(cpus), 1.0)
    m = max(float(mem_mb), 0.0)
    g = max(float(gpus), 0.0)
    sh = max(float(shards), 0.0)
    tl = max(float(timelimit_sec), 0.0)
    info = parse_partition_meta(partition, req_gpus=g, req_shards=sh, timelimit_sec=tl)

    g_equiv = g + 0.25 * sh
    g_per_node = g / n
    c_per_node = c / n
    m_per_node = m / n
    is_whole_node = int(
        info.is_bynode
        or n > 1.0
        or g_per_node >= GPUS_PER_NODE
        or c_per_node >= CPUS_PER_GPU_NODE
    )
    elig_g = info.elig_gpus
    elig_n = info.elig_nodes
    return {
        "req_cpus": c,
        "req_mem_total": m,
        "req_mem_per_cpu": m / c,
        "alloc_nodes": n,
        "req_gpus": g,
        "req_shards": sh,
        "req_gpu_equiv": g_equiv,
        "gpus_per_node": g_per_node,
        "cpus_per_node": c_per_node,
        "mem_per_node": m_per_node,
        "time_limit_sec": tl,
        "req_gpu_hours": g_equiv * tl / 3600.0,
        "req_core_hours": c * tl / 3600.0,
        "walltime_bin": float(info.walltime_bin),
        "pool_id": float(info.pool),
        "is_gpu": float(1 if (g > 0 or sh > 0 or info.pool != POOL_CPU) else 0),
        "is_shard": float(1 if sh > 0 else 0),
        "is_whole_node": float(is_whole_node),
        "is_interac": float(info.is_interac),
        "is_array_job": float(int(bool(is_array_job))),
        "account_class": float(account_class),
        "eligible_nodes_in_partition": elig_n,
        "eligible_gpus_in_partition": elig_g,
        "req_frac_of_elig_gpus": (g_equiv / elig_g) if elig_g > 0 else 0.0,
        "req_frac_of_elig_nodes": (n / elig_n) if elig_n > 0 else 0.0,
    }


def job_shape_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Vectorized-ish canonical job-shape DataFrame for a batch of jobs."""
    shards_col = df["shards"] if "shards" in df.columns else pd.Series(0.0, index=df.index)
    nodes_col = df["nodes"] if "nodes" in df.columns else pd.Series(1.0, index=df.index)
    arr_col = df["is_array_job"] if "is_array_job" in df.columns else pd.Series(0, index=df.index)
    ac_col = df["account_class"] if "account_class" in df.columns else pd.Series(6, index=df.index)
    rows = [
        job_shape_dict(p, c, m, g, sh, nd, tl, arr, ac)
        for p, c, m, g, sh, nd, tl, arr, ac in zip(
            df["partition"],
            df["cpus"],
            df["mem_mb"],
            df["gpus"],
            shards_col,
            nodes_col,
            df["timelimit_sec"],
            arr_col,
            ac_col,
        )
    ]
    return pd.DataFrame(rows, index=df.index)


# ---------------------------------------------------------------------------
# Queue + running pool engine (used by live capture, predict, and tests)
# ---------------------------------------------------------------------------

PENDING_VALUE_FNS = {
    "jobs": lambda df: np.ones(len(df)),
    "cores": lambda df: df["cpus"].to_numpy(dtype=float),
    "mem": lambda df: df["mem_mb"].to_numpy(dtype=float),
    "core_hours": lambda df: df["cpus"].to_numpy(dtype=float) * df["timelimit_sec"].to_numpy(dtype=float) / 3600.0,
    "gpus": lambda df: df["gpus"].to_numpy(dtype=float),
    "gpu_hours": lambda df: df["gpus"].to_numpy(dtype=float) * df["timelimit_sec"].to_numpy(dtype=float) / 3600.0,
}

_SCOPES = {
    "": [],
    "p_": ["partition"],
    "a_": ["account"],
    "p_a_": ["partition", "account"],
}


def _remaining_sec(running: pd.DataFrame, T: datetime) -> np.ndarray:
    """Remaining runtime in seconds (uses live `time_left_sec` when valid, else start+timelimit-T).

    Uses a realistic 60-second floor (instead of the old 1-hour floor that
    distorted backfill freeing-time calculations).
    """
    if "time_left_sec" in running.columns:
        tl_left = pd.to_numeric(running["time_left_sec"], errors="coerce").to_numpy(dtype=float)
        if np.isfinite(tl_left).any():
            start = pd.to_datetime(running["start"])
            tl = pd.to_timedelta(running["timelimit_sec"], unit="s")
            est = ((start + tl) - pd.Timestamp(T)).dt.total_seconds().to_numpy(dtype=float)
            rem = np.where(np.isfinite(tl_left) & (tl_left > 0), tl_left, est)
            return np.maximum(np.nan_to_num(rem, nan=60.0), 60.0)
    start = pd.to_datetime(running["start"])
    tl = pd.to_timedelta(running["timelimit_sec"], unit="s")
    remaining = ((start + tl) - pd.Timestamp(T)).dt.total_seconds().to_numpy(dtype=float)
    return np.maximum(np.nan_to_num(remaining, nan=60.0), 60.0)


def _running_value_fns(T: datetime):
    return {
        "jobs": lambda df: np.ones(len(df)),
        "cores": lambda df: df["cpus"].to_numpy(dtype=float),
        "mem": lambda df: df["mem_mb"].to_numpy(dtype=float),
        "core_hours": lambda df: df["cpus"].to_numpy(dtype=float) * _remaining_sec(df, T) / 3600.0,
        "gpus": lambda df: df["gpus"].to_numpy(dtype=float),
        "gpu_hours": lambda df: df["gpus"].to_numpy(dtype=float) * _remaining_sec(df, T) / 3600.0,
    }


def _ensure_pool_cols(df: pd.DataFrame) -> pd.DataFrame:
    if "pool_id" in df.columns and "walltime_bin" in df.columns and "shards" in df.columns:
        return df
    out = df.copy()
    if "shards" not in out.columns:
        out["shards"] = 0.0
    if "pool_id" not in out.columns or "walltime_bin" not in out.columns:
        metas = [
            parse_partition_meta(p, req_gpus=g, req_shards=sh, timelimit_sec=tl)
            for p, g, sh, tl in zip(
                out["partition"], out["gpus"], out["shards"], out["timelimit_sec"]
            )
        ]
        out["pool_id"] = [m.pool for m in metas]
        out["walltime_bin"] = [m.walltime_bin for m in metas]
        out["elig_gpus"] = [m.elig_gpus for m in metas]
        out["elig_cpus"] = [m.elig_cpus for m in metas]
    return out


def compute_pool_running_summary(running: pd.DataFrame, T: datetime) -> dict[int, dict[str, float]]:
    """Compute running pool load + remaining-time freeing schedule per physical pool.

    Returned dict maps `pool_id -> {r_pool_*}`. Computed ONCE per snapshot/tick.
    """
    zero = {c: 0.0 for c in POOL_RUNNING_FEATURES}
    if not len(running):
        return {POOL_CPU: dict(zero), POOL_GPU: dict(zero), POOL_SHARD: dict(zero)}

    r = _ensure_pool_cols(running)
    rem_s = _remaining_sec(r, T)
    rem_h = rem_s / 3600.0
    cpus = r["cpus"].to_numpy(dtype=float)
    gpus = r["gpus"].to_numpy(dtype=float)
    shards = r["shards"].to_numpy(dtype=float)
    pools = r["pool_id"].to_numpy(dtype=int)

    summaries: dict[int, dict[str, float]] = {}
    for pool in (POOL_CPU, POOL_GPU, POOL_SHARD):
        # Shard jobs physically live on GPU nodes too; for GPU pool include shard nodes' load
        mask = (pools == pool) if pool != POOL_GPU else ((pools == POOL_GPU) | (pools == POOL_SHARD))
        if not mask.any():
            summaries[pool] = dict(zero)
            continue
        p_cpus = cpus[mask]
        p_gpus = gpus[mask] + 0.25 * shards[mask]
        p_shards = shards[mask]
        p_rem_h = rem_h[mask]
        p_rem_s = rem_s[mask]

        cap_gpus = 976.0 if pool == POOL_GPU else (64.0 if pool == POOL_SHARD else 0.0)
        cap_cpus = 15616.0 if pool == POOL_GPU else (256.0 if pool == POOL_SHARD else 128.0)

        summaries[pool] = {
            "r_pool_jobs": float(mask.sum()),
            "r_pool_cores": float(p_cpus.sum()),
            "r_pool_gpus": float(p_gpus.sum()),
            "r_pool_shards": float(p_shards.sum()),
            "r_pool_core_hours_rem": float((p_cpus * p_rem_h).sum()),
            "r_pool_gpu_hours_rem": float((p_gpus * p_rem_h).sum()),
            "r_pool_gpu_util": float(p_gpus.sum() / cap_gpus) if cap_gpus > 0 else 0.0,
            "r_pool_cpu_util": float(p_cpus.sum() / cap_cpus) if cap_cpus > 0 else 0.0,
            "r_pool_gpus_free_1h": float(p_gpus[p_rem_s <= 3600].sum()),
            "r_pool_gpus_free_3h": float(p_gpus[p_rem_s <= 3 * 3600].sum()),
            "r_pool_gpus_free_12h": float(p_gpus[p_rem_s <= 12 * 3600].sum()),
            "r_pool_gpus_free_24h": float(p_gpus[p_rem_s <= 24 * 3600].sum()),
            "r_pool_cores_free_1h": float(p_cpus[p_rem_s <= 3600].sum()),
            "r_pool_cores_free_3h": float(p_cpus[p_rem_s <= 3 * 3600].sum()),
            "r_pool_cores_free_12h": float(p_cpus[p_rem_s <= 12 * 3600].sum()),
            "r_pool_cores_free_24h": float(p_cpus[p_rem_s <= 24 * 3600].sum()),
            "r_pool_rem_p10_h": float(np.percentile(p_rem_h, 10)),
            "r_pool_rem_p25_h": float(np.percentile(p_rem_h, 25)),
            "r_pool_rem_p50_h": float(np.percentile(p_rem_h, 50)),
        }
    return summaries


def compute_augmented_features(
    pending: pd.DataFrame,
    running: pd.DataFrame,
    T: datetime,
    ordering: str = "priority",
) -> pd.DataFrame:
    """Return a DataFrame indexed like `pending` with ALL queue + pool features.

    Emits both the classic scoped `q_*`/`r_*` columns (preserving backwards
    compatibility) AND the new nested-partition `q_pool_*`, `q_compat_*`,
    `r_pool_*` columns.
    """
    if not len(pending):
        cols = Q_COLUMNS + R_COLUMNS + POOL_QUEUE_FEATURES + POOL_RUNNING_FEATURES
        return pd.DataFrame(columns=cols, index=pending.index)

    pend = _ensure_pool_cols(pending)
    elig_rank = pd.to_datetime(pend["eligible"]).rank(method="first")
    if ordering == "priority":
        sort_cols, ascending = ["_prio", "_elig", "_job_id"], [False, True, True]
        order_df = pd.DataFrame(
            {
                "_prio": pend["priority"].astype(float),
                "_elig": elig_rank,
                "_job_id": pend["job_id"],
            },
            index=pend.index,
        )
    else:
        sort_cols, ascending = ["_elig", "_job_id"], [True, True]
        order_df = pd.DataFrame({"_elig": elig_rank, "_job_id": pend["job_id"]}, index=pend.index)
    ordered = order_df.sort_values(sort_cols, ascending=ascending, kind="mergesort").index

    out = pd.DataFrame(index=pend.index)
    p_ord = pend.loc[ordered]

    # --- 1. Classic scoped pending ("queued ahead of me") aggregates -------
    vals = pd.DataFrame(index=ordered)
    for res, fn in PENDING_VALUE_FNS.items():
        vals[res] = fn(p_ord)

    for prefix, keys in _SCOPES.items():
        if keys:
            grouped = vals.groupby(
                [p_ord[k].astype(str).to_numpy() for k in keys], sort=False
            )
        else:
            grouped = vals.groupby(np.zeros(len(vals), dtype=int), sort=False)
        ahead = grouped.cumsum() - vals
        for res in PENDING_VALUE_FNS:
            out.loc[ordered, f"q_{prefix}{res}_above"] = ahead[res].to_numpy()

    # --- 2. Physical-pool & nested-partition overlap pending aggregates ----
    p_pools = p_ord["pool_id"].to_numpy(dtype=int)
    p_bins = p_ord["walltime_bin"].to_numpy(dtype=int)
    p_cores = p_ord["cpus"].to_numpy(dtype=float)
    p_gpus = p_ord["gpus"].to_numpy(dtype=float)
    p_shards = p_ord["shards"].to_numpy(dtype=float)
    p_g_equiv = p_gpus + 0.25 * p_shards
    p_tl_h = p_ord["timelimit_sec"].to_numpy(dtype=float) / 3600.0
    p_gh = p_g_equiv * p_tl_h
    p_ch = p_cores * p_tl_h
    n_ord = len(ordered)

    pool_q = {c: np.zeros(n_ord, dtype=float) for c in POOL_QUEUE_FEATURES}

    # For each pool, maintain exclusive prefix sums broken down by walltime_bin (0..5)
    for pool in (POOL_CPU, POOL_GPU, POOL_SHARD):
        pmask = (p_pools == pool)
        if not pmask.any():
            continue
        # Pool-wide exclusive cumsum
        m_f = pmask.astype(float)
        pool_q["q_pool_jobs_above"][pmask] = (np.cumsum(m_f) - m_f)[pmask]
        pool_q["q_pool_cores_above"][pmask] = (np.cumsum(p_cores * m_f) - p_cores * m_f)[pmask]
        pool_q["q_pool_gpus_above"][pmask] = (np.cumsum(p_g_equiv * m_f) - p_g_equiv * m_f)[pmask]
        pool_q["q_pool_shards_above"][pmask] = (np.cumsum(p_shards * m_f) - p_shards * m_f)[pmask]
        pool_q["q_pool_gpu_hours_above"][pmask] = (np.cumsum(p_gh * m_f) - p_gh * m_f)[pmask]
        pool_q["q_pool_core_hours_above"][pmask] = (np.cumsum(p_ch * m_f) - p_ch * m_f)[pmask]

        # Per-bin exclusive cumsums for exact overlap weighting
        bin_jobs = {}
        bin_gpus = {}
        bin_gh = {}
        bin_cores = {}
        bin_ch = {}
        for b in range(6):
            bm = (pmask & (p_bins == b)).astype(float)
            if not bm.any():
                continue
            bin_jobs[b] = np.cumsum(bm) - bm
            bin_gpus[b] = np.cumsum(p_g_equiv * bm) - p_g_equiv * bm
            bin_gh[b] = np.cumsum(p_gh * bm) - p_gh * bm
            bin_cores[b] = np.cumsum(p_cores * bm) - p_cores * bm
            bin_ch[b] = np.cumsum(p_ch * bm) - p_ch * bm

        for tb in range(6):
            tmask = pmask & (p_bins == tb)
            if not tmask.any():
                continue
            c_j = np.zeros(tmask.sum(), dtype=float)
            c_g = np.zeros(tmask.sum(), dtype=float)
            c_gh = np.zeros(tmask.sum(), dtype=float)
            c_c = np.zeros(tmask.sum(), dtype=float)
            c_ch = np.zeros(tmask.sum(), dtype=float)
            for ob in bin_jobs:
                w = bin_overlap_weight(tb, ob, pool=pool)
                if w <= 0:
                    continue
                c_j += w * bin_jobs[ob][tmask]
                c_g += w * bin_gpus[ob][tmask]
                c_gh += w * bin_gh[ob][tmask]
                c_c += w * bin_cores[ob][tmask]
                c_ch += w * bin_ch[ob][tmask]
            pool_q["q_compat_jobs_above"][tmask] = c_j
            pool_q["q_compat_gpus_above"][tmask] = c_g
            pool_q["q_compat_gpu_hours_above"][tmask] = c_gh
            pool_q["q_compat_cores_above"][tmask] = c_c
            pool_q["q_compat_core_hours_above"][tmask] = c_ch

    elig_g = p_ord["elig_gpus"].to_numpy(dtype=float) if "elig_gpus" in p_ord else np.zeros(n_ord)
    elig_c = p_ord["elig_cpus"].to_numpy(dtype=float) if "elig_cpus" in p_ord else np.ones(n_ord)
    pool_q["q_compat_gpus_per_elig_gpu"] = np.divide(
        pool_q["q_compat_gpus_above"], elig_g, out=np.zeros(n_ord), where=elig_g > 0
    )
    pool_q["q_compat_gpu_hours_per_elig_gpu"] = np.divide(
        pool_q["q_compat_gpu_hours_above"], elig_g, out=np.zeros(n_ord), where=elig_g > 0
    )
    pool_q["q_compat_core_hours_per_elig_cpu"] = np.divide(
        pool_q["q_compat_core_hours_above"], elig_c, out=np.zeros(n_ord), where=elig_c > 0
    )

    for col, arr in pool_q.items():
        out.loc[ordered, col] = arr

    # --- 3. Classic scoped running aggregates ------------------------------
    if len(running):
        rvals = pd.DataFrame(index=running.index)
        for res, fn in _running_value_fns(T).items():
            rvals[res] = fn(running)
        for prefix, keys in _SCOPES.items():
            if keys:
                table = rvals.groupby(
                    [running[k].astype(str).to_numpy() for k in keys], sort=False
                ).sum()
                key_tuples = [(ix,) for ix in table.index] if len(keys) == 1 else list(table.index)
                lookup = {k: row for k, row in zip(key_tuples, table.to_dict("records"))}
                pending_keys = list(zip(*[pend[k].astype(str) for k in keys]))
                for res in PENDING_VALUE_FNS:
                    out[f"r_{prefix}{res}_above"] = [
                        lookup.get(k, {}).get(res, 0.0) for k in pending_keys
                    ]
            else:
                totals = rvals.sum()
                for res in PENDING_VALUE_FNS:
                    out[f"r_{prefix}{res}_above"] = float(totals[res])
    else:
        for prefix in _SCOPES:
            for res in PENDING_VALUE_FNS:
                out[f"r_{prefix}{res}_above"] = 0.0

    # --- 4. Physical-pool running summary + freeing schedule ---------------
    pool_run = compute_pool_running_summary(running, T)
    pend_pools = pend["pool_id"].to_numpy(dtype=int)
    for col in POOL_RUNNING_FEATURES:
        out[col] = [pool_run[p][col] for p in pend_pools]

    for col in PLACEHOLDER_NAN_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan

    all_cols = Q_COLUMNS + R_COLUMNS + POOL_QUEUE_FEATURES + POOL_RUNNING_FEATURES
    return out.reindex(columns=all_cols)
