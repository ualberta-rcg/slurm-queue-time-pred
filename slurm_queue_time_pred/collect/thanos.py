"""Thin Thanos/Prometheus query layer for historical Slurm cluster metrics.

CRITICAL: Federated Thanos endpoints can span multiple HPC clusters. Every
query MUST filter by `cluster="<CLUSTER>"` (from `SLURMQP_CLUSTER` /
`CC_CLUSTER`) so metrics from other clusters never contaminate training data.

Configure via environment variable `SLURMQP_THANOS_URL` (e.g.
`https://thanos.example.org/api/v1/query`). Metrics arrive per-controller
instance; we aggregate with max() across instances for gauges.

PII note: account-labelled metrics (`slurm_account_*`) are hashed by the caller
before storage; this module never writes anything. Thanos is a TRAINING-TIME
historian only — `predict_mvp.py` MUST NOT call this module.
"""

from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta

import pandas as pd

CLUSTER = os.environ.get("SLURMQP_CLUSTER") or os.environ.get("CC_CLUSTER", "default")
THANOS_URL = os.environ.get("SLURMQP_THANOS_URL", "").strip()
THANOS_RANGE_URL = (
    THANOS_URL.rsplit("/", 1)[0] + "/query_range" if THANOS_URL else ""
)

# Cluster-level gauges with direct user-visible serving equivalents.
CLUSTER_METRICS = [
    "slurm_cpus_alloc", "slurm_cpus_idle", "slurm_cpus_total",
    "slurm_gpus_alloc", "slurm_gpus_idle", "slurm_gpus_total",
    "slurm_nodes_alloc", "slurm_nodes_mix", "slurm_nodes_idle",
    "slurm_nodes_drain", "slurm_nodes_down",
    "slurm_queue_pending", "slurm_queue_running",
]

# Per-account fairshare gauges (carry `account` label; caller hashes).
ACCOUNT_METRICS = [
    "slurm_account_levelfs",
    "slurm_account_normshares",
    "slurm_account_normusage",
]


def _get(params: dict, range_query: bool = False, timeout: float = 30.0) -> dict:
    base = THANOS_RANGE_URL if range_query else THANOS_URL
    if not base:
        raise RuntimeError(
            "SLURMQP_THANOS_URL is not set; export it to enable Thanos enrichment."
        )
    url = base + "?" + urllib.parse.urlencode(params)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                return json.load(resp)
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2.0)
    raise RuntimeError("unreachable")


def _selector(metric: str, labels: dict, cluster: str | None = None) -> str:
    merged = {"cluster": cluster or CLUSTER}
    merged.update(labels)
    inner = ",".join(f'{k}="{v}"' for k, v in merged.items())
    return f"{metric}{{{inner}}}"


def instant(
    metric: str,
    at: datetime | None = None,
    cluster: str | None = None,
    **labels,
) -> float | None:
    """Instant value of a gauge on CLUSTER, max() across mirrored instances."""
    params: dict = {"query": f"max({_selector(metric, labels, cluster=cluster)})"}
    if at is not None:
        params["time"] = int(at.timestamp())
    data = _get(params)
    result = data.get("data", {}).get("result", [])
    return float(result[0]["value"][1]) if result else None


def query_range(
    metric: str,
    start: datetime,
    end: datetime,
    step: str = "1h",
    cluster: str | None = None,
    timeout: float = 60.0,
    **labels,
) -> pd.Series:
    """Hourly series of a gauge on CLUSTER, max() across instances."""
    data = _get(
        {
            "query": f"max({_selector(metric, labels, cluster=cluster)})",
            "start": int(start.timestamp()),
            "end": int(end.timestamp()),
            "step": step,
        },
        range_query=True,
        timeout=timeout,
    )
    result = data.get("data", {}).get("result", [])
    vals = None
    for entry in result:
        if "values" in entry:
            vals = entry["values"]
            break
        if "value" in entry:
            vals = [entry["value"]]
            break
    if not vals:
        return pd.Series(dtype=float)
    idx = pd.to_datetime([v[0] for v in vals], unit="s")
    return pd.Series([float(v[1]) for v in vals], index=idx).sort_index()


def query_range_raw(
    metric: str,
    start: datetime,
    end: datetime,
    step: str = "6h",
    label_key: str = "account",
    cluster: str | None = None,
    timeout: float = 120.0,
) -> pd.DataFrame:
    """All labelled series of a metric on CLUSTER, max() across controller instances.

    Returns a DataFrame indexed by timestamp with one column per label value.
    Raw label values — caller MUST hash before persisting anything.
    """
    sel = _selector(metric, {}, cluster=cluster)
    data = _get(
        {
            "query": f"max by ({label_key}) ({sel})",
            "start": int(start.timestamp()),
            "end": int(end.timestamp()),
            "step": step,
        },
        range_query=True,
        timeout=timeout,
    )
    result = data.get("data", {}).get("result", [])
    if not result:
        return pd.DataFrame()
    frames: dict[str, pd.Series] = {}
    for series in result:
        label = series["metric"].get(label_key)
        if label is None:
            continue
        vals = series.get("values") or ([series["value"]] if "value" in series else [])
        if not vals:
            continue
        idx = pd.to_datetime([v[0] for v in vals], unit="s")
        s = pd.Series([float(v[1]) for v in vals], index=idx)
        frames[label] = (
            pd.concat([frames[label], s]).groupby(level=0).max()
            if label in frames
            else s
        )
    if not frames:
        return pd.DataFrame()
    wide = pd.DataFrame(frames).sort_index()
    wide.index = wide.index.floor("h")
    return wide.groupby(level=0).max()


def audit(offsets_days=(1, 7, 30, 90, 180), cluster: str | None = None) -> pd.DataFrame:
    """Data-presence/sanity audit across metrics and lookbacks on CLUSTER."""
    rows = []
    now = datetime.now()
    for metric in CLUSTER_METRICS + ACCOUNT_METRICS:
        row: dict = {"metric": metric}
        for d in offsets_days:
            row[f"d{d}"] = instant(metric, at=now - timedelta(days=d), cluster=cluster)
        row["now"] = instant(metric, cluster=cluster)
        rows.append(row)
    return pd.DataFrame(rows).set_index("metric")
