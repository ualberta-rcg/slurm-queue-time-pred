"""Thin Thanos/Prometheus query layer for Vulcan cluster metrics.

Metrics arrive per-controller instance (vulcan1/2/3... mirror the same
state); we aggregate with max() across instances for gauges. PII note:
account-labelled metrics (slurm_account_*) are hashed by the caller before
storage; this module never writes anything.
"""

from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta

import pandas as pd

THANOS_URL = os.environ.get(
    "SLURMQP_THANOS_URL",
    "https://thanos-query.vulcan.alliancecan.ca/api/v1/query",
)
THANOS_RANGE_URL = THANOS_URL.rsplit("/", 1)[0] + "/query_range"

# Cluster-level gauges used as model features (measured context).
CLUSTER_METRICS = [
    "slurm_cpus_alloc", "slurm_cpus_idle", "slurm_cpus_total",
    "slurm_gpus_alloc", "slurm_gpus_idle", "slurm_gpus_total",
    "slurm_nodes_alloc", "slurm_nodes_mix", "slurm_nodes_idle",
    "slurm_nodes_drain", "slurm_nodes_down",
    "slurm_queue_pending", "slurm_queue_running",
    "slurm_scheduler_cycle_per_minute",
    # NOTE: slurm_scheduler_queue_size and backfill_last_queue_length are
    # dead on Vulcan (always 0 in the audit) — excluded.
]

# Per-account fairshare gauges (carry `account` label; caller hashes).
ACCOUNT_METRICS = ["slurm_account_levelfs", "slurm_account_normusage"]


def _get(params: dict, range_query: bool = False, timeout: float = 25.0) -> dict:
    base = THANOS_RANGE_URL if range_query else THANOS_URL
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


def _selector(metric: str, labels: dict) -> str:
    if not labels:
        return metric
    inner = ",".join(f'{k}="{v}"' for k, v in labels.items())
    return f"{metric}{{{inner}}}"


def instant(metric: str, at: datetime | None = None, **labels) -> float | None:
    """Instant value of a gauge, max() across mirrored instances."""
    params = {"query": f"max({_selector(metric, labels)})"}
    if at is not None:
        params["time"] = int(at.timestamp())
    data = _get(params)
    result = data.get("data", {}).get("result", [])
    return float(result[0]["value"][1]) if result else None


def query_range(metric: str, start: datetime, end: datetime,
                step: str = "1h", **labels) -> pd.Series:
    """Hourly series of a gauge, max() across instances; empty if no data."""
    data = _get({
        "query": f"max({_selector(metric, labels)})",
        "start": int(start.timestamp()),
        "end": int(end.timestamp()),
        "step": step,
    }, range_query=True)
    result = data.get("data", {}).get("result", [])
    vals = None
    for entry in result:  # matrix entries normally; be tolerant
        if "values" in entry:
            vals = entry["values"]
            break
        if "value" in entry:
            vals = [entry["value"]]
            break
    if not vals:
        return pd.Series(dtype=float)
    idx = pd.to_datetime([v[0] for v in vals], unit="s")
    return pd.Series([float(v[1]) for v in vals], index=idx)


def series_at(metric: str, times: list[datetime], **labels) -> list[float | None]:
    """Value of a gauge at each of the given times (nearest <= 2h before)."""
    if not times:
        return []
    start = min(times) - timedelta(hours=2)
    end = max(times) + timedelta(hours=1)
    s = query_range(metric, start, end, step="1h", **labels)
    if s.empty:
        return [None] * len(times)
    out = []
    for t in times:
        eligible = s[s.index <= pd.Timestamp(t)]
        recent = eligible[eligible.index >= pd.Timestamp(t) - timedelta(hours=2)]
        out.append(float(recent.iloc[-1]) if len(recent) else None)
    return out


def query_range_raw(metric: str, start: datetime, end: datetime,
                    step: str = "1h", label_key: str = "account",
                    timeout: float = 120.0) -> pd.DataFrame:
    """All labelled series of a metric, max() across mirrored instances.

    Returns a DataFrame indexed by timestamp with one column per label
    value (e.g. per account). Raw label values — caller must hash before
    persisting anything.
    """
    data = _get({
        "query": metric,
        "start": int(start.timestamp()),
        "end": int(end.timestamp()),
        "step": step,
    }, range_query=True, timeout=timeout)
    result = data.get("data", {}).get("result", [])
    if not result:
        return pd.DataFrame()
    frames = {}
    for series in result:
        label = series["metric"].get(label_key)
        if label is None:
            continue
        idx = pd.to_datetime([v[0] for v in series["values"]], unit="s")
        s = pd.Series([float(v[1]) for v in series["values"]], index=idx)
        # max across mirrored controller instances
        frames[label] = pd.concat([frames[label], s]).groupby(level=0).max() \
            if label in frames else s
    if not frames:
        return pd.DataFrame()
    wide = pd.DataFrame(frames)
    wide.index = wide.index.floor("h")
    return wide.groupby(level=0).max()


def audit(offsets_days=(1, 7, 30, 90, 180)) -> pd.DataFrame:
    """Data-presence/sanity audit across metrics and lookbacks."""
    rows = []
    now = datetime.now()
    for metric in CLUSTER_METRICS + ACCOUNT_METRICS:
        row: dict = {"metric": metric}
        for d in offsets_days:
            row[f"d{d}"] = instant(metric, at=now - timedelta(days=d))
        row["now"] = instant(metric)
        rows.append(row)
    return pd.DataFrame(rows).set_index("metric")
