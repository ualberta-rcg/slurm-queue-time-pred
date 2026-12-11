"""Pure parsers for Slurm text output (sacct / squeue fields).

No I/O here — everything is testable on fixture strings.
"""

from __future__ import annotations

import re
from datetime import datetime

_SLURM_DT_FORMATS = ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S")


def parse_slurm_dt(value: str | None) -> datetime | None:
    """Parse sacct/squeue timestamps ('2021-05-02T00:35:21'). None for empty/Unknown."""
    if value is None:
        return None
    value = value.strip()
    if value in ("", "Unknown", "N/A", "None", "INVALID"):
        return None
    for fmt in _SLURM_DT_FORMATS:
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    return None


_MEM_RE = re.compile(r"^\s*([\d.]+)\s*([KMGTP]?)([cn]?)\s*$", re.I)
_MEM_MULT_MB = {
    "": 1.0 / 1024.0,
    "K": 1.0 / 1024.0,
    "M": 1.0,
    "G": 1024.0,
    "T": 1024.0 * 1024.0,
    "P": 1024.0 * 1024.0 * 1024.0,
}


def parse_mem_mb(value: str | None) -> float:
    """Parse a ReqMem/mem field ('4000M', '384G', '12Gc', '0') to megabytes.

    Ignores trailing 'c'/'n' qualifiers; use ``parse_mem_total_mb`` when
    computing total job memory across CPUs/nodes.
    """
    if not value:
        return 0.0
    m = _MEM_RE.match(value.strip())
    if not m:
        return 0.0
    number, unit, _per = m.groups()
    return float(number) * _MEM_MULT_MB.get(unit.upper() if unit else "", 1.0)


def parse_mem_total_mb(
    req_mem: str | None,
    cpus: float = 1.0,
    nodes: float = 1.0,
    tres: dict[str, float] | None = None,
) -> float:
    """Total job memory in MB: prefer ReqTRES['mem'], else ReqMem with c/n suffix."""
    if tres and tres.get("mem", 0.0) > 0:
        return float(tres["mem"])
    if not req_mem:
        return 0.0
    s = req_mem.strip()
    m = _MEM_RE.match(s)
    if not m:
        return 0.0
    number, unit, per = m.groups()
    base = float(number) * _MEM_MULT_MB.get(unit.upper() if unit else "", 1.0)
    per_l = (per or "").lower()
    if per_l == "c":
        return base * max(float(cpus), 1.0)
    if per_l == "n":
        return base * max(float(nodes), 1.0)
    return base


def parse_timelimit_sec(value: str | None) -> float:
    """Parse a Timelimit/TimeLeft field ('30', '30:00', '27:00:00', '2-12:00:00') to seconds.

    Tolerates special tokens ('UNLIMITED', 'Partition_Limit', 'Unknown',
    'NOT_SET', 'INVALID', 'N/A', etc.) without raising.
    """
    if not value:
        return 0.0
    value = value.strip()
    if value.upper() in ("UNLIMITED", "PARTITION_LIMIT", "UNKNOWN", "NOT_SET", "INVALID", "N/A", "NONE", ""):
        return 0.0
    try:
        days = 0.0
        if "-" in value:
            days_s, _, value = value.partition("-")
            days = float(days_s)
        if not value:
            return max(days * 86400.0, 0.0)
        parts = [float(p) for p in value.split(":")]
        if len(parts) == 1:
            return max(days * 86400.0 + parts[0] * 60.0, 0.0)  # bare number = minutes
        sec = 0.0
        for part in parts:  # [m:s] or [h:m:s]
            sec = sec * 60.0 + part
        return max(days * 86400.0 + sec, 0.0)
    except ValueError:
        return 0.0


def parse_tres(value: str | None) -> dict[str, float]:
    """Parse a ReqTRES / tres-alloc string without GPU or shard double-counting.

    Slurm ReqTRES emits BOTH aggregate and typed keys, e.g.:
      'billing=1297,cpu=8,gres/gpu:l40s=4,gres/gpu=4,mem=64G,node=1'
      'billing=320,cpu=2,gres/shard:l40s=2,gres/shard=2,mem=16G,node=1'

    Prefer the exact aggregate key ('gres/gpu', 'gres/shard') when present;
    otherwise sum typed subtypes ('gres/gpu:*', 'gres/shard:*').
    """
    tres: dict[str, float] = {}
    if not value or value.strip() in ("", "Unknown", "N/A", "(null)"):
        return tres

    gpu_exact: float | None = None
    gpu_subtypes = 0.0
    shard_exact: float | None = None
    shard_subtypes = 0.0

    for item in value.split(","):
        item = item.strip()
        if "=" not in item:
            continue
        key, _, raw = item.partition("=")
        key = key.strip().lower()
        if key == "gres/gpu":
            gpu_exact = _tres_number(raw)
        elif key.startswith("gres/gpu:"):
            gpu_subtypes += _tres_number(raw)
        elif key == "gres/shard":
            shard_exact = _tres_number(raw)
        elif key.startswith("gres/shard:"):
            shard_subtypes += _tres_number(raw)
        elif key == "mem":
            tres["mem"] = parse_mem_mb(raw)
        else:
            tres[key] = _tres_number(raw)

    gpus = gpu_exact if gpu_exact is not None else gpu_subtypes
    shards = shard_exact if shard_exact is not None else shard_subtypes
    if gpus > 0:
        tres["gres/gpu"] = gpus
    if shards > 0:
        tres["gres/shard"] = shards
    return tres


def parse_squeue_tres(
    tres_alloc: str | None = None,
    tres_per_node: str | None = None,
    tres_per_job: str | None = None,
    tres_per_task: str | None = None,
    nodes: float = 1.0,
    cpus: float = 1.0,
) -> tuple[float, float]:
    """Return total (gpus, shards) for a job from squeue -O TRES fields.

    Handles both running jobs (tres-alloc populated) and pending jobs
    (tres-per-node / tres-per-job / tres-per-task populated, e.g.
    'gres/gpu:l40s:4' or 'gres:gpu:l40s:4' or 'gres/shard:l40s:2').
    """
    n_nodes = max(float(nodes), 1.0)
    t_alloc = parse_tres(tres_alloc)
    if t_alloc.get("gres/gpu", 0.0) > 0 or t_alloc.get("gres/shard", 0.0) > 0:
        return t_alloc.get("gres/gpu", 0.0), t_alloc.get("gres/shard", 0.0)

    def _count_spec(spec: str | None) -> tuple[float, float]:
        if not spec or spec.strip() in ("", "N/A", "(null)"):
            return 0.0, 0.0
        gpus = 0.0
        shards = 0.0
        for part in spec.split(","):
            part = part.strip().lower()
            if not part:
                continue
            # Handle both '=' ('gres/gpu:l40s=2') and ':' ('gres:gpu:l40s:2' / 'gres/gpu:l40s:2')
            part = part.split("(")[0]
            if "=" in part:
                k, _, v = part.partition("=")
                val = _tres_number(v)
                if k == "gres/gpu" or k.startswith("gres/gpu:") or k.startswith("gpu"):
                    gpus += val
                elif k == "gres/shard" or k.startswith("gres/shard:") or k.startswith("shard"):
                    shards += val
            else:
                toks = part.split(":")
                if toks and toks[-1].replace(".", "", 1).isdigit():
                    val = float(toks[-1])
                    head = ":".join(toks[:-1])
                    if "gpu" in head:
                        gpus += val
                    elif "shard" in head:
                        shards += val
        return gpus, shards

    g_node, s_node = _count_spec(tres_per_node)
    g_job, s_job = _count_spec(tres_per_job)
    g_task, s_task = _count_spec(tres_per_task)

    gpus = g_job if g_job > 0 else (g_node * n_nodes if g_node > 0 else g_task)
    shards = s_job if s_job > 0 else (s_node * n_nodes if s_node > 0 else s_task)
    return gpus, shards


def _tres_number(raw: str) -> float:
    raw = raw.strip()
    try:
        return float(raw)
    except ValueError:
        return parse_mem_mb(raw)


def tres_gpus(tres: dict[str, float]) -> float:
    return tres.get("gres/gpu", 0.0)


def tres_shards(tres: dict[str, float]) -> float:
    return tres.get("gres/shard", 0.0)


def reason_code(reason: str | None) -> str:
    """Truncate a squeue/sacct Reason to its code — the text after '(' can embed names."""
    if not reason:
        return ""
    return reason.split("(", 1)[0].strip()


# Ordinal account class codes (derived from plaintext account prefix in memory,
# never storing the account name itself).
ACCOUNT_CLASS_MAP = {
    "def": 0,
    "aip": 1,
    "rrg": 2,
    "rpp": 3,
    "ctb": 4,
    "cc-debug": 5,
    "other": 6,
}


def account_class_code(account: str | None) -> int:
    """Map an Alliance account name prefix ('aip-...', 'def-...', 'rrg-...') to an int."""
    if not account:
        return ACCOUNT_CLASS_MAP["other"]
    a = account.strip().lower()
    if a == "cc-debug" or a.startswith("cc-debug"):
        return ACCOUNT_CLASS_MAP["cc-debug"]
    prefix = a.split("-", 1)[0]
    return ACCOUNT_CLASS_MAP.get(prefix, ACCOUNT_CLASS_MAP["other"])
