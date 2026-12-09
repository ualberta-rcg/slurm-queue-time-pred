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
    if value in ("", "Unknown", "N/A", "None"):
        return None
    for fmt in _SLURM_DT_FORMATS:
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    return None


_MEM_RE = re.compile(r"^\s*([\d.]+)\s*([KMGTP]?)([cn]?)\s*$", re.I)
_MEM_MULT_MB = {"": 1.0 / 1024.0, "K": 1.0 / 1024.0, "M": 1.0, "G": 1024.0, "T": 1024.0 * 1024.0,
                "P": 1024.0 * 1024.0 * 1024.0}


def parse_mem_mb(value: str | None) -> float:
    """Parse a ReqMem/mem field ('4000M', '384G', '12Gc', '0') to megabytes.

    A trailing 'c' means per-CPU (caller multiplies by cpu count); 'n' per-node.
    """
    if not value:
        return 0.0
    m = _MEM_RE.match(value)
    if not m:
        return 0.0
    number, unit, _per = m.groups()
    return float(number) * _MEM_MULT_MB.get(unit.upper() if unit else "", 1.0)


def parse_timelimit_sec(value: str | None) -> float:
    """Parse a Timelimit field ('30', '30:00', '27:00:00', '2-12:00:00') to seconds."""
    if not value:
        return 0.0
    value = value.strip()
    if value in ("UNLIMITED", "Partition_Limit", "Unknown", "NOT_SET"):
        return 0.0
    days = 0
    if "-" in value:
        days_s, _, value = value.partition("-")
        days = float(days_s)
    if not value:
        return days * 86400.0
    parts = [float(p) for p in value.split(":")]
    if len(parts) == 1:
        return days * 86400.0 + parts[0] * 60.0  # bare number = minutes
    sec = 0.0
    for part in parts:  # [m:s] or [h:m:s]
        sec = sec * 60.0 + part
    return days * 86400.0 + sec


def parse_tres(value: str | None) -> dict[str, float]:
    """Parse a ReqTRES string ('billing=96,cpu=96,mem=384000M,node=2,gres/gpu:l40s=2').

    Keys are lowercased. GPU counts are aggregated under 'gres/gpu'.
    """
    tres: dict[str, float] = {}
    if not value or value in ("Unknown", "N/A"):
        return tres
    for item in value.split(","):
        item = item.strip()
        if "=" not in item:
            continue
        key, _, raw = item.partition("=")
        key = key.strip().lower()
        if key.startswith("gres/gpu"):
            tres["gres/gpu"] = tres.get("gres/gpu", 0.0) + _tres_number(raw)
        elif key == "mem":
            tres["mem"] = parse_mem_mb(raw)
        else:
            tres[key] = _tres_number(raw)
    return tres


def _tres_number(raw: str) -> float:
    raw = raw.strip()
    # Mem-valued TRES can carry a unit suffix; numbers otherwise.
    try:
        return float(raw)
    except ValueError:
        return parse_mem_mb(raw)


def tres_gpus(tres: dict[str, float]) -> float:
    return tres.get("gres/gpu", 0.0)


def reason_code(reason: str | None) -> str:
    """Truncate a squeue/sacct Reason to its code — the text after '(' can embed names."""
    if not reason:
        return ""
    return reason.split("(", 1)[0].strip()
