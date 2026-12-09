"""The serving-side feature source: everything a regular user can see.

Architecture rule: predict NEVER depends on Thanos. Every `uv_*` feature is
computable from user-visible Slurm commands (`sinfo`, `squeue`, `sshare`,
`sbatch --test-only`). Thanos is used only to backfill these same feature
names for historical training data (see collect/enrich.py).

All commands here are light gauges — no slurmdbd history queries.
"""

from __future__ import annotations

import math
import os
import re
import subprocess
from datetime import datetime


def _run(cmd: list[str], timeout: float = 30.0) -> str:
    return subprocess.run(cmd, capture_output=True, text=True,
                          timeout=timeout, check=True).stdout


def _gres_gpus(raw: str | None) -> float:
    """'gpu:l40s:4(S:0-1)' -> 4.0 (any gpu gres type)."""
    if not raw or raw in ("", "(null)"):
        return 0.0
    total = 0.0
    for part in raw.split(","):
        bits = part.strip().split("(")[0].split(":")
        if bits and bits[0] == "gpu" and bits[-1].isdigit():
            total += float(bits[-1])
    return total


def cluster_state() -> dict:
    """CPUs / nodes / GPUs from sinfo (the user-visible cluster state).

    sinfo -N lists one row per node PER PARTITION — dedupe by node name so
    multi-partition nodes are counted once.
    """
    cpus = {"alloc": 0.0, "idle": 0.0, "other": 0.0, "total": 0.0}
    nodes = {"alloc": 0.0, "mix": 0.0, "idle": 0.0, "drain": 0.0, "down": 0.0,
             "other": 0.0}
    gpus = {"total": 0.0, "idle": 0.0}
    seen: set[str] = set()
    out = _run(["sinfo", "-h", "-N", "-o", "%N %t %C %G"])
    for line in out.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        nodename, state, cpu_s = parts[0], parts[1], parts[2]
        gres = parts[3] if len(parts) > 3 else ""
        if nodename in seen:
            continue
        seen.add(nodename)
        base = state.rstrip("*~#%+")
        a, i, o, t = (float(x) for x in cpu_s.split("/"))
        cpus["alloc"] += a
        cpus["idle"] += i
        cpus["other"] += o
        cpus["total"] += t
        g = _gres_gpus(gres)
        gpus["total"] += g
        if base == "idle":
            nodes["idle"] += 1
            gpus["idle"] += g
        elif base == "mix":
            nodes["mix"] += 1
        elif base == "alloc":
            nodes["alloc"] += 1
        elif base in ("drain", "drng"):
            nodes["drain"] += 1
        elif base in ("down", "down*"):
            nodes["down"] += 1
        else:
            nodes["other"] += 1
    return {
        "uv_cpus_alloc": cpus["alloc"], "uv_cpus_idle": cpus["idle"],
        "uv_cpus_total": cpus["total"], "uv_nodes_alloc": nodes["alloc"],
        "uv_nodes_mix": nodes["mix"], "uv_nodes_idle": nodes["idle"],
        "uv_nodes_drain": nodes["drain"], "uv_nodes_down": nodes["down"],
        "uv_gpus_total": gpus["total"], "uv_gpus_idle": gpus["idle"],
        "uv_gpus_alloc": max(gpus["total"] - gpus["idle"], 0.0),
    }


def queue_state() -> dict:
    """Pending/running counts from squeue (all users' states are public)."""
    counts: dict[str, float] = {}
    for line in _run(["squeue", "-h", "-o", "%T"]).splitlines():
        s = line.strip()
        if s:
            counts[s] = counts.get(s, 0.0) + 1.0
    return {
        "uv_queue_pending": counts.get("PENDING", 0.0),
        "uv_queue_running": counts.get("RUNNING", 0.0),
        "uv_queue_suspended": counts.get("SUSPENDED", 0.0),
    }


def sshare_table() -> dict[tuple[str, str], dict[str, float]]:
    """Per (account, user) fairshare from `sshare -a` — one query for all.

    Raw account/user strings are keys; callers hash before persisting.
    """
    table: dict[tuple[str, str], dict[str, float]] = {}
    try:
        out = _run(["sshare", "-a", "--parsable2"])
    except Exception:
        return table
    for line in out.splitlines():
        parts = line.split("|")
        if len(parts) < 7 or parts[0] in ("Account",):
            continue
        account, user = parts[0], parts[1]
        try:
            table[(account, user)] = {
                "rawshares": float(parts[2] or 0),
                "normshares": float(parts[3] or 0),
                "rawusage": float(parts[4] or 0),
                "effectvusage": float(parts[5] or 0),
                "fairshare": float(parts[6]) if parts[6] else float("nan"),
            }
        except ValueError:
            continue
    return table


def user_fairshare(user: str, account: str | None = None) -> dict[str, float]:
    """Fairshare numbers for one user (best match: exact account, else any)."""
    table = sshare_table()
    row = None
    if account:
        row = table.get((account, user))
    if row is None:
        for (acct, usr), r in table.items():
            if usr == user:
                row = r
                break
    if row is None:
        return {"uv_user_fairshare": float("nan"), "uv_user_effectvusage": float("nan"),
                "uv_user_rawusage": float("nan")}
    return {
        "uv_user_fairshare": row["fairshare"],
        "uv_user_effectvusage": row["effectvusage"],
        "uv_user_rawusage": row["rawusage"],
    }


def gpus_usable() -> float:
    """GPUs that could actually host another job (vulcan-status heuristic).

    A free GPU is only usable if its node also has the GPU-proportional
    share of CPU and memory free. Source: `scontrol -o show nodes`
    (user-visible), mirroring vulcan-motd-bake.
    """
    usable = 0.0
    try:
        out = _run(["scontrol", "-o", "show", "nodes"], timeout=90.0)
    except Exception:
        return float("nan")
    for line in out.splitlines():
        cfg_gpus = alloc_gpus = cfg_cpus = alloc_cpus = real_mem = alloc_mem = 0.0
        for tok in line.split():
            if tok.startswith("CfgTRES="):
                m = re.search(r"gres/gpu=(\d+)", tok)
                if m:
                    cfg_gpus = float(m.group(1))
                m = re.search(r"cpu=(\d+)", tok)
                if m:
                    cfg_cpus = float(m.group(1))
            elif tok.startswith("AllocTRES="):
                m = re.search(r"gres/gpu=(\d+)", tok)
                if m:
                    alloc_gpus = float(m.group(1))
                m = re.search(r"cpu=(\d+)", tok)
                if m:
                    alloc_cpus = float(m.group(1))
            elif tok.startswith("RealMemory="):
                real_mem = float(tok.split("=")[1])
            elif tok.startswith("AllocMem="):
                alloc_mem = float(tok.split("=")[1])
        if cfg_gpus <= 0:
            continue
        cpu_per = cfg_cpus / cfg_gpus
        mem_per = real_mem / cfg_gpus if real_mem > 0 else 0.0
        free = cfg_gpus - alloc_gpus
        by_cpu = int((cfg_cpus - alloc_cpus) / cpu_per) if cpu_per > 0 else 0
        by_mem = int((real_mem - alloc_mem) / mem_per) if mem_per > 0 else 0
        usable += max(min(free, by_cpu, by_mem), 0)
    return usable


def user_running_usage() -> dict[str, dict[str, float]]:
    """Per-user running core/GPU usage from squeue (visible to everyone).

    Keys are plaintext usernames — callers hash before persisting.
    """
    usage: dict[str, dict[str, float]] = {}
    try:
        out = _run(["squeue", "-h", "-t", "R", "-o", "%u %C %b"], timeout=60.0)
    except Exception:
        return usage
    for line in out.splitlines():
        parts = line.split(None, 2)
        if len(parts) < 2:
            continue
        user, cpus = parts[0], float(parts[1])
        gres = parts[2] if len(parts) > 2 else ""
        d = usage.setdefault(user, {"cores": 0.0, "gpus": 0.0})
        d["cores"] += cpus
        d["gpus"] += _gres_gpus(gres)
    return usage


def time_features(when: datetime) -> dict[str, float]:
    """Cyclical calendar features — identical at train and serve time."""
    hod = when.hour + when.minute / 60.0
    dow = when.weekday()
    return {
        "uv_hour_sin": math.sin(2 * math.pi * hod / 24.0),
        "uv_hour_cos": math.cos(2 * math.pi * hod / 24.0),
        "uv_dow_sin": math.sin(2 * math.pi * dow / 7.0),
        "uv_dow_cos": math.cos(2 * math.pi * dow / 7.0),
    }


def snapshot(user: str | None = None, account: str | None = None) -> dict:
    """The full user-visible serving block."""
    out: dict = {}
    out.update(cluster_state())
    out.update(queue_state())
    out["uv_gpus_usable"] = gpus_usable()
    if user:
        out.update(user_fairshare(user, account))
        ru = user_running_usage().get(user)
        if ru:
            out["uv_user_used_cores"] = ru["cores"]
            out["uv_user_used_gpus"] = ru["gpus"]
    out.update(time_features(datetime.now()))
    return out


def routed_partition(spec: list[str]) -> str | None:
    """Learn Vulcan's Lua-routed partition for a spec via --test-only output.

    The warning 'The partition you requested (X) is being changed to Y'
    (or sbatch's success line 'in partition Y') tells us the real partition.
    """
    try:
        proc = subprocess.run(
            ["sbatch", "--test-only", *spec, "--wrap=true"],
            capture_output=True, text=True, timeout=150.0, check=True,
        )
        out = proc.stdout + proc.stderr  # sbatch prints info on stderr
    except Exception:
        return None
    m = re.search(r"being changed to ([\w-]+)", out) or re.search(
        r"in partition ([\w-]+)", out)
    return m.group(1) if m else None
