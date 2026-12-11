"""The serving-side feature source: everything a regular user can see.

Architecture rule: predict NEVER depends on Thanos. Every `uv_*` feature is
computable from user-visible Slurm commands (`sinfo`, `scontrol`, `squeue`,
`sshare`, `sbatch --test-only`) or an optional local MOTD cache (`SLURMQP_MOTD_PATH`).
Thanos is used ONLY to backfill these exact same feature names for historical
training data (see `collect/enrich.py`).
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import time
from datetime import datetime

from slurm_queue_time_pred.collect.parsing import parse_slurm_dt

MOTD_CLUSTER_PATH = os.environ.get("SLURMQP_MOTD_PATH", "")

# Default Vulcan Slurm decay parameters (PriorityDecayHalfLife=7d, CalcPeriod=5m)
# matching /cvmfs/soft.computecanada.ca/custom/bin/computecanada/sshare2
_DEFAULT_HALF_LIFE_SEC = 7 * 86400.0
_DEFAULT_CALC_PERIOD_SEC = 300.0


def _run(cmd: list[str], timeout: float = 30.0) -> str:
    return subprocess.run(
        cmd, capture_output=True, text=True, timeout=timeout, check=True
    ).stdout


def _asymptotical_raw_usage(
    half_life_sec: float = _DEFAULT_HALF_LIFE_SEC,
    calc_period_sec: float = _DEFAULT_CALC_PERIOD_SEC,
) -> float:
    """Exact sshare2 denominator: RawUsage of 1 unit used continuously forever."""
    decay_factor = 0.5 ** (calc_period_sec / half_life_sec)
    return calc_period_sec / (1.0 - decay_factor)


def compute_sshare2_metrics(
    raw_shares: float,
    raw_usage: float,
    raw_usage_factor: float | None = None,
    billing_factor: float = 1.0,
) -> tuple[float, float]:
    """Compute sshare2's (Scaled_LevelFS, PercentUse) from RawShares & RawUsage."""
    factor = raw_usage_factor or _asymptotical_raw_usage()
    recent_usage = max(float(raw_usage), 1.0) * billing_factor / factor
    rs = float(raw_shares)
    if rs <= 1.0:
        percent_use = float("nan")
        scaled_levelfs = rs / recent_usage if recent_usage > 0 else float("nan")
    else:
        percent_use = (recent_usage / rs) * 100.0
        scaled_levelfs = rs / recent_usage if recent_usage > 0 else rs * factor
    return scaled_levelfs, percent_use


def _gres_gpus(raw: str | None) -> float:
    """'gpu:l40s:4(S:0-1)' -> 4.0 (any gpu gres type; ignores shards)."""
    if not raw or raw in ("", "(null)"):
        return 0.0
    total = 0.0
    for part in raw.split(","):
        bits = part.strip().split("(")[0].split(":")
        if bits and bits[0] == "gpu" and bits[-1].isdigit():
            total += float(bits[-1])
    return total


def _read_motd_cluster(max_age_sec: float = 900.0) -> dict[str, float] | None:
    """Fast-path: read SLURMQP_MOTD_PATH cluster cache if present and fresh (<15m)."""
    if not MOTD_CLUSTER_PATH or not os.path.isfile(MOTD_CLUSTER_PATH):
        return None
    try:
        kv: dict[str, float] = {}
        with open(MOTD_CLUSTER_PATH) as fh:
            for ln in fh:
                if "=" in ln:
                    k, v = ln.strip().split("=", 1)
                    kv[k.strip()] = float(v.strip())
        baked = kv.get("baked_epoch", 0.0)
        if baked > 0 and (time.time() - baked) <= max_age_sec:
            return kv
    except Exception:
        return None
    return None


def cluster_state() -> dict[str, float]:
    """CPUs / nodes / GPUs from sinfo (deduped by node across partitions)."""
    cpus = {"alloc": 0.0, "idle": 0.0, "other": 0.0, "total": 0.0}
    nodes = {"alloc": 0.0, "mix": 0.0, "idle": 0.0, "drain": 0.0, "down": 0.0, "other": 0.0}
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
        base = state.rstrip("*~#%+-")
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
        elif base in ("down", "fail"):
            nodes["down"] += 1
        else:
            nodes["other"] += 1

    # Prefer accurate GPU alloc/idle from MOTD cache if fresh (since mix nodes
    # have partially allocated GPUs that sinfo -o %t cannot distinguish).
    motd = _read_motd_cluster()
    if motd and motd.get("gpu_total", 0) > 0:
        gpu_total = motd["gpu_total"]
        gpu_alloc = motd["gpu_alloc"]
        gpu_idle = max(gpu_total - gpu_alloc, 0.0)
        gpu_usable = motd.get("gpu_usable", float("nan"))
    else:
        gpu_total = gpus["total"]
        gpu_usable, gpu_alloc = _scontrol_gpu_stats()
        if math.isnan(gpu_alloc):
            gpu_alloc = max(gpu_total - gpus["idle"], 0.0)
        gpu_idle = max(gpu_total - gpu_alloc, 0.0)

    cpu_total = cpus["total"]
    return {
        "uv_cpus_alloc": cpus["alloc"],
        "uv_cpus_idle": cpus["idle"],
        "uv_cpus_total": cpu_total,
        "uv_cpu_util": (cpus["alloc"] / cpu_total) if cpu_total > 0 else 0.0,
        "uv_nodes_alloc": nodes["alloc"],
        "uv_nodes_mix": nodes["mix"],
        "uv_nodes_idle": nodes["idle"],
        "uv_nodes_drain": nodes["drain"],
        "uv_nodes_down": nodes["down"],
        "uv_gpus_total": gpu_total,
        "uv_gpus_idle": gpu_idle,
        "uv_gpus_alloc": gpu_alloc,
        "uv_gpus_usable": gpu_usable,
        "uv_gpu_util": (gpu_alloc / gpu_total) if gpu_total > 0 else 0.0,
    }


def _scontrol_gpu_stats() -> tuple[float, float]:
    """Return (gpus_usable, gpus_alloc) from `scontrol -o show nodes` (vulcan-status heuristic)."""
    usable = 0.0
    total_alloc = 0.0
    try:
        out = _run(["scontrol", "-o", "show", "nodes"], timeout=60.0)
    except Exception:
        return float("nan"), float("nan")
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
        total_alloc += alloc_gpus
        cpu_per = cfg_cpus / cfg_gpus
        mem_per = real_mem / cfg_gpus if real_mem > 0 else 0.0
        free = cfg_gpus - alloc_gpus
        by_cpu = int((cfg_cpus - alloc_cpus) / cpu_per) if cpu_per > 0 else 0
        by_mem = int((real_mem - alloc_mem) / mem_per) if mem_per > 0 else 0
        usable += max(min(free, by_cpu, by_mem), 0)
    return usable, total_alloc


def gpus_usable() -> float:
    """Usable GPUs (MOTD fast path, fallback scontrol)."""
    motd = _read_motd_cluster()
    if motd and "gpu_usable" in motd:
        return float(motd["gpu_usable"])
    u, _ = _scontrol_gpu_stats()
    return u


def queue_state() -> dict[str, float]:
    """Pending/running counts from squeue (or fresh MOTD cache)."""
    counts: dict[str, float] = {}
    try:
        for line in _run(["squeue", "-h", "-o", "%T"]).splitlines():
            s = line.strip()
            if s:
                counts[s] = counts.get(s, 0.0) + 1.0
    except Exception:
        motd = _read_motd_cluster()
        if motd:
            return {
                "uv_queue_pending": float(motd.get("queue_pd", 0.0)),
                "uv_queue_running": float(motd.get("queue_r", 0.0)),
                "uv_queue_suspended": 0.0,
            }
    return {
        "uv_queue_pending": counts.get("PENDING", 0.0),
        "uv_queue_running": counts.get("RUNNING", 0.0),
        "uv_queue_suspended": counts.get("SUSPENDED", 0.0),
    }


def _safe_float(val: str) -> float:
    val = (val or "").strip()
    if not val:
        return float("nan")
    try:
        f = float(val)
        return f
    except ValueError:
        return float("nan")


def sshare_long_tables() -> tuple[dict[str, dict[str, float]], dict[tuple[str, str], dict[str, float]]]:
    """Parse `sshare -l --parsable2` (account rows + invoking user only — NEVER `-a`!).

    Without `-a`, Slurm returns account-level rows (User == "") plus ONLY the
    invoking user's own rows — zero enumeration of other researchers' usernames.
    """
    acct_table: dict[str, dict[str, float]] = {}
    user_table: dict[tuple[str, str], dict[str, float]] = {}
    try:
        out = _run(
            [
                "sshare", "-l", "--parsable2", "--noheader",
                "-o", "Account,User,RawShares,NormShares,RawUsage,NormUsage,EffectvUsage,FairShare,LevelFS",
            ],
            timeout=30.0,
        )
    except Exception:
        return acct_table, user_table

    raw_usage_factor = _asymptotical_raw_usage()
    for line in out.splitlines():
        parts = line.split("|")
        if len(parts) < 9:
            continue
        account = parts[0].strip()
        user = parts[1].strip()
        if not account or account == "root":
            continue
        raw_shares = _safe_float(parts[2])
        norm_shares = _safe_float(parts[3])
        raw_usage = _safe_float(parts[4])
        norm_usage = _safe_float(parts[5])
        eff_usage = _safe_float(parts[6])
        fairshare = _safe_float(parts[7])
        level_fs = _safe_float(parts[8])

        if user == "":
            # Clip inf LevelFS (zero recent usage) to 1e4 for finite ML features
            lfs_finite = 1e4 if math.isinf(level_fs) else level_fs
            log_lfs = (
                math.log10(min(max(lfs_finite, 1e-4), 1e4))
                if not math.isnan(lfs_finite)
                else float("nan")
            )
            scaled_lfs, pct_use = (
                compute_sshare2_metrics(raw_shares, raw_usage, raw_usage_factor)
                if not (math.isnan(raw_shares) or math.isnan(raw_usage))
                else (float("nan"), float("nan"))
            )
            if math.isinf(scaled_lfs):
                scaled_lfs = 1e4
            acct_table[account] = {
                "uv_account_levelfs": lfs_finite,
                "uv_account_log_levelfs": log_lfs,
                "uv_account_normshares": norm_shares,
                "uv_account_normusage": norm_usage,
                "uv_account_scaled_levelfs": scaled_lfs,
                "uv_account_percent_use": pct_use,
            }
        else:
            user_table[(account, user)] = {
                "uv_user_fairshare": fairshare,
                "uv_user_effectvusage": eff_usage,
                "uv_user_rawusage": raw_usage,
            }
    return acct_table, user_table


def user_and_account_fairshare(user: str | None, account: str | None) -> dict[str, float]:
    """Fetch fairshare features for (user, account) using user-visible `sshare -l`."""
    defaults = {
        "uv_account_levelfs": float("nan"),
        "uv_account_log_levelfs": float("nan"),
        "uv_account_normshares": float("nan"),
        "uv_account_normusage": float("nan"),
        "uv_account_scaled_levelfs": float("nan"),
        "uv_account_percent_use": float("nan"),
        "uv_user_fairshare": float("nan"),
    }
    acct_table, user_table = sshare_long_tables()
    if account and account in acct_table:
        defaults.update(acct_table[account])
    if user:
        u_row = user_table.get((account or "", user))
        if u_row is None:
            for (_a, u), r in user_table.items():
                if u == user and not math.isnan(r.get("uv_user_fairshare", float("nan"))):
                    u_row = r
                    break
        if u_row:
            defaults["uv_user_fairshare"] = u_row["uv_user_fairshare"]
    return defaults


def user_running_usage(user: str | None = None) -> dict[str, dict[str, float]]:
    """Running core/GPU usage for ONE invoking user via `squeue -u` (never enumerates others)."""
    target_user = user or os.environ.get("USER")
    if not target_user:
        return {}
    usage: dict[str, dict[str, float]] = {}
    cmd = ["squeue", "-h", "-u", target_user, "-t", "R", "-o", "%C|%b"]
    try:
        out = _run(cmd, timeout=30.0)
    except Exception:
        return usage
    cores = 0.0
    gpus = 0.0
    for line in out.splitlines():
        parts = line.split("|")
        if not parts:
            continue
        try:
            cores += float(parts[0].strip())
        except ValueError:
            pass
        if len(parts) > 1:
            gpus += _gres_gpus(parts[1].strip())
    usage[target_user] = {"cores": cores, "gpus": gpus}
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


def read_rolling_waits(
    is_gpu: int,
    walltime_bin: int,
    is_whole_node: int,
    data_dir: str | None = None,
    cluster: str | None = None,
    max_age_sec: float = 6 * 3600.0,
) -> dict[str, float]:
    """Read strictly-causal trailing wait stats from hourly-baked rolling_waits.json."""
    empty = {
        "roll_wait_6h_p50_log10": float("nan"),
        "roll_wait_6h_p75_log10": float("nan"),
        "roll_wait_6h_n": float("nan"),
        "roll_wait_24h_p50_log10": float("nan"),
        "roll_wait_24h_p75_log10": float("nan"),
        "roll_wait_24h_n": float("nan"),
        "roll_wait_24h_pct_instant": float("nan"),
        "roll_wait_24h_pct_gt2h": float("nan"),
    }
    ddir = data_dir or os.environ.get("SLURMQP_DATA_DIR", os.path.join(".", "data", "sqtp"))
    cl = cluster or os.environ.get("SLURMQP_CLUSTER") or os.environ.get("CC_CLUSTER", "default")
    path = os.path.join(ddir, cl, "rolling_waits.json")
    if not os.path.isfile(path):
        return empty
    try:
        with open(path) as fh:
            payload = json.load(fh)
        updated = payload.get("updated_epoch", 0.0)
        if updated > 0 and (time.time() - updated) > max_age_sec:
            return empty
        buckets = payload.get("buckets", {})
        # Hierarchical lookup: exact -> (is_gpu, walltime_bin) -> (is_gpu) -> all
        for key in (
            f"{int(is_gpu)}_{int(walltime_bin)}_{int(is_whole_node)}",
            f"{int(is_gpu)}_{int(walltime_bin)}",
            f"{int(is_gpu)}",
            "all",
        ):
            if key in buckets:
                res = dict(empty)
                res.update(buckets[key])
                return res
    except Exception:
        return empty
    return empty


def test_only_probe(spec: list[str], timeout: float = 90.0) -> tuple[float | None, str | None]:
    """Run ONE `sbatch --test-only` call and extract (est_wait_sec, routed_partition).

    Reads BOTH stdout and stderr because Slurm prints routing warnings and
    'Job X to start at ... in partition Y' to stderr.
    """
    try:
        proc = subprocess.run(
            ["sbatch", "--test-only", *spec, "--wrap=true"],
            capture_output=True, text=True, timeout=timeout, check=False,
        )
        out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    except Exception:
        return None, None

    est_wait: float | None = None
    m_est = re.search(r"start at (\S+)", out)
    if m_est:
        est_dt = parse_slurm_dt(m_est.group(1))
        if est_dt is not None:
            est_wait = max((est_dt - datetime.now()).total_seconds(), 0.0)

    m_part = re.search(r"in partition ([\w-]+)", out) or re.search(r"being changed to ([\w-]+)", out)
    routed = m_part.group(1) if m_part else None
    return est_wait, routed


def snapshot(user: str | None = None, account: str | None = None) -> dict[str, float]:
    """The full user-visible serving block (NO Thanos)."""
    out: dict[str, float] = {}
    out.update(cluster_state())
    out.update(queue_state())
    out.update(user_and_account_fairshare(user, account))
    if user:
        ru = user_running_usage(user=user).get(user)
        used_c = ru["cores"] if ru else 0.0
        used_g = ru["gpus"] if ru else 0.0
        out["uv_user_used_cores"] = used_c
        out["uv_user_used_gpus"] = used_g
        out["uv_user_usage_share"] = used_c / max(out.get("uv_cpus_alloc", 1.0), 1.0)
    out.update(time_features(datetime.now()))
    return out
