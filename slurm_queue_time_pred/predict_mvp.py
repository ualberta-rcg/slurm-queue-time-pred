"""Predict queue wait for a job spec against the live cluster (ZERO Thanos at serve).

Shared entry point `predict_spec()` is used by BOTH `slurmqp-predict` CLI and
`collect/probe.py`, guaranteeing identical features and calibration everywhere.

Examples:
  python -m slurm_queue_time_pred.predict_mvp \\
      --cpus 8 --mem-gb 64 --gpus 4 --timelimit 1-00:00:00 --account def-example
  python -m slurm_queue_time_pred.predict_mvp --script myjob.sbatch --no-test-only
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys

import numpy as np

from slurm_queue_time_pred.collect.parsing import (
    parse_mem_mb,
    parse_timelimit_sec,
)
from slurm_queue_time_pred.collect.topology import parse_partition_meta, walltime_to_bin

CLUSTER = os.environ.get("SLURMQP_CLUSTER") or os.environ.get("CC_CLUSTER", "default")


def latest_model_dir(cluster: str | None = None) -> str:
    cl = cluster or CLUSTER
    root = os.path.join(os.path.dirname(__file__), "..", "models", cl)
    candidates = sorted(glob.glob(os.path.join(root, "*")))
    candidates = [c for c in candidates if os.path.isdir(c)]
    if not candidates:
        raise SystemExit(f"no trained models under {os.path.normpath(root)} — run train_mvp first")
    return candidates[-1]


def parse_sbatch_script(path: str) -> dict[str, str]:
    """Extract #SBATCH directives from a job script."""
    directives = {
        "partition": "partition",
        "account": "account",
        "cpus-per-task": "cpus",
        "cpus": "cpus",
        "mem": "mem",
        "gres": "gres",
        "time": "timelimit",
        "nodes": "nodes",
    }
    out: dict[str, str] = {}
    with open(path) as fh:
        for line in fh:
            m = re.match(r"^\s*#SBATCH\s+--([\w-]+)(?:=(\S+))?(?:\s+(.*))?$", line)
            if not m:
                continue
            key = m.group(1)
            val = m.group(2) if m.group(2) else (m.group(3).strip().split()[0] if m.group(3) else "")
            if key in directives and val:
                out[directives[key]] = val
    return out


def parse_mem_gb(raw: str | None) -> float:
    if raw is None:
        return 4.0
    clean = raw.replace("GB", "G").replace("MB", "M").replace("MiB", "M").replace("GiB", "G")
    return max(parse_mem_mb(clean) / 1024.0, 0.1)


def parse_gres_counts(raw: str | None) -> tuple[float, float]:
    """Return (gpus, shards) from a --gres value."""
    if not raw:
        return 0.0, 0.0
    gpus = 0.0
    shards = 0.0
    for part in raw.split(","):
        p = part.strip().lower()
        m = re.search(r"gpu[^:=]*[:=](\d+)", p)
        if m:
            gpus += float(m.group(1))
        ms = re.search(r"shard[^:=]*[:=](\d+)", p)
        if ms:
            shards += float(ms.group(1))
    return gpus, shards


def _logit(p: float) -> float:
    pc = min(max(p, 1e-6), 1.0 - 1e-6)
    return math.log(pc / (1.0 - pc))


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(min(z, 30.0), -30.0)))


def _infer_default_partition(gpus: float, shards: float, nodes: float, timelimit_sec: float) -> str:
    b = walltime_to_bin(timelimit_sec)
    if gpus > 0 or shards > 0:
        mode = "bynode" if (nodes > 1 or (gpus / max(nodes, 1.0)) >= 4.0) else "bygpu"
        return f"gpubase_{mode}_b{b}"
    mode = "bynode" if nodes > 1 else "bycore"
    return f"cpubase_{mode}_b{b}"


def predict_spec(
    *,
    cpus: float = 1.0,
    mem_gb: float = 4.0,
    gpus: float = 0.0,
    shards: float = 0.0,
    nodes: float = 1.0,
    timelimit: str = "1:00:00",
    account: str | None = None,
    user: str | None = None,
    partition: str | None = None,
    model_dir: str | None = None,
    use_test_only: bool = True,
    privacy_mode: bool = False,
    fairshare: float | None = None,
    used_cores: float | None = None,
    used_gpus: float | None = None,
    is_array_job: int = 0,
    test_only_timeout: float = 90.0,
) -> dict:
    """Predict wait-time quantiles & start probabilities using ONLY user-visible info."""
    import lightgbm as lgb

    from slurm_queue_time_pred.collect import user_view
    from slurm_queue_time_pred.collect.live import _trend_features, live_feature_row

    acct = account or os.environ.get("SLURMQP_ACCOUNT") or os.environ.get("SLURM_JOB_ACCOUNT", "")
    usr = user or os.environ.get("USER")
    tl_sec = parse_timelimit_sec(timelimit) or 3600.0
    n_nodes = max(float(nodes), 1.0)

    mdir = os.path.abspath(model_dir or latest_model_dir())
    with open(os.path.join(mdir, "manifest.json")) as fh:
        manifest = json.load(fh)
    schema_ver = manifest.get("schema_version", 1)

    # 1. Single sbatch --test-only call for BOTH estimate & Lua-routed partition
    est_wait: float | None = None
    routed: str | None = None
    if use_test_only:
        spec_flags = [
            f"--account={acct}",
            f"--cpus-per-task={max(int(round(cpus / n_nodes)), 1)}",
            f"--mem={max(int(round(mem_gb * 1024 / n_nodes)), 64)}M",
            f"--time={timelimit}",
        ]
        if gpus > 0:
            spec_flags.append(f"--gpus-per-node=l40s:{max(int(round(gpus / n_nodes)), 1)}")
        elif shards > 0:
            # Alliance Soft-MIG dot-notation: denominator must divide 4 shards/GPU (2 or 4; .1 rejected)
            denom = 4 if shards <= 1.0 else 2
            spec_flags.append(f"--gres=gpu:l40s.{denom}:1")
        if n_nodes > 1:
            spec_flags.append(f"--nodes={int(round(n_nodes))}")
        est_wait, routed = user_view.test_only_probe(spec_flags, timeout=test_only_timeout)

    eff_part = routed or partition or _infer_default_partition(gpus, shards, n_nodes, tl_sec)

    # 2. User-visible cluster state + sshare/sshare2 fairshare + trends (NO Thanos!)
    uv = user_view.snapshot(user=usr, account=acct)
    uv.update(_trend_features(uv))

    # 3. Live queue features (unless privacy_mode explicitly forced)
    row_dict: dict = {}
    visible_pending = 0.0
    if not privacy_mode:
        try:
            row_s, _ = live_feature_row(
                partition=eff_part,
                account_plain=acct,
                cpus=cpus,
                mem_mb=mem_gb * 1024.0,
                gpus=gpus,
                shards=shards,
                nodes=n_nodes,
                timelimit_sec=tl_sec,
                is_array_job=is_array_job,
            )
            row_dict.update(row_s.to_dict())
            visible_pending = float(row_dict.get("_visible_pending_count", 0.0))
        except Exception as exc:
            print(f"warning: live queue unavailable, using privacy mode: {exc}", file=sys.stderr)
            privacy_mode = True

    # Auto-switch to Privacy-Mode model if squeue hides other users' jobs
    uv_pd = float(uv.get("uv_queue_pending", 0.0))
    has_priv_models = os.path.isfile(os.path.join(mdir, "privacy_p50.lgb"))
    if not privacy_mode and has_priv_models and uv_pd > 20 and visible_pending < 0.5 * uv_pd:
        privacy_mode = True

    if privacy_mode:
        from slurm_queue_time_pred.collect.features import job_shape_dict
        from slurm_queue_time_pred.collect.parsing import account_class_code

        row_dict.update(
            job_shape_dict(
                partition=eff_part, cpus=cpus, mem_mb=mem_gb * 1024.0,
                gpus=gpus, shards=shards, nodes=n_nodes, timelimit_sec=tl_sec,
                is_array_job=is_array_job, account_class=account_class_code(acct),
            )
        )
        row_dict["queue_age_sec"] = 0.0
        row_dict["eligible_age_sec"] = 0.0

    # Merge user_view features + explicit CLI overrides + rolling_waits.json
    row_dict.update(uv)
    if fairshare is not None:
        row_dict["uv_user_fairshare"] = float(fairshare)
    if used_cores is not None:
        row_dict["uv_user_used_cores"] = float(used_cores)
        row_dict["uv_user_usage_share"] = float(used_cores) / max(float(uv.get("uv_cpus_alloc", 1.0)), 1.0)
    if used_gpus is not None:
        row_dict["uv_user_used_gpus"] = float(used_gpus)
    if est_wait is not None:
        row_dict["slurm_estimate_wait_sec"] = float(est_wait)
        row_dict["slurm_estimate_log10"] = math.log10(max(float(est_wait), 0.0) + 1.0)

    info = parse_partition_meta(eff_part, req_gpus=gpus, req_shards=shards, timelimit_sec=tl_sec)
    is_gpu_flag = int(row_dict.get("is_gpu", 1 if (gpus > 0 or shards > 0 or info.pool != 0) else 0))
    is_wn_flag = int(row_dict.get("is_whole_node", 0))
    row_dict.update(user_view.read_rolling_waits(is_gpu_flag, info.walltime_bin, is_wn_flag))

    # 4. Run quantile models + Mondrian CQR calibration
    use_priv = privacy_mode and has_priv_models
    prefix = "privacy" if use_priv else "model"
    feat_list = manifest["privacy_features"] if use_priv else manifest["features"]
    calib = manifest.get("privacy_calibration" if use_priv else "calibration", {})

    X = np.array(
        [[float(row_dict.get(c, np.nan)) if row_dict.get(c) is not None else np.nan for c in feat_list]],
        dtype=np.float64,
    )
    q_raw = {}
    for alpha in (10, 50, 90):
        booster = lgb.Booster(model_file=os.path.join(mdir, f"{prefix}_p{alpha}.lgb"))
        q_raw[alpha] = float(booster.predict(X)[0])

    if calib.get("method") == "cqr_mondrian":
        d_glob = float(calib.get("delta_global", 0.0))
        delta = float(calib.get("delta_by_is_gpu", {}).get(str(is_gpu_flag), d_glob))
        p10_log = max(min(q_raw[10], q_raw[50]) - delta, 0.0)
        p90_log = max(max(q_raw[90], q_raw[50]) + delta, p10_log)
        p50_log = min(max(q_raw[50], p10_log), p90_log)
    else:
        p10_log = min(q_raw[10], q_raw[50])
        p90_log = max(q_raw[90], q_raw[50])
        p50_log = q_raw[50]

    # Target inverse: schema v2 uses log10(wait + 1); legacy v1 used log10(wait)
    offset = 1.0 if schema_ver >= 2 else 0.0
    w10 = max(10.0 ** p10_log - offset, 0.0)
    w50 = max(10.0 ** p50_log - offset, 0.0)
    w90 = max(10.0 ** p90_log - offset, 0.0)

    # 5. Threshold start-time probabilities (Platt-calibrated + monotonic)
    probs = {}
    thresh_cfg = manifest.get("thresholds", {})
    if not use_priv and thresh_cfg:
        for name in ("15m", "2h", "24h"):
            mpath = os.path.join(mdir, f"model_cls_{name}.lgb")
            if name in thresh_cfg and os.path.isfile(mpath):
                raw_p = float(lgb.Booster(model_file=mpath).predict(X)[0])
                a = float(thresh_cfg[name]["a"])
                b = float(thresh_cfg[name]["b"])
                probs[name] = _sigmoid(a * _logit(raw_p) + b)
        # Enforce monotonicity: P(<=15m) <= P(<=2h) <= P(<=24h)
        if "15m" in probs and "2h" in probs:
            probs["2h"] = max(probs["2h"], probs["15m"])
        if "2h" in probs and "24h" in probs:
            probs["24h"] = max(probs["24h"], probs["2h"])

    q_ahead = row_dict.get("q_compat_jobs_above", row_dict.get("q_jobs_above", np.nan))
    result = {
        "cluster": CLUSTER,
        "model": mdir,
        "privacy_mode": use_priv,
        "request": {
            "partition": eff_part,
            "cpus": float(cpus),
            "mem_gb": float(mem_gb),
            "gpus": float(gpus),
            "shards": float(shards),
            "nodes": n_nodes,
            "timelimit": timelimit,
        },
        "wait_sec_p10": round(w10, 1),
        "wait_sec_p50": round(w50, 1),
        "wait_sec_p90": round(w90, 1),
        "wait_min_p50": round(w50 / 60.0, 1),
        "wait_hr_p50": round(w50 / 3600.0, 2),
        "prob_le_15m": round(probs["15m"], 3) if "15m" in probs else None,
        "prob_le_2h": round(probs["2h"], 3) if "2h" in probs else None,
        "prob_le_24h": round(probs["24h"], 3) if "24h" in probs else None,
        "slurm_estimate_wait_sec": round(est_wait, 1) if est_wait is not None else None,
        "queue_jobs_ahead": int(q_ahead) if q_ahead is not None and not math.isnan(float(q_ahead)) else None,
        "account_scaled_levelfs": (
            round(float(row_dict["uv_account_scaled_levelfs"]), 3)
            if "uv_account_scaled_levelfs" in row_dict and not math.isnan(float(row_dict["uv_account_scaled_levelfs"]))
            else None
        ),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--script", help="read resources from #SBATCH directives")
    parser.add_argument("--partition", default=None)
    parser.add_argument("--account", default=os.environ.get("SLURMQP_ACCOUNT", ""))
    parser.add_argument("--cpus", type=float, default=None)
    parser.add_argument("--mem-gb", type=float, default=None)
    parser.add_argument("--gpus", type=float, default=None, help="total GPUs across all nodes")
    parser.add_argument("--shards", type=float, default=None, help="total GPU shards")
    parser.add_argument("--nodes", type=float, default=None, help="number of nodes")
    parser.add_argument("--timelimit", default=None, help="e.g. 4:00:00 or 240 (minutes)")
    parser.add_argument("--no-test-only", action="store_true", help="skip sbatch --test-only for <2s fast output")
    parser.add_argument("--privacy-mode", action="store_true", help="force Tier-A privacy-safe model")
    parser.add_argument("--fairshare", type=float, default=None)
    parser.add_argument("--used-cores", type=float, default=None)
    parser.add_argument("--used-gpus", type=float, default=None)

    args = parser.parse_args()
    spec = parse_sbatch_script(args.script) if args.script else {}
    nodes = args.nodes if args.nodes is not None else float(spec.get("nodes", 1.0))
    cpus = args.cpus if args.cpus is not None else float(spec.get("cpus", 1.0)) * nodes
    mem_gb = args.mem_gb if args.mem_gb is not None else parse_mem_gb(spec.get("mem")) * nodes
    g_s, sh_s = parse_gres_counts(spec.get("gres"))
    gpus = args.gpus if args.gpus is not None else g_s * nodes
    shards = args.shards if args.shards is not None else sh_s * nodes
    timelimit = args.timelimit or spec.get("timelimit") or "1:00:00"

    result = predict_spec(
        cpus=cpus,
        mem_gb=mem_gb,
        gpus=gpus,
        shards=shards,
        nodes=nodes,
        timelimit=timelimit,
        account=args.account,
        partition=args.partition or spec.get("partition"),
        model_dir=args.model_dir,
        use_test_only=not args.no_test_only,
        privacy_mode=args.privacy_mode,
        fairshare=args.fairshare,
        used_cores=args.used_cores,
        used_gpus=args.used_gpus,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
