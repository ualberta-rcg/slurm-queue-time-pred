"""Predict queue wait for a job spec against the live Vulcan queue.

  python -m slurm_queue_time_pred.predict_mvp \
      --partition cpu --account aip-rahimk --cpus 8 --mem-gb 16 --gpus 0 \
      --timelimit 4:00:00
  python -m slurm_queue_time_pred.predict_mvp --script myjob.sbatch

Prints JSON: {"wait_sec_p10": ..., "wait_sec_p50": ..., "wait_sec_p90": ...,
"wait_min_p50": ..., "queue_jobs_ahead": ..., "model": ...}
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

CLUSTER = os.environ.get("SLURMQP_CLUSTER", "vulcan")
DATE_FEATURES = ["submit_time", "eligible_time", "poll_time"]


def latest_model_dir() -> str:
    root = os.path.join(os.path.dirname(__file__), "..", "models", CLUSTER)
    candidates = sorted(glob.glob(os.path.join(root, "*")))
    candidates = [c for c in candidates if os.path.isdir(c)]
    if not candidates:
        raise SystemExit(f"no trained models under {os.path.normpath(root)} — run train_mvp first")
    return candidates[-1]


def parse_sbatch_script(path: str) -> dict:
    """Extract #SBATCH directives from a job script."""
    directives = {"partition": "partition", "account": "account", "cpus-per-task": "cpus",
                  "cpus": "cpus", "mem": "mem", "gres": "gres", "time": "timelimit"}
    out: dict[str, str] = {}
    with open(path) as fh:
        for line in fh:
            m = re.match(r"^\s*#SBATCH\s+--([\w-]+)(?:=(\S+))?\s+(.*)$", line) or \
                re.match(r"^\s*#SBATCH\s+(-[\w-]+)\s+(\S+)", line)
            if not m:
                continue
            key, _, rest = m.group(1).lstrip("-"), m.group(2), m.group(3)
            key = key.lstrip("-")
            if m.lastindex and m.group(2):  # --key=value form
                value = m.group(2)
            else:
                value = rest.strip().split()[0] if rest.strip() else ""
            if key in directives:
                out[directives[key]] = value
    return out


def parse_mem_gb(raw: str | None) -> float:
    from slurm_queue_time_pred.collect.parsing import parse_mem_mb

    if raw is None:
        return 4.0
    return parse_mem_mb(raw.replace("GB", "G").replace("MB", "M").replace("MiB", "M")) / 1024.0


def parse_gpus(raw: str | None) -> float:
    if not raw:
        return 0.0
    m = re.search(r"gpu[^:=]*[:=]?(\d+)", raw)
    return float(m.group(1)) if m else 0.0


def parse_timelimit_min(raw: str | None) -> float:
    from slurm_queue_time_pred.collect.parsing import parse_timelimit_sec

    if raw is None:
        return 60.0
    return parse_timelimit_sec(raw) / 60.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--script", help="read resources from #SBATCH directives")
    parser.add_argument("--partition", default=None)
    parser.add_argument("--account", default=os.environ.get("SLURMQP_ACCOUNT", "aip-rahimk"))
    parser.add_argument("--cpus", type=float, default=None)
    parser.add_argument("--mem-gb", type=float, default=None)
    parser.add_argument("--gpus", type=float, default=None,
                        help="total GPUs across all nodes")
    parser.add_argument("--nodes", type=float, default=None,
                        help="number of nodes (gpus/cpus/mem are totals)")
    parser.add_argument("--timelimit", default=None, help="e.g. 4:00:00 or 240 (minutes)")
    parser.add_argument("--fairshare", type=float, default=None,
                        help="your current FairShare (sshare); auto-fetched if omitted")
    parser.add_argument("--rawusage", type=float, default=None,
                        help="your current RawUsage (sshare); auto-fetched if omitted")
    parser.add_argument("--effectvusage", type=float, default=None,
                        help="your current EffectvUsage (sshare); auto-fetched if omitted")
    parser.add_argument("--used-cores", type=float, default=None,
                        help="your current running CPU usage (squeue); auto-derived if omitted")
    parser.add_argument("--used-gpus", type=float, default=None,
                        help="your current running GPU usage (squeue); auto-derived if omitted")

    args = parser.parse_args()

    spec = {}
    if args.script:
        spec = parse_sbatch_script(args.script)
    partition = args.partition or spec.get("partition") or "cpu"
    cpus = args.cpus if args.cpus is not None else float(spec.get("cpus", 1))
    mem_gb = args.mem_gb if args.mem_gb is not None else parse_mem_gb(spec.get("mem"))
    gpus = args.gpus if args.gpus is not None else parse_gpus(spec.get("gres"))
    timelimit = args.timelimit or spec.get("timelimit") or "1:00:00"
    timelimit_sec = parse_timelimit_min(timelimit) * 60.0

    model_dir = os.path.abspath(args.model_dir or latest_model_dir())
    with open(os.path.join(model_dir, "manifest.json")) as fh:
        manifest = json.load(fh)
    features = manifest["features"]

    import lightgbm as lgb

    from slurm_queue_time_pred.collect.live import live_feature_row

    # Slurm's own backfill-simulator answer for THIS spec (--test-only:
    # zero queue impact) — a feature the model learns to correct. The
    # routing warning also tells us the real partition Vulcan assigns, so
    # it must run BEFORE the scope features are built.
    try:
        import subprocess as _sp
        from datetime import datetime as _dt

        from slurm_queue_time_pred.collect.parsing import parse_slurm_dt
        from slurm_queue_time_pred.collect.user_view import routed_partition

        nodes_f = args.nodes if args.nodes is not None else 1.0
        spec = [f"--account={args.account}",
                f"--cpus-per-task={max(int(cpus / nodes_f), 1)}",
                f"--mem={max(int(mem_gb / nodes_f), 1)}G",
                f"--time={timelimit}"] + (
            [f"--gres=gpu:l40s:{max(int(gpus / nodes_f), 1)}"] if gpus else []) + (
            [f"--nodes={int(nodes_f)}"] if nodes_f > 1 else [])
        proc = _sp.run(["sbatch", "--test-only", *spec, "--wrap=true"],
                       capture_output=True, text=True, timeout=150.0, check=True)
        test_out = proc.stdout + proc.stderr
        m_est = re.search(r"start at (\S+)", test_out)
        est_wait = None
        if m_est:
            est = parse_slurm_dt(m_est.group(1))
            if est:
                est_wait = max((est - _dt.now()).total_seconds(), 0.0)
        routed = routed_partition(spec)
        if routed:
            partition = routed
    except Exception as exc:
        print(f"warning: sbatch --test-only unavailable: {exc}", file=sys.stderr)
        est_wait = None

    row, _snapshot = live_feature_row(
        partition=partition,
        account_plain=args.account,
        cpus=cpus,
        mem_mb=mem_gb * 1024.0,
        gpus=gpus,
        timelimit_sec=timelimit_sec,
        nodes=args.nodes if args.nodes is not None else 1.0,
    )
    if est_wait is not None:
        row["slurm_estimate_wait_sec"] = est_wait

    # user-visible serving block — NO Thanos: everything a regular user can
    # see (sinfo/squeue/sshare), matching the uv_* training feature space.
    # The user's own current numbers arrive via flags (verbatim) or are
    # auto-fetched from sshare for the invoking user.
    try:
        from slurm_queue_time_pred.collect import user_view
        from slurm_queue_time_pred.collect.live import _trend_features

        uv = user_view.snapshot(user=os.environ.get("USER"), account=args.account)
        uv.update(_trend_features(uv))
        for k, v in uv.items():
            row[k] = v
        if args.fairshare is not None:
            row["uv_user_fairshare"] = args.fairshare
        if args.rawusage is not None:
            row["uv_user_rawusage"] = args.rawusage
        if args.effectvusage is not None:
            row["uv_user_effectvusage"] = args.effectvusage
        if args.used_cores is not None:
            row["uv_user_used_cores"] = args.used_cores
        if args.used_gpus is not None:
            row["uv_user_used_gpus"] = args.used_gpus
    except Exception as exc:
        print(f"warning: user_view features unavailable: {exc}", file=sys.stderr)

    raw = {col: (row[col] if col in row.index else np.nan) for col in features}
    for c in DATE_FEATURES:
        if c in raw and isinstance(raw[c], str) and raw[c]:
            raw[c] = pd.to_datetime(raw[c]).timestamp()
        elif c in raw:
            raw[c] = np.nan
    X = np.array([[float(raw[c]) for c in features]])

    preds = {}
    for alpha in (10, 50, 90):
        booster = lgb.Booster(model_file=os.path.join(model_dir, f"model_p{alpha}.lgb"))
        preds[alpha] = float(booster.predict(X)[0])

    result = {
        "cluster": CLUSTER,
        "model": model_dir,
        "request": {"partition": partition, "cpus": cpus, "mem_gb": mem_gb,
                    "gpus": gpus, "timelimit": timelimit},
        "wait_sec_p10": round(10 ** preds[10]),
        "wait_sec_p50": round(10 ** preds[50]),
        "wait_sec_p90": round(10 ** preds[90]),
        "wait_min_p50": round(10 ** preds[50] / 60, 1),
        "wait_hr_p50": round(10 ** preds[50] / 3600, 2),
        "queue_jobs_ahead": int(row.get("q_jobs_above", np.nan)),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
