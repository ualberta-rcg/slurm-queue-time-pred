"""Estimator probes: submit-and-cancel jobs that never do real work (Vulcan only).

Fixes over v1:
- Calls shared `predict_mvp.predict_spec()` for BOTH `small` and `big` probes
  (identical uv_* features + CQR calibration, zero train/serve drift!).
- Reads BOTH stdout + stderr for `sbatch --test-only` via `user_view.test_only_probe()`
  (fixes empty `test_only_wait_sec`!).
- Logs true Vulcan-only queue/GPU stats via `user_view` (fixes Narval Thanos leak!).
"""

from __future__ import annotations

import os
import subprocess
import time
from datetime import datetime

import pandas as pd

from slurm_queue_time_pred.collect import user_view
from slurm_queue_time_pred.collect.parsing import parse_slurm_dt

CLUSTER = os.environ.get("SLURMQP_CLUSTER") or os.environ.get("CC_CLUSTER", "default")
ACCOUNT = os.environ.get("SLURMQP_ACCOUNT") or os.environ.get("SLURM_JOB_ACCOUNT", "")
PROBE_CSV = os.path.join(
    os.environ.get("SLURMQP_DATA_DIR", os.path.join(".", "data", "sqtp")),
    CLUSTER, "probes.csv",
)

BIG_SPEC = ["--gres=gpu:l40s:4", "--cpus-per-task=8", "--mem=64G", "--time=1-00:00:00"]

PROBE_COLUMNS = [
    "kind", "jobid", "submit_ts", "ts", "actual_wait_sec",
    "our_p10_sec", "our_p50_sec", "our_p90_sec",
    "test_only_wait_sec", "squeue_S_wait_sec", "state_at_cancel",
    "queue_pending", "gpus_idle",
]


def _run(cmd: list[str], timeout: float = 60.0) -> str:
    return subprocess.run(
        cmd, capture_output=True, text=True, timeout=timeout, check=True
    ).stdout


def _local_cluster_stats() -> dict:
    """True Vulcan-only queue & GPU counts (NO cross-cluster Thanos!)."""
    try:
        cs = user_view.cluster_state()
        qs = user_view.queue_state()
        return {
            "queue_pending": qs.get("uv_queue_pending"),
            "gpus_idle": cs.get("uv_gpus_idle"),
        }
    except Exception as exc:
        print(f"[probe] local cluster stats unavailable: {exc}")
        return {}


def _append(row: dict) -> None:
    row["ts"] = datetime.now().isoformat(timespec="seconds")
    ordered = {c: row.get(c, "") for c in PROBE_COLUMNS}
    header = not os.path.exists(PROBE_CSV)
    os.makedirs(os.path.dirname(PROBE_CSV), exist_ok=True)
    pd.DataFrame([ordered]).to_csv(PROBE_CSV, mode="a", header=header, index=False)
    print(f"[probe] recorded: {ordered}", flush=True)


def _predict_row(cpus: float, mem_gb: float, gpus: float, timelimit: str) -> dict:
    try:
        from slurm_queue_time_pred.predict_mvp import predict_spec

        res = predict_spec(
            cpus=cpus, mem_gb=mem_gb, gpus=gpus, nodes=1.0,
            timelimit=timelimit, account=ACCOUNT, use_test_only=True,
            test_only_timeout=90.0,
        )
        return {
            "our_p10_sec": res.get("wait_sec_p10", ""),
            "our_p50_sec": res.get("wait_sec_p50", ""),
            "our_p90_sec": res.get("wait_sec_p90", ""),
            "test_only_wait_sec": res.get("slurm_estimate_wait_sec")
            if res.get("slurm_estimate_wait_sec") is not None else "",
        }
    except Exception as exc:
        print(f"[probe] predict_spec failed: {exc}", flush=True)
        return {}


def probe_small() -> None:
    """1-CPU flash job -> actual ground-truth wait + model prediction."""
    submitted = datetime.now()
    pred = _predict_row(cpus=1.0, mem_gb=0.25, gpus=0.0, timelimit="00:01:00")
    out = _run([
        "sbatch", "--parsable", f"--account={ACCOUNT}", "--time=00:01:00",
        "--cpus-per-task=1", "--mem=100M", "--job-name=sqtp-probe-small",
        "--output=/dev/null", "--wrap=true",
    ])
    jobid = out.strip().split(";")[0]
    actual = None
    for _ in range(6):
        time.sleep(30)
        try:
            st = _run([
                "sacct", "-n", "-X", "--parsable2", "-j", jobid, "-o", "Start,State"
            ]).strip()
            if st:
                start = parse_slurm_dt(st.split("|")[0])
                if start:
                    actual = max((start - submitted).total_seconds(), 0.0)
                    break
        except subprocess.CalledProcessError:
            pass
    _append({
        "kind": "small",
        "jobid": jobid,
        "submit_ts": submitted.isoformat(timespec="seconds"),
        "actual_wait_sec": actual if actual is not None else "",
        **pred,
        **_local_cluster_stats(),
    })


def probe_big() -> None:
    """4x L40S request: collect model + test-only + squeue %S, then cancel. Never runs."""
    submitted = datetime.now()
    pred = _predict_row(cpus=8.0, mem_gb=64.0, gpus=4.0, timelimit="1-00:00:00")
    row: dict = {
        "kind": "big",
        "submit_ts": submitted.isoformat(timespec="seconds"),
        **pred,
        **_local_cluster_stats(),
    }

    # If predict_spec didn't populate test_only_wait_sec, try once directly
    if not row.get("test_only_wait_sec"):
        est, _ = user_view.test_only_probe([f"--account={ACCOUNT}", *BIG_SPEC], timeout=90.0)
        if est is not None:
            row["test_only_wait_sec"] = round(est, 1)

    jobid = None
    try:
        out = _run([
            "sbatch", "--parsable", f"--account={ACCOUNT}", *BIG_SPEC,
            "--job-name=sqtp-probe-big", "--output=/dev/null", "--wrap=true",
        ])
        jobid = out.strip().split(";")[0]
        row["jobid"] = jobid
        time.sleep(60)
        s = _run(["squeue", "-h", "-j", jobid, "-o", "%S|%T"]).strip()
        if s:
            parts = s.split("|")
            if len(parts) >= 2:
                row["state_at_cancel"] = parts[1]
            if "N/A" not in parts[0]:
                est_dt = parse_slurm_dt(parts[0])
                if est_dt:
                    row["squeue_S_wait_sec"] = round(max((est_dt - submitted).total_seconds(), 0.0), 1)
    except Exception as exc:
        print(f"[probe] big submit/sample failed: {exc}", flush=True)
    finally:
        if jobid:
            try:
                _run(["scancel", jobid])
            except subprocess.CalledProcessError:
                pass
    _append(row)


def main() -> None:
    probe_small()
    probe_big()


if __name__ == "__main__":
    main()
