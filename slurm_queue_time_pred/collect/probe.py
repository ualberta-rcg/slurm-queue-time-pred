"""Estimator probes: submit-and-cancel jobs that never do real work.

Two probe kinds, both on Vulcan only, both harmless by construction:
- small: 1 CPU, 1-minute limit, `true` payload -> starts fast -> REAL
  ground-truth wait for the easy regime (runs < 1 s).
- big: 4x L40S request that cannot be filled now -> stays PENDING while we
  record every estimator's opinion (ours, squeue %S, sbatch --test-only),
  then scancel. Never runs.

Appends one row per probe to $SLURMQP_DATA_DIR/vulcan/probes.csv.
No user/account PII is recorded (fixed account, hashed where relevant).
"""

from __future__ import annotations

import os
import re
import subprocess
import time
from datetime import datetime

import numpy as np
import pandas as pd

CLUSTER = os.environ.get("SLURMQP_CLUSTER", "vulcan")
ACCOUNT = os.environ.get("SLURMQP_ACCOUNT", "aip-rahimk")
PROBE_CSV = os.path.join(
    os.environ.get("SLURMQP_DATA_DIR", "/project/aip-rahimk/cluv_working/data/sqtp"),
    CLUSTER, "probes.csv",
)

BIG_SPEC = ["--gres=gpu:l40s:4", "--cpus-per-task=8", "--mem=64G", "--time=1-00:00:00"]


def _run(cmd: list[str], timeout: float = 60.0) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                          check=True).stdout


def _parse_start(raw: str) -> datetime | None:
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(raw.strip(), fmt)
        except ValueError:
            continue
    return None


def _model_prediction() -> dict:
    """Our model's p50/interval for the BIG spec, or {} if unavailable."""
    try:
        from slurm_queue_time_pred.predict_mvp import latest_model_dir
        import glob as _glob
        import json as _json

        import lightgbm as lgb

        from slurm_queue_time_pred.collect.live import live_feature_row

        model_dir = latest_model_dir()
        with open(os.path.join(model_dir, "manifest.json")) as fh:
            manifest = _json.load(fh)
        features = manifest["features"]
        halfwidth = manifest.get("calibration", {}).get("log10_halfwidth")

        row, _ = live_feature_row(
            partition="gpubase_bygpu_b3", account_plain=ACCOUNT,
            cpus=8, mem_mb=64 * 1024, gpus=4, timelimit_sec=86400.0,
        )
        import pandas as pd

        raw = {c: (row[c] if c in row.index else np.nan) for c in features}
        for c in ("submit_time", "eligible_time", "poll_time"):
            if c in raw and isinstance(raw[c], str) and raw[c]:
                raw[c] = pd.to_datetime(raw[c]).timestamp()
            elif c in raw:
                raw[c] = np.nan
        X = np.array([[float(raw[c]) for c in features]])
        p50 = float(lgb.Booster(model_file=os.path.join(model_dir, "model_p50.lgb")).predict(X)[0])
        if halfwidth is not None:
            p10, p90 = p50 - halfwidth, p50 + halfwidth
        else:
            p10 = float(lgb.Booster(model_file=os.path.join(model_dir, "model_p10.lgb")).predict(X)[0])
            p90 = float(lgb.Booster(model_file=os.path.join(model_dir, "model_p90.lgb")).predict(X)[0])
        return {"our_p10_sec": 10 ** p10, "our_p50_sec": 10 ** p50, "our_p90_sec": 10 ** p90}
    except Exception as exc:
        print(f"[probe] model prediction unavailable: {exc}")
        return {}


def _thanos_now() -> dict:
    try:
        from slurm_queue_time_pred.collect.thanos import instant

        return {
            "queue_pending": instant("slurm_queue_pending"),
            "gpus_idle": instant("slurm_gpus_idle"),
        }
    except Exception as exc:
        print(f"[probe] thanos unavailable: {exc}")
        return {}


PROBE_COLUMNS = [
    "kind", "jobid", "submit_ts", "ts", "actual_wait_sec",
    "our_p10_sec", "our_p50_sec", "our_p90_sec",
    "test_only_wait_sec", "squeue_S_wait_sec", "state_at_cancel",
    "queue_pending", "gpus_idle",
]


def _append(row: dict) -> None:
    row["ts"] = datetime.now().isoformat(timespec="seconds")
    ordered = {c: row.get(c, "") for c in PROBE_COLUMNS}
    ordered.update({k: v for k, v in row.items() if k not in PROBE_COLUMNS})
    header = not os.path.exists(PROBE_CSV)
    os.makedirs(os.path.dirname(PROBE_CSV), exist_ok=True)
    pd.DataFrame([ordered]).to_csv(PROBE_CSV, mode="a", header=header, index=False)
    print(f"[probe] recorded: {ordered}")


def probe_small() -> None:
    """1-CPU flash job -> actual ground-truth wait."""
    submitted = datetime.now()
    out = _run([
        "sbatch", "--parsable", f"--account={ACCOUNT}", "--time=00:01:00",
        "--cpus-per-task=1", "--mem=100M", "--job-name=sqtp-probe-small",
        "--output=/dev/null", "--wrap=true",
    ])
    jobid = out.strip().split(";")[0]
    actual = None
    for _ in range(6):  # bounded wait, ~3 min max
        time.sleep(30)
        try:
            st = _run(["sacct", "-n", "-X", "--parsable2", "-j", jobid,
                       "-o", "Start,State"]).strip()
            if st:
                start_s = st.split("|")[0]
                start = _parse_start(start_s)
                if start:
                    actual = (start - submitted).total_seconds()
                    break
        except subprocess.CalledProcessError:
            pass
    _append({
        "kind": "small", "jobid": jobid,
        "submit_ts": submitted.isoformat(timespec="seconds"),
        "actual_wait_sec": actual, **_thanos_now(),
    })


def probe_big() -> None:
    """4x L40S request: collect every estimate, then cancel. Never runs."""
    submitted = datetime.now()
    row: dict = {"kind": "big", "submit_ts": submitted.isoformat(timespec="seconds"),
                 **_model_prediction(), **_thanos_now()}

    # Slurm's own simulator estimate, zero queue impact
    try:
        out = _run(["sbatch", "--test-only", "--parsable",
                    f"--account={ACCOUNT}", *BIG_SPEC,
                    "--job-name=sqtp-probe-big", "--output=/dev/null", "--wrap=true"],
                   timeout=60.0)
        m = re.search(r"start at (\S+)", out)  # e.g. 'start at 2026-12-10T10:49:47'
        est = _parse_start(m.group(1)) if m else None
        if est:
            row["test_only_wait_sec"] = (est - submitted).total_seconds()
    except Exception as exc:
        print(f"[probe] test-only failed: {exc}")

    # real submission, stays PENDING, cancelled after one sample
    jobid = None
    try:
        out = _run(["sbatch", "--parsable", f"--account={ACCOUNT}", *BIG_SPEC,
                    "--job-name=sqtp-probe-big", "--output=/dev/null", "--wrap=true"])
        jobid = out.strip().split(";")[0]
        row["jobid"] = jobid
        time.sleep(60)
        s = _run(["squeue", "-h", "-j", jobid, "-o", "%S|%T"]).strip()
        if s and "N/A" not in s:
            est = _parse_start(s.split("|")[0])
            if est:
                row["squeue_S_wait_sec"] = (est - submitted).total_seconds()
            row["state_at_cancel"] = s.split("|")[1]
    except Exception as exc:
        print(f"[probe] big submit/sample failed: {exc}")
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
