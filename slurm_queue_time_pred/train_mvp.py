"""MVP training: LightGBM quantile models + torch MLP baseline on Vulcan snapshots.

Reads the reconstructed snapshot CSVs, splits chronologically by poll day,
trains p10/p50/p90 quantile GBMs on log10(wait_sec) plus the original MLP
architecture as a baseline, and writes cluster-keyed artifacts:

  models/vulcan/<YYYY-MM-DD>/{model_p10.lgb, model_p50.lgb, model_p90.lgb,
                              model.pt, manifest.json, metrics.json}

Run from repo root:
  python -m slurm_queue_time_pred.train_mvp [--data-dir ...] [--epochs 30]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
from datetime import datetime

import numpy as np
import pandas as pd

# Columns that leak the ground truth (mirrors the original drop-list in
# wait_time_prediction/datasets.py:74-77 plus our own additions).
LEAKY_COLUMNS = {
    "start_time", "time_limit", "time_limit_sec", "req_tres", "submit_wait",
    "submit_wait_sec", "eligible_wait", "eligible_wait_sec", "run_time",
    "run_time_sec", "poll_wait", "end_time", "state", "priority_x",
    "job_augment_id", "job_summary_id", "elapsed_sec", "reason_code",
    "source", "cluster_id",
    # priority is source-inconsistent: sacct-history scale in reconstruction
    # vs million-scale live squeue %Q (which embeds fairshare). Drop until
    # the model is trained on live data with a consistent scale.
    # NOTE: slurm_estimate_wait_sec (squeue %S / sbatch --test-only) is NOT
    # here — it's known at prediction time and is a legitimate feature the
    # model can learn to correct (NaN on recon rows, LightGBM handles it).
    "priority_y",
}
DATE_FEATURES = ["submit_time", "eligible_time", "poll_time"]
ID_COLUMNS = {"job_unique_id", "account_id", "partition_id_x", "partition_id_y",
              "pending_id", "running_id", "sshare_id", "cluster", "partition", "account"}

CLUSTER = os.environ.get("SLURMQP_CLUSTER", "vulcan")


def default_data_dir() -> str:
    return os.environ.get(
        "SLURMQP_DATA_DIR", "/project/aip-rahimk/cluv_working/data/sqtp"
    )


def _poll_day_of(path: str) -> str:
    """'jobs_vulcan_2026-12-08.csv' / 'jobs_vulcan_live_20261209T1219.csv' -> day."""
    name = os.path.basename(path)
    m = re.search(r"(\d{4}-\d{2}-\d{2})", name)
    if m:
        return m.group(1)
    m = re.search(r"(\d{8})T\d{6}", name)
    return f"{m.group(1)[:4]}-{m.group(1)[4:6]}-{m.group(1)[6:]}" if m else name


def load_snapshots(data_dir: str) -> pd.DataFrame:
    """Enriched recon snapshots + labeled live captures (one frame)."""
    frames = []
    for sub in ("snapshots_enriched", "snapshots"):
        files = sorted(glob.glob(os.path.join(data_dir, CLUSTER, sub, "*.csv")))
        if files:
            break
    if not files:
        raise SystemExit(f"no snapshot CSVs under {data_dir}/{CLUSTER}/snapshots* — run collect first")
    for f in files:
        df = pd.read_csv(f, low_memory=False)
        df["_poll_day"] = _poll_day_of(f)
        frames.append(df)
    live_files = sorted(glob.glob(os.path.join(data_dir, CLUSTER, "live", "*.csv")))
    for f in live_files:
        df = pd.read_csv(f, low_memory=False)
        if "poll_wait_sec" not in df.columns or not df["poll_wait_sec"].notna().any():
            continue  # not yet labeled
        df["_poll_day"] = _poll_day_of(f)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def feature_columns(df: pd.DataFrame) -> list[str]:
    cols = []
    for c in df.columns:
        if c.startswith("_") or c in LEAKY_COLUMNS or c in ID_COLUMNS:
            continue
        if c in ("poll_wait_sec", "y", "poll_wait"):
            continue
        if df[c].dtype == object and c not in DATE_FEATURES:
            continue
        if df[c].isna().all():
            continue  # sshare block, leaky run_hours placeholders
        cols.append(c)
    return cols


def to_design_matrix(df: pd.DataFrame, features: list[str]) -> np.ndarray:
    X = df[features].copy()
    for c in DATE_FEATURES:
        if c in X.columns:
            X[c] = pd.to_datetime(X[c], errors="coerce").astype("int64") / 1e9
    return X.to_numpy(dtype=np.float64)


def chronological_split(df: pd.DataFrame, test_frac: float = 0.1, valid_frac: float = 0.1):
    days = sorted(df["_poll_day"].unique())
    n_test = max(1, int(len(days) * test_frac))
    n_valid = max(1, int(len(days) * valid_frac))
    test_days = set(days[-n_test:])
    valid_days = set(days[-(n_test + n_valid):-n_test])
    train_days = set(days) - test_days - valid_days
    return (
        df[df["_poll_day"].isin(train_days)],
        df[df["_poll_day"].isin(valid_days)],
        df[df["_poll_day"].isin(test_days)],
    )


def train_lightgbm(Xtr, ytr, Xva, yva, alpha: float):
    """Native lgb.train API (not the sklearn wrapper) — avoids the
    lightgbm-4.5/sklearn-1.8 check_X_y incompatibility, handles NaN natively."""
    import lightgbm as lgb

    params = dict(
        objective="quantile", alpha=alpha, learning_rate=0.05,
        num_leaves=63, min_data_in_leaf=50, feature_fraction=0.9,
        bagging_fraction=0.8, bagging_freq=1, verbose=-1,
    )
    dtrain = lgb.Dataset(Xtr, label=ytr)
    dvalid = lgb.Dataset(Xva, label=yva, reference=dtrain)
    return lgb.train(
        params, dtrain, num_boost_round=2000, valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )


def train_mlp(Xtr, ytr, Xva, yva, features, epochs=50, batch_size=1024):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from slurm_queue_time_pred.wait_time_prediction.model import NN

    # torch can't digest NaN — impute with train-column medians
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    Xtr = np.where(np.isnan(Xtr), med, Xtr)
    Xva = np.where(np.isnan(Xva), med, Xva)

    mus = Xtr.mean(axis=0, keepdims=True)
    sigmas = Xtr.std(axis=0, keepdims=True) + 1e-4
    Ztr = (Xtr - mus) / sigmas
    Zva = (Xva - mus) / sigmas

    model = NN(input_size=len(features), output_size=1, hidden_size=128, nbr_layers=4)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    ds = TensorDataset(torch.tensor(Ztr).float(), torch.tensor(ytr).float())
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    Xva_t = torch.tensor(Zva).float()
    yva_t = torch.tensor(yva).float()
    best_val, best_state, patience = np.inf, None, 0
    for epoch in range(epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(model(xb).squeeze(), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = torch.nn.functional.mse_loss(model(Xva_t).squeeze(), yva_t).item()
        if val < best_val - 1e-5:
            best_val, best_state, patience = val, model.state_dict(), 0
        else:
            patience += 1
            if patience >= 5:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, mus, sigmas, best_val


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=default_data_dir())
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--out-root", default=os.path.join("models", CLUSTER))
    args = parser.parse_args()

    df = load_snapshots(args.data_dir)
    df = df.replace([np.inf, -np.inf], np.nan)
    labeled = df[df["poll_wait_sec"].notna() & (df["poll_wait_sec"] > 0)].copy()
    labeled["y"] = np.log10(labeled["poll_wait_sec"])
    print(f"[data] {len(df)} rows, {len(labeled)} labeled, "
          f"{labeled['_poll_day'].nunique()} days")

    train_df, valid_df, test_df = chronological_split(labeled)
    features = feature_columns(labeled)
    print(f"[data] {len(features)} features; train/valid/test = "
          f"{len(train_df)}/{len(valid_df)}/{len(test_df)} rows")

    def xy(split):
        return to_design_matrix(split, features), split["y"].to_numpy()

    Xtr, ytr = xy(train_df)
    Xva, yva = xy(valid_df)
    Xte, yte = xy(test_df)

    metrics: dict = {"n_rows": dict(train=len(train_df), valid=len(valid_df), test=len(test_df)),
                     "features": features, "target": "log10(poll_wait_sec)"}

    # --- LightGBM quantiles -------------------------------------------------
    preds, fitted = {}, {}
    for alpha in (0.1, 0.5, 0.9):
        m = train_lightgbm(Xtr, ytr, Xva, yva, alpha)
        fitted[alpha] = m
        preds[alpha] = m.predict(Xte)
        print(f"[lgbm] q{int(alpha*100)}: test pinball "
              f"{np.mean(np.maximum(alpha*(yte-preds[alpha]), (alpha-1)*(yte-preds[alpha]))):.4f}")

    p50 = preds[0.5]
    mse = float(np.mean((yte - p50) ** 2))
    const = float(np.mean((yte - ytr.mean()) ** 2))
    # conformal-style calibration: symmetric log10 half-width from VALIDATION
    # residuals of the p50 model, so the interval reflects real uncertainty
    p50_va = fitted[0.5].predict(Xva)
    halfwidth = float(np.percentile(np.abs(yva - p50_va), 90))
    within = float(np.mean((p50 - halfwidth <= yte) & (yte <= p50 + halfwidth)))
    raw_within = float(np.mean((preds[0.1] <= yte) & (yte <= preds[0.9])))
    err_sec = np.abs(10 ** p50 - 10 ** yte)
    metrics["lightgbm"] = {
        "test_log10_mse": mse,
        "constant_baseline_log10_mse": const,
        "improvement_over_constant": (const - mse) / const if const else None,
        "calibrated_halfwidth_log10": halfwidth,
        "calibrated_p10_p90_coverage": within,
        "raw_p10_p90_coverage": raw_within,
        "median_abs_error_sec": float(np.median(err_sec)),
        "p90_abs_error_sec": float(np.percentile(err_sec, 90)),
    }
    print(f"[lgbm] test log10-MSE {mse:.4f} vs constant {const:.4f} "
          f"({metrics['lightgbm']['improvement_over_constant']:.1%} better), "
          f"p10-p90 coverage {within:.1%}, median err "
          f"{metrics['lightgbm']['median_abs_error_sec']/60:.1f} min")

    out_dir = os.path.join(args.out_root, datetime.now().strftime("%Y-%m-%d"))
    os.makedirs(out_dir, exist_ok=True)
    for alpha, m in fitted.items():
        m.save_model(os.path.join(out_dir, f"model_p{int(alpha*100)}.lgb"))

    # --- MLP baseline -------------------------------------------------------
    try:
        mlp, mus, sigmas, best_val = train_mlp(
            Xtr, ytr, Xva, yva, features, epochs=args.epochs
        )
        import torch

        mlp_mse = float(np.mean((yte - mlp(torch.tensor(Xte).float()).detach().numpy().squeeze()) ** 2))
        metrics["mlp"] = {"test_log10_mse": mlp_mse, "best_valid_log10_mse": best_val}
        torch.save({"state_dict": mlp.state_dict(), "features": features,
                    "mus": mus.tolist(), "sigmas": sigmas.tolist(),
                    "hidden_size": 128, "nbr_layers": 4},
                   os.path.join(out_dir, "model.pt"))
        print(f"[mlp ] test log10-MSE {mlp_mse:.4f}")
    except Exception as exc:  # MLP is a baseline; don't fail the run on it
        metrics["mlp"] = {"error": str(exc)}
        print(f"[mlp ] failed: {exc}")

    with open(os.path.join(out_dir, "manifest.json"), "w") as fh:
        json.dump({
            "cluster": CLUSTER,
            "created": datetime.now().isoformat(timespec="seconds"),
            "git_sha": subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                capture_output=True, text=True).stdout.strip(),
            "model": "lightgbm-quantile p10/p50/p90 + mlp baseline",
            "features": features,
            "target": "log10(poll_wait_sec)",
            "calibration": {"log10_halfwidth": metrics["lightgbm"]["calibrated_halfwidth_log10"]},
            "train_days": sorted(train_df["_poll_day"].unique()),
            "test_days": sorted(test_df["_poll_day"].unique()),
            "data_source": "reconstructed",
        }, fh, indent=2)
    with open(os.path.join(out_dir, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)
    print(f"[done] artifacts -> {out_dir}")


if __name__ == "__main__":
    main()
