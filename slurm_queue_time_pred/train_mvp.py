"""Overhauled Vulcan wait-time training: submission-time replay + live data.

Trains and saves cluster-keyed artifacts under `models/<cluster>/<YYYY-MM-DD>/`:
  - model_p10.lgb, model_p50.lgb, model_p90.lgb  (Full LightGBM quantiles + Mondrian CQR)
  - model_cls_15m.lgb, model_cls_2h.lgb, model_cls_24h.lgb  (Platt-calibrated threshold probs)
  - privacy_p10.lgb, privacy_p50.lgb, privacy_p90.lgb  (Tier-A Privacy-Mode safe quantiles + CQR)
  - manifest.json  (canonical features, CQR deltas, Platt params, provenance)
  - metrics.json   (overall + stratified replay test, live vs squeue %S, feature importances)

Target: y = log10(max(wait_sec, 0) + 1.0) — preserves wait==0 instant starts!
Raw epoch timestamps and random hashed IDs (user_id, account_id) are strictly forbidden.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import subprocess
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import brier_score_loss, roc_auc_score

from slurm_queue_time_pred.collect.features import (
    ALL_MODEL_FEATURES,
    FORBIDDEN_COLUMNS,
    TIER_A_FEATURES,
)

CLUSTER = os.environ.get("SLURMQP_CLUSTER") or os.environ.get("CC_CLUSTER", "default")
THRESHOLDS = [("15m", 900.0), ("2h", 7200.0), ("24h", 86400.0)]


def default_data_dir() -> str:
    return os.environ.get("SLURMQP_DATA_DIR", os.path.join(".", "data", "sqtp"))


def _poll_day_of(path: str, df: pd.DataFrame) -> pd.Series:
    if "poll_time" in df.columns:
        s = df["poll_time"].astype(str).str.slice(0, 10)
        if s.str.match(r"^\d{4}-\d{2}-\d{2}$").mean() > 0.9:
            return s
    name = os.path.basename(path)
    m = re.search(r"(\d{4}-\d{2}-\d{2})", name)
    if m:
        return pd.Series(m.group(1), index=df.index)
    m = re.search(r"(\d{8})T\d{6}", name)
    day = f"{m.group(1)[:4]}-{m.group(1)[4:6]}-{m.group(1)[6:]}" if m else name
    return pd.Series(day, index=df.index)


def load_training_data(data_dir: str) -> pd.DataFrame:
    """Load enriched replay (fallback replay -> snapshots) + labeled live captures."""
    frames = []
    loaded_src = None
    for sub, pat in (
        ("replay_enriched", "*.csv.gz"),
        ("replay", "*.csv.gz"),
        ("snapshots_enriched", "*.csv"),
        ("snapshots", "*.csv"),
    ):
        files = sorted(glob.glob(os.path.join(data_dir, CLUSTER, sub, pat)))
        if files:
            loaded_src = sub
            for f in files:
                df = pd.read_csv(f, low_memory=False)
                if not len(df):
                    continue
                df["_poll_day"] = _poll_day_of(f, df)
                if "source" not in df.columns:
                    df["source"] = sub
                frames.append(df)
            break

    if not frames:
        raise SystemExit(
            f"no replay/snapshot files under {data_dir}/{CLUSTER}/ — run build-replay first"
        )

    # Include labeled live captures (started or censored)
    n_live_files = 0
    live_files = sorted(glob.glob(os.path.join(data_dir, CLUSTER, "live", "*.csv")))
    for f in live_files:
        df = pd.read_csv(f, low_memory=False)
        if not len(df) or "poll_wait_sec" not in df.columns:
            continue
        has_lbl = df["poll_wait_sec"].notna()
        if "label_status" in df.columns:
            has_lbl = has_lbl | df["label_status"].isin(["censored_cancelled", "censored_expired"])
        if not has_lbl.any():
            continue
        df = df.loc[has_lbl].copy()
        # Normalize legacy live column name timelimit_sec -> time_limit_sec
        if "timelimit_sec" in df.columns and "time_limit_sec" not in df.columns:
            df["time_limit_sec"] = df["timelimit_sec"]
        if "slurm_estimate_wait_sec" in df.columns and "slurm_estimate_log10" not in df.columns:
            ew = pd.to_numeric(df["slurm_estimate_wait_sec"], errors="coerce")
            df["slurm_estimate_log10"] = np.where(ew >= 0, np.log10(ew + 1.0), np.nan)
        df["_poll_day"] = _poll_day_of(f, df)
        df["source"] = "live"
        frames.append(df)
        n_live_files += 1

    print(f"[load] source={loaded_src} + {n_live_files} labeled live files", flush=True)
    df_all = pd.concat(frames, ignore_index=True)
    if "label_status" not in df_all.columns:
        df_all["label_status"] = np.where(df_all["poll_wait_sec"].notna(), "started", "pending")
    if "censored_wait_sec" not in df_all.columns:
        df_all["censored_wait_sec"] = np.nan
    if "sample_weight" not in df_all.columns:
        df_all["sample_weight"] = 1.0
    else:
        df_all["sample_weight"] = df_all["sample_weight"].fillna(1.0)
    return df_all


def select_features(df: pd.DataFrame, allowed: list[str]) -> list[str]:
    """Keep canonical allowed features present in df with at least some finite values."""
    cols = []
    for c in allowed:
        if c in FORBIDDEN_COLUMNS or c not in df.columns:
            continue
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().any():
            cols.append(c)
    return cols


def to_matrix(df: pd.DataFrame, features: list[str]) -> np.ndarray:
    mat = np.empty((len(df), len(features)), dtype=np.float64)
    for j, c in enumerate(features):
        if c in df.columns:
            arr = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64, copy=True)
            arr[~np.isfinite(arr)] = np.nan
            mat[:, j] = arr
        else:
            mat[:, j] = np.nan
    return mat


def chronological_4way_split(
    df: pd.DataFrame,
    valid_frac: float = 0.10,
    calib_frac: float = 0.08,
    test_frac: float = 0.10,
):
    """Strict chronological split by calendar day: Train | Valid-ES | Calib | Test."""
    days = sorted(df["_poll_day"].dropna().unique())
    n_days = len(days)
    if n_days < 4:
        raise SystemExit(f"need >= 4 distinct days to split, found {n_days}")
    n_test = max(1, int(round(n_days * test_frac)))
    n_calib = max(1, int(round(n_days * calib_frac)))
    n_valid = max(1, int(round(n_days * valid_frac)))
    while (n_test + n_calib + n_valid) >= n_days:
        n_test = max(1, n_test - 1)
        if (n_test + n_calib + n_valid) >= n_days:
            n_valid = max(1, n_valid - 1)
        if (n_test + n_calib + n_valid) >= n_days:
            n_calib = max(1, n_calib - 1)

    test_days = set(days[-n_test:])
    calib_days = set(days[-(n_test + n_calib):-n_test])
    valid_days = set(days[-(n_test + n_calib + n_valid):-(n_test + n_calib)])
    train_days = set(days) - test_days - calib_days - valid_days
    return (
        df[df["_poll_day"].isin(train_days)],
        df[df["_poll_day"].isin(valid_days)],
        df[df["_poll_day"].isin(calib_days)],
        df[df["_poll_day"].isin(test_days)],
    )


def compute_sample_weights(df: pd.DataFrame, max_day_str: str) -> np.ndarray:
    """Recency decay (90d half-scale) x live-source upweight (3x) x burst sample_weight."""
    max_dt = pd.Timestamp(max_day_str)
    days_dt = pd.to_datetime(df["_poll_day"], errors="coerce").fillna(max_dt)
    age_days = np.clip((max_dt - days_dt).dt.total_seconds().to_numpy() / 86400.0, 0.0, 365.0)
    recency = np.exp(-age_days / 90.0)
    src_w = np.where(df["source"].to_numpy() == "live", 3.0, 1.0)
    base_w = df["sample_weight"].to_numpy(dtype=np.float64)
    return base_w * recency * src_w


def train_lgb_quantile(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xva: np.ndarray,
    yva: np.ndarray,
    alpha: float,
    wtr: np.ndarray | None = None,
    wva: np.ndarray | None = None,
    feature_names: list[str] | None = None,
    n_threads: int = 4,
):
    import lightgbm as lgb

    params = dict(
        objective="quantile",
        alpha=alpha,
        learning_rate=0.03,
        num_leaves=63,
        min_data_in_leaf=80,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=1,
        reg_lambda=5.0,
        num_threads=n_threads,
        verbose=-1,
        seed=42,
    )
    dtrain = lgb.Dataset(Xtr, label=ytr, weight=wtr, feature_name=feature_names or "auto")
    dvalid = lgb.Dataset(Xva, label=yva, weight=wva, reference=dtrain, feature_name=feature_names or "auto")
    return lgb.train(
        params,
        dtrain,
        num_boost_round=2500,
        valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )


def train_lgb_huber(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xva: np.ndarray,
    yva: np.ndarray,
    wtr: np.ndarray | None = None,
    wva: np.ndarray | None = None,
    feature_names: list[str] | None = None,
    n_threads: int = 4,
):
    import lightgbm as lgb

    params = dict(
        objective="huber",
        learning_rate=0.03,
        num_leaves=63,
        min_data_in_leaf=80,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=1,
        reg_lambda=5.0,
        num_threads=n_threads,
        verbose=-1,
        seed=42,
    )
    dtrain = lgb.Dataset(Xtr, label=ytr, weight=wtr, feature_name=feature_names or "auto")
    dvalid = lgb.Dataset(Xva, label=yva, weight=wva, reference=dtrain, feature_name=feature_names or "auto")
    return lgb.train(
        params,
        dtrain,
        num_boost_round=2500,
        valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )


def train_lgb_binary(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xva: np.ndarray,
    yva: np.ndarray,
    wtr: np.ndarray | None = None,
    wva: np.ndarray | None = None,
    feature_names: list[str] | None = None,
    n_threads: int = 4,
):
    import lightgbm as lgb

    params = dict(
        objective="binary",
        metric="binary_logloss",
        learning_rate=0.03,
        num_leaves=63,
        min_data_in_leaf=80,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=1,
        reg_lambda=5.0,
        num_threads=n_threads,
        verbose=-1,
        seed=42,
    )
    dtrain = lgb.Dataset(Xtr, label=ytr, weight=wtr, feature_name=feature_names or "auto")
    dvalid = lgb.Dataset(Xva, label=yva, weight=wva, reference=dtrain, feature_name=feature_names or "auto")
    return lgb.train(
        params,
        dtrain,
        num_boost_round=2000,
        valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(80, verbose=False)],
    )


# ---------------------------------------------------------------------------
# Conformalized Quantile Regression (Mondrian CQR) & Platt Calibration
# ---------------------------------------------------------------------------

def fit_mondrian_cqr(
    q10: np.ndarray,
    q90: np.ndarray,
    y_cal: np.ndarray,
    is_gpu_cal: np.ndarray,
    target_coverage: float = 0.80,
    min_stratum_n: int = 500,
) -> dict:
    """Fit finite-sample CQR offsets globally and stratified by `is_gpu`."""
    lo = np.minimum(q10, q90)
    hi = np.maximum(q10, q90)
    scores = np.maximum(lo - y_cal, y_cal - hi)

    def _q_finite(arr: np.ndarray) -> float:
        n = len(arr)
        if n == 0:
            return 0.0
        level = min(math.ceil(target_coverage * (n + 1)) / n, 1.0)
        return float(np.quantile(arr, level, method="higher"))

    delta_global = _q_finite(scores)
    by_gpu = {}
    for g_val in (0, 1):
        m = (is_gpu_cal == g_val)
        by_gpu[str(g_val)] = _q_finite(scores[m]) if m.sum() >= min_stratum_n else delta_global

    return {
        "method": "cqr_mondrian",
        "target_coverage": target_coverage,
        "delta_global": delta_global,
        "delta_by_is_gpu": by_gpu,
    }


def apply_mondrian_cqr(
    q10: np.ndarray,
    q50: np.ndarray,
    q90: np.ndarray,
    is_gpu: np.ndarray,
    calib: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply CQR offsets with non-crossing enforcement."""
    d_glob = float(calib.get("delta_global", 0.0))
    by_g = calib.get("delta_by_is_gpu", {})
    deltas = np.where(
        is_gpu == 1,
        float(by_g.get("1", d_glob)),
        float(by_g.get("0", d_glob)),
    )
    lo = np.maximum(np.minimum(q10, q50) - deltas, 0.0)
    hi = np.maximum(np.maximum(q90, q50) + deltas, lo)
    mid = np.clip(q50, lo, hi)
    return lo, mid, hi


def _logit(p: np.ndarray) -> np.ndarray:
    p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p_c / (1.0 - p_c))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def fit_platt(p_cal: np.ndarray, y_cal: np.ndarray) -> tuple[float, float]:
    """Fit 2-parameter Platt scaling sigmoid(a * logit(p) + b) via L-BFGS."""
    z = _logit(p_cal)
    y = y_cal.astype(np.float64)

    def nll(params):
        a, b = params
        prob = _sigmoid(a * z + b)
        eps = 1e-9
        return -float(np.mean(y * np.log(prob + eps) + (1.0 - y) * np.log(1.0 - prob + eps)))

    res = minimize(nll, x0=[1.0, 0.0], method="BFGS")
    return float(res.x[0]), float(res.x[1])


def expected_calibration_error(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    if n == 0:
        return float("nan")
    for i in range(n_bins):
        m = (p >= bins[i]) & (p <= bins[i + 1] if i == n_bins - 1 else p < bins[i + 1])
        if m.any():
            ece += (m.sum() / n) * abs(float(p[m].mean()) - float(y[m].mean()))
    return float(ece)


def regression_metrics(
    y_true: np.ndarray,
    p10: np.ndarray,
    p50: np.ndarray,
    p90: np.ndarray,
    y_train_mean: float,
) -> dict:
    if len(y_true) == 0:
        return {"n": 0}
    mse = float(np.mean((y_true - p50) ** 2))
    mae = float(np.mean(np.abs(y_true - p50)))
    const_mse = float(np.mean((y_true - y_train_mean) ** 2))
    cov = float(np.mean((p10 <= y_true) & (y_true <= p90)))
    true_s = np.maximum(10.0 ** y_true - 1.0, 0.0)
    pred_s = np.maximum(10.0 ** p50 - 1.0, 0.0)
    p10_s = np.maximum(10.0 ** p10 - 1.0, 0.0)
    p90_s = np.maximum(10.0 ** p90 - 1.0, 0.0)
    err_s = np.abs(pred_s - true_s)
    width_ratio = float(np.median((p90_s + 1.0) / (p10_s + 1.0)))
    within_2x = float(np.mean((pred_s + 60.0 <= 2.0 * (true_s + 60.0)) & (true_s + 60.0 <= 2.0 * (pred_s + 60.0))))
    return {
        "n": int(len(y_true)),
        "log10_mse": round(mse, 4),
        "log10_mae": round(mae, 4),
        "constant_log10_mse": round(const_mse, 4),
        "improvement_over_constant": round((const_mse - mse) / const_mse, 4) if const_mse > 0 else None,
        "cqr_coverage": round(cov, 4),
        "median_width_ratio": round(width_ratio, 2),
        "median_abs_err_sec": round(float(np.median(err_s)), 1),
        "p90_abs_err_sec": round(float(np.percentile(err_s, 90)), 1),
        "within_2x_plus60s": round(within_2x, 4),
    }


def train_mlp_baseline(Xtr, ytr, Xva, yva, Xte, yte, epochs=40, batch_size=1024):
    """Fixed MLP baseline: imputes NaN with train medians and evaluates on normalized Zte."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from slurm_queue_time_pred.wait_time_prediction.model import NN

    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    Xtr_i = np.where(np.isnan(Xtr), med, Xtr)
    Xva_i = np.where(np.isnan(Xva), med, Xva)
    Xte_i = np.where(np.isnan(Xte), med, Xte)

    mus = Xtr_i.mean(axis=0, keepdims=True)
    sigmas = Xtr_i.std(axis=0, keepdims=True) + 1e-4
    Ztr = np.clip((Xtr_i - mus) / sigmas, -10.0, 10.0)
    Zva = np.clip((Xva_i - mus) / sigmas, -10.0, 10.0)
    Zte = np.clip((Xte_i - mus) / sigmas, -10.0, 10.0)

    model = NN(input_size=Xtr.shape[1], output_size=1, hidden_size=128, nbr_layers=4)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loader = DataLoader(
        TensorDataset(torch.tensor(Ztr).float(), torch.tensor(ytr).float()),
        batch_size=batch_size,
        shuffle=True,
    )
    Xva_t = torch.tensor(Zva).float()
    yva_t = torch.tensor(yva).float()
    best_val, best_state, patience = np.inf, None, 0
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(model(xb).squeeze(-1), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            val = torch.nn.functional.mse_loss(model(Xva_t).squeeze(-1), yva_t).item()
        if val < best_val - 1e-4:
            best_val = val
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= 5:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        preds = model(torch.tensor(Zte).float()).squeeze(-1).numpy()
    test_mse = float(np.mean((yte - preds) ** 2))
    return model, med, mus, sigmas, best_val, test_mse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=default_data_dir())
    parser.add_argument("--out-root", default=os.path.join("models", CLUSTER))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--with-mlp", action="store_true", help="also train fixed MLP baseline")
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()

    df_all = load_training_data(args.data_dir)
    df_all = df_all.replace([np.inf, -np.inf], np.nan)

    # Regression rows: started jobs with wait_sec >= 0 (INCLUDES wait == 0 instant starts!)
    started = df_all[
        (df_all["label_status"] == "started")
        & df_all["poll_wait_sec"].notna()
        & (df_all["poll_wait_sec"] >= 0.0)
    ].copy()
    started["y"] = np.log10(started["poll_wait_sec"].to_numpy(dtype=np.float64) + 1.0)

    n_days = started["_poll_day"].nunique()
    n_instant = int((started["poll_wait_sec"] <= 60.0).sum())
    n_live = int((started["source"] == "live").sum())
    print(
        f"[data] {len(started):,} started rows across {n_days} days "
        f"({n_instant:,} <=60s [{n_instant/max(len(started),1):.1%}], {n_live:,} live)",
        flush=True,
    )

    tr_df, va_df, cal_df, te_df = chronological_4way_split(started)
    full_features = select_features(started, ALL_MODEL_FEATURES)
    priv_features = select_features(started, TIER_A_FEATURES)
    assert not (set(full_features) & FORBIDDEN_COLUMNS), "forbidden column leaked!"
    assert not (set(priv_features) & FORBIDDEN_COLUMNS), "forbidden column leaked!"

    print(
        f"[data] full={len(full_features)} feats, privacy={len(priv_features)} feats; "
        f"train/valid/calib/test = {len(tr_df):,}/{len(va_df):,}/{len(cal_df):,}/{len(te_df):,}",
        flush=True,
    )

    max_train_day = str(tr_df["_poll_day"].max())
    wtr = compute_sample_weights(tr_df, max_train_day)
    wva = compute_sample_weights(va_df, str(va_df["_poll_day"].max()))

    Xtr, ytr = to_matrix(tr_df, full_features), tr_df["y"].to_numpy()
    Xva, yva = to_matrix(va_df, full_features), va_df["y"].to_numpy()
    Xcal, ycal = to_matrix(cal_df, full_features), cal_df["y"].to_numpy()
    Xte, yte = to_matrix(te_df, full_features), te_df["y"].to_numpy()
    is_gpu_cal = pd.to_numeric(cal_df.get("is_gpu", 0), errors="coerce").fillna(0).to_numpy(dtype=int)
    is_gpu_te = pd.to_numeric(te_df.get("is_gpu", 0), errors="coerce").fillna(0).to_numpy(dtype=int)
    ytr_mean = float(ytr.mean())

    out_dir = os.path.join(args.out_root, datetime.now().strftime("%Y-%m-%d"))
    os.makedirs(out_dir, exist_ok=True)

    # --- 1. Full LightGBM Quantile Models + Mondrian CQR --------------------
    fitted_full = {}
    for alpha in (0.10, 0.50, 0.90):
        m = train_lgb_quantile(
            Xtr, ytr, Xva, yva, alpha, wtr=wtr, wva=wva,
            feature_names=full_features, n_threads=args.threads,
        )
        fitted_full[alpha] = m
        m.save_model(os.path.join(out_dir, f"model_p{int(alpha * 100)}.lgb"))
        print(f"[full-lgbm] q{int(alpha*100)} best_iter={m.best_iteration}", flush=True)

    cqr_full = fit_mondrian_cqr(
        fitted_full[0.10].predict(Xcal),
        fitted_full[0.90].predict(Xcal),
        ycal,
        is_gpu_cal,
        target_coverage=0.80,
    )
    te_p10, te_p50, te_p90 = apply_mondrian_cqr(
        fitted_full[0.10].predict(Xte),
        fitted_full[0.50].predict(Xte),
        fitted_full[0.90].predict(Xte),
        is_gpu_te,
        cqr_full,
    )
    overall_m = regression_metrics(yte, te_p10, te_p50, te_p90, ytr_mean)
    print(
        f"[full-lgbm] TEST log10-MSE {overall_m['log10_mse']} vs const {overall_m['constant_log10_mse']} "
        f"({overall_m['improvement_over_constant']:.1%} better), CQR cov {overall_m['cqr_coverage']:.1%}, "
        f"width_ratio {overall_m['median_width_ratio']}x, med_err {overall_m['median_abs_err_sec']/60:.1f}m",
        flush=True,
    )

    # Huber benchmark
    m_huber = train_lgb_huber(
        Xtr, ytr, Xva, yva, wtr=wtr, wva=wva,
        feature_names=full_features, n_threads=args.threads,
    )
    huber_pred = m_huber.predict(Xte)
    huber_mse = float(np.mean((yte - huber_pred) ** 2))
    print(f"[full-huber] TEST log10-MSE {huber_mse:.4f}", flush=True)

    # Stratified evaluation on test split
    stratified = {}
    stratified["cpu"] = regression_metrics(
        yte[is_gpu_te == 0], te_p10[is_gpu_te == 0], te_p50[is_gpu_te == 0], te_p90[is_gpu_te == 0], ytr_mean
    )
    stratified["gpu"] = regression_metrics(
        yte[is_gpu_te == 1], te_p10[is_gpu_te == 1], te_p50[is_gpu_te == 1], te_p90[is_gpu_te == 1], ytr_mean
    )
    if "walltime_bin" in te_df.columns:
        wb_te = pd.to_numeric(te_df["walltime_bin"], errors="coerce").fillna(-1).to_numpy(dtype=int)
        for b in range(1, 6):
            bm = (is_gpu_te == 1) & (wb_te == b)
            if bm.sum() >= 20:
                stratified[f"gpu_b{b}"] = regression_metrics(
                    yte[bm], te_p10[bm], te_p50[bm], te_p90[bm], ytr_mean
                )
    if "is_whole_node" in te_df.columns:
        wn_te = pd.to_numeric(te_df["is_whole_node"], errors="coerce").fillna(0).to_numpy(dtype=int)
        for label, mask in (("whole_node", wn_te == 1), ("partial_node", wn_te == 0)):
            if mask.sum() >= 20:
                stratified[label] = regression_metrics(
                    yte[mask], te_p10[mask], te_p50[mask], te_p90[mask], ytr_mean
                )
    if "eligible_age_sec" in te_df.columns:
        ea_te = pd.to_numeric(te_df["eligible_age_sec"], errors="coerce").fillna(0).to_numpy()
        for label, mask in (("submit_time", ea_te == 0), ("mid_wait", ea_te > 0)):
            if mask.sum() >= 20:
                stratified[label] = regression_metrics(
                    yte[mask], te_p10[mask], te_p50[mask], te_p90[mask], ytr_mean
                )

    # Top-20 feature importances
    gains = fitted_full[0.50].feature_importance("gain")
    tot_gain = float(gains.sum()) or 1.0
    top_feats = [
        {"feature": f, "gain_pct": round(float(g / tot_gain), 4)}
        for f, g in sorted(zip(full_features, gains), key=lambda x: -x[1])[:20]
    ]
    print("[top-5 feats]", [(x["feature"], f"{x['gain_pct']:.1%}") for x in top_feats[:5]], flush=True)

    # --- 2. Threshold Binary Classifiers (using censored jobs!) + Platt -----
    train_days = set(tr_df["_poll_day"].unique())
    valid_days = set(va_df["_poll_day"].unique())
    calib_days = set(cal_df["_poll_day"].unique())
    test_days = set(te_df["_poll_day"].unique())

    cls_metrics = {}
    platt_params = {}
    for name, thresh_s in THRESHOLDS:
        # Include started jobs AND pending-cancelled jobs that waited > thresh_s (exact negatives!)
        is_st = (df_all["label_status"] == "started") & df_all["poll_wait_sec"].notna() & (df_all["poll_wait_sec"] >= 0)
        is_cn_neg = (
            df_all["label_status"].isin(["censored_cancelled", "censored_expired"])
            & df_all["censored_wait_sec"].notna()
            & (df_all["censored_wait_sec"] > thresh_s)
        )
        sub = df_all[is_st | is_cn_neg].copy()
        y_bin = np.where(is_st.loc[sub.index], (sub["poll_wait_sec"] <= thresh_s).astype(int), 0)
        sub["_ybin"] = y_bin

        c_tr = sub[sub["_poll_day"].isin(train_days)]
        c_va = sub[sub["_poll_day"].isin(valid_days)]
        c_cal = sub[sub["_poll_day"].isin(calib_days)]
        c_te = sub[sub["_poll_day"].isin(test_days)]
        if len(c_tr) < 100 or len(c_te) < 20 or len(np.unique(c_tr["_ybin"])) < 2:
            continue

        clf = train_lgb_binary(
            to_matrix(c_tr, full_features),
            c_tr["_ybin"].to_numpy(),
            to_matrix(c_va, full_features),
            c_va["_ybin"].to_numpy(),
            wtr=compute_sample_weights(c_tr, max_train_day),
            wva=compute_sample_weights(c_va, str(va_df["_poll_day"].max())),
            feature_names=full_features,
            n_threads=args.threads,
        )
        clf.save_model(os.path.join(out_dir, f"model_cls_{name}.lgb"))
        p_cal_raw = clf.predict(to_matrix(c_cal, full_features))
        a, b = fit_platt(p_cal_raw, c_cal["_ybin"].to_numpy())
        platt_params[name] = {"a": a, "b": b, "threshold_sec": thresh_s}

        p_te_raw = clf.predict(to_matrix(c_te, full_features))
        p_te = _sigmoid(a * _logit(p_te_raw) + b)
        y_te_b = c_te["_ybin"].to_numpy()
        auc = float(roc_auc_score(y_te_b, p_te)) if len(np.unique(y_te_b)) == 2 else float("nan")
        brier = float(brier_score_loss(y_te_b, p_te))
        ece = expected_calibration_error(p_te, y_te_b)
        cls_metrics[name] = {
            "n_test": int(len(c_te)),
            "pos_rate": round(float(y_te_b.mean()), 4),
            "roc_auc": round(auc, 4),
            "brier": round(brier, 4),
            "ece": round(ece, 4),
            "n_censored_neg_train": int((c_tr["label_status"] != "started").sum()),
        }
        print(f"[cls-{name}] AUC={auc:.4f} Brier={brier:.4f} ECE={ece:.4f}", flush=True)

    # --- 3. Privacy-Mode Models (Tier A features only + CQR) ----------------
    Xtr_p = to_matrix(tr_df, priv_features)
    Xva_p = to_matrix(va_df, priv_features)
    Xcal_p = to_matrix(cal_df, priv_features)
    Xte_p = to_matrix(te_df, priv_features)
    fitted_priv = {}
    for alpha in (0.10, 0.50, 0.90):
        m = train_lgb_quantile(
            Xtr_p, ytr, Xva_p, yva, alpha, wtr=wtr, wva=wva,
            feature_names=priv_features, n_threads=args.threads,
        )
        fitted_priv[alpha] = m
        m.save_model(os.path.join(out_dir, f"privacy_p{int(alpha * 100)}.lgb"))

    cqr_priv = fit_mondrian_cqr(
        fitted_priv[0.10].predict(Xcal_p),
        fitted_priv[0.90].predict(Xcal_p),
        ycal,
        is_gpu_cal,
        target_coverage=0.80,
    )
    pr_p10, pr_p50, pr_p90 = apply_mondrian_cqr(
        fitted_priv[0.10].predict(Xte_p),
        fitted_priv[0.50].predict(Xte_p),
        fitted_priv[0.90].predict(Xte_p),
        is_gpu_te,
        cqr_priv,
    )
    priv_m = regression_metrics(yte, pr_p10, pr_p50, pr_p90, ytr_mean)
    print(
        f"[privacy-lgbm] TEST log10-MSE {priv_m['log10_mse']} ({priv_m['improvement_over_constant']:.1%} better), "
        f"CQR cov {priv_m['cqr_coverage']:.1%}",
        flush=True,
    )

    # --- 4. Live-labeled head-to-head vs Slurm squeue %S --------------------
    live_bench = {}
    live_te = te_df[te_df["source"] == "live"] if (te_df["source"] == "live").any() else started[started["source"] == "live"]
    if len(live_te) >= 20:
        is_oos = bool((te_df["source"] == "live").any())
        Xl = to_matrix(live_te, full_features)
        Xl_p = to_matrix(live_te, priv_features)
        yl = live_te["y"].to_numpy()
        ig_l = pd.to_numeric(live_te.get("is_gpu", 0), errors="coerce").fillna(0).to_numpy(dtype=int)
        lp10, lp50, lp90 = apply_mondrian_cqr(
            fitted_full[0.10].predict(Xl), fitted_full[0.50].predict(Xl),
            fitted_full[0.90].predict(Xl), ig_l, cqr_full,
        )
        pp10, pp50, pp90 = apply_mondrian_cqr(
            fitted_priv[0.10].predict(Xl_p), fitted_priv[0.50].predict(Xl_p),
            fitted_priv[0.90].predict(Xl_p), ig_l, cqr_priv,
        )
        live_bench = {
            "out_of_sample": is_oos,
            "full_model": regression_metrics(yl, lp10, lp50, lp90, ytr_mean),
            "privacy_model": regression_metrics(yl, pp10, pp50, pp90, ytr_mean),
        }
        if "slurm_estimate_wait_sec" in live_te.columns:
            est_s = pd.to_numeric(live_te["slurm_estimate_wait_sec"], errors="coerce").to_numpy()
            has_est = np.isfinite(est_s) & (est_s >= 0)
            if has_est.sum() >= 10:
                y_est = np.log10(est_s[has_est] + 1.0)
                live_bench["slurm_squeue_S_subset"] = {
                    "n": int(has_est.sum()),
                    "slurm_S_log10_mse": round(float(np.mean((yl[has_est] - y_est) ** 2)), 4),
                    "full_model_log10_mse": round(float(np.mean((yl[has_est] - lp50[has_est]) ** 2)), 4),
                    "privacy_model_log10_mse": round(float(np.mean((yl[has_est] - pp50[has_est]) ** 2)), 4),
                    "constant_log10_mse": round(float(np.mean((yl[has_est] - ytr_mean) ** 2)), 4),
                }
                print("[live-vs-S]", live_bench["slurm_squeue_S_subset"], flush=True)

    # --- 5. Optional fixed MLP baseline -------------------------------------
    mlp_m = {"skipped": True}
    if args.with_mlp:
        try:
            import torch

            mlp, med, mus, sigmas, best_val, mlp_mse = train_mlp_baseline(
                Xtr, ytr, Xva, yva, Xte, yte, epochs=args.epochs
            )
            mlp_m = {"test_log10_mse": round(mlp_mse, 4), "best_valid_log10_mse": round(best_val, 4)}
            torch.save(
                {
                    "state_dict": mlp.state_dict(),
                    "features": full_features,
                    "medians": med.tolist(),
                    "mus": mus.tolist(),
                    "sigmas": sigmas.tolist(),
                    "hidden_size": 128,
                    "nbr_layers": 4,
                },
                os.path.join(out_dir, "model.pt"),
            )
            print(f"[mlp] TEST log10-MSE {mlp_mse:.4f} (valid {best_val:.4f})", flush=True)
        except Exception as exc:
            mlp_m = {"error": str(exc)}
            print(f"[mlp] failed: {exc}", flush=True)

    # --- Write manifest.json & metrics.json ---------------------------------
    git_sha = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    manifest = {
        "cluster": CLUSTER,
        "schema_version": 2,
        "created": datetime.now().isoformat(timespec="seconds"),
        "git_sha": git_sha,
        "target": "log10(wait_sec + 1)",
        "features": full_features,
        "privacy_features": priv_features,
        "calibration": cqr_full,
        "privacy_calibration": cqr_priv,
        "thresholds": platt_params,
        "train_days": sorted(str(d) for d in train_days),
        "valid_days": sorted(str(d) for d in valid_days),
        "calib_days": sorted(str(d) for d in calib_days),
        "test_days": sorted(str(d) for d in test_days),
        "n_live_rows": n_live,
    }
    metrics = {
        "n_rows": {
            "train": len(tr_df),
            "valid": len(va_df),
            "calib": len(cal_df),
            "test": len(te_df),
            "live_started": n_live,
        },
        "target": "log10(wait_sec + 1)",
        "lightgbm_full": overall_m,
        "lightgbm_huber_log10_mse": round(huber_mse, 4),
        "lightgbm_privacy": priv_m,
        "stratified_test": stratified,
        "threshold_classifiers": cls_metrics,
        "live_benchmark": live_bench,
        "top_features_p50": top_feats,
        "mlp": mlp_m,
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    with open(os.path.join(out_dir, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)
    print(f"[done] v2 artifacts -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
