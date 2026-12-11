from datetime import datetime

from slurm_queue_time_pred.collect.thanos import _selector
from slurm_queue_time_pred.collect.user_view import (
    _asymptotical_raw_usage,
    _gres_gpus,
    compute_sshare2_metrics,
    time_features,
)


def test_gres_gpus():
    assert _gres_gpus("gpu:l40s:4(S:0-1)") == 4.0
    assert _gres_gpus("gpu:l40s:4(S:0-1),shard:l40s:16(S:0-1)") == 4.0
    assert _gres_gpus("gpu:l40s:2") == 2.0
    assert _gres_gpus("(null)") == 0.0
    assert _gres_gpus("") == 0.0
    assert _gres_gpus(None) == 0.0


def test_time_features_deterministic_and_cyclic():
    a = time_features(datetime(2026, 12, 9, 12, 0))
    b = time_features(datetime(2026, 12, 9, 12, 0))
    assert a == b
    assert abs(a["uv_hour_sin"]) < 1e-9
    assert abs(a["uv_hour_cos"] + 1.0) < 1e-9
    m = time_features(datetime(2026, 12, 9, 0, 0))
    assert abs(m["uv_hour_cos"] - 1.0) < 1e-9


def test_sshare2_math_matches_cvmfs():
    # Half-life 7d, calc period 5m -> asymptotical raw usage ~ 872,665
    factor = _asymptotical_raw_usage(7 * 86400.0, 300.0)
    assert 870_000 < factor < 875_000
    # 100% usage -> Scaled_LevelFS == 1.0, PercentUse == 100%
    scaled, pct = compute_sshare2_metrics(raw_shares=1000.0, raw_usage=1000.0 * factor, raw_usage_factor=factor)
    assert abs(scaled - 1.0) < 1e-6
    assert abs(pct - 100.0) < 1e-4


def test_thanos_selector_always_scopes_to_cluster():
    sel = _selector("slurm_cpus_total", {}, cluster="vulcan")
    assert 'cluster="vulcan"' in sel
    sel_a = _selector("slurm_account_levelfs", {"account": "aip-test"}, cluster="vulcan")
    assert 'cluster="vulcan"' in sel_a and 'account="aip-test"' in sel_a
