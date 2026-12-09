from datetime import datetime

from slurm_queue_time_pred.collect.user_view import (
    _gres_gpus,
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
    # noon: hour angle pi -> sin 0, cos -1
    assert abs(a["uv_hour_sin"]) < 1e-9
    assert abs(a["uv_hour_cos"] + 1.0) < 1e-9
    # midnight: cos +1
    m = time_features(datetime(2026, 12, 9, 0, 0))
    assert abs(m["uv_hour_cos"] - 1.0) < 1e-9


def test_time_features_dow_range():
    for day in range(7):
        f = time_features(datetime(2026, 12, 7 + day, 3, 0))
        assert -1.0 <= f["uv_dow_sin"] <= 1.0
        assert -1.0 <= f["uv_dow_cos"] <= 1.0
