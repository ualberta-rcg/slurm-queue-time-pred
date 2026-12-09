from datetime import datetime

from slurm_queue_time_pred.collect.parsing import (
    parse_mem_mb,
    parse_slurm_dt,
    parse_timelimit_sec,
    parse_tres,
    reason_code,
)


def test_parse_slurm_dt():
    assert parse_slurm_dt("2021-05-02T00:35:21") == datetime(2021, 5, 2, 0, 35, 21)
    assert parse_slurm_dt("2021-05-02 00:35:21") == datetime(2021, 5, 2, 0, 35, 21)
    assert parse_slurm_dt("Unknown") is None
    assert parse_slurm_dt("") is None
    assert parse_slurm_dt(None) is None


def test_parse_mem_mb():
    assert parse_mem_mb("4000M") == 4000.0
    assert parse_mem_mb("384G") == 384.0 * 1024.0
    assert parse_mem_mb("4000Mc") == 4000.0  # per-cpu suffix ignored here
    assert parse_mem_mb("1T") == 1024.0 * 1024.0
    assert parse_mem_mb("0") == 0.0
    assert parse_mem_mb(None) == 0.0


def test_parse_timelimit_sec():
    assert parse_timelimit_sec("30") == 30.0 * 60.0  # bare number = minutes
    assert parse_timelimit_sec("30:00") == 30.0 * 60.0
    assert parse_timelimit_sec("27:00:00") == 27.0 * 3600.0
    assert parse_timelimit_sec("2-12:00:00") == 2.0 * 86400.0 + 12.0 * 3600.0
    assert parse_timelimit_sec("UNLIMITED") == 0.0
    assert parse_timelimit_sec("Partition_Limit") == 0.0


def test_parse_tres():
    tres = parse_tres("billing=96,cpu=96,mem=384000M,node=2,gres/gpu:l40s=2")
    assert tres["cpu"] == 96
    assert tres["mem"] == 384000.0
    assert tres["gres/gpu"] == 2.0
    assert parse_tres("gres/gpu:l40s=1,gres/gpu=2")["gres/gpu"] == 3.0
    assert parse_tres("") == {}
    assert parse_tres(None) == {}


def test_reason_code_strips_pii():
    assert reason_code("Resources (username123@cluster)") == "Resources"
    assert reason_code("Priority") == "Priority"
    assert reason_code(None) == ""
