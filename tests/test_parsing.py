from datetime import datetime

from slurm_queue_time_pred.collect.parsing import (
    account_class_code,
    parse_mem_mb,
    parse_mem_total_mb,
    parse_slurm_dt,
    parse_squeue_tres,
    parse_timelimit_sec,
    parse_tres,
    reason_code,
)


def test_parse_slurm_dt():
    assert parse_slurm_dt("2021-05-02T00:35:21") == datetime(2021, 5, 2, 0, 35, 21)
    assert parse_slurm_dt("2021-05-02 00:35:21") == datetime(2021, 5, 2, 0, 35, 21)
    assert parse_slurm_dt("Unknown") is None
    assert parse_slurm_dt("INVALID") is None
    assert parse_slurm_dt("") is None
    assert parse_slurm_dt(None) is None


def test_parse_mem_mb_and_total():
    assert parse_mem_mb("4000M") == 4000.0
    assert parse_mem_mb("384G") == 384.0 * 1024.0
    assert parse_mem_mb("4000Mc") == 4000.0
    assert parse_mem_mb("1T") == 1024.0 * 1024.0
    assert parse_mem_mb("0") == 0.0
    assert parse_mem_mb(None) == 0.0

    # c = per-CPU, n = per-node, ReqTRES['mem'] wins when present
    assert parse_mem_total_mb("4Gc", cpus=8, nodes=1) == 8 * 4 * 1024.0
    assert parse_mem_total_mb("64Gn", cpus=80, nodes=10) == 10 * 64 * 1024.0
    assert parse_mem_total_mb("4Gc", cpus=8, nodes=1, tres={"mem": 12345.0}) == 12345.0


def test_parse_timelimit_sec_and_invalid_tokens():
    assert parse_timelimit_sec("30") == 30.0 * 60.0
    assert parse_timelimit_sec("30:00") == 30.0 * 60.0
    assert parse_timelimit_sec("27:00:00") == 27.0 * 3600.0
    assert parse_timelimit_sec("2-12:00:00") == 2.0 * 86400.0 + 12.0 * 3600.0
    assert parse_timelimit_sec("UNLIMITED") == 0.0
    assert parse_timelimit_sec("Partition_Limit") == 0.0
    assert parse_timelimit_sec("INVALID") == 0.0
    assert parse_timelimit_sec("garbage:value") == 0.0


def test_parse_tres_no_double_counting_and_shards():
    # Exact key + typed key together MUST NOT double-count!
    tres = parse_tres("billing=96,cpu=96,mem=384000M,node=2,gres/gpu:l40s=4,gres/gpu=4")
    assert tres["cpu"] == 96
    assert tres["mem"] == 384000.0
    assert tres["gres/gpu"] == 4.0

    # Shards with both exact + typed keys MUST NOT double-count!
    sh = parse_tres("cpu=2,gres/shard:l40s=2,gres/shard=2,mem=16G,node=1")
    assert sh["gres/shard"] == 2.0
    assert sh.get("gres/gpu", 0.0) == 0.0

    # Subtypes only (no aggregate key) -> sum subtypes
    sub = parse_tres("gres/gpu:l40s=2,gres/gpu:a100=1")
    assert sub["gres/gpu"] == 3.0

    assert parse_tres("") == {}
    assert parse_tres(None) == {}


def test_parse_squeue_tres():
    # Running job with tres-alloc
    g, sh = parse_squeue_tres(tres_alloc="cpu=8,gres/gpu:l40s=4,gres/gpu=4,mem=64G,node=1", nodes=1)
    assert (g, sh) == (4.0, 0.0)
    # Pending multi-node job with tres-per-node
    g, sh = parse_squeue_tres(tres_per_node="gres/gpu:l40s:4", nodes=10)
    assert (g, sh) == (40.0, 0.0)
    # Pending shard job
    g, sh = parse_squeue_tres(tres_per_node="gres/shard:l40s:2", nodes=1)
    assert (g, sh) == (0.0, 2.0)


def test_reason_code_and_account_class():
    assert reason_code("Resources (username123@cluster)") == "Resources"
    assert reason_code("Priority") == "Priority"
    assert reason_code(None) == ""
    assert account_class_code("def-someone") == 0
    assert account_class_code("aip-example") == 1
    assert account_class_code("rrg-group") == 2
    assert account_class_code("cc-debug") == 5
