"""Vulcan nested-partition topology (clusterstats-inspired physical pool model).

On Vulcan (and other Alliance clusters), batch partitions overlap on nested
subsets of the same physical nodes by walltime bin:
  gpubase_{bygpu,bynode}_b1 (3h):  230 GPU nodes (920 GPUs, 4 shard nodes)
  gpubase_{bygpu,bynode}_b2 (12h): 215 GPU nodes (860 GPUs, 3 shard nodes)
  gpubase_{bygpu,bynode}_b3 (24h): 147 GPU nodes (588 GPUs, 3 shard nodes)
  gpubase_{bygpu,bynode}_b4 (3d):  147 GPU nodes (588 GPUs, 3 shard nodes)
  gpubase_{bygpu,bynode}_b5 (7d):   30 GPU nodes (120 GPUs, 1 shard node)
  gpubase_interac (8h):            244 GPU nodes (976 GPUs, 4 shard nodes)
  cpubase_{bycore,bynode}_b1..b5:    2 CPU nodes (128 CPUs, 0 GPUs)

Every GPU job in b1..b5 / bygpu / bynode competes on overlapping physical
nodes. `bin_overlap_weight(src_bin, dst_bin)` captures the fraction of
`src_bin` nodes that can also be occupied by `dst_bin` jobs.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass

GPUS_PER_NODE = 4.0
SHARDS_PER_SHARD_NODE = 16.0
CPUS_PER_GPU_NODE = 64.0
CPUS_PER_CPU_NODE = 64.0

# Static verified Vulcan baseline (used for historical replay and offline tests).
GPU_BIN_NODES = {
    0: 244.0,  # gpubase_interac
    1: 230.0,  # b1 (3h)
    2: 215.0,  # b2 (12h)
    3: 147.0,  # b3 (24h)
    4: 147.0,  # b4 (3d)
    5: 30.0,   # b5 (7d)
}
SHARD_BIN_NODES = {
    0: 4.0,
    1: 4.0,
    2: 3.0,
    3: 3.0,
    4: 3.0,
    5: 1.0,
}
CPU_BIN_NODES = {
    0: 2.0,
    1: 2.0,
    2: 2.0,
    3: 2.0,
    4: 2.0,
    5: 2.0,
}

# Pool ids: 0 = cpu, 1 = gpu, 2 = shard
POOL_CPU = 0
POOL_GPU = 1
POOL_SHARD = 2

_BIN_RE = re.compile(r"_b([1-5])\b")


@dataclass(frozen=True)
class PartitionInfo:
    pool: int
    walltime_bin: int
    is_interac: int
    is_bynode: int
    elig_nodes: float
    elig_gpus: float
    elig_shards: float
    elig_cpus: float


def walltime_to_bin(timelimit_sec: float) -> int:
    """Map requested walltime in seconds to Alliance b1..b5 bin."""
    if timelimit_sec <= 0:
        return 1
    if timelimit_sec <= 3 * 3600:
        return 1
    if timelimit_sec <= 12 * 3600:
        return 2
    if timelimit_sec <= 24 * 3600:
        return 3
    if timelimit_sec <= 3 * 86400:
        return 4
    return 5


def parse_partition_meta(
    partition: str | None,
    req_gpus: float = 0.0,
    req_shards: float = 0.0,
    timelimit_sec: float = 0.0,
) -> PartitionInfo:
    """Resolve physical pool, walltime bin, and eligible capacity for a job."""
    p = (partition or "").strip().lower()
    # Multi-partition strings (e.g. 'cpubase_bycore_b1,gpubase_bygpu_b1'): pick primary
    if "," in p:
        parts = [x.strip() for x in p.split(",") if x.strip()]
        if req_gpus > 0 or req_shards > 0:
            p = next((x for x in parts if "gpu" in x), parts[0])
        else:
            p = next((x for x in parts if "cpu" in x), parts[0])

    is_interac = 1 if "interac" in p else 0
    is_bynode = 1 if "bynode" in p else 0
    m = _BIN_RE.search(p)
    if is_interac:
        wbin = 0
    elif m:
        wbin = int(m.group(1))
    else:
        wbin = walltime_to_bin(timelimit_sec)

    if req_shards > 0:
        pool = POOL_SHARD
    elif req_gpus > 0 or p.startswith("gpubase"):
        pool = POOL_GPU
    else:
        pool = POOL_CPU

    if pool == POOL_SHARD:
        n_nodes = SHARD_BIN_NODES.get(wbin, 3.0)
        return PartitionInfo(
            pool=pool,
            walltime_bin=wbin,
            is_interac=is_interac,
            is_bynode=is_bynode,
            elig_nodes=n_nodes,
            elig_gpus=n_nodes * GPUS_PER_NODE,
            elig_shards=n_nodes * SHARDS_PER_SHARD_NODE,
            elig_cpus=n_nodes * CPUS_PER_GPU_NODE,
        )
    if pool == POOL_GPU:
        n_nodes = GPU_BIN_NODES.get(wbin, 147.0)
        return PartitionInfo(
            pool=pool,
            walltime_bin=wbin,
            is_interac=is_interac,
            is_bynode=is_bynode,
            elig_nodes=n_nodes,
            elig_gpus=n_nodes * GPUS_PER_NODE,
            elig_shards=0.0,
            elig_cpus=n_nodes * CPUS_PER_GPU_NODE,
        )
    n_nodes = CPU_BIN_NODES.get(wbin, 2.0)
    return PartitionInfo(
        pool=pool,
        walltime_bin=wbin,
        is_interac=is_interac,
        is_bynode=is_bynode,
        elig_nodes=n_nodes,
        elig_gpus=0.0,
        elig_shards=0.0,
        elig_cpus=n_nodes * CPUS_PER_CPU_NODE,
    )


def bin_overlap_weight(target_bin: int, other_bin: int, pool: int = POOL_GPU) -> float:
    """Fraction of `target_bin`'s eligible nodes that `other_bin` can also run on.

    Because Vulcan's partitions are nested (`b5 ⊂ b4 = b3 ⊂ b2 ⊂ b1 ⊂ interac`):
    - If `other_bin` has >= nodes than `target_bin` (shorter/equal walltime),
      every node of `target_bin` is eligible for `other_bin` -> weight 1.0.
    - If `other_bin` has fewer nodes (longer walltime), it competes on
      `|N(other)| / |N(target)|` of `target_bin`'s nodes.
    """
    if pool == POOL_CPU:
        return 1.0
    table = SHARD_BIN_NODES if pool == POOL_SHARD else GPU_BIN_NODES
    n_target = table.get(target_bin, 147.0)
    n_other = table.get(other_bin, 147.0)
    if n_target <= 0:
        return 0.0
    return min(n_other / n_target, 1.0)


def refresh_from_sinfo() -> dict[str, float]:
    """Optional live refresh of partition node counts via sinfo (returns partition->nodes)."""
    counts: dict[str, float] = {}
    try:
        out = subprocess.run(
            ["sinfo", "-h", "-o", "%P|%D"],
            capture_output=True, text=True, timeout=15.0, check=True,
        ).stdout
    except Exception:
        return counts
    for ln in out.splitlines():
        if "|" not in ln:
            continue
        p, d = ln.split("|", 1)
        p = p.strip().rstrip("*").lower()
        try:
            counts[p] = counts.get(p, 0.0) + float(d.strip())
        except ValueError:
            continue
    return counts
