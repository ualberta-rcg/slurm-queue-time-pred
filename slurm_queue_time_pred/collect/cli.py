"""Collector CLI: history pull, submission-time replay, Thanos enrichment, live capture.

Usage (from repo root):
  python -m slurm_queue_time_pred.collect.cli pull-history [--months 6]
  python -m slurm_queue_time_pred.collect.cli build-replay [--ordering priority|fifo] [--workers 4]
  python -m slurm_queue_time_pred.collect.cli enrich-replay
  python -m slurm_queue_time_pred.collect.cli capture-live
  python -m slurm_queue_time_pred.collect.cli label-live [--min-age-hours 2] [--max-age-days 7]
  python -m slurm_queue_time_pred.collect.cli update-rolling-waits
  python -m slurm_queue_time_pred.collect.cli audit-thanos
"""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pull = sub.add_parser("pull-history", help="incremental sacct -> cached history.csv")
    p_pull.add_argument("--months", type=int, default=6)

    p_rep = sub.add_parser("build-replay", help="history.csv -> monthly submission-time replay")
    p_rep.add_argument("--ordering", choices=("priority", "fifo"), default="priority")
    p_rep.add_argument("--burst-cap", type=int, default=5)
    p_rep.add_argument("--workers", type=int, default=4)

    sub.add_parser("enrich-replay", help="join Vulcan-only Thanos history onto replay files")

    p_snap = sub.add_parser("build-snapshots", help="(legacy) noon-only snapshots")
    p_snap.add_argument("--ordering", choices=("fifo", "priority"), default="fifo")

    sub.add_parser("enrich", help="(legacy) enrich noon snapshots")
    sub.add_parser("capture-live", help="current queue -> anonymized live CSV")

    p_label = sub.add_parser("label-live", help="multi-day labeling of live captures")
    p_label.add_argument("--min-age-hours", type=float, default=2.0)
    p_label.add_argument("--max-age-days", type=float, default=7.0)
    p_label.add_argument("--max-chunks", type=int, default=15)
    p_label.add_argument("--min-age-days", type=float, default=None, help="(legacy alias)")

    sub.add_parser("update-rolling-waits", help="bake trailing 6h/24h waits -> rolling_waits.json")
    sub.add_parser("audit-thanos", help="Vulcan-only Thanos retention/sanity audit")

    args = parser.parse_args()

    from slurm_queue_time_pred.collect import live, reconstruct

    if args.cmd == "pull-history":
        reconstruct.pull_history(months=args.months)
    elif args.cmd == "build-replay":
        reconstruct.build_replay(
            ordering=args.ordering, burst_cap=args.burst_cap, workers=args.workers
        )
    elif args.cmd == "enrich-replay":
        from slurm_queue_time_pred.collect import enrich
        enrich.enrich_replay()
    elif args.cmd == "build-snapshots":
        reconstruct.build_snapshots(ordering=args.ordering)
    elif args.cmd == "enrich":
        from slurm_queue_time_pred.collect import enrich
        enrich.enrich_snapshots()
    elif args.cmd == "capture-live":
        live.capture_live()
    elif args.cmd == "label-live":
        min_h = args.min_age_days * 24.0 if args.min_age_days is not None else args.min_age_hours
        live.label_live_captures(
            min_age_hours=min_h,
            max_age_days=args.max_age_days,
            max_chunks_per_run=args.max_chunks,
        )
    elif args.cmd == "update-rolling-waits":
        live.update_rolling_waits()
    elif args.cmd == "audit-thanos":
        from slurm_queue_time_pred.collect import thanos
        print(thanos.audit().to_string())


if __name__ == "__main__":
    main()
