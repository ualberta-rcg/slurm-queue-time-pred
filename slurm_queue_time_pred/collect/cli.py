"""Collector CLI: pull history, build reconstructed snapshots, capture live.

Usage (from repo root):
  python -m slurm_queue_time_pred.collect.cli pull-history [--months 6]
  python -m slurm_queue_time_pred.collect.cli build-snapshots [--ordering fifo]
  python -m slurm_queue_time_pred.collect.cli capture-live
"""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pull = sub.add_parser("pull-history", help="sacct -> cached history.csv")
    p_pull.add_argument("--months", type=int, default=6)

    p_snap = sub.add_parser("build-snapshots", help="history.csv -> labeled per-day CSVs")
    p_snap.add_argument("--ordering", choices=("fifo", "priority"), default="fifo")

    sub.add_parser("capture-live", help="current queue -> unlabeled live CSV")

    p_label = sub.add_parser("label-live", help="fill poll_wait_sec on old live captures")
    p_label.add_argument("--min-age-days", type=float, default=1.0)

    sub.add_parser("audit-thanos", help="retention/sanity audit of Thanos metrics")
    sub.add_parser("enrich", help="join Thanos history onto snapshots")

    args = parser.parse_args()

    from slurm_queue_time_pred.collect import live, reconstruct

    if args.cmd == "pull-history":
        reconstruct.pull_history(months=args.months)
    elif args.cmd == "build-snapshots":
        reconstruct.build_snapshots(ordering=args.ordering)
    elif args.cmd == "capture-live":
        live.capture_live()
    elif args.cmd == "label-live":
        live.label_live_captures(min_age_days=args.min_age_days)
    elif args.cmd == "audit-thanos":
        from slurm_queue_time_pred.collect import thanos
        print(thanos.audit().to_string())
    elif args.cmd == "enrich":
        from slurm_queue_time_pred.collect import enrich
        enrich.enrich_snapshots()


if __name__ == "__main__":
    main()
