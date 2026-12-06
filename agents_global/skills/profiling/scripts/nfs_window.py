# /// script
# requires-python = ">=3.10"
# ///
"""Totals of an nfs_sampler.py CSV over time windows: how many RPCs of each kind a phase sent from the node, how many
MB it read and wrote, and their mean round trip, e.g. the metadata calls (GETATTR, LOOKUP, ACCESS) of a startup scan
between two logged timestamps, to compare arms by work done rather than by wall time on a shared, noisy file server.

Each row's rates count for the interval since the previous row; a row belongs to a window when its interval ends
inside it. Round trips are weighted by RPC count.

Usage: uv run --script nfs_window.py node.csv --window START END [--window START END ...] [--label NAME ...]
       (START/END: unix seconds; with --relative, seconds after the CSV's first row)
"""

import argparse
import csv


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv")
    parser.add_argument("--window", nargs=2, type=float, action="append", required=True, metavar=("START", "END"))
    parser.add_argument("--label", action="append", default=[])
    parser.add_argument("--relative", action="store_true")
    args = parser.parse_args()

    with open(args.csv) as f:
        rows = list(csv.DictReader(f))
    times = [float(row["time"]) for row in rows]
    kinds = [name[: -len("_ops_s")] for name in rows[0] if name.endswith("_ops_s")]
    origin = times[0] if args.relative else 0.0
    print(f"{'window':>16} {'s':>7} {'read MB':>9} {'write MB':>9}" + "".join(f" {k + ' ops':>14} {'rtt ms':>7}" for k in kinds))
    for i, (start, end) in enumerate(args.window):
        label = args.label[i] if i < len(args.label) else f"{start:.0f}-{end:.0f}"
        start, end = start + origin, end + origin
        totals = {kind: [0.0, 0.0] for kind in kinds}
        read_mb = write_mb = 0.0
        for previous, row, t in zip(times, rows[1:], times[1:]):
            if not start < t <= end:
                continue
            dt = t - previous
            read_mb += float(row["read_mb_s"]) * dt
            write_mb += float(row["write_mb_s"]) * dt
            for kind in kinds:
                ops = float(row[f"{kind}_ops_s"]) * dt
                totals[kind][0] += ops
                totals[kind][1] += ops * float(row.get(f"{kind}_rtt_ms") or 0.0)
        line = f"{label:>16} {end - start:7.1f} {read_mb:9.1f} {write_mb:9.1f}"
        for kind in kinds:
            ops, weighted = totals[kind]
            line += f" {ops:14.0f} {weighted / ops if ops else 0.0:7.3f}"
        print(line)


if __name__ == "__main__":
    main()
