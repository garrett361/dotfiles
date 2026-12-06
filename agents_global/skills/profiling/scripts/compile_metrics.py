# /// script
# requires-python = ">=3.10"
# ///
"""Per-frame torch.compile time from TORCH_TRACE structured logs: which compiled frames cost a (warm or cold) start,
split into Dynamo's own time (bytecode tracing, guard building) and the backend's (AOTAutograd and Inductor, cache
loads included).

Input: the `dedicated_log_torch_trace_rank_<R>_*.log` files that `TORCH_TRACE=<dir>` makes each rank write (a
directory, or files). Every `{"compilation_metrics": {...}}` record is one frame compile; its
`entire_frame_compile_time_s` is the whole compile, `backend_compile_time_s` the backend's part, and the rest is
Dynamo. Prints per rank: each compile (`--rank`, default the lowest rank), the time summed per function
(`co_name` and file:line), and the totals; then the totals of every rank (min, median, max), since one slow rank holds
every collective after it. `--csv` writes every compile of every rank.

Usage: uv run --script compile_metrics.py TRACE_DIR_OR_FILES... [--rank 0] [--top 30] [--csv out.csv]
"""

import argparse
import csv
import glob
import json
import os
import re
import statistics
from collections import defaultdict


def records(path):
    with open(path) as f:
        for line in f:
            start = line.find('{"compilation_metrics"')
            if start < 0:
                continue
            try:
                yield json.loads(line[start:])["compilation_metrics"]
            except json.JSONDecodeError:
                continue


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--rank", type=int)
    parser.add_argument("--top", type=int, default=30)
    parser.add_argument("--csv")
    args = parser.parse_args()
    files = []
    for path in args.paths:
        files += sorted(glob.glob(os.path.join(path, "*rank_*.log"))) if os.path.isdir(path) else [path]
    by_rank = {}
    for path in files:
        match = re.search(r"rank_(\d+)", os.path.basename(path))
        by_rank[int(match.group(1)) if match else len(by_rank)] = list(records(path))
    if not by_rank:
        raise SystemExit("no compilation_metrics records found")

    rows = []
    for rank, compiles in by_rank.items():
        for c in compiles:
            total = c.get("entire_frame_compile_time_s") or 0.0
            backend = c.get("backend_compile_time_s") or 0.0
            where = f"{os.path.basename(c.get('co_filename') or '?')}:{c.get('co_firstlineno')}"
            rows.append(
                {
                    "rank": rank,
                    "compile_id": c.get("compile_id"),
                    "function": f"{c.get('co_name')} ({where})",
                    "start": c.get("start_time") or 0.0,
                    "total_s": total,
                    "backend_s": backend,
                    "dynamo_s": total - backend,
                    "guards": c.get("guard_count"),
                    "nodes": c.get("graph_node_count"),
                    "fail": c.get("fail_type") or "",
                }
            )

    rank = min(by_rank) if args.rank is None else args.rank
    mine = sorted((r for r in rows if r["rank"] == rank), key=lambda r: r["start"])
    t0 = mine[0]["start"] if mine else 0.0
    print(f"rank {rank}: {len(mine)} frame compiles (seconds; start relative to the first)")
    print(f"{'start':>7} {'total':>7} {'dynamo':>7} {'backend':>7} {'guards':>6} {'nodes':>6}  id      function")
    for r in mine[: args.top] if len(mine) > args.top else mine:
        print(
            f"{r['start'] - t0:7.1f} {r['total_s']:7.2f} {r['dynamo_s']:7.2f} {r['backend_s']:7.2f} "
            f"{r['guards'] or 0:6d} {r['nodes'] or 0:6d}  {r['compile_id']:<7} {r['function']} {r['fail']}"
        )
    per_function = defaultdict(lambda: [0, 0.0, 0.0, 0.0])
    for r in mine:
        entry = per_function[r["function"]]
        entry[0] += 1
        entry[1] += r["total_s"]
        entry[2] += r["dynamo_s"]
        entry[3] += r["backend_s"]
    print(f"\nrank {rank} per function: compiles, total, dynamo, backend")
    for function, (count, total, dynamo, backend) in sorted(per_function.items(), key=lambda item: -item[1][1]):
        print(f"  {count:3d} {total:7.2f} {dynamo:7.2f} {backend:7.2f}  {function}")
    print(
        f"rank {rank} total: {sum(r['total_s'] for r in mine):.2f} s, dynamo {sum(r['dynamo_s'] for r in mine):.2f} s, "
        f"backend {sum(r['backend_s'] for r in mine):.2f} s"
    )

    totals = {k: [sum(r[f"{k}_s"] for r in rows if r["rank"] == rk) for rk in by_rank] for k in ("total", "dynamo", "backend")}
    print(f"\nover {len(by_rank)} ranks (min / median / max):")
    for k, values in totals.items():
        print(f"  {k:8s} {min(values):7.2f} {statistics.median(values):7.2f} {max(values):7.2f}")
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
