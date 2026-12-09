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

`--detail` adds each compile's graph inputs (`graph_input_count`), guard check latency (`guard_latency_us`), local FX
graph and AOTAutograd cache hits and misses, and the structured-logging overhead TORCH_TRACE itself added
(`structured_logging_overhead_s`, already inside the totals). `--phases a,b` adds a column per `dynamo_timed` event
(the log's `chromium_event` begin/end pairs, summed per compile; e.g. `bytecode_tracing,build_guards`, or
`AOTAutogradCache.inductor_load`), and `--phase-totals N` lists the N event names with the most seconds on the rank, to
find which to pass. `--reasons` lists the recompile reason of every compile that has one. `--window START END` keeps
the compiles that start between those unix times (e.g. one startup phase of a prime-pt `phases_rank<R>.jsonl`).

Usage: uv run --script compile_metrics.py TRACE_DIR_OR_FILES... [--rank 0] [--top 30] [--csv out.csv] [--detail]
       [--phases bytecode_tracing,build_guards] [--phase-totals 25] [--reasons] [--window START END]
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


def chromium_events(path):
    """Each `chromium_event` payload of a TORCH_TRACE log: the tab-indented JSON lines after its record line."""
    payload, inside = [], False
    with open(path) as f:
        for line in f:
            if line.startswith("\t"):
                if inside:
                    payload.append(line[1:])
                continue
            if inside and payload:
                try:
                    yield json.loads("".join(payload))
                except json.JSONDecodeError:
                    pass
            payload, inside = [], '{"chromium_event"' in line
    if inside and payload:
        try:
            yield json.loads("".join(payload))
        except json.JSONDecodeError:
            pass


def phase_seconds(path):
    """Seconds per (compile id, event name), from the begin/end pairs of the log's `dynamo_timed` events."""
    open_events = defaultdict(list)
    seconds = defaultdict(float)
    for event in chromium_events(path):
        compile_id = (event.get("args") or {}).get("compile_id")
        key = (compile_id, event.get("name"))
        if event.get("ph") == "B":
            open_events[key].append(event["ts"])
        elif event.get("ph") == "E" and open_events[key]:
            seconds[key] += (event["ts"] - open_events[key].pop()) / 1e6
    return seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--rank", type=int)
    parser.add_argument("--top", type=int, default=30)
    parser.add_argument("--csv")
    parser.add_argument("--detail", action="store_true")
    parser.add_argument("--phases", default="")
    parser.add_argument("--phase-totals", type=int, default=0)
    parser.add_argument("--reasons", action="store_true")
    parser.add_argument("--window", type=float, nargs=2)
    args = parser.parse_args()
    phases = [name for name in args.phases.split(",") if name]
    files = []
    for path in args.paths:
        files += sorted(glob.glob(os.path.join(path, "*rank_*.log"))) if os.path.isdir(path) else [path]
    by_rank, phase_by_rank = {}, {}
    for path in files:
        match = re.search(r"rank_(\d+)", os.path.basename(path))
        rank_id = int(match.group(1)) if match else len(by_rank)
        by_rank[rank_id] = list(records(path))
        if phases or args.phase_totals:
            phase_by_rank[rank_id] = phase_seconds(path)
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
                    "inputs": c.get("graph_input_count"),
                    "guard_check_us": c.get("guard_latency_us"),
                    "fx_hit": c.get("inductor_fx_local_cache_hit_count"),
                    "fx_miss": c.get("inductor_fx_local_cache_miss_count"),
                    "aot_hit": c.get("aotautograd_local_cache_hit_count"),
                    "aot_miss": c.get("aotautograd_local_cache_miss_count"),
                    "structlog_s": c.get("structured_logging_overhead_s"),
                    "recompile_reason": c.get("recompile_reason") or "",
                    **{
                        f"phase:{name}": phase_by_rank.get(rank, {}).get((c.get("compile_id"), name), 0.0)
                        for name in phases
                    },
                }
            )

    if args.window:
        rows = [r for r in rows if args.window[0] <= r["start"] <= args.window[1]]
    rank = min(by_rank) if args.rank is None else args.rank
    mine = sorted((r for r in rows if r["rank"] == rank), key=lambda r: r["start"])
    t0 = mine[0]["start"] if mine else 0.0
    print(f"rank {rank}: {len(mine)} frame compiles (seconds; start relative to the first)")
    extra_header = "".join(f" {name[:14]:>14}" for name in phases)
    if args.detail:
        extra_header += f" {'inputs':>6} {'chk_ms':>7} {'fx h/m':>7} {'aot h/m':>7} {'log_s':>6}"
    print(f"{'start':>7} {'total':>7} {'dynamo':>7} {'backend':>7} {'guards':>6} {'nodes':>6}{extra_header}  id      function")
    for r in mine[: args.top] if len(mine) > args.top else mine:
        extra = "".join(f" {r[f'phase:{name}']:14.2f}" for name in phases)
        if args.detail:
            fx = f"{r['fx_hit'] or 0}/{r['fx_miss'] or 0}"
            aot = f"{r['aot_hit'] or 0}/{r['aot_miss'] or 0}"
            extra += (
                f" {r['inputs'] or 0:6d} {(r['guard_check_us'] or 0) / 1e3:7.2f} {fx:>7} {aot:>7}"
                f" {r['structlog_s'] or 0:6.2f}"
            )
        print(
            f"{r['start'] - t0:7.1f} {r['total_s']:7.2f} {r['dynamo_s']:7.2f} {r['backend_s']:7.2f} "
            f"{r['guards'] or 0:6d} {r['nodes'] or 0:6d}{extra}  {r['compile_id']:<7} {r['function']} {r['fail']}"
        )
    if args.reasons:
        print(f"\nrank {rank} recompile reasons:")
        for r in mine:
            if r["recompile_reason"]:
                print(f"  {r['compile_id']:<7} {r['function']}: {r['recompile_reason'][:300]}")
    if args.phase_totals:
        totals_by_name = defaultdict(float)
        for (_, name), seconds in phase_by_rank.get(rank, {}).items():
            totals_by_name[name] += seconds
        print(f"\nrank {rank} dynamo_timed events with the most seconds (nested events overlap):")
        for name, seconds in sorted(totals_by_name.items(), key=lambda item: -item[1])[: args.phase_totals]:
            print(f"  {seconds:8.2f}  {name}")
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
    for name in phases:
        totals[name] = [sum(r[f"phase:{name}"] for r in rows if r["rank"] == rk) for rk in by_rank]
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
