# /// script
# requires-python = ">=3.10"
# ///
"""Summarize host memory sample logs: peak used memory, shared memory and locked memory of a node during a run.

Answers "how much host RAM did this run (or one phase of it) take, against the node's idle level?", e.g. pinned
staging buffers, offloaded activations or page cache from checkpoint writes. Each input is one CSV log, optionally
labeled `LABEL=path`, with a header row: `time` (epoch seconds) and `/proc/meminfo` fields in kB (at least `MemTotal`
and `MemAvailable`; `Shmem`, `Mlocked`, `Cached`, `Dirty` and `Writeback` are reported when present). A logger that
writes this format, one line per interval:

    fields=(MemTotal MemAvailable Shmem Cached Dirty Writeback Mlocked); (IFS=,; echo "time,${fields[*]}")
    while true; do awk -v t="$(date +%s.%N)" -v want="${fields[*]}" 'BEGIN {n = split(want, o, " ")}
      {sub(":", "", $1); kb[$1] = $2} END {l = t; for (i = 1; i <= n; i++) l = l "," kb[o[i]]; print l}' /proc/meminfo
      sleep 0.5; done > host_memory.csv

`--log host_memory.csv [--interval 0.5]` writes the same columns, plus per-NUMA-node columns from
`/sys/devices/system/node/node<N>/meminfo` (`node<N>_MemFree`, `node<N>_Inactive(file)`, `node<N>_Shmem`), until
stopped. On a two-socket GPU host a rank's pinned or offloaded memory should sit on its GPU's node, and one node can
run short while the host total looks fine (`numa_check.py` checks each rank's placement).

Used memory is `MemTotal - MemAvailable` (page cache the kernel can drop does not count). Per log it prints the
number of samples, the baseline (median used over the first `--baseline-s` seconds, default 5, before the run
allocates), and the peak of used, `Shmem` (includes shared anonymous mappings such as page-locked `mmap` buffers),
`Mlocked`, `Cached` and `Dirty + Writeback`, each in GiB with its time offset from the log's start; and the peak used
above the baseline. `--window NAME=START,END` (repeatable; epoch seconds, or offsets from the log's start when both
are below 1e6) adds the same peaks over that window, e.g. a checkpoint's staging or write. When the log has
per-node columns, a second table gives each node's lowest MemFree, lowest MemFree plus Inactive(file) (memory the
node can hand out without swapping, since inactive page cache is reclaimable) and peak Shmem, per window. `--json PATH`
writes everything.

Usage: uv run --script host_memory.py [LABEL=]host_memory.csv [...] [--baseline-s 5] [--window NAME=START,END ...]
       [--json out.json]
       uv run --script host_memory.py --log host_memory.csv [--interval 0.5]
"""

import argparse
import csv
import glob
import json
import os
import re
import statistics
import time

KIB_PER_GIB = 2**20
PEAK_FIELDS = ["used", "Shmem", "Mlocked", "Cached", "dirty_writeback"]
LOG_FIELDS = ["MemTotal", "MemAvailable", "Shmem", "Cached", "Dirty", "Writeback", "Mlocked"]
NODE_FIELDS = ["MemFree", "Inactive(file)", "Shmem"]
NODE_COLUMN = re.compile(r"node(\d+)_(.+)")


def sample_meminfo() -> dict[str, int]:
    """One sample: /proc/meminfo's LOG_FIELDS and each NUMA node's NODE_FIELDS, in kB."""
    sample = {}
    with open("/proc/meminfo") as f:
        for line in f:
            name, value = line.split(":", 1)
            if name in LOG_FIELDS:
                sample[name] = int(value.split()[0])
    nodes = glob.glob("/sys/devices/system/node/node[0-9]*")
    for path in sorted(nodes, key=lambda p: int(os.path.basename(p)[4:])):
        node = os.path.basename(path)[4:]
        with open(os.path.join(path, "meminfo")) as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 4 and parts[2].rstrip(":") in NODE_FIELDS:
                    sample[f"node{node}_{parts[2].rstrip(':')}"] = int(parts[3])
    return sample


def log(path: str, interval: float) -> None:
    columns = ["time", *sample_meminfo()]
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        while True:
            sample = {"time": time.time(), **sample_meminfo()}
            writer.writerow([sample.get(c, "") for c in columns])
            f.flush()
            time.sleep(interval)


def read_log(path: str) -> list[dict]:
    rows = []
    with open(path) as f:
        for row in csv.DictReader(f):
            try:
                sample = {key: float(value) for key, value in row.items() if value not in (None, "")}
            except ValueError:
                continue
            if "MemTotal" not in sample or "MemAvailable" not in sample:
                continue
            sample["used"] = sample["MemTotal"] - sample["MemAvailable"]
            if "Dirty" in sample and "Writeback" in sample:
                sample["dirty_writeback"] = sample["Dirty"] + sample["Writeback"]
            for node in numa_nodes(sample):
                if f"node{node}_MemFree" in sample and f"node{node}_Inactive(file)" in sample:
                    sample[f"node{node}_room"] = sample[f"node{node}_MemFree"] + sample[f"node{node}_Inactive(file)"]
            rows.append(sample)
    return rows


def numa_nodes(sample: dict) -> list[int]:
    return sorted({int(m.group(1)) for m in map(NODE_COLUMN.fullmatch, sample) if m})


def node_extremes(samples: list[dict], t0: float) -> dict:
    """Per NUMA node: lowest MemFree and MemFree + Inactive(file), and peak Shmem, each with its time offset."""
    out = {}
    for node in numa_nodes(samples[0]) if samples else []:
        entry = {}
        for name, field, pick in (("min_free", "MemFree", min), ("min_room", "room", min), ("peak_shmem", "Shmem", max)):
            present = [s for s in samples if f"node{node}_{field}" in s]
            if present:
                top = pick(present, key=lambda s: s[f"node{node}_{field}"])
                entry[name] = {"gib": top[f"node{node}_{field}"] / KIB_PER_GIB, "at_s": top["time"] - t0}
        out[node] = entry
    return out


def peaks(samples: list[dict], t0: float) -> dict:
    out = {}
    for field in PEAK_FIELDS:
        present = [s for s in samples if field in s]
        if present:
            top = max(present, key=lambda s: s[field])
            out[field] = {"gib": top[field] / KIB_PER_GIB, "at_s": top["time"] - t0}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("logs", nargs="*", help="[LABEL=]path of a CSV log")
    p.add_argument("--baseline-s", type=float, default=5.0, help="seconds at the log's start for the baseline")
    p.add_argument("--window", action="append", default=[], metavar="NAME=START,END")
    p.add_argument("--json", default=None)
    p.add_argument("--log", metavar="PATH", help="write a sample log to PATH until stopped, instead of summarizing")
    p.add_argument("--interval", type=float, default=0.5, help="seconds between --log samples")
    args = p.parse_args()
    if args.log:
        log(args.log, args.interval)
        return
    if not args.logs:
        p.error("give CSV logs to summarize, or --log PATH to record one")

    result = {}
    for spec in args.logs:
        label, path = spec.split("=", 1) if "=" in spec else (spec, spec)
        samples = read_log(path)
        if not samples:
            print(f"{label}: no samples")
            continue
        t0 = samples[0]["time"]
        baseline = statistics.median(s["used"] for s in samples if s["time"] - t0 <= args.baseline_s)
        entry = {"path": path, "samples": len(samples), "span_s": samples[-1]["time"] - t0,
                 "baseline_used_gib": baseline / KIB_PER_GIB, "peaks": peaks(samples, t0),
                 "nodes": node_extremes(samples, t0), "windows": {}}
        entry["peak_above_baseline_gib"] = entry["peaks"]["used"]["gib"] - entry["baseline_used_gib"]
        for window in args.window:
            name, bounds = window.split("=", 1)
            start, end = (float(x) for x in bounds.split(","))
            if start < 1e6 and end < 1e6:
                start, end = start + t0, end + t0
            inside = [s for s in samples if start <= s["time"] <= end]
            entry["windows"][name] = {"samples": len(inside), "peaks": peaks(inside, t0) if inside else {},
                                      "nodes": node_extremes(inside, t0)}
        result[label] = entry

        print(f"## {label} ({path}): {entry['samples']} samples over {entry['span_s']:.0f} s\n")
        print("| window | samples | " + " | ".join(f"peak {f} GiB (at s)" for f in PEAK_FIELDS) + " |")
        print("|---|---|" + "---|" * len(PEAK_FIELDS))
        rows = [("whole log", entry["samples"], entry["peaks"])]
        rows += [(name, w["samples"], w["peaks"]) for name, w in entry["windows"].items()]
        for name, count, pk in rows:
            cells = " | ".join(f"{pk[f]['gib']:.1f} ({pk[f]['at_s']:.0f})" if f in pk else "-" for f in PEAK_FIELDS)
            print(f"| {name} | {count} | {cells} |")
        print(f"\nbaseline used {entry['baseline_used_gib']:.1f} GiB (median of the first {args.baseline_s:g} s); "
              f"peak used above it {entry['peak_above_baseline_gib']:.1f} GiB\n")
        if entry["nodes"]:
            columns = [("min_free", "min MemFree"), ("min_room", "min MemFree + Inactive(file)"), ("peak_shmem", "peak Shmem")]
            print("| window | node | " + " | ".join(f"{title} GiB (at s)" for _, title in columns) + " |")
            print("|---|---|" + "---|" * len(columns))
            node_rows = [("whole log", entry["nodes"])] + [(name, w["nodes"]) for name, w in entry["windows"].items()]
            for name, nodes in node_rows:
                for node, ext in nodes.items():
                    cells = " | ".join(f"{ext[k]['gib']:.1f} ({ext[k]['at_s']:.0f})" if k in ext else "-" for k, _ in columns)
                    print(f"| {name} | {node} | {cells} |")
            print()

    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
