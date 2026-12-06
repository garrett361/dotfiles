# /// script
# requires-python = ">=3.10"
# ///
"""Where a Python process's import time goes, from `python -X importtime` output (stderr), for startup phases.

Answers "which imports cost a process's start, and which are self time vs the modules they pull in": prints the
total import time (sum of top-level cumulative times), then the top `--top` modules by self time, the top modules by
cumulative time at depth `--depth` or shallower (the import tree's upper levels, where a lazy import would cut a
whole subtree), and self time summed per top-level package. Several files can be given as `LABEL=path` to compare
runs (e.g. a shared-filesystem venv against a local copy); the per-package table then has one column per label.

Usage: uv run --script importtime.py [LABEL=]importtime.txt [...] [--top 15] [--depth 2] [--csv out.csv]
"""

import argparse
import csv
import re
from collections import defaultdict

LINE = re.compile(r"^import time:\s+(\d+) \|\s+(\d+) \|( *)(\S+)")


def parse(path):
    """Rows of (module, self_us, cumulative_us, depth) in file order; depth 0 is a top-level import."""
    rows = []
    with open(path) as f:
        for line in f:
            match = LINE.match(line)
            if match:
                self_us, cumulative_us, indent, module = match.groups()
                rows.append((module, int(self_us), int(cumulative_us), (len(indent) - 1) // 2))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+")
    parser.add_argument("--top", type=int, default=15)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--csv")
    args = parser.parse_args()

    runs = {}
    for spec in args.files:
        label, _, path = spec.rpartition("=")
        runs[label or path] = parse(path)

    packages = defaultdict(dict)
    for label, rows in runs.items():
        total = sum(cumulative for _, _, cumulative, depth in rows if depth == 0)
        print(f"== {label}: {len(rows)} modules, {total / 1e6:.2f} s total import time")
        print(f"top {args.top} by self time (s):")
        for module, self_us, _, _ in sorted(rows, key=lambda row: -row[1])[: args.top]:
            print(f"  {self_us / 1e6:8.3f}  {module}")
        print(f"top {args.top} by cumulative time at depth <= {args.depth} (s):")
        shallow = [row for row in rows if row[3] <= args.depth]
        for module, _, cumulative_us, depth in sorted(shallow, key=lambda row: -row[2])[: args.top]:
            print(f"  {cumulative_us / 1e6:8.3f}  {'  ' * depth}{module}")
        for module, self_us, _, _ in rows:
            top = module.split(".")[0]
            packages[top][label] = packages[top].get(label, 0) + self_us
    labels = list(runs)
    print("self time per top-level package (s):")
    print("  " + "".join(f"{label[:14]:>15}" for label in labels) + "  package")
    ranked = sorted(packages.items(), key=lambda item: -max(item[1].values()))
    for top, by_label in ranked[: args.top]:
        print("  " + "".join(f"{by_label.get(label, 0) / 1e6:15.3f}" for label in labels) + f"  {top}")
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["package", *labels])
            for top, by_label in ranked:
                writer.writerow([top, *(by_label.get(label, 0) / 1e6 for label in labels)])


if __name__ == "__main__":
    main()
