# /// script
# requires-python = ">=3.10"
# ///
"""Compare two prime-pt runs' micro-batch fingerprints (`<run>/<fingerprint dir>/rank_<R>.jsonl`, `<fingerprint option>`
on): did both runs train on exactly the same data, micro-batch by micro-batch, on the steps both logged?

Matches lines by (rank file, step, micro-batch index) and compares the fingerprint hash and the rows; `start_step`
(the attempt's first step) is ignored, so a resumed run compares against an unbroken one. `--steps FIRST LAST` limits
the comparison to a step window. Prints per rank the compared, equal and differing micro-batches and the first
differences; exits 1 if anything differs or no step overlaps, 0 otherwise.

Usage: uv run --script fingerprint_diff.py RUN_A RUN_B [--steps 11 30] [--show 5]
"""

import argparse
import glob
import json
import os
import sys


def load(run, steps):
    found = {}
    for path in sorted(glob.glob(os.path.join(run, "<fingerprint dir>", "rank_*.jsonl"))):
        entries = {}
        with open(path) as f:
            for line in f:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if steps and not steps[0] <= record["step"] <= steps[1]:
                    continue
                entries[(record["step"], record["micro_batch"])] = (record["hash"], record.get("rows"))
        found[os.path.basename(path)] = entries
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_a")
    parser.add_argument("run_b")
    parser.add_argument("--steps", nargs=2, type=int)
    parser.add_argument("--show", type=int, default=5)
    args = parser.parse_args()

    a, b = load(args.run_a, args.steps), load(args.run_b, args.steps)
    failed, compared_total = False, 0
    for rank in sorted(set(a) | set(b)):
        left, right = a.get(rank, {}), b.get(rank, {})
        common = sorted(set(left) & set(right))
        differing = [key for key in common if left[key] != right[key]]
        compared_total += len(common)
        steps = f"steps {common[0][0]}-{common[-1][0]}" if common else "no common steps"
        print(f"{rank}: {len(common)} micro-batches compared ({steps}), {len(common) - len(differing)} equal, "
              f"{len(differing)} differ, {len(set(left) - set(right))} only in A, {len(set(right) - set(left))} only in B")
        for key in differing[: args.show]:
            print(f"  step {key[0]} micro-batch {key[1]}: A {left[key]} B {right[key]}")
        failed = failed or bool(differing) or rank not in a or rank not in b
    if not compared_total:
        print("no common micro-batches")
    sys.exit(1 if failed or not compared_total else 0)


if __name__ == "__main__":
    main()
