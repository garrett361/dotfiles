# /// script
# requires-python = ">=3.10"
# ///
"""Compare two runs' state hashes from state_hashes/sitecustomize.py (`hashes_rank<R>_call<N>.json` in each directory).

Prints, per rank and call present in either run, how many keys match, differ, or exist in only one run, and the first
`--show` differing keys; exits 1 if anything differs or is missing, 0 if every rank's hashes are identical.

Usage: uv run --script state_hash_diff.py DIR_A DIR_B [--show 10]
"""

import argparse
import glob
import json
import os
import sys


def load(directory):
    runs = {}
    for path in sorted(glob.glob(os.path.join(directory, "hashes_rank*_call*.json"))):
        with open(path) as f:
            record = json.load(f)
        flat = {f"{arg}|{key}": value for arg, keys in record["hashes"].items() for key, value in keys.items()}
        runs[os.path.basename(path)] = flat
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dir_a")
    parser.add_argument("dir_b")
    parser.add_argument("--show", type=int, default=10)
    args = parser.parse_args()
    a, b = load(args.dir_a), load(args.dir_b)
    if not a and not b:
        raise SystemExit("no hashes_rank*_call*.json in either directory")
    failed = False
    for name in sorted(set(a) | set(b)):
        if name not in a or name not in b:
            print(f"{name}: only in {'A' if name in a else 'B'}")
            failed = True
            continue
        keys_a, keys_b = a[name], b[name]
        common = set(keys_a) & set(keys_b)
        differ = sorted(key for key in common if keys_a[key] != keys_b[key])
        only_a, only_b = sorted(set(keys_a) - common), sorted(set(keys_b) - common)
        print(
            f"{name}: {len(common) - len(differ)} identical, {len(differ)} differ, {len(only_a)} only in A, "
            f"{len(only_b)} only in B"
        )
        for key in (differ + only_a + only_b)[: args.show]:
            print(f"  {key}: A={keys_a.get(key)} B={keys_b.get(key)}")
        failed |= bool(differ or only_a or only_b)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
