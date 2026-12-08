# /// script
# requires-python = ">=3.10"
# ///
"""NCCL communicators per process from `NCCL_DEBUG=INFO` logs: how many each rank created, and their sizes.

Each communicator costs GPU memory outside PyTorch's allocator (NCCL buffers per channel and peer), so a rank that
creates more or larger communicators than its peers holds more device memory that `max_memory_allocated()` never
sees. This reads the `... - Init COMPLETE` lines NCCL prints once per communicator and process, e.g.
`host:pid:tid [0] NCCL INFO ncclCommSplit comm 0x62808290 rank 3 nranks 4 ... commId 0xc511... parent 0x52d5... -
Init COMPLETE`. Lines are grouped by process (`host:pid`, wherever the line sits in the file, so node logs that
interleave ranks work too), and a line that appears in several files (a node log and a per-rank log) counts once.
A process's rank is its rank in its largest communicator created without a parent (the world group under torch).

Per process it prints the communicator count and the sizes (`nranks`) sorted; `--ids` adds each communicator's
`commId` (or its address when the line has none). The summary names the most common size multiset and lists the
processes that differ from it.

Usage: uv run --script nccl_comms.py LOG [LOG ...] [--ids]
"""

import argparse
import re
import sys
from collections import Counter, defaultdict

INIT_COMPLETE = re.compile(
    r"(?P<host>[^\s:\[\]]+):(?P<pid>\d+):\d+ \[\d+\] NCCL INFO (?:\w+ )?comm (?P<comm>0x[0-9a-f]+) "
    r"rank (?P<rank>\d+) nranks (?P<nranks>\d+)(?P<rest>.*?) - Init COMPLETE"
)


def read_comms(paths):
    """Map each `host:pid` to its communicators, keyed by address, as (rank, nranks, commId or None, has parent)."""
    comms = defaultdict(dict)
    for path in paths:
        with open(path, errors="replace") as f:
            for line in f:
                if "Init COMPLETE" not in line:
                    continue
                m = INIT_COMPLETE.search(line)
                if not m:
                    continue
                comm_id = re.search(r"commId (0x[0-9a-f]+)", m["rest"])
                comms[f"{m['host']}:{m['pid']}"][m["comm"]] = (
                    int(m["rank"]), int(m["nranks"]), comm_id[1] if comm_id else None, " parent " in m["rest"])
    return comms


def global_rank(comms):
    roots = [(nranks, rank) for rank, nranks, _, has_parent in comms.values() if not has_parent]
    return max(roots)[1] if roots else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", nargs="+", help="NCCL_DEBUG=INFO log files (any mix of per-rank and per-node logs)")
    parser.add_argument("--ids", action="store_true", help="also list each communicator's commId (or address)")
    args = parser.parse_args()
    comms = read_comms(args.logs)
    if not comms:
        sys.exit("no `NCCL INFO ... - Init COMPLETE` lines found; was NCCL_DEBUG=INFO set?")
    rows = []
    for proc, by_addr in comms.items():
        sizes = tuple(sorted(nranks for _, nranks, _, _ in by_addr.values()))
        ids = " ".join(f"{nranks}:{comm_id or addr}" for addr, (_, nranks, comm_id, _) in
                       sorted(by_addr.items(), key=lambda kv: (kv[1][1], kv[1][2] or kv[0])))
        rows.append((global_rank(by_addr), proc, sizes, ids))
    rows.sort(key=lambda row: (row[0] is None, row[0] or 0, row[1]))
    majority, majority_count = Counter(row[2] for row in rows).most_common(1)[0]

    print(f"# NCCL communicators per process over {len(args.logs)} log files\n")
    header = "| rank | process | communicators | sizes |" + (" size:commId |" if args.ids else "")
    print(header)
    print("|" + "---|" * header.count(" |"))
    for rank, proc, sizes, ids in rows:
        cells = ["-" if rank is None else str(rank), proc, str(len(sizes)), " ".join(map(str, sizes))]
        print("| " + " | ".join(cells + ([ids] if args.ids else [])) + " |")
    print(f"\n- processes: {len(rows)}; most common sizes ({majority_count} processes): "
          f"{' '.join(map(str, majority))}")
    differ = [row for row in rows if row[2] != majority]
    if differ:
        print(f"- {len(differ)} processes differ from it:")
        for rank, proc, sizes, _ in differ:
            print(f"  - rank {'-' if rank is None else rank} ({proc}): {' '.join(map(str, sizes))}")
    else:
        print("- every process matches it")


if __name__ == "__main__":
    main()
