# /// script
# requires-python = ">=3.10"
# ///
"""Where a Slurm job's wall time goes before and between its steps: a waterfall of the job's steps (sacct start, end,
elapsed; 1 s resolution) and of marks from other logs, relative to the job start or to `--origin`.

Answers "how long from the job start to the batch script's first line, to each srun step, and to the application's
process start", e.g. a relaunch's setup steps (sync, unpack, cleanup) before the trainer step. Rows are sorted by
time; each gets its offset from the origin and the gap since the previous row's end. `--match REGEX` keeps steps whose
submit line matches (to pick one launch's steps out of a shared hold job; a submit line with newlines, such as a
heredoc, is matched on its first line), `--after`/`--before` (unix times) keep steps starting in a window.
`--mark NAME=UNIX_TIME` (repeatable) adds a point event, e.g. the batch script's first line from a file's mtime, or a
process start computed from an application log. `--emit PREFIX` also prints one `PREFIX event=<name> start=.. end=..
elapsed=.. gap=..` line per row (steps named `stepN_<name>` in time order, marks by name) followed by `--tags "k=v
..."`, so phase_timers.py can take medians over several launches (e.g. `--by arm,event`); `--wide` prints all rows
as one line instead (`<event>_start=.. <event>_elapsed=.. <event>_gap=..`), for phase_timers.py `--derive` across
events (e.g. `--derive spawn=worker_create_start-step2_bash_start`).

Usage: uv run --script slurm_steps.py JOBID [--origin UNIX_TIME] [--match REGEX] [--after T] [--before T]
       [--mark script_start=1796537192.8] [--csv out.csv] [--emit LAUNCH --tags "arm=b round=1"]
"""

import argparse
import csv
import re
import subprocess
from datetime import datetime, timezone


def epoch(stamp):
    if stamp in ("Unknown", "None", ""):
        return None
    return datetime.fromisoformat(stamp).replace(tzinfo=timezone.utc).timestamp()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("job")
    parser.add_argument("--origin", type=float)
    parser.add_argument("--match")
    parser.add_argument("--after", type=float)
    parser.add_argument("--before", type=float)
    parser.add_argument("--mark", action="append", default=[])
    parser.add_argument("--csv")
    parser.add_argument("--emit")
    parser.add_argument("--tags", default="")
    parser.add_argument("--wide", action="store_true")
    args = parser.parse_args()

    fields = "JobID,JobName,Start,End,NNodes,State,SubmitLine"
    out = subprocess.run(
        ["sacct", "-j", args.job, "-n", "-P", "-o", fields], capture_output=True, text=True, check=True
    ).stdout
    rows, job_start = [], None
    for line in out.splitlines():
        fields = line.split("|", 6)
        if len(fields) < 7 or not fields[0].startswith(args.job):
            continue
        job_id, name, start, end, nodes, state, submit = fields
        if job_id == args.job:
            job_start = epoch(start)
            continue
        if job_id.endswith((".batch", ".extern")):
            continue
        begin = epoch(start)
        if begin is None:
            continue
        if args.match and not re.search(args.match, submit):
            continue
        if (args.after is not None and begin < args.after) or (args.before is not None and begin > args.before):
            continue
        rows.append((begin, epoch(end), f"step {job_id.split('.', 1)[1]} {name} ({nodes} nodes, {state})", name))
    for spec in args.mark:
        name, value = spec.split("=", 1)
        rows.append((float(value), None, f"mark {name}", None))
    origin = args.origin if args.origin is not None else job_start
    rows.sort(key=lambda row: row[0])
    print(f"origin {origin:.1f} ({'--origin' if args.origin is not None else 'job start'}); seconds")
    print(f"{'start':>8} {'end':>8} {'elapsed':>8} {'gap':>7}  event")
    previous_end = origin
    table = []
    emitted = []
    steps_seen = 0
    for begin, end, label, step_name in rows:
        elapsed = (end - begin) if end is not None else None
        gap = begin - previous_end
        print(
            f"{begin - origin:8.1f} {'' if end is None else f'{end - origin:8.1f}':>8} "
            f"{'' if elapsed is None else f'{elapsed:8.1f}':>8} {gap:7.1f}  {label}"
        )
        table.append((label, begin - origin, None if end is None else end - origin, elapsed, gap))
        if args.emit:
            if step_name is None:
                event = label.split(" ", 1)[1]
            else:
                event = f"step{steps_seen}_{step_name}"
                steps_seen += 1
            values = {"start": begin - origin, "gap": gap}
            if end is not None:
                values.update(end=end - origin, elapsed=elapsed)
            emitted.append((event, values))
        previous_end = max(previous_end, end if end is not None else begin)
    if args.emit and args.wide:
        fields = " ".join(f"{event}_{key}={value:.2f}" for event, values in emitted for key, value in values.items())
        print(f"{args.emit} {args.tags} {fields}")
    elif args.emit:
        for event, values in emitted:
            fields = " ".join(f"{key}={value:.2f}" for key, value in values.items())
            print(f"{args.emit} event={event} {fields} {args.tags}".rstrip())
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["event", "start", "end", "elapsed", "gap"])
            writer.writerows(table)


if __name__ == "__main__":
    main()
