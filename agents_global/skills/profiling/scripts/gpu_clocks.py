# /// script
# requires-python = ">=3.10"
# ///
"""Summarize `nvidia-smi --query-gpu=... --format=csv -lms N` logs: SM clock, power and throttle reasons while busy.

Answers "did both arms run at the same clocks?" for a timing run. Each input is one CSV log, optionally labeled
`LABEL=path`. Recognized columns (by header prefix): `index`, `clocks.current.sm` / `clocks.sm`, `power.draw`,
`temperature.gpu`, `clocks_event_reasons.active`; others are ignored. Only busy samples (power above `--busy-watts`,
default 200 W; idle H200s draw about 75 W) enter the statistics, so the idle head and tail of a log do not dilute
them. `power.draw` is averaged over about a second, so short bursts (under ~0.5 s of GPU work between idle gaps) never
reach 200 W: lower `--busy-watts` (e.g. 100) for those. Per log (and per GPU with `--per-gpu`) it prints sample counts, busy GPU-seconds (busy samples times the median
sampling interval), the SM clock median, p20 and p80, the median power, the maximum temperature, and the share of
busy samples with each active throttle reason bit (e.g. 0x4 SW power cap). With a `memory.used` column it also prints
the maximum device memory in use over all samples, which counts allocations outside PyTorch's allocator. A log
without the SM clock or power column (for example a memory-only log) still gives that maximum, with `-` for the rest.

`--start`/`--end` (HH:MM:SS on the log's clock, or a full `YYYY/MM/DD HH:MM:SS` timestamp) keep only samples inside a
window. `--with-reason BIT` (e.g. 0x80, HW power brake) adds a row per log or GPU over every sample with that reason
active, whatever its power, so a throttle that hits short bursts shows its clocks and sample count.

`--trace LABEL=TRACE` (repeatable) windows the log labeled LABEL on a torch.profiler chrome trace captured during it:
from its first to its last GPU event, at `baseTimeNanoseconds` plus the event's `ts`, in the analysing machine's local
time (nvidia-smi logs local time, so run this where the node's time zone applies). `--before-trace-s S` instead keeps
the S seconds before the trace's first GPU event, e.g. the timed steps a bench runs just before its traced step. A
traced step shorter than a few sampling intervals gives few samples, and a 100 ms log cannot attribute clocks to
individual kernels.

`--steps FIRST LAST` with `--steps-log LABEL=LOG` (repeatable) windows the log labeled LABEL on a training run's steps:
from the end of step FIRST-1 to the end of step LAST, read from the run's log lines that match `--step-regex` (an
HH:MM:SS time, then the step number; the default matches prime-rl and prime-pt `Step N |` lines, which print at each
step's end, local time, 1 s resolution). The start is rounded up a second, so the window holds only steady steps:
throttle shares over a whole log include compile and warmup and can understate throttling in the steady window.

Usage: uv run --script gpu_clocks.py [LABEL=]log.csv [...] [--busy-watts 200] [--per-gpu] [--decimals 0]
       [--start T] [--end T] [--with-reason BIT] [--trace LABEL=TRACE [--before-trace-s S]]
       [--steps FIRST LAST --steps-log LABEL=LOG [--step-regex REGEX]]
"""

import argparse
import csv
import gzip
import json
import re
import statistics
from datetime import datetime, timedelta

REASONS = {
    0x1: "idle",
    0x2: "app clocks",
    0x4: "SW power cap",
    0x8: "HW slowdown",
    0x10: "sync boost",
    0x20: "SW thermal",
    0x40: "HW thermal",
    0x80: "HW power brake",
    0x100: "display clocks",
}


def column(header, *prefixes):
    for i, name in enumerate(header):
        if any(name.strip().startswith(p) for p in prefixes):
            return i
    return None


def number(text):
    return float(text.strip().split()[0])


def quantile(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def read_log(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], [r for r in rows[1:] if r and not r[0].startswith("timestamp")]
    cols = {
        "time": column(header, "timestamp"),
        "gpu": column(header, "index"),
        "sm": column(header, "clocks.current.sm", "clocks.sm"),
        "power": column(header, "power.draw"),
        "temp": column(header, "temperature.gpu"),
        "reasons": column(header, "clocks_event_reasons.active", "clocks_throttle_reasons.active"),
        "mem": column(header, "memory.used"),
    }
    samples = []
    for r in body:
        try:
            samples.append(
                {
                    "time": datetime.strptime(r[cols["time"]].strip(), "%Y/%m/%d %H:%M:%S.%f")
                    if cols["time"] is not None
                    else None,
                    "gpu": r[cols["gpu"]].strip() if cols["gpu"] is not None else "all",
                    "sm": number(r[cols["sm"]]) if cols["sm"] is not None else None,
                    "power": number(r[cols["power"]]) if cols["power"] is not None else None,
                    "temp": number(r[cols["temp"]]) if cols["temp"] is not None else None,
                    "reasons": int(r[cols["reasons"]].strip(), 16) if cols["reasons"] is not None else 0,
                    "mem": number(r[cols["mem"]]) if cols["mem"] is not None else None,
                }
            )
        except (ValueError, IndexError):
            continue
    return samples


def in_window(time, start, end):
    if time is None:
        return start is None and end is None

    def bound(text):
        if " " in text:
            return datetime.strptime(text, "%Y/%m/%d %H:%M:%S")
        return datetime.combine(time.date(), datetime.strptime(text, "%H:%M:%S").time())

    return (start is None or time >= bound(start)) and (end is None or time <= bound(end))


def trace_window(path, before_s):
    """Local-time [start, end] of a chrome trace's GPU events, or the `before_s` seconds before its first one."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        trace = json.load(f)
    base_ns = trace.get("baseTimeNanoseconds")
    if base_ns is None:
        raise SystemExit(f"{path}: no baseTimeNanoseconds, cannot place the trace on the wall clock")
    gpu = [e for e in trace["traceEvents"] if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    if not gpu:
        raise SystemExit(f"{path}: no GPU events")
    first = min(e["ts"] for e in gpu)
    last = max(e["ts"] + e.get("dur", 0) for e in gpu)
    start = datetime.fromtimestamp(base_ns / 1e9) + timedelta(microseconds=first)
    end = datetime.fromtimestamp(base_ns / 1e9) + timedelta(microseconds=last)
    return (start - timedelta(seconds=before_s), start) if before_s is not None else (start, end)


def steps_window(path, first, last, step_regex):
    """Times of day [end of step first-1 plus 1 s, end of step last] from a run log's step lines."""
    ends = {}
    with open(path, errors="replace") as f:
        for line in f:
            m = re.search(step_regex, line)
            if m:
                ends[int(m[2])] = datetime.strptime(m[1], "%H:%M:%S")
    missing = [step for step in (first - 1, last) if step not in ends]
    if missing:
        raise SystemExit(f"{path}: no line matching --step-regex for step(s) {missing} "
                         "(the window starts at the end of step FIRST-1)")
    return (ends[first - 1] + timedelta(seconds=1)).time(), ends[last].time()


def in_time_of_day(time, start, end):
    if time is None:
        return False
    if start <= end:
        return start <= time.time() <= end
    return time.time() >= start or time.time() <= end


def interval_s(samples):
    gaps = []
    for gpu in {s["gpu"] for s in samples}:
        times = [s["time"] for s in samples if s["gpu"] == gpu and s["time"] is not None]
        gaps += [(b - a).total_seconds() for a, b in zip(times, times[1:]) if b > a]
    return statistics.median(gaps) if gaps else 0.0


def summarize(label, samples, busy_watts, decimals):
    busy = [s for s in samples if s["sm"] is not None and (s["power"] or 0.0) > busy_watts]
    row = [label, str(len(samples)), str(len(busy))]
    mems = [s["mem"] for s in samples if s["mem"] is not None]
    max_mem = f"{max(mems):.0f}" if mems else "-"
    if not busy:
        return row + [f"{len(busy) * interval_s(samples):.1f}"] + ["-"] * 6 + [max_mem]
    sm = [s["sm"] for s in busy]
    powers = [s["power"] for s in busy if s["power"] is not None]
    temps = [s["temp"] for s in busy if s["temp"] is not None]
    bits = {}
    for s in busy:
        for bit, name in REASONS.items():
            if s["reasons"] & bit:
                bits[name] = bits.get(name, 0) + 1
    reasons = ", ".join(f"{n} {100 * c / len(busy):.0f}%" for n, c in sorted(bits.items(), key=lambda kv: -kv[1]))
    fmt = f"{{:.{decimals}f}}"
    return row + [
        f"{len(busy) * interval_s(samples):.1f}",
        fmt.format(statistics.median(sm)),
        fmt.format(quantile(sm, 0.2)),
        fmt.format(quantile(sm, 0.8)),
        fmt.format(statistics.median(powers)) if powers else "-",
        fmt.format(max(temps)) if temps else "-",
        reasons or "none",
        max_mem,
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", nargs="+", help="[LABEL=]path to an nvidia-smi CSV log")
    parser.add_argument("--busy-watts", type=float, default=200.0, help="power above which a sample counts as busy")
    parser.add_argument("--per-gpu", action="store_true", help="one row per GPU index instead of one per log")
    parser.add_argument("--decimals", type=int, default=0)
    parser.add_argument("--start", help="keep samples at or after this time (HH:MM:SS or YYYY/MM/DD HH:MM:SS)")
    parser.add_argument("--end", help="keep samples at or before this time (HH:MM:SS or YYYY/MM/DD HH:MM:SS)")
    parser.add_argument("--with-reason", type=lambda text: int(text, 0),
                        help="also summarize every sample with this throttle reason bit active (e.g. 0x80)")
    parser.add_argument("--trace", action="append", default=[], metavar="LABEL=TRACE",
                        help="window the log labeled LABEL on this torch.profiler trace's GPU time span")
    parser.add_argument("--before-trace-s", type=float, default=None,
                        help="with --trace: keep the S seconds before the trace's first GPU event instead")
    parser.add_argument("--steps", type=int, nargs=2, metavar=("FIRST", "LAST"),
                        help="with --steps-log: keep samples from the end of step FIRST-1 to the end of step LAST")
    parser.add_argument("--steps-log", action="append", default=[], metavar="LABEL=LOG",
                        help="window the clock log labeled LABEL on --steps, from this run log's step lines")
    parser.add_argument("--step-regex", default=r"(\d\d:\d\d:\d\d)\D.*?Step (\d+) \|",
                        help="regex matching a step's end line: group 1 its HH:MM:SS time, group 2 its step number")
    args = parser.parse_args()
    if args.steps_log and not args.steps:
        parser.error("--steps-log needs --steps FIRST LAST")
    windows = {label: trace_window(path, args.before_trace_s) for label, _, path in (t.partition("=") for t in args.trace)}
    step_windows = {label: steps_window(path, *args.steps, args.step_regex)
                    for label, _, path in (t.partition("=") for t in args.steps_log)}

    print(
        "| log | samples | busy samples | busy GPU-s | SM MHz median | p20 | p80 | power W median | max temp C "
        "| throttle reasons (share of busy) | max memory.used MiB |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|")
    for spec in args.logs:
        label, _, path = spec.partition("=") if "=" in spec else (spec, "", spec)
        samples = [s for s in read_log(path) if in_window(s["time"], args.start, args.end)]
        if label in windows:
            start, end = windows[label]
            samples = [s for s in samples if s["time"] is not None and start <= s["time"] <= end]
            label = f"{label} ({start:%H:%M:%S.%f}"[:-3] + f" to {end:%H:%M:%S.%f}"[:-3] + ")"
        if label in step_windows:
            start, end = step_windows[label]
            samples = [s for s in samples if in_time_of_day(s["time"], start, end)]
            label = f"{label} (steps {args.steps[0]}-{args.steps[1]}: {start:%H:%M:%S} to {end:%H:%M:%S})"
        groups = [(label, samples)]
        if args.per_gpu:
            groups = [(f"{label} GPU {gpu}", [s for s in samples if s["gpu"] == gpu])
                      for gpu in sorted({s["gpu"] for s in samples}, key=lambda g: (len(g), g))]
        for name, subset in groups:
            print("| " + " | ".join(summarize(name, subset, args.busy_watts, args.decimals)) + " |")
            if args.with_reason is not None:
                flagged = [s for s in subset if s["reasons"] & args.with_reason]
                row = summarize(f"{name} with {args.with_reason:#x}", flagged, float("-inf"), args.decimals)
                print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
