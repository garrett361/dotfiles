# /// script
# requires-python = ">=3.10"
# ///
"""Main-stream stalls by cause, and how much side-stream work (copy-engine transfers, NCCL) overlaps compute, per op,
layer and pass, from a torch trace; plus one layer invocation's timeline.

Built for transfers that a side stream runs and the compute stream waits for through CUDA events (copy-engine
all-to-alls, peer copies, collectives on NCCL's stream): the trace shows no wait itself, only a gap on the main stream
that ends when the side-stream work it waited for ends.

Every GPU activity (kernel, memcpy, memset) is joined to its launch (`args["correlation"]`) and labeled by the
innermost host op enclosing the launch whose name matches `--op` (default: any namespaced op outside torch's own
namespaces, e.g. `moe_ep::combine`; `--op-strip` removes module and process-group suffixes), else `-`. An
activity with no launch record, such as the copies of a `cuMemcpyBatchAsync` call (torch 2.14's profiler records one
`Memcpy PtoP` per call, with the call's total bytes, and no driver call), is joined instead through its
`args["External id"]` to the cpu_op that issued it. It gets a segment (layer) and pass from the latest host event on
the launch's thread at or before the launch matching `--segment` (named groups `segment` and `pass`; default FSDP2's
`FSDP::pre_forward (<module>)` / `FSDP::pre_backward (<module>)` hooks). Pass is backward if that text contains
"backward" (any case); a backward activity whose op matches `--recompute-op` becomes pass `recompute` (activation checkpointing
replays). The main stream is the stream with the most kernel time outside `--comm`.

Stalls: every gap of at least `--min-gap-us` between consecutive main-stream activities is split into
- `host`: the part before the next activity's launch call began (the GPU had nothing queued; host-bound or a host
  sync), and
- `wait:<kind>:<op>` for the rest when a side-stream activity ended within `--match-us` before the next activity
  started (the latest-ending one; kind is `memcpy`, `nccl` or `kernel`), else `other`.
A gap is booked to the pass and segment of the activity after it, and labeled `<last labeled op before> > <op
after>`, which locates it between two ops (e.g. the host gap after a dispatch, before the GEMM that waits for it).
Communication kernels that run on the main stream (e.g. a small all-to-all) are not gaps; they get their own table
(count, ms, p50/p90/max per call; with `--per-segment`, mean and max per segment), since their time includes waiting
for the slowest peer.

Side-stream overlap: per side-stream activity matching `--side` (default: memcpys and `--comm` kernels), its
duration, the part covered by main-stream compute (main-stream kernels not matching `--comm`), and the exposed part
(no compute kernel on any stream). Transfer time that the main stream did not wait for costs nothing even when exposed;
the stalls are the cost.

Input: a torch trace, or an nsys SQLite export (`.sqlite`, one `--device`), whose activities join their runtime or
driver call by correlation id; it has no host ops, so every op label is `-` and a wait is labeled by the name of the
activity it waited for (e.g. `wait:memcpy:Memcpy PtoP`). Use it to check a torch trace's stalls without the
profiler's host overhead.

Window: the whole trace, or from the `--annotation-index`th CPU-side `user_annotation` named `--annotation` (`<name>`
or `<name>#<any suffix>`) to the start of the next one matching `--end-annotation`, selected by launch time;
`--tail-ms T` keeps only the last T ms (for a capture without annotations). `--steps N` divides the totals by N.

Several traces (e.g. one capture per step of the same process, as prime-pt's `<kernel profile option>` writes them): pass them
all, and the totals add up over them, per step when `--steps` is the number of traces (its default with several traces).
Each trace is shifted onto the first one's clock by its `baseTimeNanoseconds`, its launch ids are kept apart from the
other traces', the window (`--annotation`, `--tail-ms`) is applied to each trace on its own, and no main-stream gap spans
two traces. Traces that overlap in time (concurrent ranks, or one trace passed twice) are refused. `--inflight`'s time between windows then includes the time between traces.

`--cause-group` appends ` pg=<process group name>` (from the profiler's collective args) to a wait cause whose
activity is a collective, so stalls behind collectives of different communicators that share an op name (e.g. two
process groups over the same ranks) book apart; it also splits the main-stream communication table by process group
name and description. `--pg-labels FILE` (JSON, name to label) renames the groups there, e.g. when the profiler
records a group under a name it had before the application renamed it.

`--queueing` adds, per side-stream collective grouped by stream, process group (name, renamed by `--pg-labels`, and
description) and op: its count, the main-stream wait booked to it (as in the stall table), and its queueing delay, the
time its stream was still busy with earlier work after the collective was both launched and its inputs ready (the end
of every main-stream activity launched before it). A delay means it ran behind earlier work on its stream, e.g.
another collective on the same communicator's NCCL stream; `queued` counts delays of at least `--min-gap-us`.

`--ops-total REGEX` adds, per pass and cause kind, the total of the stall rows whose ops label (`<op before> > <op
after>`) matches REGEX, e.g. one path's stalls (`moe_ep::(dispatch|padded_routes)`) compared across arms.

`--during REGEX` adds, per pass and cause kind (host, wait:memcpy, wait:nccl, ...), how much of the stall time a
side-stream activity matching REGEX was running: a metric that counts a GPU as busy whenever any kernel runs books
such stalls as that activity's exposed time (e.g. a copy-engine wait read as exposed FSDP all-gather).

`--inflight LABEL:REGEX` (repeatable) reports when activities matching REGEX (on any stream, e.g. `ag:AllGather`,
`rs:ReduceScatter`, `h2d:Memcpy HtoD`) are running, per pass window. REGEX is matched against the activity name,
followed for a collective by ` group=<G> pg=<process group description>` from its args, so one kind can be split
by process group (e.g. `ag16:AllGather.*group=16\\b`); with `--inflight-stream`, followed by ` stream=<id>` (the
trace's stream id), so one kind can be split by the stream that ran it (e.g. `ckpt:DtoH.*stream=27\\b`). A pass window is a maximal run of
consecutive main-stream activities of one pass (recompute counts as backward), from the first one's start to the
last one's end, e.g. one micro-batch's forward; an activity whose thread's segment mark is older than another
thread's latest mark at its launch (e.g. gradient clipping on the main thread after autograd's backward) belongs to
no window. Per window and per label: the union of the matching activities' GPU
intervals inside the window (in-flight ms and its fraction of the window), and their bytes, booked to windows in
proportion to each activity's time inside them, as bus bytes: the bytes each rank sends and receives under a
bandwidth-optimal algorithm (nccl-tests' busbw convention: (G-1)/G of the full buffer for all-gather, reduce-scatter
and all-to-all, 2(G-1)/G for all-reduce, for group size G; the buffer is `In msg nelems` or `Out msg nelems` times the
dtype size, from the profiler's collective args; a memcpy counts its `bytes`). Also printed: totals per pass, the time
between windows, and each label's distinct messages (collective, group size, dtype, in and out bytes, count, p50
duration). With `--per-segment`, the same per (pass, segment) run, e.g. per layer, averaged over that pass's windows.

`--timeline REGEX` prints every activity of the `--timeline-index`th invocation of a segment whose name matches REGEX
in pass `--timeline-pass` (forward or backward; a backward invocation includes its recompute): offset from its first
activity, duration, stream (main or side), pass, op, kernel name, and each main-stream gap with its cause. `--csv P`
writes `P_stalls.csv` (one row per gap), `P_side.csv` (one row per side activity, with a collective's dtype and in and
out bytes), `P_main_comm.csv` (one row per main-stream communication kernel), with `--timeline`, `P_timeline.csv` and, with `--inflight`, `P_inflight.csv`
(one row per pass window and, with `--per-segment`, per segment window); `--json` writes the totals.

Usage:
  uv run --script stream_stalls.py <trace.json.gz> [<trace.json.gz> ...] [--annotation forward --annotation-index -4]
    [--end-annotation '^Optimizer\\.step'] [--steps 1] [--comm '^nccl'] [--op REGEX] [--segment REGEX]
    [--recompute-op REGEX] [--side REGEX] [--min-gap-us 2] [--match-us 30] [--per-segment] [--ops-total REGEX]
    [--during REGEX] [--inflight ag:AllGather --inflight rs:ReduceScatter] [--timeline 'model\\.layers\\.12$' --timeline-index -1 --timeline-pass backward] [--csv PREFIX] [--json out.json]
  prime-pt copy-engine MoE: --recompute-op 'moe_ep::(dispatch|dispatch_routes|gate_up|down|combine)$|all_to_all_single_equal|host_copy'
"""

import argparse
import bisect
import csv
import itertools
import json
import pathlib
import re
import sqlite3
import sys
from collections import defaultdict

from top_kernels import GPU_CATS, short_name
from trace_events import LAUNCH_CATEGORIES, is_marker, launch_stacks, latest_marks, read_trace

DEFAULT_OP = r"^(?!aten::|c10d::|cuda::|profiler::|autograd::|torch::|Torch-Compiled|CompiledFunction)\w+::\w+"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("trace", nargs="+")
    p.add_argument("--annotation", default=None)
    p.add_argument("--annotation-index", type=int, default=-1)
    p.add_argument("--end-annotation", default=r"^Optimizer\.step")
    p.add_argument("--steps", type=float, default=None, help="divide totals by this (default: the number of traces)")
    p.add_argument("--tail-ms", type=float, default=None,
                   help="keep only activities launched in this many ms before the last activity's end")
    p.add_argument("--device", type=int, default=0, help="nsys SQLite input: the CUDA device to analyze")
    p.add_argument("--comm", default=r"^nccl", help="regex of communication kernel names (not compute)")
    p.add_argument("--op", default=DEFAULT_OP, help="regex of host ops that label an activity (innermost wins)")
    p.add_argument("--op-strip", default=r"\s*[\[(].*$", help="regex removed from op labels (module, group suffixes)")
    p.add_argument("--segment", default=r"^FSDP::pre_(?P<pass>forward|backward) \((?P<segment>[^)]*)\)")
    p.add_argument("--recompute-op", default=None, help="regex: backward activities under these ops are recompute")
    p.add_argument("--side", default=None, help="regex of side-stream activity names to report (default memcpys + comm)")
    p.add_argument("--min-gap-us", type=float, default=2.0)
    p.add_argument("--match-us", type=float, default=30.0)
    p.add_argument("--during", default=None,
                   help="regex of side-stream activity names: report how much of each stall cause overlaps them")
    p.add_argument("--inflight", action="append", default=[], metavar="LABEL:REGEX",
                   help="activity names to time and count bytes for while in flight, per pass window")
    p.add_argument("--inflight-stream", action="store_true",
                   help="append ' stream=<id>' to the text --inflight regexes match, to split one kind by stream")
    p.add_argument("--cause-group", action="store_true",
                   help="append ' pg=<process group name>' to a wait cause whose activity is a collective, to book "
                        "stalls per communicator")
    p.add_argument("--pg-labels", default=None,
                   help="JSON file mapping process group names to labels, used by --cause-group")
    p.add_argument("--per-segment", action="store_true", help="also print totals per segment")
    p.add_argument("--queueing", action="store_true",
                   help="per side-stream collective: queueing behind the previous activity on its stream")
    p.add_argument("--ops-total", default=None,
                   help="regex: also print, per pass and cause kind, the total of the stall rows whose ops label matches")
    p.add_argument("--timeline", default=None, help="regex of the segment whose invocation to print")
    p.add_argument("--timeline-index", type=int, default=-1)
    p.add_argument("--timeline-pass", default="forward", choices=("forward", "backward"))
    p.add_argument("--csv", default=None)
    p.add_argument("--json", default=None)
    return p.parse_args()


def merge(intervals):
    out = []
    for start, end in sorted(intervals):
        if out and start <= out[-1][1]:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return out


def covered(lo, hi, merged, starts):
    """Length of [lo, hi) inside the merged intervals (``starts`` their start times)."""
    total = 0.0
    i = max(bisect.bisect_right(starts, lo) - 1, 0)
    while i < len(merged) and merged[i][0] < hi:
        total += max(0.0, min(hi, merged[i][1]) - max(lo, merged[i][0]))
        i += 1
    return total


def percentile(values, q):
    """The q-th quantile (0 to 1) of ``values``, linearly interpolated between the two nearest ranks."""
    ordered = sorted(values)
    position = q * (len(ordered) - 1)
    below = int(position)
    above = min(below + 1, len(ordered) - 1)
    return ordered[below] + (position - below) * (ordered[above] - ordered[below])


def kind(name, comm):
    if name.startswith("Memcpy"):
        return "memcpy"
    if name.startswith("Memset"):
        return "memset"
    return "nccl" if comm.search(name) else "kernel"


DTYPE_BYTES = {"BFloat16": 2, "Half": 2, "Float": 4, "Double": 8, "Long": 8, "Int": 4, "Short": 2, "Char": 1,
               "Byte": 1, "Bool": 1, "Float8_e4m3fn": 1, "Float8_e5m2": 1, "Float8_e4m3fnuz": 1, "Float8_e5m2fnuz": 1}


def message(a):
    """(collective, group size, dtype, in bytes, out bytes, bus bytes) of a collective kernel or memcpy, else None."""
    args = a.get("args", {})
    if "bytes" in args:
        return ("memcpy", 1, "-", args["bytes"], args["bytes"], args["bytes"])
    size = DTYPE_BYTES.get(args.get("dtype"))
    if size is None or "In msg nelems" not in args:
        return None
    group = int(args.get("Group size", 1))
    nin, nout = args["In msg nelems"] * size, args["Out msg nelems"] * size
    name = re.sub(r"[^a-z]", "", str(args.get("Collective name", "")).lower())
    if "allgather" in name:
        bus = nout * (group - 1) / group
    elif "reducescatter" in name or "alltoall" in name:
        bus = nin * (group - 1) / group
    elif "allreduce" in name:
        bus = 2 * nin * (group - 1) / group
    else:
        bus = max(nin, nout)
    return (args.get("Collective name", "?"), group, args.get("dtype"), nin, nout, bus)


def inflight_text(a, with_stream=False):
    """The text `--inflight` regexes match: the name, plus ` group=<G> pg=<description>` for a collective, plus
    ` stream=<id>` with `--inflight-stream`."""
    args = a.get("args", {})
    text = a["name"]
    if "Group size" in args:
        text += f" group={args['Group size']} pg={args.get('Process Group Description', '-')}"
    if with_stream:
        text += f" stream={a['stream'][1]}"
    return text


def runs(acts, key):
    """Maximal runs of consecutive activities with the same non-None key, as [key, start, end]."""
    out = []
    for a in acts:
        k = key(a)
        if k is None:
            continue
        if out and out[-1][0] == k:
            out[-1][2] = max(out[-1][2], a["ts"] + a["dur"])
        else:
            out.append([k, a["ts"], a["ts"] + a["dur"]])
    return out


def inflight_windows(windows, labeled):
    """Per window: in-flight union us and pro-rata bus bytes of each label's activities."""
    rows = []
    for k, lo, hi in windows:
        row = {"key": k, "start": lo, "wall": hi - lo, "labels": {}}
        for label, (acts, merged, starts) in labeled.items():
            bus_b = 0.0
            for a in acts:
                overlap = min(hi, a["ts"] + a["dur"]) - max(lo, a["ts"])
                if overlap > 0 and a["msg"] is not None:
                    bus_b += overlap / a["dur"] * a["msg"][5]
            row["labels"][label] = {"us": covered(lo, hi, merged, starts), "bus_bytes": bus_b}
        rows.append(row)
    return rows


MEMCPY_KINDS = {1: "HtoD", 2: "DtoH", 8: "DtoD", 10: "PtoP"}


def load_nsys(path, device):
    """An nsys SQLite export as chrome-trace events: kernels, memcpys and memsets of ``device`` (CUDA ordinal) on
    pid 0 with the stream as tid, and every runtime or driver call as a launch with its correlation id."""
    db = sqlite3.connect(pathlib.Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    names = dict(db.execute("select id, value from StringIds"))
    events = []
    for start, end, stream, corr, name in db.execute(
        "select start, end, streamId, correlationId, demangledName from CUPTI_ACTIVITY_KIND_KERNEL where deviceId = ?",
        (device,),
    ):
        events.append({"ph": "X", "cat": "kernel", "name": names[name], "pid": 0, "tid": stream, "ts": start / 1e3,
                       "dur": (end - start) / 1e3, "args": {"correlation": corr}})
    for start, end, stream, corr, kind, nbytes in db.execute(
        "select start, end, streamId, correlationId, copyKind, bytes from CUPTI_ACTIVITY_KIND_MEMCPY where deviceId = ?",
        (device,),
    ):
        events.append({"ph": "X", "cat": "gpu_memcpy", "name": f"Memcpy {MEMCPY_KINDS.get(kind, kind)}", "pid": 0,
                       "tid": stream, "ts": start / 1e3, "dur": (end - start) / 1e3,
                       "args": {"correlation": corr, "bytes": nbytes}})
    for start, end, stream, corr in db.execute(
        "select start, end, streamId, correlationId from CUPTI_ACTIVITY_KIND_MEMSET where deviceId = ?", (device,)
    ):
        events.append({"ph": "X", "cat": "gpu_memset", "name": "Memset", "pid": 0, "tid": stream, "ts": start / 1e3,
                       "dur": (end - start) / 1e3, "args": {"correlation": corr}})
    for start, end, tid, corr, name in db.execute(
        "select start, end, globalTid, correlationId, nameId from CUPTI_ACTIVITY_KIND_RUNTIME"
    ):
        events.append({"ph": "X", "cat": "cuda_runtime", "name": names[name], "pid": 1, "tid": tid, "ts": start / 1e3,
                       "dur": (end - start) / 1e3, "args": {"correlation": corr}})
    return events


def main():
    args = parse_args()
    comm, op_re, seg_re = re.compile(args.comm), re.compile(args.op), re.compile(args.segment)
    strip_re = re.compile(args.op_strip)
    recompute_re = re.compile(args.recompute_op) if args.recompute_op else None
    side_re = re.compile(args.side) if args.side else None
    events = []
    spans = []
    base = None
    for index, path in enumerate(args.trace):
        if path.endswith(".sqlite"):
            loaded, shift = load_nsys(path, args.device), 0.0
        else:
            trace = read_trace(path)
            loaded = [e for e in trace["traceEvents"] if e.get("ph") == "X"]
            base = trace.get("baseTimeNanoseconds", 0) if base is None else base
            shift = (trace.get("baseTimeNanoseconds", 0) - base) / 1e3
        for e in loaded:
            e["trace"] = index
            e["ts"] += shift
            if len(args.trace) > 1 and "args" in e:
                e["args"] = dict(e["args"])
                for key in ("correlation", "External id"):
                    if key in e["args"]:
                        e["args"][key] = (index, e["args"][key])
        events += loaded
        spans.append((min(e["ts"] for e in loaded), max(e["ts"] + e.get("dur", 0) for e in loaded), path))
    spans.sort()
    for (_, prev_end, prev_path), (start, _, path) in itertools.pairwise(spans):
        if start < prev_end:
            sys.exit(f"{path} overlaps {prev_path} in time: pass captures of one process at different steps, not "
                     "concurrent traces (e.g. of other ranks)")
    if args.steps is None:
        args.steps = float(len(args.trace))
    launches = {e["args"]["correlation"]: e for e in events
                if e.get("cat") in LAUNCH_CATEGORIES and "correlation" in e.get("args", {})}
    gpu = [e for e in events if e.get("cat") in GPU_CATS and "dur" in e]
    ops_by_external = {e["args"]["External id"]: e for e in events
                       if e.get("cat") == "cpu_op" and "External id" in e.get("args", {})}
    for i, e in enumerate(gpu):
        if e.get("args", {}).get("correlation") not in launches:
            op = ops_by_external.get(e.get("args", {}).get("External id"))
            if op is not None:
                proxy = {"ph": "X", "cat": "cuda_runtime", "name": "external id", "pid": op["pid"], "tid": op["tid"],
                         "ts": op["ts"], "dur": 0, "trace": op["trace"], "args": {"correlation": ("external", i)}}
                events.append(proxy)
                launches[proxy["args"]["correlation"]] = proxy
                e.setdefault("args", {})["correlation"] = proxy["args"]["correlation"]
    windows_by_trace = {}
    for index in range(len(args.trace)):
        lo, hi = float("-inf"), float("inf")
        if args.annotation:
            marks = sorted((e for e in events if e["trace"] == index and e.get("cat") == "user_annotation"
                            and is_marker(e["name"], args.annotation)), key=lambda e: e["ts"])
            if not marks:
                sys.exit(f"no user_annotation named {args.annotation} in {args.trace[index]}")
            lo = marks[args.annotation_index]["ts"]
            end_re = re.compile(args.end_annotation)
            hi = min((e["ts"] for e in events if e["trace"] == index and e.get("cat") == "user_annotation"
                      and e["ts"] > lo and end_re.search(e["name"])), default=float("inf"))
        if args.tail_ms is not None:
            lo = max(lo, max(e["ts"] + e["dur"] for e in gpu if e["trace"] == index) - args.tail_ms * 1e3)
        windows_by_trace[index] = (lo, hi)
    acts = []
    for e in gpu:
        launch = launches.get(e.get("args", {}).get("correlation"))
        if launch is None or not windows_by_trace[e["trace"]][0] <= launch["ts"] < windows_by_trace[e["trace"]][1]:
            continue
        acts.append(e | {"launch": launch, "kind": kind(e["name"], comm), "stream": (e["pid"], e["tid"])})
    if not acts:
        sys.exit("no GPU activity launched in the window")
    correlations = {a["args"]["correlation"] for a in acts}
    stacks = launch_stacks(events, correlations)
    marks = latest_marks(events, correlations, seg_re)
    for a in acts:
        c = a["args"]["correlation"]
        a["op"] = next((strip_re.sub("", h["name"]) for h in reversed(stacks.get(c, [])) if op_re.search(h["name"])), "-")
        mark = marks.get(c)
        if mark is None:
            a["segment"], a["pass"], a["inv"] = "-", "-", None
        else:
            event, found = mark
            a["segment"] = found.groupdict().get("segment") or event["name"]
            a["pass"] = "backward" if "backward" in (found.groupdict().get("pass") or event["name"]).lower() else "forward"
            a["inv"] = (event["ts"], event["tid"], a["segment"], a["pass"])
            if a["pass"] == "backward" and recompute_re and recompute_re.search(a["op"]):
                a["pass"] = "recompute"
    per_stream = defaultdict(float)
    for a in acts:
        if a["kind"] == "kernel":
            per_stream[a["stream"]] += a["dur"]
    main_stream = max(per_stream, key=per_stream.get)
    main = sorted((a for a in acts if a["stream"] == main_stream), key=lambda a: a["ts"])
    side = sorted((a for a in acts if a["stream"] != main_stream), key=lambda a: a["ts"] + a["dur"])
    side_ends = [a["ts"] + a["dur"] for a in side]
    main_compute = merge([(a["ts"], a["ts"] + a["dur"]) for a in main if a["kind"] == "kernel"])
    any_compute = merge([(a["ts"], a["ts"] + a["dur"]) for a in acts if a["kind"] == "kernel"])
    mc_starts, ac_starts = [m[0] for m in main_compute], [m[0] for m in any_compute]

    pg_labels = json.loads(pathlib.Path(args.pg_labels).read_text()) if args.pg_labels else {}
    stalls = []
    prev_end = main[0]["ts"] + main[0]["dur"]
    prev_op = main[0]["op"]
    prev_trace = main[0]["trace"]
    for b in main[1:]:
        if b["trace"] != prev_trace:
            prev_end, prev_op, prev_trace = b["ts"] + b["dur"], b["op"], b["trace"]
            continue
        gap = b["ts"] - prev_end
        if gap >= args.min_gap_us:
            host = min(max(b["launch"]["ts"] - prev_end, 0.0), gap)
            cause, rest, by = "other", gap - host, None
            if rest > 0:
                j = bisect.bisect_right(side_ends, b["ts"]) - 1
                best = None
                while j >= 0 and side_ends[j] >= b["ts"] - args.match_us:
                    if side_ends[j] > prev_end:
                        best = side[j]
                        break
                    j -= 1
                if best is not None:
                    by = best
                    label = best["op"] if best["op"] != "-" else short_name(best["name"])[:40]
                    cause = f"wait:{best['kind']}:{label}"
                    group = best.get("args", {}).get("Process Group Name")
                    if args.cause_group and group is not None:
                        cause += f" pg={pg_labels.get(group, group)}"
            stalls.append({"start": prev_end, "gap": gap, "host": host, "rest": rest, "cause": cause,
                           "pass": b["pass"], "segment": b["segment"], "op": f"{prev_op} > {b['op']}", "next": short_name(b["name"]),
                           "inv": b["inv"], "by": by})
        prev_end = max(prev_end, b["ts"] + b["dur"])
        if b["op"] != "-":
            prev_op = b["op"]

    report_side = [a for a in side if (side_re.search(a["name"]) if side_re else a["kind"] in ("memcpy", "nccl"))]
    for a in report_side:
        s, e = a["ts"], a["ts"] + a["dur"]
        a["covered"] = covered(s, e, main_compute, mc_starts)
        a["exposed"] = a["dur"] - covered(s, e, any_compute, ac_starts)

    if args.during:
        during_re = re.compile(args.during)
        during = merge([(a["ts"], a["ts"] + a["dur"]) for a in side if during_re.search(a["name"])])
        d_starts = [m[0] for m in during]
        for s_ in stalls:
            s_["during_host"] = covered(s_["start"], s_["start"] + s_["host"], during, d_starts)
            s_["during_rest"] = covered(s_["start"] + s_["host"], s_["start"] + s_["gap"], during, d_starts)

    n = args.steps
    out = {"trace": args.trace if len(args.trace) > 1 else args.trace[0], "main_stream": list(main_stream), "steps": n,
           "stalls": {}, "side": {}}
    stall_tot = defaultdict(lambda: [0, 0.0])
    for s in stalls:
        if s["host"] > 0:
            stall_tot[(s["pass"], "host", s["op"])][0] += 1
            stall_tot[(s["pass"], "host", s["op"])][1] += s["host"]
        if s["rest"] > 0:
            stall_tot[(s["pass"], s["cause"], s["op"])][0] += 1
            stall_tot[(s["pass"], s["cause"], s["op"])][1] += s["rest"]
    print(f"# {' '.join(args.trace)}\nmain stream {main_stream}, window launches {len(acts)}, per step = totals / {n:g}\n")
    print("## Main-stream stalls (ms per step), by pass, cause, and the last labeled op before > the op after\n")
    print("| pass | cause | ops | gaps | ms |\n|---|---|---|---|---|")
    for (ps, cause, op), (cnt, t) in sorted(stall_tot.items(), key=lambda kv: (kv[0][0], -kv[1][1])):
        if t / n >= 0.05:
            print(f"| {ps} | {cause} | {op} | {cnt / n:.0f} | {t / n / 1e3:.2f} |")
        out["stalls"][f"{ps}|{cause}|{op}"] = {"gaps": cnt / n, "ms": t / n / 1e3}
    by_pass = defaultdict(lambda: defaultdict(float))
    for (ps, cause, _), (_, t) in stall_tot.items():
        by_pass[ps][cause.split(":")[0]] += t / n / 1e3
    print("\n| pass | host ms | wait ms | other ms |\n|---|---|---|---|")
    for ps, d in sorted(by_pass.items()):
        print(f"| {ps} | {d['host']:.2f} | {d['wait']:.2f} | {d['other']:.2f} |")
    out["stalls_by_pass"] = {ps: dict(d) for ps, d in by_pass.items()}
    if args.ops_total:
        matched = defaultdict(lambda: defaultdict(float))
        for (ps, cause, op), (_, t) in stall_tot.items():
            if re.search(args.ops_total, op):
                matched[ps][cause.split(":")[0]] += t / n / 1e3
        print(f"\n## Stalls whose ops label matches {args.ops_total!r} (ms per step)\n")
        print("| pass | host ms | wait ms | other ms | total ms |\n|---|---|---|---|---|")
        for ps, d in sorted(matched.items()):
            print(f"| {ps} | {d['host']:.2f} | {d['wait']:.2f} | {d['other']:.2f} | {sum(d.values()):.2f} |")
        out["stalls_matching_ops"] = {"regex": args.ops_total, **{ps: dict(d) for ps, d in matched.items()}}
    if args.during:
        dur_tot = defaultdict(lambda: [0.0, 0.0])
        for s_ in stalls:
            dur_tot[(s_["pass"], "host")][0] += s_["host"]
            dur_tot[(s_["pass"], "host")][1] += s_["during_host"]
            key = (s_["pass"], ":".join(s_["cause"].split(":")[:2]))
            dur_tot[key][0] += s_["rest"]
            dur_tot[key][1] += s_["during_rest"]
        print(f"\n## Stall time during side activity matching `{args.during}` (ms per step)\n")
        print("| pass | cause | stall ms | of which during |\n|---|---|---|---|")
        for (ps, c), (t, d) in sorted(dur_tot.items()):
            print(f"| {ps} | {c} | {t / n / 1e3:.2f} | {d / n / 1e3:.2f} |")
        out["during"] = {f"{ps}|{c}": {"stall_ms": t / n / 1e3, "during_ms": d / n / 1e3}
                         for (ps, c), (t, d) in dur_tot.items()}

    if args.queueing:
        def comm_key(a):
            group = a.get("args", {}).get("Process Group Name")
            group = pg_labels.get(group, group) if group is not None else "-"
            return a["stream"][1], group, a.get("args", {}).get("Process Group Description", "-"), a["op"]

        main_by_launch = sorted(main, key=lambda a: a["launch"]["ts"])
        main_launches = [a["launch"]["ts"] for a in main_by_launch]
        main_ready = list(itertools.accumulate((a["ts"] + a["dur"] for a in main_by_launch), max))
        queue = defaultdict(lambda: {"count": 0, "queued": 0, "queue_us": 0.0, "max_us": 0.0, "waited_us": 0.0})
        for s_ in stalls:
            if s_["by"] is not None and s_["by"]["kind"] == "nccl":
                queue[comm_key(s_["by"])]["waited_us"] += s_["rest"]
        for stream in sorted({a["stream"] for a in side if a["kind"] == "nccl"}):
            busy_until = float("-inf")
            for a in sorted((a for a in side if a["stream"] == stream), key=lambda a: a["ts"]):
                i = bisect.bisect_left(main_launches, a["launch"]["ts"]) - 1
                ready = max(a["launch"]["ts"], main_ready[i] if i >= 0 else float("-inf"))
                delay = max(0.0, min(busy_until, a["ts"]) - ready)
                busy_until = max(busy_until, a["ts"] + a["dur"])
                if a["kind"] != "nccl":
                    continue
                q = queue[comm_key(a)]
                q["count"] += 1
                q["queued"] += delay >= args.min_gap_us
                q["queue_us"] += delay
                q["max_us"] = max(q["max_us"], delay)
        print("\n## Collectives on side streams: main-stream wait and queueing behind the stream's previous activity\n")
        print("Queueing = how long a collective's stream was still busy with earlier work after the collective was both "
              "launched and its inputs ready (the end of every main-stream activity launched before it).\n")
        print("| stream | pg | pg description | op | count | wait ms | queued | queue ms | max queue us |\n"
              "|---|---|---|---|---|---|---|---|---|")
        out["queueing"] = {}
        for key, q in sorted(queue.items(), key=lambda kv: -kv[1]["waited_us"]):
            print(f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {q['count'] / n:g} | {q['waited_us'] / n / 1e3:.2f} | "
                  f"{q['queued'] / n:g} | {q['queue_us'] / n / 1e3:.3f} | {q['max_us']:.1f} |")
            out["queueing"]["|".join(map(str, key))] = {
                "count": q["count"] / n, "wait_ms": q["waited_us"] / n / 1e3, "queued": q["queued"] / n,
                "queue_ms": q["queue_us"] / n / 1e3, "max_queue_us": q["max_us"]}

    main_comm = defaultdict(list)
    for a in main:
        if a["kind"] == "nccl":
            op = a["op"]
            if args.cause_group:
                group = a.get("args", {}).get("Process Group Name", "-")
                op += f" pg={pg_labels.get(group, group)} ({a.get('args', {}).get('Process Group Description', '-')})"
            main_comm[(a["pass"], op)].append(a["dur"])
    if main_comm:
        print("\n## Communication kernels on the main stream (ms per step; their time includes waiting for peers)\n")
        print("| pass | op | count | ms | p50 us | p90 us | max us |\n|---|---|---|---|---|---|---|")
        for (ps, op), durs in sorted(main_comm.items(), key=lambda kv: -sum(kv[1])):
            d = sorted(durs)
            print(f"| {ps} | {op} | {len(d) / n:.0f} | {sum(d) / n / 1e3:.2f} | {percentile(d, 0.5):.0f} | "
                  f"{percentile(d, 0.9):.0f} | {d[-1]:.0f} |")
    if main_comm and args.per_segment:
        per_seg = defaultdict(list)
        for a in main:
            if a["kind"] == "nccl":
                per_seg[(a["segment"], a["pass"])].append(a["dur"])
        print("\n| segment | pass | count | mean us | max us |\n|---|---|---|---|---|")
        for (sg, ps), d in sorted(per_seg.items()):
            print(f"| {sg} | {ps} | {len(d)} | {sum(d) / len(d):.0f} | {max(d):.0f} |")
    out["main_comm"] = {f"{ps}|{op}": {"count": len(d) / n, "ms": sum(d) / n / 1e3, "p50_us": percentile(d, 0.5)}
                        for (ps, op), d in main_comm.items()}

    side_tot = defaultdict(lambda: [0, 0.0, 0.0, 0.0])
    for a in report_side:
        t = side_tot[(a["pass"], a["kind"], a["op"])]
        t[0] += 1
        t[1] += a["dur"]
        t[2] += a["covered"]
        t[3] += a["exposed"]
    print("\n## Side-stream activity (ms per step): covered by main-stream compute, exposed (no compute anywhere)\n")
    print("| pass | kind | op | count | ms | covered ms | exposed ms |\n|---|---|---|---|---|---|---|")
    for (ps, k, op), (cnt, d, c, x) in sorted(side_tot.items(), key=lambda kv: (kv[0][0], -kv[1][1])):
        if d / n >= 0.05:
            print(f"| {ps} | {k} | {op} | {cnt / n:.0f} | {d / n / 1e3:.2f} | {c / n / 1e3:.2f} | {x / n / 1e3:.2f} |")
        out["side"][f"{ps}|{k}|{op}"] = {"count": cnt / n, "ms": d / n / 1e3, "covered_ms": c / n / 1e3,
                                          "exposed_ms": x / n / 1e3}

    inflight_rows = []
    if args.inflight:
        labeled = {}
        for spec in args.inflight:
            label, regex = spec.split(":", 1)
            mine = [a | {"msg": message(a)} for a in acts if re.search(regex, inflight_text(a, args.inflight_stream))]
            merged = merge([(a["ts"], a["ts"] + a["dur"]) for a in mine])
            labeled[label] = (mine, merged, [m[0] for m in merged])
        mark_times = sorted(e["ts"] for e in events if e.get("cat") in ("cpu_op", "user_annotation")
                            and seg_re.search(e["name"]))

        def phase(a):
            if a["inv"] is None or mark_times[bisect.bisect_right(mark_times, a["launch"]["ts"]) - 1] > a["inv"][0]:
                return None
            return {"forward": "forward", "backward": "backward", "recompute": "backward"}.get(a["pass"])

        windows = inflight_windows(runs(main, phase), labeled)
        t0 = windows[0]["start"] if windows else 0.0
        heads = " | ".join(f"{lb} ms | {lb} frac | {lb} bus MB" for lb in labeled)
        print("\n## In flight per pass window (bus MB = 10^6 bytes each rank sends, pro rata to time in the window)\n")
        print(f"| # | pass | start ms | wall ms | {heads} |\n|---|---|---|---|" + "---|" * (3 * len(labeled)))
        for i, w in enumerate(windows):
            cells = " | ".join(f"{v['us'] / 1e3:.2f} | {v['us'] / w['wall']:.3f} | {v['bus_bytes'] / 1e6:.1f}"
                               for v in w["labels"].values())
            print(f"| {i} | {w['key']} | {(w['start'] - t0) / 1e3:.2f} | {w['wall'] / 1e3:.2f} | {cells} |")
        tot = defaultdict(lambda: {"windows": 0, "wall": 0.0, "labels": defaultdict(lambda: [0.0, 0.0])})
        for w in windows:
            t = tot[w["key"]]
            t["windows"] += 1
            t["wall"] += w["wall"]
            for lb, v in w["labels"].items():
                t["labels"][lb][0] += v["us"]
                t["labels"][lb][1] += v["bus_bytes"]
        span = (windows[-1]["start"] + windows[-1]["wall"] - t0) if windows else 0.0
        between = span - sum(t["wall"] for t in tot.values())
        print(f"\nPer pass, per step (first window start to last window end {span / n / 1e3:.2f} ms, of which "
              f"{between / n / 1e3:.2f} ms between windows)\n")
        print(f"| pass | windows | wall ms | {heads} |\n|---|---|---|" + "---|" * (3 * len(labeled)))
        out["inflight"] = {"labels": dict(spec.split(":", 1) for spec in args.inflight),
                           "span_ms": span / n / 1e3, "between_ms": between / n / 1e3, "per_pass": {}, "windows": [],
                           "messages": {}}
        for ps, t in tot.items():
            cells = " | ".join(f"{us / n / 1e3:.2f} | {us / t['wall']:.3f} | {b / n / 1e6:.1f}"
                               for us, b in t["labels"].values())
            print(f"| {ps} | {t['windows'] / n:g} | {t['wall'] / n / 1e3:.2f} | {cells} |")
            out["inflight"]["per_pass"][ps] = {
                "windows": t["windows"] / n, "wall_ms": t["wall"] / n / 1e3,
                "labels": {lb: {"inflight_ms": us / n / 1e3, "fraction": us / t["wall"], "bus_bytes": b / n}
                           for lb, (us, b) in t["labels"].items()}}
        for i, w in enumerate(windows):
            out["inflight"]["windows"].append({
                "index": i, "pass": w["key"], "start_ms": (w["start"] - t0) / 1e3, "wall_ms": w["wall"] / 1e3,
                "labels": {lb: {"inflight_ms": v["us"] / 1e3, "fraction": v["us"] / w["wall"],
                                "bus_bytes": v["bus_bytes"]} for lb, v in w["labels"].items()}})
            inflight_rows.append(["pass", w["key"], "-", (w["start"] - t0) / 1e3, w["wall"] / 1e3]
                                 + [x for v in w["labels"].values() for x in (v["us"] / 1e3, v["bus_bytes"])])
        print("\nMessages per label (MB = 10^6 bytes; count per step)\n")
        print("| label | collective | group | dtype | in MB | out MB | bus MB | count | p50 us |\n"
              "|---|---|---|---|---|---|---|---|---|")
        for lb, (mine, _, _) in labeled.items():
            msgs = defaultdict(list)
            for a in mine:
                msgs[a["msg"]].append(a["dur"])
            out["inflight"]["messages"][lb] = []
            for m, durs in sorted(msgs.items(), key=lambda kv: -len(kv[1]) * (kv[0][5] if kv[0] else 0)):
                d = sorted(durs)
                coll, group, dtype, nin, nout, bus = m if m else ("?", "?", "?", 0, 0, 0)
                print(f"| {lb} | {coll} | {group} | {dtype} | {nin / 1e6:.2f} | {nout / 1e6:.2f} | {bus / 1e6:.2f} | "
                      f"{len(d) / n:g} | {percentile(d, 0.5):.0f} |")
                out["inflight"]["messages"][lb].append(
                    {"collective": coll, "group": group, "dtype": dtype, "in_bytes": nin, "out_bytes": nout,
                     "bus_bytes": bus, "count": len(d) / n, "p50_us": percentile(d, 0.5)})
        if args.per_segment:
            seg_windows = inflight_windows(
                runs(main, lambda a: (phase(a), a["segment"]) if phase(a) else None), labeled)
            agg = defaultdict(lambda: {"runs": 0, "wall": 0.0, "labels": defaultdict(lambda: [0.0, 0.0])})
            for w in seg_windows:
                g = agg[w["key"]]
                g["runs"] += 1
                g["wall"] += w["wall"]
                for lb, v in w["labels"].items():
                    g["labels"][lb][0] += v["us"]
                    g["labels"][lb][1] += v["bus_bytes"]
                inflight_rows.append(["segment", w["key"][0], w["key"][1], (w["start"] - t0) / 1e3, w["wall"] / 1e3]
                                     + [x for v in w["labels"].values() for x in (v["us"] / 1e3, v["bus_bytes"])])
            print("\nPer segment and pass, mean per pass window (runs = segment runs over all windows)\n")
            print(f"| pass | segment | runs | wall ms | {heads} |\n|---|---|---|---|" + "---|" * (3 * len(labeled)))
            out["inflight"]["per_segment"] = {}
            order = {}
            for w in seg_windows:
                order.setdefault(w["key"], w["start"])
            for key in sorted(agg, key=lambda k: (k[0], order[k])):
                g, per = agg[key], tot[key[0]]["windows"]
                cells = " | ".join(f"{us / per / 1e3:.2f} | {us / g['wall']:.3f} | {b / per / 1e6:.1f}"
                                   for us, b in g["labels"].values())
                print(f"| {key[0]} | {key[1]} | {g['runs']} | {g['wall'] / per / 1e3:.2f} | {cells} |")
                out["inflight"]["per_segment"][f"{key[0]}|{key[1]}"] = {
                    "runs": g["runs"], "wall_ms_per_window": g["wall"] / per / 1e3,
                    "labels": {lb: {"inflight_ms_per_window": us / per / 1e3, "fraction": us / g["wall"],
                                    "bus_bytes_per_window": b / per} for lb, (us, b) in g["labels"].items()}}

    if args.per_segment:
        seg = defaultdict(lambda: defaultdict(float))
        for s in stalls:
            seg[(s["segment"], s["pass"])]["host"] += s["host"]
            seg[(s["segment"], s["pass"])][s["cause"].split(":")[0]] += s["rest"]
        print("\n## Stalls per segment and pass (ms per step)\n")
        print("| segment | pass | host | wait | other |\n|---|---|---|---|---|")
        for (sg, ps), d in sorted(seg.items()):
            print(f"| {sg} | {ps} | {d['host'] / n / 1e3:.3f} | {d['wait'] / n / 1e3:.3f} | {d['other'] / n / 1e3:.3f} |")
        out["per_segment"] = {f"{sg}|{ps}": {k: v / n / 1e3 for k, v in d.items()} for (sg, ps), d in seg.items()}

    rows = None
    if args.timeline:
        tl_re = re.compile(args.timeline)
        invs = sorted({a["inv"] for a in acts if a["inv"] and tl_re.search(a["inv"][2])
                       and a["inv"][3] == args.timeline_pass}, key=lambda i: i[0])
        if not invs:
            sys.exit(f"no {args.timeline_pass} invocation of a segment matching {args.timeline}")
        inv = invs[args.timeline_index]
        mine = sorted((a for a in acts if a["inv"] == inv), key=lambda a: a["ts"])
        t0 = mine[0]["ts"]
        gaps = {s["start"]: s for s in stalls if s["inv"] == inv}
        rows = []
        for a in mine:
            where = "main" if a["stream"] == main_stream else f"side:{a['tid']}"
            rows.append({"t_us": round(a["ts"] - t0, 1), "dur_us": round(a["dur"], 1), "stream": where,
                         "pass": a["pass"], "op": a["op"], "name": short_name(a["name"])[:70]})
        for s in gaps.values():
            rows.append({"t_us": round(s["start"] - t0, 1), "dur_us": round(s["gap"], 1), "stream": "main-gap",
                         "pass": s["pass"], "op": s["op"],
                         "name": f"host {s['host']:.0f} us, {s['cause']} {s['rest']:.0f} us"})
        rows.sort(key=lambda r: r["t_us"])
        print(f"\n## Timeline: {inv[2]} {inv[3]} (invocation {args.timeline_index} of {len(invs)})\n")
        print("| t us | dur us | stream | pass | op | name |\n|---|---|---|---|---|---|")
        for r in rows:
            print(f"| {r['t_us']} | {r['dur_us']} | {r['stream']} | {r['pass']} | {r['op']} | {r['name']} |")

    if args.csv:
        with open(f"{args.csv}_stalls.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["start_us", "gap_us", "host_us", "rest_us", "cause", "pass", "segment", "op", "next"])
            for s in stalls:
                w.writerow([s["start"], s["gap"], s["host"], s["rest"], s["cause"], s["pass"], s["segment"], s["op"],
                            s["next"]])
        with open(f"{args.csv}_side.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["start_us", "dur_us", "covered_us", "exposed_us", "kind", "pass", "segment", "op", "name",
                        "dtype", "in_bytes", "out_bytes"])
            for a in report_side:
                msg = message(a) or ("-", "-", "-", "", "", "")
                w.writerow([a["ts"], a["dur"], a["covered"], a["exposed"], a["kind"], a["pass"], a["segment"], a["op"],
                            a["name"], msg[2], msg[3], msg[4]])
        with open(f"{args.csv}_main_comm.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["start_us", "dur_us", "pass", "segment", "op", "name"])
            for a in main:
                if a["kind"] == "nccl":
                    w.writerow([a["ts"], a["dur"], a["pass"], a["segment"], a["op"], a["name"]])
        if inflight_rows:
            with open(f"{args.csv}_inflight.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["window", "pass", "segment", "start_ms", "wall_ms"]
                           + [f"{lb}_{c}" for lb in out["inflight"]["labels"] for c in ("inflight_ms", "bus_bytes")])
                w.writerows(inflight_rows)
        if rows is not None:
            with open(f"{args.csv}_timeline.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
