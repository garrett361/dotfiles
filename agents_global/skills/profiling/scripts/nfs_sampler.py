# /// script
# requires-python = ">=3.10"
# ///
"""Sample one node's NFS client throughput for a mount from /proc/self/mountstats, while a phase reads or writes.

Answers "how much is this node actually reading from the file server, with how many requests in flight, and how
long does each take", next to per-rank phase times: a per-rank read rate far below the node's NFS rate means time
goes outside I/O (decode, copies, waits), and a node rate flat while RPC latency climbs means the server or network
is the limit. Counters are the client's (all processes on the node), so run one sampler per node, e.g. with
`srun --overlap --ntasks-per-node=1` beside the job.

Every --interval seconds it prints a CSV row: unix time, READ and WRITE MB/s (wire bytes of those RPCs), READ and
WRITE RPCs per second, mean READ RPC round trip and execute ms (execute includes client queueing), and the mean READ
RPCs in flight over the interval (Little's law: READ execute seconds per second). Stops after --seconds (0: never).

--ops adds three columns per named RPC (e.g. GETATTR,LOOKUP,ACCESS,READDIRPLUS for metadata-bound phases such as a
scan that stats thousands of files): `<op>_ops_s`, `<op>_rtt_ms` and `<op>_in_flight`, computed as for READ. Summing
`<op>_ops_s` times the interval over a phase counts that phase's metadata round trips on the node.

Usage: uv run --script nfs_sampler.py [--mount /home] [--interval 1] [--seconds 0] [--ops GETATTR,LOOKUP] > node.csv
"""

import argparse
import time


def read_counters(mount, names=("READ", "WRITE")):
    counters = {}
    inside = False
    with open("/proc/self/mountstats") as f:
        for line in f:
            if line.startswith("device "):
                inside = f" mounted on {mount} " in line
                continue
            if not inside:
                continue
            fields = line.split()
            if fields and fields[0].endswith(":") and fields[0][:-1] in names and len(fields) >= 9:
                ops, _, _, sent, received, _, rtt, execute = (int(v) for v in fields[1:9])
                counters[fields[0][:-1]] = (ops, sent, received, rtt, execute)
    if set(counters) != set(names):
        missing = sorted(set(names) - set(counters))
        raise SystemExit(f"no NFS per-op statistics for {missing} of {mount} in /proc/self/mountstats")
    return counters


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mount", default="/home")
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--seconds", type=float, default=0.0)
    parser.add_argument("--ops", default="", help="comma-separated extra RPC names, e.g. GETATTR,LOOKUP,ACCESS")
    args = parser.parse_args()
    extra = [name.strip().upper() for name in args.ops.split(",") if name.strip()]
    names = ("READ", "WRITE", *extra)

    header = "time,read_mb_s,write_mb_s,read_ops_s,write_ops_s,read_rtt_ms,read_exe_ms,read_in_flight"
    header += "".join(f",{name.lower()}_ops_s,{name.lower()}_rtt_ms,{name.lower()}_in_flight" for name in extra)
    print(header, flush=True)
    start = time.time()
    previous, previous_t = read_counters(args.mount, names), time.time()
    while not args.seconds or time.time() - start < args.seconds:
        time.sleep(args.interval)
        current, now = read_counters(args.mount, names), time.time()
        dt = now - previous_t
        r0, r1 = previous["READ"], current["READ"]
        w0, w1 = previous["WRITE"], current["WRITE"]
        read_ops, write_ops = r1[0] - r0[0], w1[0] - w0[0]
        read_mb = (r1[2] - r0[2]) / 1e6
        write_mb = (w1[1] - w0[1]) / 1e6
        rtt = (r1[3] - r0[3]) / read_ops if read_ops else 0.0
        execute = (r1[4] - r0[4]) / read_ops if read_ops else 0.0
        in_flight = (r1[4] - r0[4]) / 1e3 / dt
        row = (
            f"{now:.1f},{read_mb / dt:.1f},{write_mb / dt:.1f},{read_ops / dt:.1f},{write_ops / dt:.1f},"
            f"{rtt:.2f},{execute:.2f},{in_flight:.1f}"
        )
        for name in extra:
            o0, o1 = previous[name], current[name]
            ops = o1[0] - o0[0]
            row += f",{ops / dt:.1f},{(o1[3] - o0[3]) / ops if ops else 0.0:.3f},{(o1[4] - o0[4]) / 1e3 / dt:.2f}"
        print(row, flush=True)
        previous, previous_t = current, now


if __name__ == "__main__":
    main()
