# /// script
# requires-python = ">=3.10"
# ///
"""Host memory placement of GPU processes: is each rank's host memory on its GPU's NUMA node, and is a node short?

On a two-socket GPU host each GPU hangs off one socket (NUMA node). Host memory a rank copies to or from its GPU
(pinned staging buffers, offloaded activations or optimizer state) crosses the socket interconnect when its pages sit
on the other node, which slows those copies and the rank, and in a synchronous job the whole group waits for it.
Pages are placed when first touched, by the touching thread's memory policy: pinning a rank's CPUs to its GPU's node
(CPU affinity) places them locally only while that node has free memory, and falls back to the other node silently
when it runs short. `cudaHostRegister` pins pages where they already are, so a buffer must get its policy (`mbind`)
before registration. This script reads what actually happened, without touching the job.

Run it on each host of a live job (read only; on Slurm `srun --jobid=<job> --overlap -N <n> --ntasks-per-node=1`).
It finds the GPU processes with `nvidia-smi --query-compute-apps` (a process seen on several GPUs is assigned to the
one where it holds the most memory), takes each GPU's node from `/sys/bus/pci/devices/<bus>/numa_node`, and reads
`/proc/<pid>/numa_maps`, which lists every mapping's memory policy and its resident pages per node. Mappings with at
least `--min-mib` resident are kept and grouped by kind:
- `shared`: shared anonymous memory (`/dev/zero`, memfd, SysV, `/dev/shm`): `mmap(-1, ...)` buffers later passed to
  `cudaHostRegister`, and torch's `pin_memory=True` blocks (`cudaHostAlloc`), which show as `/dev/zero (deleted)`;
- `anon`: private anonymous memory (heap, pageable CPU tensors such as `torch.empty` on the CPU);
- `device`: mappings of `/dev/nvidia*` (driver memory);
- `file`: other file mappings (libraries, mmapped datasets), reported but left out of the verdict.
Per rank it reports, per kind, GiB on the GPU's node (`local`) and on other nodes (`remote`), the number of mappings
and how many carry a `bind` policy, plus the nodes of the rank's CPU affinity. Per host it reports each node's
MemTotal, MemFree, Inactive(file) (page cache the kernel can reclaim) and Shmem from
`/sys/devices/system/node/node<N>/meminfo`, since low MemFree with gigabytes of inactive page cache is not a shortage.

Verdicts: a rank is WARN when more than `--max-remote` (default 0.05) of its `shared`, `anon` and `device` pages are
remote (a run binding its offload buffers read 0 remote pages on every host; unbound, one host had 87% of four GPUs'
pinned pages on the other socket and was its replica's slowest host), or when its CPU affinity spans several nodes or
a node other than its GPU's. Memory a process touched before it set its affinity (often the heap from importing torch)
stays where it landed, so a small remote `anon` share next to local `shared` buffers is expected. A host is WARN when
a node's MemFree plus Inactive(file) is under `--min-free-gib` (default 16), where a strict `bind` policy would have to
reclaim active memory or fail. Reading `numa_maps` of another user's process needs root; such ranks are listed as
unreadable. Each read walks the process's page tables (under a second for two processes holding 3 GiB each), so run
it once per check, not in a fast loop.

`--out FILE` writes one JSON line per host (`kind: host`) and per rank (`kind: rank`); give each host its own file
(e.g. `DIR/$(hostname).jsonl`). `--summarize FILE...` reads those files and prints one row per host, worst remote
fraction first.

Usage: uv run --script numa_check.py [--out FILE] [--min-mib 16] [--max-remote 0.05] [--min-free-gib 16]
                                     [--pid PID ...] [--match REGEX]
       uv run --script numa_check.py --summarize FILE [FILE ...] [--top 20]
"""

import argparse
import glob
import json
import os
import re
import socket
import subprocess
from collections import defaultdict
from pathlib import Path

KIB_PER_GIB = 2**20
VERDICT_KINDS = ("shared", "anon", "device")
SHARED_FILES = ("/dev/zero", "/memfd:", "/SYSV", "/dev/shm/")


def parse_cpulist(text: str) -> set[int]:
    cpus: set[int] = set()
    for part in text.strip().split(","):
        if not part:
            continue
        start, _, end = part.partition("-")
        cpus.update(range(int(start), int(end or start) + 1))
    return cpus


def node_cpus() -> dict[int, set[int]]:
    nodes = {}
    for path in glob.glob("/sys/devices/system/node/node[0-9]*"):
        nodes[int(os.path.basename(path)[4:])] = parse_cpulist(Path(path, "cpulist").read_text())
    return nodes


def node_meminfo() -> dict[int, dict[str, float]]:
    """Per NUMA node: memory fields in GiB from /sys/devices/system/node/node<N>/meminfo."""
    wanted = ("MemTotal", "MemFree", "Inactive(file)", "FilePages", "Shmem")
    nodes = {}
    for path in glob.glob("/sys/devices/system/node/node[0-9]*"):
        fields = {}
        for line in Path(path, "meminfo").read_text().splitlines():
            parts = line.split()
            if len(parts) >= 4 and parts[2].rstrip(":") in wanted:
                fields[parts[2].rstrip(":")] = int(parts[3]) / KIB_PER_GIB
        nodes[int(os.path.basename(path)[4:])] = fields
    return dict(sorted(nodes.items()))


def sysfs_bus_id(smi_bus_id: str) -> str:
    domain, rest = smi_bus_id.strip().split(":", 1)
    return f"{int(domain, 16):04x}:{rest}".lower()


def smi_rows(query: str) -> list[list[str]]:
    out = subprocess.run(["nvidia-smi", query, "--format=csv,noheader,nounits"], capture_output=True, text=True,
                         check=True).stdout
    return [[f.strip() for f in line.split(",")] for line in out.strip().splitlines() if line.strip()]


def gpu_processes() -> dict[int, dict]:
    """Each GPU process's GPU index, PCI bus id and NUMA node; a process on several GPUs gets its largest."""
    gpus = {}
    for index, bus in smi_rows("--query-gpu=index,pci.bus_id"):
        bus = sysfs_bus_id(bus)
        numa = Path(f"/sys/bus/pci/devices/{bus}/numa_node")
        gpus[bus] = {"gpu": int(index), "bus": bus, "gpu_node": int(numa.read_text()) if numa.exists() else -1}
    best: dict[int, tuple[float, str]] = {}
    for pid, bus, used in smi_rows("--query-compute-apps=pid,gpu_bus_id,used_memory"):
        mib = float(used) if used.replace(".", "", 1).isdigit() else 0.0
        if int(pid) not in best or mib > best[int(pid)][0]:
            best[int(pid)] = (mib, sysfs_bus_id(bus))
    return {pid: gpus[bus] for pid, (_, bus) in best.items() if bus in gpus}


def mapping_kind(tokens: list[str]) -> str:
    path = next((t[5:] for t in tokens if t.startswith("file=")), None)
    if path is None:
        return "anon"
    if path.startswith(SHARED_FILES):
        return "shared"
    if path.startswith("/dev/nvidia"):
        return "device"
    return "file"


def read_numa_maps(pid: int, gpu_node: int, min_mib: float) -> dict[str, dict]:
    """Per mapping kind: resident GiB on the GPU's node and elsewhere, mapping count and bound-mapping count."""
    kinds: dict[str, dict] = defaultdict(lambda: {"local_gib": 0.0, "remote_gib": 0.0, "mappings": 0, "bound": 0,
                                                  "per_node_gib": defaultdict(float)})
    for line in Path(f"/proc/{pid}/numa_maps").read_text().splitlines():
        tokens = line.split()
        if len(tokens) < 2:
            continue
        page_kib = next((int(t.split("=")[1]) for t in tokens if t.startswith("kernelpagesize_kB=")), 4)
        per_node = {int(m.group(1)): int(m.group(2)) * page_kib / KIB_PER_GIB
                    for m in (re.fullmatch(r"N(\d+)=(\d+)", t) for t in tokens[2:]) if m}
        if sum(per_node.values()) * 1024 < min_mib:
            continue
        entry = kinds[mapping_kind(tokens[2:])]
        entry["mappings"] += 1
        entry["bound"] += tokens[1].startswith("bind:")
        for node, gib in per_node.items():
            entry["per_node_gib"][node] += gib
            entry["local_gib" if node == gpu_node else "remote_gib"] += gib
    return {kind: {**v, "per_node_gib": dict(v["per_node_gib"])} for kind, v in kinds.items()}


def affinity_nodes(pid: int, cpus_by_node: dict[int, set[int]]) -> list[int]:
    status = Path(f"/proc/{pid}/status").read_text()
    allowed = parse_cpulist(re.search(r"^Cpus_allowed_list:\s*(\S+)", status, re.MULTILINE).group(1))
    return sorted(node for node, cpus in cpus_by_node.items() if cpus & allowed)


def remote_fraction(kinds: dict[str, dict]) -> float | None:
    local = sum(kinds[k]["local_gib"] for k in VERDICT_KINDS if k in kinds)
    remote = sum(kinds[k]["remote_gib"] for k in VERDICT_KINDS if k in kinds)
    return remote / (local + remote) if local + remote else None


def rank_problems(rank: dict, max_remote: float) -> list[str]:
    if rank.get("unreadable"):
        return ["numa_maps unreadable (another user's process: run as that user or root)"]
    problems = []
    fraction = rank["remote_fraction"]
    if rank["gpu_node"] < 0:
        problems.append("GPU reports no NUMA node")
    elif fraction is not None and fraction > max_remote:
        remote = sum(rank["kinds"][k]["remote_gib"] for k in VERDICT_KINDS if k in rank["kinds"])
        problems.append(f"{100 * fraction:.0f}% of pinned/anon pages ({remote:.1f} GiB) off GPU node {rank['gpu_node']}")
    if rank["gpu_node"] >= 0 and rank["affinity_nodes"] != [rank["gpu_node"]]:
        problems.append(f"CPU affinity on nodes {rank['affinity_nodes']}, GPU on node {rank['gpu_node']}")
    return problems


def host_problems(host: dict, min_free_gib: float) -> list[str]:
    problems = []
    for node, mem in host["nodes"].items():
        room = mem.get("MemFree", 0) + mem.get("Inactive(file)", 0)
        if room < min_free_gib:
            problems.append(f"node {node}: {mem.get('MemFree', 0):.1f} GiB free + {mem.get('Inactive(file)', 0):.1f} "
                            f"GiB inactive page cache < {min_free_gib:g}")
    return problems


def check(args: argparse.Namespace) -> None:
    hostname = socket.gethostname().split(".")[0]
    cpus_by_node = node_cpus()
    procs = gpu_processes()
    if args.pid:
        procs = {pid: info for pid, info in procs.items() if pid in args.pid}
    ranks = []
    for pid, info in sorted(procs.items(), key=lambda kv: kv[1]["gpu"]):
        try:
            cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
        except FileNotFoundError:
            continue
        if args.match and not re.search(args.match, cmdline):
            continue
        rank = {"kind": "rank", "host": hostname, "pid": pid, **info, "cmdline": cmdline[:200]}
        try:
            rank["kinds"] = read_numa_maps(pid, info["gpu_node"], args.min_mib)
            rank["affinity_nodes"] = affinity_nodes(pid, cpus_by_node)
            rank["remote_fraction"] = remote_fraction(rank["kinds"])
        except PermissionError:
            rank["unreadable"] = True
        except FileNotFoundError:
            continue
        rank["problems"] = rank_problems(rank, args.max_remote)
        ranks.append(rank)
    host = {"kind": "host", "host": hostname, "nodes": node_meminfo(), "ranks": len(ranks),
            "min_mib": args.min_mib}
    host["problems"] = host_problems(host, args.min_free_gib)
    if args.out:
        with open(args.out, "w") as f:
            f.writelines(json.dumps(record) + "\n" for record in [host, *ranks])
    print_host(host, ranks)


def print_host(host: dict, ranks: list[dict]) -> None:
    print(f"## {host['host']}: {host['ranks']} GPU processes, mappings with at least {host['min_mib']:g} MiB resident\n")
    print("| node | MemTotal | MemFree | Inactive(file) | Shmem |")
    print("|---|---|---|---|---|")
    for node, mem in host["nodes"].items():
        print(f"| {node} | " + " | ".join(f"{mem.get(k, 0):.1f}" for k in ("MemTotal", "MemFree", "Inactive(file)",
                                                                           "Shmem")) + " |")
    print("\n| gpu | pid | gpu node | cpu nodes | remote | " + " | ".join(f"{k} local/remote GiB (bound/maps)"
                                                                         for k in (*VERDICT_KINDS, "file")) + " |")
    print("|---" * (5 + len(VERDICT_KINDS) + 1) + "|")
    for rank in ranks:
        if rank.get("unreadable"):
            print(f"| {rank['gpu']} | {rank['pid']} | {rank['gpu_node']} | - | unreadable |" + " - |" * 4)
            continue
        cells = []
        for kind in (*VERDICT_KINDS, "file"):
            k = rank["kinds"].get(kind)
            cells.append(f"{k['local_gib']:.1f}/{k['remote_gib']:.1f} ({k['bound']}/{k['mappings']})" if k else "-")
        fraction = rank["remote_fraction"]
        print(f"| {rank['gpu']} | {rank['pid']} | {rank['gpu_node']} | {','.join(map(str, rank['affinity_nodes']))} | "
              f"{'-' if fraction is None else f'{100 * fraction:.1f}%'} | " + " | ".join(cells) + " |")
    problems = host["problems"] + [f"gpu{r['gpu']} pid {r['pid']}: {p}" for r in ranks for p in r["problems"]]
    print(f"\n{'WARN' if problems else 'PASS'} {host['host']}")
    for problem in problems:
        print(f"WARN {host['host']}: {problem}")


def summarize(paths: list[str], top: int) -> None:
    hosts, ranks = {}, defaultdict(list)
    for path in paths:
        with open(path) as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    if record["kind"] == "host":
                        hosts[record["host"]] = record
                    else:
                        ranks[record["host"]].append(record)
    rows = []
    for name, host in hosts.items():
        readable = [r for r in ranks[name] if not r.get("unreadable")]
        fractions = [r["remote_fraction"] for r in readable if r["remote_fraction"] is not None]
        remote = sum(r["kinds"][k]["remote_gib"] for r in readable for k in VERDICT_KINDS if k in r["kinds"])
        problems = len(host["problems"]) + sum(len(r["problems"]) for r in ranks[name])
        rows.append((max(fractions, default=0.0), remote, name, host, len(ranks[name]) - len(readable), problems))
    rows.sort(key=lambda row: (-row[0], -row[1], row[2]))
    nodes = sorted({node for host in hosts.values() for node in host["nodes"]})
    print(f"{len(rows)} hosts; {sum(1 for r in rows if r[5])} with warnings; worst first, top {top}\n")
    print("| host | worst rank remote | remote GiB | unreadable | " + " | ".join(
        f"node {n} free+inactive / Shmem GiB" for n in nodes) + " | warnings |")
    print("|---" * (5 + len(nodes)) + "|")
    for worst, remote, name, host, unreadable, problems in rows[:top]:
        cells = []
        for node in nodes:
            mem = host["nodes"].get(node, {})
            cells.append(f"{mem.get('MemFree', 0) + mem.get('Inactive(file)', 0):.0f} / {mem.get('Shmem', 0):.0f}")
        print(f"| {name} | {100 * worst:.1f}% | {remote:.1f} | {unreadable} | " + " | ".join(cells) + f" | {problems} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", help="JSONL file for this host's records")
    parser.add_argument("--min-mib", type=float, default=16.0, help="smallest resident size of a mapping to count")
    parser.add_argument("--max-remote", type=float, default=0.05, help="remote page fraction above which a rank warns")
    parser.add_argument("--min-free-gib", type=float, default=16.0,
                        help="a node's MemFree + Inactive(file) below which the host warns")
    parser.add_argument("--pid", type=int, nargs="+", help="only these GPU processes")
    parser.add_argument("--match", help="only GPU processes whose command line matches this regex")
    parser.add_argument("--summarize", nargs="+", metavar="FILE", help="fleet table over per-host --out files")
    parser.add_argument("--top", type=int, default=20, help="hosts shown by --summarize")
    args = parser.parse_args()
    if args.summarize:
        summarize(args.summarize, args.top)
    else:
        check(args)


if __name__ == "__main__":
    main()
