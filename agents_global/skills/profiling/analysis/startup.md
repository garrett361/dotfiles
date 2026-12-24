# Startup and relaunch time

Use this when a launch or relaunch is slow up to the end of step 1: Slurm launch, imports, process groups, data setup, checkpoint load, compile from a warm cache. The capture scripts are the ones `SKILL.md` routes to (`scripts/slurm_steps.py`, `scripts/importtime.py`, `scripts/host_phases/`, `scripts/gil_probe/`, `scripts/nfs_sampler.py`, `scripts/compile_metrics.py`); this file covers what they have shown and which first guesses to rule out.

## Rule out garbage collection before I/O

- Phases that build millions of Python objects pay for the cyclic garbage collector's gen2 collections, each of which walks every live object. A 4-rank proxy relaunch paid 17 gen2 collections per rank (4.6-5.4 s, 0.3-0.7 s each) during imports, model build and checkpoint load, and unpickling a 167 MB DCP `.metadata` (7.3M objects) took 11.7 s with GC on against 2.1 s with it off. Read the `scripts/gil_probe/` collection records (`scripts/gil_probe.py --timeline <rank> --gc-ms 50`) before attributing such a phase to I/O. The fix is to pause GC only around the phase and restore it afterwards, or to `gc.freeze()` once the long-lived objects exist: a full collection with that metadata alive cost 1.5 s, and nothing after `gc.freeze()`.
- Moving bulk object construction to a background thread does not hide it: the C unpickler holds the GIL throughout, and the main thread lost 8.1 s, with stalls up to 1 s, while another thread unpickled that metadata.
- A forked worker (e.g. a dataloader worker) inherits its parent's heap, and its first full collection walks all of it, copy-on-writing the pages; `gc.freeze()` at the start of the worker's iteration avoids that. `gil_probe` records each collection's pid, so a forked worker's collections show in its parent rank's file.

## NFS reads and metadata

- Random lookups into a memory-mapped file on NFS fault one page at a time, each a blocking round trip, and each fault reads around its page (about 128 KB fetched per 8-byte lookup). A dataloader worker's first plan (22,776 lookups in 5,362 files, cold page cache) took 18.4 s and pulled about 1.6 GB; `madvise(MADV_WILLNEED)` on every page about to be looked up, before the lookups, put those reads in flight at once and cut it to 2.1 s with identical results. In `scripts/nfs_sampler.py` output the slow form shows as about one READ in flight per reader.
- Node counters include every job on the node; when another stream shares the node, attribute bytes only within a phase window (`scripts/nfs_window.py`) of a run you own. A per-rank read rate far under the node's ceiling with about one request in flight per reader means latency-bound sequential reads (add reads in flight), a flat node rate with rising round trips means the server or link is the limit.
- Per-node metadata counts are not per-rank counts times ranks: `stat()` can be answered from the attribute cache that another process on the node filled (a 4-rank scan sent about a third of the expected GETATTRs), while `open()` always revalidates with the server (close-to-open consistency).
- A Python thread pool doing NFS metadata calls (stat, or open and read a small file) tops out near 5k files/s per process with `pathlib` and 12k/s with plain `os` calls, whatever the thread count past about 16: the GIL is the limit, not the server (8 processes of 8 threads reached 46k/s, 32 of 4 reached 64k/s). Spread such a scan over ranks (each takes every world-size-th file, then all-gather) rather than adding threads.
- Per-rank read volume is not per-rank file size. A DCP checkpoint saved under HSDP (`dp_replicate` R) stores each shard once, so a same-world resume makes every replica group read the whole checkpoint, R times its size from NFS (8.75 TB for a 2.2 TB checkpoint at R = 4). Compute a rank's read bytes from `.metadata` (the summed storage lengths of the chunks it loads) before deriving a read rate from a phase time.

## Checkpoint load

- DCP's load reads only the saved chunks that overlap each tensor and never checks that they cover it: a chunk missing from `.metadata` silently leaves the load template's values in place (a missing key does raise). A change to the load path therefore needs the bitwise gate (`scripts/state_hashes/`, compared with `scripts/state_hash_diff.py`), not only a load that finishes. It hashes every byte, so keep it out of timing runs.
- Pinning host staging buffers (`cudaHostRegister` per tensor) cost about 0.66 s per GB per rank with 4 ranks of one node pinning at once. Compare a staging phase's time against that before calling it allocation.

## Compile at startup

- From a full cache, step 1's compile was 75% Dynamo tracing (9.7 of 12.9 s on a proxy, `scripts/compile_metrics.py`), which no Inductor or FX cache skips; cache loads were the rest.
- With `scripts/stack_sampler/` and `scripts/stack_timeline.py`, group by a lock or build frame (`torch/utils/_filelock`, `cpp_extension`) to catch ranks waiting on another rank's JIT build.
- Never run a warm-up compile in a background thread of a process that uses torch RNG: Dynamo's `preserve_global_state` (`torch/_dynamo/convert_frame.py`) saves and restores the process-global CPU and CUDA RNG state and the fp32 matmul precision around every compile, so a compile off the main thread rolls back RNG draws (and precision changes) the main thread made meanwhile. A warm-up thread left every rank's RNG different before step 1.
- Dynamo's automatic-dynamic choices follow the order in which a function sees its shapes, so compiling the same calls in another order yields different graphs (static vs symbolic sizes) and different numerics. A warm-up must replay the real call order with the real input layouts (`scripts/arg_log/` with `ARG_LOG_TENSOR_LAYOUT=1` records them).

## Process groups

- Eager gloo group creation connects a rank's N-1 pairs one at a time, each waiting for the peer's handshake (gloo `tcp/context.cc`): one `new_group` over 128 CPU ranks of one node took 1.19 s. `TORCH_GLOO_LAZY_INIT=1`, read per group at creation (so it can be scoped to one `new_group` call), connects a pair at its first use instead (0.012 s): barrier and broadcast then touch O(log N) peers, allgather 2, and gather or scatter N-1 only at the root.
- In a CPU-only benchmark the first gloo collective also pays about 0.3 s per local process for CUDA initialization, which a GPU trainer has already paid; leave it out of the comparison.

## Launch and caches

- Slurm's own launch, from the job's `sacct` start to its batch script's first line, grows with node count: on one cluster 1-2 node jobs ran their first step within 2 s, 32- and 64-node jobs within 9-18 s, and 128-node jobs reached the script's first lines 14-21 s after start (24 of 24 attempts). That is Slurm's prolog and step setup, not job-script work; measure it with `scripts/slurm_steps.py` (a file the script creates early, e.g. a symlink's `lstat` mtime, marks its first lines) before optimizing the script.
- An archive unpack can be bound by decompression rather than I/O: a compile-cache bundle's gzip unpack spent all 11.1 s decompressing on a node that already held every file, while zstd at level 3 was 0.58x the size and decompressed 3.9 GB in 3.6 s. Check the unpacking process's CPU time before blaming the filesystem.
- A parallel step at a few percent CPU on many cores is dispatch-bound: `python -m compileall -j 0` hands its process pool one file per task, so a 49k-file venv took 33 s at 2-8% CPU on 208 cores, while size-ordered batches through `compileall.compile_file` on every core took 1.6 s with identical `.pyc` files.
