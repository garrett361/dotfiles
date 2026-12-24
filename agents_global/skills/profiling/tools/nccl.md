# NCCL collectives: rates, NIC choice, versions and communicators

Use this when a collective runs slower than its links allow, when a torch upgrade changes step time, before trusting a per-GPU network rate in a model or a kernel floor, or when deciding whether two process groups should share a communicator.

## Measure the production pattern, all groups at once

Time collectives with the real group structure, and with every group the job runs concurrently running at once. A group timed alone can read well above the rate the same group gets in training (1.7x in the example below). Example (H100 nodes, 8 GPUs and 8 InfiniBand NICs, each GPU pair sharing two NICs on one PCIe switch; NCCL 2.30.7): FSDP under expert parallelism 8 shards expert weights over groups of one GPU per node, one group per local GPU index. One such group alone read 33 GB/s per GPU (stock settings); all eight at once read 19.6, because NCCL put both GPUs of each pair on the same NIC. Groups that contain whole nodes read full rate either way. `scripts/node_check.py --checks comm` runs a concurrent one-GPU-per-node all-gather (`rail_all_gather`) next to the solo one (`rail_all_gather_solo`); `scripts/nic_share_check.py` is the same test as a self-contained script for sharing or for comparing versions.

Collective buffers: make each rank's share a multiple of 64 elements. Unaligned shares at GPU counts that are not a power of two read all-gather and reduce-scatter about 2x low.

## Read which NIC each rank uses

`NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET` (add `NCCL_DEBUG_FILE=<dir>/%h.%p.log` for one file per process) prints the NIC table once per process (`NET/IB : Using [0]mlx5_0:1/IB [1]mlx5_1:1/IB ...`) and one line per channel and peer (`Channel 01/0 : 9[1] -> 1[1] [send] via NET/IB/1/GDRDMA`, where the number after `NET/IB/` indexes that table). Compare against `nvidia-smi topo -m`, where `PIX` marks a NIC on the GPU's own PCIe switch. Two GPUs whose concurrent groups name the same NIC share its bandwidth.

## The NCCL version is part of the arm

- torch wheels pin an NCCL wheel (`nvidia-nccl-cu12` or `nvidia-nccl-cu13`, in the wheel's Requires-Dist), so a torch upgrade is also an NCCL upgrade. Example: torch 2.13 pins NCCL 2.29.7; torch 2.14 and 2.15 pin 2.30.7, which cut the concurrent one-GPU-per-node rate above by 40%; NCCL 2.31.2's release notes fix it ("limiting consistent start-NIC selection to Blackwell systems with ConnectX-8").
- To isolate NCCL with torch fixed, put another build in a directory (`uv pip install --no-deps --target <dir> nvidia-nccl-cu13==<version>`) and run with `LD_PRELOAD=<dir>/nvidia/nccl/lib/libnccl.so.2`. torch's pip wheels load `libnccl.so.2` dynamically, so the preloaded one wins (a torch built with NCCL linked statically ignores it). For a lasting pin under uv, `[tool.uv] override-dependencies`.
- Record the version that actually loaded: the `NCCL version x.y.z` line of the INFO log, or `ncclGetVersion` through ctypes on `libnccl.so.2`. `torch.cuda.nccl.version()` reports the version torch was built against and ignores a preload.
- Read the release notes of every version between the two you compare; behavior changes can be documented only in the release that reverts them.

## Environment

- Clusters inject `NCCL_*` variables into every job (from the node image or Slurm prolog). Log `env | grep ^NCCL_` per run and treat it as part of the arm.
- Check a knob name against the installed library before using it (`strings libnccl.so.2 | grep NCCL_<NAME>`); unknown names are ignored silently, and defaults change between versions (check the env docs for the version you run).
- Workarounds are version-specific. Example: `NCCL_NET_FORCE_MERGE` (fusing each GPU pair's two NICs into one virtual NIC) plus `NCCL_IB_SPLIT_DATA_ON_QPS=1` recovered most of the rate on 2.30.7 and cut it by 27% on 2.29.7. Re-measure any NCCL setting after a version change.

## Communicators: memory and queueing

Every process group is its own NCCL communicator, and each holds device memory outside PyTorch's allocator (`max_memory_allocated()` never sees it). Torch creates the communicator with the group (an `ncclCommSplit` when `init_process_group` got `device_id`, otherwise at the group's first collective); NCCL then allocates connection buffers lazily, at the first collective that needs each algorithm and peer. So an idle duplicate group costs only its creation, about 0.1 GiB per GPU, while a group that runs every kind of collective can cost about 2 GiB.

Example (8x H100 nodes, NCCL 2.32.3 with cuMem, NVLS on, `NCCL_IB_QPS_PER_CONNECTION=4`): device memory per GPU (MiB, `torch.cuda.mem_get_info` deltas) added by a new `dist.split_group` group at creation and at its first collective of each kind, under `NCCL_MIN_NCHANNELS=NCCL_MAX_NCHANNELS=16`; the last column is the total at NCCL's default channel counts. Identical on every rank and within 2 MiB across repeats.

| group (ranks per node) | create | + AG/RS/AR | + large AR | + all-to-all | total | total, defaults |
|---|---|---|---|---|---|---|
| in-node 2 | 137 | 192 | 0 | 192 | 521 | 906 |
| in-node 8 | 137 | 192 | 256 | 1344 | 1929 | 3465 |
| cross-node 2 (1+1) | 102 | 320 | 0 | 64 | 486 | 126 |
| cross-node 4 (2+2) | 136 | 256 | 256 | 144 | 792 | 488 |
| spanning 16 (8+8) | 136 | 208 | 768 | 624 | 1736 | 1736 |

- Creation: about 0.1 GiB, mostly small allocations each rounded up to a 2 MiB cuMem granule.
- All-gather, reduce-scatter, all-reduce: ring buffers of about 12 MiB per channel over NVLink (13 to 20 MiB per channel across nodes, more with fewer ranks per node).
- A large all-reduce adds NVLS buffers (256 MiB) when 8 ranks share a node, and tree buffers across nodes (256 MiB at 2+2, 512 MiB at 8+8).
- All-to-all and point-to-point: about 12 MiB per channel per NVLink peer (192 MiB per peer at 16 channels); an InfiniBand peer gets 4 channels (about 64 MiB). A zero-byte send still connects its peer.
- Channel counts set the cost: at defaults NCCL gave in-node groups 24 collective and 32 point-to-point channels (more memory than a forced 16) and a 2-rank cross-node group 4 (less).
- Moving traffic onto a new group refunds part of its cost, because the group that lost the traffic connects less (moving a 16-rank group's traffic onto its own group cost a trainer 578 MiB, against 968 MiB for the same group measured alone); a duplicate that only adds traffic refunds nothing.

Collectives on one communicator run one after another in issue order: torch gives each process group one NCCL stream per device for its asynchronous collectives, and NCCL orders each communicator's kernels. A small collective on the critical path therefore waits behind every large asynchronous one queued before it on the same communicator (an FSDP prefetch all-gather, a reduce-scatter, an HSDP all-reduce), while collectives on separate communicators can run concurrently. Only asynchronous collectives run on that NCCL stream, which first waits on the current stream: a c10d collective called with `async_op=True`, or any functional collective (`_c10d_functional::*`), so a small one can queue behind an earlier asynchronous one on the same communicator. With the default `async_op=False` (torch 2.15, since pytorch/pytorch#148590), or implemented as an op on the current stream (e.g. a custom all-to-all op), a collective runs in that stream's order: two such collectives on the compute stream cannot queue behind each other however they share communicators, while FSDP2 by default issues its collectives this way on one stream per kind (all-gather, reduce-scatter, all-reduce), so those queue behind each other across process groups. `scripts/stream_stalls.py --queueing` (queueing per stream, process group and op) and `--cause-group` (waits per process group) show which case a trace is in. Share a communicator when its collectives already run one after another on the critical path; split one only when a critical collective would queue behind bulk asynchronous traffic, and judge the split by both its memory and the waits it removes, then by step time. A group created with `splitShare` (torch: `ProcessGroupNCCL.Options().config.split_share = 1`) reuses its parent's buffers, but NCCL launches its kernels behind the parent's on one shared internal stream (`ncclLaunchPrepare` in NCCL's `src/enqueue/enqueue.cc`), so it saves memory and gives up the overlap.

To check:
- How many communicators each rank holds and of what sizes: `scripts/nccl_comms.py` over `NCCL_DEBUG=INFO` logs; `NCCL_DEBUG_SUBSYS=INIT,ALLOC` also lists each communicator's allocations.
- Which mesh code creates one (torch 2.15): slicing a `DeviceMesh` (`mesh["dp"]`, `mesh["dp", "cp"]`) and `DeviceMesh._concatenate` reuse existing groups. `_flatten` creates a new group, so a one-dimension `_flatten` under a new name duplicates that dimension's group, and so does a standalone `DeviceMesh(...)` or `init_device_mesh` over ranks an existing group already spans.
- How long the compute stream waits on each communicator: `scripts/stream_stalls.py --cause-group`. The torch profiler records a group under the name it had at creation (`Process Group Name`, often a hash), so after a rename (`_set_group_name`) pass the old-name-to-label map as JSON with `--pg-labels`: `scripts/pg_names/` on PYTHONPATH (with `PG_NAMES_OUT` set) writes that map per rank with no project edit. Trace at least 5 steps per arm before attributing exposed waits per communicator: the wait at a step's first all-gather alone ranged from 8 to 50 ms between runs, and a change expected to move only memory read +27 ms of stalls in a single traced step.
