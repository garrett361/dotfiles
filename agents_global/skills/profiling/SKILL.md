---
name: profiling
description: Measure and explain GPU/PyTorch performance and A/B a change fairly, with hard evidence (numbers plus trace figures). Use when benchmarking a kernel, op or PR; asking why a speedup misses end to end or where step time goes; profiling a training run (torch.profiler, Nsight Systems, Nsight Compute); finding host syncs or torch.compile recompiles; SASS stall analysis or per-line spill attribution; viewing a trace in Perfetto; or producing perf evidence for a PR. To write or restructure a kernel, use the kernels skill instead.
---

# Profiling

## Rule: everything goes through this skill's scripts

Every analysis, table, merged trace, and figure comes from running a script in this skill's `scripts/` with
explicit arguments: no inline `python -c`, no heredoc analysis, no scratch scripts in `~/tmp`, no hand-edited
traces or figures. Every number and figure must be regenerable from the raw traces and the investigation's
`commands.sh`, which records each command that produced a result, in order, with all arguments. The rule covers
analysis. Code that defines what runs is not analysis: inputs a script takes (a `bench_ops.py` cases file, a toy
repro) go in the investigation's `inputs/`, and kernel variants and instrumented copies are project code, committed
in the project branch however they were generated.

When a script can't do what's needed, extend it (or add one), run it, and route to it from this file or the doc
that covers its question. Keep extensions general and backward compatible: a flag with a sensible default,
documented in the script's usage docstring, never hardcoded to one model, run, or kernel. Project-specific
knowledge goes in arguments or `projects/<repo>.md`. Capture harnesses that run inside a project (e.g. a
`sitecustomize.py` hook) also live in `scripts/`.

When adding to this skill, write only general advice that holds on any machine: state a fact by the condition it depends on (GPU architecture, driver setting, tool or library version, symptom). Never record hostnames or node names, job ids, machine-specific install paths, paths to one investigation's files, private repo or workload names, the user's personal setup, or dated session notes.

This skill directory is a symlink into the dotfiles git repo (`readlink -f` on it shows where). Commit each extension that meets the bar above there right away, with a conventional commit such as `feat(profiling): ...`, staging only the files you changed, because other sessions may hold uncommitted edits in the same repo. Git is the backup, so keep no `.orig` copies.

## 1. Pick the tool by the question

This skill measures. To change a kernel (Triton or CuTe DSL authoring, fusion design, reading compiled artifacts while writing it), use the kernels skill (`../kernels/SKILL.md`), then come back here to measure the change.

Read only what the matching line names. A script named without a doc is documented by its module docstring at the top of
the file. Run each script as its docstring says: `uv run --script` by default (each file's header declares its
dependencies), and the project's interpreter (`uv run --no-sync python`) for the few that import torch or the project
(`bench_ops.py`, `prime_rl_logprob_ab.py`, and `node_check.py` under torchrun).

Op level:
- Is this op faster, and by how much (median, p20, p80, peak memory, output check)? `scripts/bench_ops.py`
  (`--cudagraph` for ops under ~20 us); `tools/do-bench.md`.
- The op runs collectives or peer copies across ranks? `bench_ops.py --distributed` under torchrun;
  `tools/do-bench.md`.
- How did an op's time move between code versions or sessions, with each run's own reference ratio (drift-proof)?
  `scripts/bench_compare.py` over the arms' `bench_ops.py --csv` files.
- Did both arms run at the same SM clock and power state (power-capped GEMMs)? Log `nvidia-smi
  --query-gpu=timestamp,index,clocks.sm,power.draw,temperature.gpu,clocks_event_reasons.active --format=csv -lms 100`
  in the background during each timing run, then `scripts/gpu_clocks.py`; `tools/do-bench.md` (power cap, which
  also covers one clock log per arm in one process, and fused arms that intrinsically run at lower clocks).
- Is this node or node pair healthy, can I trust its timings or put it in a multi-node job (GEMM TFLOP/s short and
  sustained, HBM, NVLink and InfiniBand bandwidth, all-reduce/all-gather/all-to-all busbw, ECC, row remaps, IB port
  state), judged against per-GPU-model bands and the fleet median? `scripts/node_check.py --out <file>.jsonl` under
  torchrun, then `--summarize` over every node's and pair's results.
- A node failed a check or ran hot or slow in a run: how do I confirm it and report it with a reproducer anyone on the
  cluster can run? `reporting/bad-nodes.md`.
- A node's power brake fires in training but its short and sustained GEMM checks pass? `scripts/power_swing_check.py`
  (GEMM bursts and idle gaps at a step cadence); `reporting/bad-nodes.md`.
- How long does a region of my code take, per call? Copy `scripts/cuda_timer.py` into the project (meant to be copied,
  not run, like `scripts/triton_event_recorder.py`).
- How long does one Python call (an optimizer step, a forward) take on the GPU per step and rank, in arms that cannot
  carry the same in-code timer (a base commit against a branch)? `scripts/cuda_phases/` on PYTHONPATH (CUDA events
  per call, no added host sync), then `scripts/run_metrics.py` or `scripts/paired_rounds.py` over its per-rank `.jsonl`.
- Which kernels inside an op cost the time? `bench_ops.py --trace`, then `scripts/top_kernels.py --whole-trace
  --decimals 3` and `scripts/kernel_diff.py --decimals 3`.
- A CuTe DSL op: does it re-trace or pay host overhead on every call? `tools/cute-dsl.md`, before timing it.
- How much communication does a fused or overlapped implementation hide, split into SMs taken from the GEMM,
  measured waits inside the kernel and contention, comparably across implementations? `tools/exposed-comm.md`
  (`scripts/exposed_comm.py`, `scripts/triton_event_recorder.py`; known-answer controls: `scripts/exposed_comm_controls.py`).
- What should this cost in principle, compute- vs bandwidth-bound per op, and what MFU could it reach? `scripts/roofline.py`
  over a TOML ops file in the investigation's `inputs/` (no GPU); `--measured` sets `step_accounting.py --csv` totals beside it; at what tokens per GPU compute would hide communication: `roofline.py --sweep` / `--balance` with pass multipliers in `calls`.

End to end, from traces:
- Why doesn't an op win show up in step time? Capture both arms (`tools/torch-profiler.md`), then diff them with
  the scripts below.
- Starting on a code path's speed, especially a new or ported one under `torch.compile` or across ranks: before tuning
  kernels, check it for host syncs and host-bound gaps (`scripts/find_syncs.py`, `scripts/host_ops.py`); a blocking copy
  or a per-item `.item()`/`.tolist()` per layer can cost more than the kernels being tuned.
- Where should I optimize, which kernels cost most and which op launched them? `scripts/top_kernels.py` (torch
  trace) or `scripts/nsys_kernels.py` (nsys SQLite); `analysis/top-kernels.md`.
- Which kernels changed between two traces, per kernel, category or launching op? `scripts/kernel_diff.py`.
- Where does the step time go (compute by category, exposed comm, idle by cause), and why is arm B slower,
  reconciled with untraced step time? `scripts/step_accounting.py`, then `scripts/accounting_figure.py`. On
  per-rank op traces from `bench_ops.py --distributed --trace`: `tools/torch-profiler.md`.
- How much host work (launches, thread busy time, named ops) does each arm issue per step? `scripts/host_ops.py`.
- Which Python functions hold the host per iteration without torch.profiler's overhead, per thread and arm, when a
  host-bound path's gap must be attributed to code? py-spy raw stacks, then `scripts/pyspy_frames.py`.
- Where does a long host-side phase go (startup, a slow first step: JIT builds, autotuning, lock waits, cache loads;
  checkpoint load or save), when py-spy cannot attach (ptrace_scope 1) or is not installed? `scripts/stack_sampler/` on
  PYTHONPATH (in-process wall-clock sampler, every thread), then `scripts/stack_timeline.py` (seconds per labelled
  frame and a timeline; `--collapsed` feeds `pyspy_frames.py`). Group by a lock or build frame
  (`torch/utils/_filelock`, `cpp_extension`) to catch ranks waiting on another rank's JIT build.
- How long does each named host function take on every rank, which rank is slowest, and which phases only wait on
  the last rank (checkpoint load or save: metadata, planning, reads, decode, collectives; startup; data setup)?
  `scripts/host_phases/` on PYTHONPATH (per-call timers on `module:function` targets, summed timers for hot calls,
  no project edit; it also starts the stack sampler), then `scripts/host_phases.py` (per-rank min, median, max and
  span on the merged clock). Is a phase I/O-bound on NFS: how many bytes the node reads, with how many requests in
  flight and what round trip? `scripts/nfs_sampler.py`, one per node beside the job (`--ops GETATTR,LOOKUP,ACCESS` adds
  metadata RPCs; `scripts/nfs_window.py` totals each RPC kind over a phase's window, to compare arms by calls sent). Node counters include every job on the node; when another stream shares the node, attribute bytes only within a phase window (`nfs_window.py`) of a run you own. A per-rank read rate far under
  the node's ceiling with about one request in flight per reader means latency-bound sequential reads (add reads in
  flight), a flat node rate with rising round trips means the server or link is the limit.
- Does a background thread (async checkpoint writer, metrics or data thread) starve the training thread of the GIL,
  when and by how much, and do garbage collection pauses line up with a stall? `scripts/gil_probe/` on PYTHONPATH
  (1 ms wake-up lateness probe plus every collection, per rank), then `scripts/gil_probe.py`; name the thread that
  holds the GIL in a flagged window with `py-spy record --gil --threads` and `scripts/pyspy_frames.py`.
- How long is one module (e.g. a MoE block) on the compute stream, wall time with its waits, when torch.compile left
  it no `record_function` range? `scripts/region_spans.py` (spans from kernel-label regexes).
- Per layer type and pass (forward, backward, AC recompute), how much time goes to Inductor, eager ATen, custom-op and GEMM kernels, and which runs of small kernels could one fused kernel replace? `scripts/layer_inventory.py`.
- Do host-side stream waits (e.g. FSDP's reduce-scatter cap) stall the GPU, and how much does labeled communication overlap compute? `scripts/comm_waits.py`, figure via `scripts/timeline_figure.py --comm-kernel` (`--comm-rows stream`: one row per stream, named by its process groups; `--comm-span next`, or `comm_waits.py --span next`: a forward that has no host range of its own).
- Does the compute stream wait for side-stream transfers it should overlap (copy engines, peer copies, collectives on NCCL's stream), how much of each transfer runs beside compute, per op, layer and pass, and what does one layer's timeline look like? `scripts/stream_stalls.py`; how such transfers appear in traces: `tools/torch-profiler.md`. Per communicator: `--cause-group` books waits and compute-stream collectives to process groups, `--queueing` shows how long each collective queued behind earlier work on its own stream (`tools/nccl.md`). Trace at least 5 steps per arm before attributing exposed waits per communicator: the wait at a step's first all-gather alone ranged from 8 to 50 ms between runs, and a change expected to move only memory read +27 ms of stalls in a single traced step.
- What fraction of each forward and backward window (and of each layer) has an all-gather, reduce-scatter or other
  collective or copy in flight, and how many bytes each moves per rank (a link budget)? `scripts/stream_stalls.py --inflight`.
- Is a slow collective transferring or waiting for a late rank, and which rank arrives last? `scripts/collective_skew.py`
  over every rank's trace from one node.
- What annotations and host ranges does a trace have; where does one op's host time go, down to Python frames?
  `scripts/trace_events.py` (`--include-python` on a `with_stack=True` trace).
- Host gaps, stream overlap and NCCL across a whole step, with no code change? `tools/nsight-systems.md`.
- Is a collective slower than its links allow, which NIC does each rank use, did a torch or NCCL upgrade change
  collective rates, and which NCCL version actually loaded? How much device memory does each communicator hold, and should
  two process groups share one or split? `tools/nccl.md`.

Runs, host and compiler:
- How do arms compare on step time, memory, loss (prime-rl run dirs or any `.jsonl` with a step key)?
  `scripts/run_metrics.py`; `--step-table` puts arms side by side per step, for parity checks and per-step stalls.
- Where does the host block on the GPU (syncs), from which Python line? `scripts/find_syncs.py` (costs), then
  `scripts/sync_stacks/`, `sync_stacks_report.py` (file:line) and `join_sync_dumps.py`; syncs outside torch (NCCL, ctypes
  launches) and pageable copies per rank from nsys: `scripts/nsys_syncs.py`; `analysis/cuda-syncs.md`.
- What is allocated at a run's peak, by allocation site, and which buffers differ between two arms' peaks? Record with `scripts/memory_history/` on PYTHONPATH (no project edit), or pass a pickled `torch.cuda.memory._snapshot()` directly (which `scripts/memory_peak.py` reads without conversion); then `scripts/memory_peak.py` (`--diff`, `--blocks`).
- Did a slow step retry allocations or call cudaMalloc? `scripts/alloc_stats/` on PYTHONPATH (per-rank, per-step allocator counters, no project edit), then `run_metrics.py --step-table "delta(alloc/num_alloc_retries)@<out>/alloc_rank<R>.jsonl"` beside the run's step time.
- How much host RAM did a run or one phase of it take (pinned buffers, offloaded tensors, page cache), against the
  node's idle level? Log `/proc/meminfo` during the run, then `scripts/host_memory.py` (logger in its docstring).
- Is each rank's pinned or offloaded host memory on its GPU's NUMA node (socket), and is one node short of memory
  while the host total looks fine? `scripts/numa_check.py` on every host of the live job (read only, `srun --overlap`),
  then `--summarize`; one node's memory over time: `host_memory.py --log`. What does a copy from the other socket cost
  on this node? `node_check.py --checks gpu` (`d2h_remote_all` against `d2h_local_all`).
- One host finishes forward last in its group in every sample of a synchronous job? Rule out heat and clocks first
  (`gpu_clocks.py`, `reporting/bad-nodes.md`), then host memory placement with `scripts/numa_check.py`.
- What did one Python function receive on each call, per rank (e.g. each micro-batch's document lengths), with no
  project edit and no host sync? `scripts/arg_log/` on PYTHONPATH (a custom op too, e.g. one called from compiled
  code; tensor strides, offsets, bases and storage aliasing: `ARG_LOG_TENSOR_LAYOUT=1`). When did each rank first reach it, and how long did the earliest rank of each group wait (startup skew at a
  collective)? `scripts/arg_log_arrivals.py` over those logs.
- Did two runs (e.g. a resumed arm against an unbroken one) train on exactly the same micro-batches, step by
  step? `scripts/fingerprint_diff.py` over their per-rank fingerprint directories.
- What keeps `torch.compile` recompiling, at which step? `scripts/recompile_reasons.py`.
- Where does a Slurm job's time go before the application starts (job start to the batch script's first line, each srun
  setup step, the gaps between them, the process start from the app's log)? `scripts/slurm_steps.py` (`--match` picks
  one launch's steps from a shared hold job, `--mark` adds events from other logs).
- Which imports cost a process's start (self vs cumulative, per package), and how do two runs compare (a venv on NFS vs a
  local copy)? Run with `python -X importtime`, then `scripts/importtime.py` over the stderr files.
- Why is a launch or relaunch slow up to step 1, and which first guesses should I rule out (GC pauses taken for I/O, NFS page-fault and metadata patterns, checkpoint read volume, warm-start compile, process-group creation, archive unpack)? `analysis/startup.md`.
- Which ATen ops and source lines does each Inductor kernel cover, and which backward-graph kernels replay the checkpointed forward? `scripts/inductor_kernels.py` over a `TORCH_COMPILE_DEBUG=1` dump.
- Which rank or node compiled (Dynamo recompile, DeepGEMM or Triton JIT) in which step, and when was the last compile, so
  step time can be reported over all steps and after it? `scripts/compile_events.py`, then `scripts/run_metrics.py
  --steady <last+1> <end>` (and `--stat mean` for the all-step view).
- How much of a cold or warm start's compile time is Dynamo (tracing, guards) and how much the backend (AOTAutograd, Inductor, cache loads), per compiled frame and rank? `scripts/compile_metrics.py` over `TORCH_TRACE` logs.
- How much slower is arm B than arm A at the operating point, with an interval, from interleaved rounds of runs on the
  same hosts (the round as the unit), and how many rounds does a target standard error need (two same-arm pilot runs:
  offset, step-difference spread, autocorrelation)? `scripts/paired_rounds.py`.
- Did a run compile in any JIT cache (Inductor, Triton, DeepGEMM, quack, CuTe DSL, torch extensions, KDA, TileLang)
  after step 1, including a warm start that wrote no listings? `scripts/compile_events.py --bundle <compile cache
  bundle> --start <job start epoch>` reads the bundle's members as listings (on a compute node).
- Did two code versions load bit-identical state from one checkpoint (model, optimizer, dataloader, progress) on
  every rank, a zero-effect gate for a checkpoint-load change? `scripts/state_hashes/` on PYTHONPATH (hashes the
  arguments of a named load function after it returns; chains gil_probe, host_phases and the stack sampler), then
  `scripts/state_hash_diff.py`. It hashes every byte, so keep it out of timing runs.
- Does a prime-rl model change move logprobs, step time or peak memory on real weights, and which class did a
  module become? `scripts/prime_rl_logprob_ab.py`.

Inside one kernel:
- Why is it slow (bandwidth, latency stalls, occupancy), and which source lines do warps stall on?
  `tools/nsight-compute.md` (`scripts/ncu_source_lines.py`).
- A CuTe DSL kernel: JIT cache? `tools/cute-dsl.md`. PTX/SASS dumps, registers, spills? `../kernels/cute-dsl/authoring.md`.
- A Triton kernel on Hopper: is it pipelined, spilling, flattened, using TMA, and why does it lag a sibling kernel? `../kernels/triton/hopper.md`.
- Did a change alter a kernel's generated code at all (two worktrees, or two values of a compile-time constant),
  and which instructions changed? `scripts/artifact_diff.py`; `tools/sass.md`.
- Do two kernels (TileLang, CuTe DSL, Triton, CUDA) share a design: MMA, TMA vs `cp.async`, barriers,
  registers, spills by source line? `tools/sass.md` (`scripts/sass_inventory.py`).
- When does each warp role issue, wait and finish, and which wait gates the next step? `tools/intra-kernel.md`
  (`intra_kernel_events.py`, `intra_kernel_intervals.py`, `intra_kernel_ab_figure.py`; Triton kernels:
  `scripts/triton_event_recorder.py`).

Showing results:
- A before/after timeline figure: `scripts/timeline_figure.py`; `reporting/figures.md`.
- The user views a remote trace locally (one step via `scripts/trim_last_step.py`, or arms side by side via
  `scripts/merge_traces.py`): `viewing/remote-perfetto.md`.

Project-specific capture recipes live in `projects/` (e.g. `projects/prime-rl.md`). Read the one for the
current repo before launching anything. Without one, capture as in `tools/torch-profiler.md` and pass the
repo's step annotation and optimizer kernel to the scripts' step flags (`--annotation`, `--step-marker`,
`--step-boundary`), whose defaults, where they have one, follow prime-rl. A `torch.profiler.schedule` capture
names each step `ProfilerStep#<n>`, which the scripts match as `ProfilerStep`; for `top_kernels.py` prefer
`--launched-in ProfilerStep`, since CPU-timed windows misplace kernels when the GPU lags the host.

## Where artifacts go

One root per investigation, `~/tmp/profiling/<investigation>/` (e.g. `rope-fusion`):

| Path | Contents |
|---|---|
| `traces/<run>/` | Raw per-rank traces; point the capture here (e.g. prime-rl `--trace-path`) |
| `derived/` | Trimmed and merged traces, kernel tables, CSVs, nsys reports and exports |
| `figures/` | Rendered figures |
| `inputs/` | Files scripts take as input: cases files, toy repros |
| `serve/` | Symlinks to what the user views in Perfetto; the CORS server is rooted here |
| `commands.sh` | Every skill-script invocation that produced a result, in order, with all arguments |
| `NOTES.md` | Index: each run's name, job, commit, config, and what each file is |

Per-run compile caches go in `~/tmp/profiling/caches/<run>/` (node-local ones in `/tmp/$USER/<run>/`). Timing
metrics stay where the tool writes them (e.g. the prime-rl run dir); don't move or delete those.

Cleanup, when the user says an investigation is done: report `du -sh` per path and propose deletions; delete
only with approval. Usually safe: other ranks' raw traces, nsys `.sqlite` exports (regenerable from
`.nsys-rep`), decompressed copies of `.json.gz`, filled compile caches. Keep rank-0 raw traces, `derived/`,
`figures/` and `NOTES.md` until the PR merges.

## 2. Work in layers, diff arms at every layer

1. **Op timing**: fast to iterate, but only covers the code you chose to include.
2. **Op kernel breakdown**: shows which kernels inside the op changed (casts vs GEMMs, launch counts).
3. **End-to-end trace diff**: the only layer that catches costs in code the op benchmark never runs.

An op-level win that disappears end to end is a finding, not noise: go to layer 3 and find what cancels it.

## 3. A/B hygiene

- Freeze each arm's code in its own worktree or commit; never time against a tree you are editing.
- A torch upgrade is also an NCCL (and cuDNN, cuBLAS) upgrade: compare torch versions with everything else held
  fixed, and record the loaded NCCL version and `env | grep ^NCCL_` per arm (`tools/nccl.md`). A torch 2.13 run with
  fp32 gradient reduce against a 2.14 run with bf16 reduce read equal and hid a 2x collective regression.
- Identical config, data, seed, step count, and rank for every arm. Change one thing.
- Fresh compile caches per arm (`TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `TILELANG_CACHE_DIR`,
  `CUTE_DSL_CACHE_DIR`), or JIT warmth biases the comparison. Processes running at the same time (one per GPU) each
  need their own Triton cache: two sharing one raced while compiling the same kernel and one failed with a Triton
  `CompilationError`. Do not edit a JIT-built source (a `torch.utils.cpp_extension.load` `.cu`) or a bench script
  while a run or queue that will load it is in flight: each process reads whatever is on disk when it starts, and a
  half-applied edit to a harness failed every queued run after it.
- Time ops and regions with CUDA events (`bench_ops.py`, `cuda_timer.py`), never host clocks around
  `torch.cuda.synchronize()`. Events also count idle gaps while the host is still launching, so a host-bound
  region reads as host time. Step time comes from untraced runs (median over steady-state steps); traces are
  for attribution only, since profiler overhead changes step time.
- To split a feature's cost from its effect (a load balancer, a re-router, a cache), add a control arm that applies
  the feature's decision without its machinery, e.g. the baseline dispatcher run over the balancer's output
  assignment. Feature minus control is the machinery; control minus baseline is what the decision leaves (residual
  imbalance, smaller GEMM groups). On a least-loaded expert-parallel MoE layer this showed 5.1 of 5.2 ms of the
  overhead at one routing was machinery, and at another that 5.2 ms of the routing's cost remained with perfectly
  balanced routes (receive-side transfers), which no balancer could remove.
- Before extrapolating a one-layer bench to a model, time at least two stacked layers: a fixed cost can be paid once
  per step rather than per layer. A least-loaded expert-parallel layer paid 2.9 ms the first time its plan moved
  anything in a step and about 0.2 ms for each further such layer, so a per-layer reading of the one-layer bench
  overstated a 39-layer cost about 14-fold. When fitting a cost model to per-rank times, separate what every rank
  waits for (equal across ranks, e.g. a forward behind all-to-alls) from a per-rank tail (e.g. the backward after the
  last exchange), each with its own max over ranks; group totals alone cannot split the two, so fit the split from
  per-rank times.
- Validate numerics before timing: bitwise (`torch.equal`, which compares fp8 directly in torch 2.13) when the change
  should be exact, otherwise loss/grad-norm curves that track step by step. Poisoned destinations, bitwise A/B of
  env-selected variants in one process, proving a device-predicated branch ran, and proving a fused path did not silently
  fall back: `tools/do-bench.md` (correctness). A bitwise check of `torch.compile`d code across commits or processes
  needs one shared compile cache (seed each arm's `TORCHINDUCTOR_CACHE_DIR` and `TRITON_CACHE_DIR` from the same run):
  Inductor's autotuner picks configs from noisy cold-compile timings and caches them, and two cold compiles of one tree
  chose different configs for 136 of 568 kernels, moving gradients by up to 4e-3 relative with no code change.
  Warm caches still leave backward atomics: rerun the reference arm, and if it is not bitwise, make every arm
  deterministic (FA3's backward takes `deterministic=True`; `torch.use_deterministic_algorithms(True, warn_only=True)`
  lists the other ops) before comparing. For a change that is not exact, also run both arms at learning rate 0: each
  step then compares the same weights, which separates the change's per-step error from the trajectories drifting
  apart (an MoE trainer A/B stayed within 1.6e-5 in loss per step at learning rate 0 but drifted 1.4e-4 by step 5).
- Run arms on the same hardware class, on nodes that pass `scripts/node_check.py` with `--sustain-s 120` or longer (the
  15 s default never showed a GPU in thermal slowdown), serially or in parallel as the user asks (ask if unclear); never
  share GPUs between a timing run and anything else. A pass does not clear the run's own load: a GPU that passed 120 s
  of GEMMs throttled under long FA3 load, so the clock log below still decides.
- Time the op in its production calling convention (the same operand kinds, offsets, capacity bounds and flags
  the real caller passes), not only with plain tensors; a per-launch win measured one way can be a regression the
  other way (record-and-replay recipe: `tools/do-bench.md`). Confirm every op-level result end to end, where the gain
  can also be larger than per launch.
- Time data-dependent ops (routing, top-k, gathers, sparse indexing) on inputs captured from a real step, not on
  random, zero or forced-balanced ones: the value distribution sets cache reuse and load balance. A top-k ran 20 us on
  random inputs and 62 ms on real ones, and random inputs misjudged a MoE grouped GEMM by 4 to 21%
  ([Together AI, 2026](https://www.together.ai/blog/road-to-together-compiler)). A bench with forced balanced routing
  is synthetic input too: say so next to its numbers.
- Log per-GPU SM clocks and power during every timing run and summarize them over the steady steps only
  (`gpu_clocks.py --per-gpu --steps FIRST LAST --steps-log ...`, or `--start`/`--end`): whole-log shares include compile
  and warmup and understate throttling (one GPU: 57% SW thermal over the whole log, 72% over steps 6-20). A GPU in SW
  thermal slowdown (`0x20`) in the steady window is a confound to rule out: rerun without its node, or report the
  slowest GPU's clock next to the result. In collective-heavy runs every rank waits for the slowest GPU: one GPU at
  1,450-1,560 MHz against a 1,650-1,700 MHz median made context-parallel attention overhead read 2 to 4 times its real size.
- Compare memory between runs on the allocator's allocated peak (`max_memory_allocated()`), not on reserved-based peaks (`max_memory_reserved()`, `perf/peak_memory`): those carry the reserved high-water mark and memory outside the allocator, which vary run to run. A 3.4 GiB gap between two runs of the same config was a one-step transient that raised the reserved high-water mark plus 0.8 GiB of outside-allocator memory; their allocated peaks differed by 11 MiB. NCCL communicators hold outside-allocator memory too: `scripts/nccl_comms.py` counts each rank's communicators and their sizes from `NCCL_DEBUG=INFO` logs, so arms or ranks that create different ones show up.
- Host CPU clocks bias arms with different host waits. Under the `powersave` cpufreq governor
  (`/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor`), a thread that sleeps in a blocking wait wakes on a slow or
  sleeping core, and a host-bound forward then launches late. A host sync on the autograd thread (e.g. `torch.tensor(list,
  device="cuda")`, a pageable copy) parks the main thread in `backward()` instead of spinning in the end-of-step sync.
  For example, replacing one such pageable copy with a pinned `non_blocking` copy cut a 2.0 ms gap
  to 0.4 ms. Test the mechanism by removing the sync, not with a pre-step host spin: the spin also idles the GPUs and
  lowers power-cap throttling, so it moves the control arm too.
- Host memory placement differs per launch. Pinning a rank's CPUs to its GPU's NUMA node places its host memory there
  only by first touch and only while that node has free memory; the kernel falls back to the other node silently, and
  `cudaHostRegister` pins pages wherever they already are, so bind a buffer (`mbind`) before registering it and check
  with `scripts/numa_check.py`. The cost shows only under contention: on 8x H100 one GPU alone copied as fast from
  either socket (55 GB/s), but with all 8 copying at once, device-to-host into the far socket ran 18.9 GB/s per GPU
  against 27.8 local (host-to-device 27.9 both), so a one-GPU bench hides it. A relaunch re-places memory, so a
  before/after comparison across a restart cannot separate a placement fix from the restart: A/B the policy on the
  same hosts. On a 128-node run with unbound offload buffers, 30 hosts had pages on the far socket and one had 87% of
  four GPUs' pinned pages there; that host finished forward last in its replica in every sample, and the relaunch that
  bound the buffers came with +3.2 points of MFU.
- Write down the decision metric before measuring (which number, which node and session, arm order such as ABBA),
  especially when the arms cannot run at the same clock (fused vs unfused under a power cap: `tools/do-bench.md`).
- Splitting an investigation across subagents (implementers, timers, tuners on a cluster)? `tools/agents.md`.

## 4. Report hard evidence

- A results table with medians, spread (min/max), and the exact configs and commits of both arms.
- An ASCII diagram of what differs between the arms: `reporting/ascii-diagrams.md`.
- A trace figure when the mechanism is visual (a removed gap, new overlap): `reporting/figures.md`.
- Say what was measured where: scaled-down proxy vs full model, traced vs untraced, which rank and step.
- Single runs are single runs; say so rather than implying statistics you did not collect.
