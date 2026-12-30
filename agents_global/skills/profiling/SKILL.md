---
name: profiling
description: Measure and explain GPU/PyTorch performance and A/B a change fairly, with hard evidence (numbers plus trace figures). Use when benchmarking a kernel, op or PR; asking why a speedup misses end to end or where step time goes; profiling a training run (torch.profiler, Nsight Systems, Nsight Compute); finding host syncs or torch.compile recompiles; SASS stall analysis or per-line spill attribution; viewing a trace in Perfetto; or producing perf evidence for a PR. To write or restructure a kernel, use the kernels skill instead.
---

# Profiling

Paths in this skill are relative to this skill's directory. This skill measures performance and attributes where time goes; to write or restructure a kernel (Triton or CuTe DSL authoring, fusion design, reading compiled artifacts while writing it), use the kernels skill (`../kernels/SKILL.md`), then come back here to measure the change.

## Rule: everything goes through this skill's scripts

Every analysis, table, merged trace, and figure comes from running a script in `scripts/` with explicit arguments: no inline `python -c`, no heredoc analysis, no scratch scripts in `~/tmp`, no hand-edited traces or figures. Every number and figure must be regenerable from the raw traces and the investigation's `commands.sh`, which records each command that produced a result, in order, with all arguments. The rule covers analysis. Code that defines what runs is not analysis: inputs a script takes (a `scripts/bench_ops.py` cases file, a toy repro) go in the investigation's `inputs/`, and kernel variants and instrumented copies are project code, committed in the project branch however they were generated.

When a script can't do what's needed, extend it (or add one), run it, and route to it from this file or the doc that covers its question. Keep extensions general and backward compatible: a flag with a sensible default, documented in the script's usage docstring, never hardcoded to one model, run, or kernel. Project-specific knowledge goes in arguments or `projects/<repo>.md`. Capture harnesses that run inside a project (e.g. a `sitecustomize.py` hook) also live in `scripts/`.

When adding to this skill, write only general advice that holds on any machine: state a fact by the condition it depends on (GPU architecture, driver setting, tool or library version, symptom). Never record hostnames or node names, job ids, machine-specific install paths, paths to one investigation's files, private repo or workload names, the user's personal setup, or dated session notes.

This skill directory is a symlink into the dotfiles git repo (`readlink -f` on it shows where). Commit each extension that meets the bar above there right away, with a conventional commit such as `feat(profiling): ...`, staging only the files you changed, because other sessions may hold uncommitted edits in the same repo. Git is the backup, so keep no `.orig` copies.

## 1. Pick the tool by the question

Read only what the matching line names. A script named without a doc is documented by its module docstring at the top of the file. Run each script as its docstring says: `uv run --script` by default (each file's header declares its dependencies), and the project's interpreter (`uv run --no-sync python`) for the few that import torch or the project (`scripts/bench_ops.py`, `scripts/prime_rl_logprob_ab.py`, and `scripts/node_check.py` under torchrun).

Op level:
- Is this op faster, single-GPU or multi-rank with collectives (median, spread, peak memory, output check)? `scripts/bench_ops.py`; `tools/do-bench.md`.
- How did an op's time move between code versions or sessions, with each run's own reference ratio (drift-proof)? `scripts/bench_compare.py`.
- Did both arms run at the same SM clock and power state (power-capped GEMMs)? `scripts/gpu_clocks.py`; `tools/do-bench.md`.
- Is this node or node pair healthy (GEMM TFLOP/s, HBM, NVLink, IB, collective busbw, ECC, row remaps, IB port state)? `scripts/node_check.py`.
- A node failed a check, ran hot or slow, or tripped its power brake in training: how do I confirm and report it with a cluster reproducer? `scripts/power_swing_check.py` and sibling checks; `reporting/bad-nodes.md`.
- How long does an in-code region take per call (CUDA events, copied into the project)? `scripts/cuda_timer.py`; `tools/do-bench.md`.
- How long does one Python call take on the GPU per step and rank without editing the project? `scripts/cuda_phases/` on PYTHONPATH, then `scripts/run_metrics.py` or `scripts/paired_rounds.py`.
- Which kernels inside an op cost the time? `scripts/bench_ops.py`, `scripts/top_kernels.py`, `scripts/kernel_diff.py`; `tools/torch-profiler.md`.
- Does a CuTe DSL op re-trace or pay host overhead on every call? `tools/cute-dsl.md`.
- How much communication does a fused or overlapped kernel hide (SM share, in-kernel waits, contention)? `scripts/exposed_comm.py`, `scripts/triton_event_recorder.py`, `scripts/exposed_comm_controls.py`; `tools/exposed-comm.md`.
- What should an op or step cost in principle (compute vs bandwidth bound, ideal MFU, compute/comm balance)? `scripts/roofline.py`.

End to end, from traces:
- Why doesn't an op win show up in step time? Capture and diff both arms; `tools/torch-profiler.md`.
- Starting on a code path's speed (especially under `torch.compile` or across ranks): check for host syncs and host-bound gaps before tuning kernels? `scripts/find_syncs.py`, `scripts/host_ops.py`; `analysis/cuda-syncs.md`.
- Where should I optimize, which kernels cost most and which op launched them? `scripts/top_kernels.py` or `scripts/nsys_kernels.py`; `analysis/top-kernels.md`.
- Which kernels changed between two traces, per kernel, category or launching op? `scripts/kernel_diff.py`; `tools/torch-profiler.md`.
- Where does step time go (compute by category, exposed comm, idle by cause), reconciled with untraced step time? `scripts/step_accounting.py`, `scripts/accounting_figure.py`; `tools/torch-profiler.md`.
- How much host work (launches, thread busy time, named ops) does each arm issue per step? `scripts/host_ops.py`.
- Which Python functions hold the host per iteration without profiler overhead? `py-spy` raw stacks, then `scripts/pyspy_frames.py`.
- Where does a long host-side phase go (startup, slow first step, checkpoint load/save) when `py-spy` cannot attach? `scripts/stack_sampler/`, `scripts/stack_timeline.py`; `analysis/startup.md`.
- How long does each named host function take on every rank, which rank is slowest, and which phases wait on the last rank? `scripts/host_phases/`, `scripts/host_phases.py`; `analysis/startup.md`.
- Is a phase I/O-bound on NFS (node read/write MB/s, metadata RPCs, requests in flight, round trip)? `scripts/nfs_sampler.py`, `scripts/nfs_window.py`; `analysis/startup.md`.
- Does a background thread starve the GIL, or do garbage collection pauses line up with a stall? `scripts/gil_probe/`, `scripts/gil_probe.py` (and `scripts/pyspy_frames.py`); `analysis/startup.md`.
- How long is one module on the compute stream when `torch.compile` left no `record_function` range? `scripts/region_spans.py`.
- Per layer type and pass (forward, backward, AC recompute), how does time split across Inductor, eager ATen, custom-op and GEMM kernels, and which small-kernel chains could fuse? `scripts/layer_inventory.py`.
- Do host-side stream waits (e.g. FSDP reduce-scatter cap) stall the GPU, and how much does labeled communication overlap compute? `scripts/comm_waits.py`, `scripts/timeline_figure.py`; `reporting/figures.md`.
- Does the compute stream wait for side-stream transfers (copy engines, peer copies, NCCL), how do collectives queue per communicator, and what is the in-flight link budget? `scripts/stream_stalls.py`; `tools/torch-profiler.md`, `tools/nccl.md`.
- Is a slow collective transferring or waiting for a late rank, and which rank arrives last? `scripts/collective_skew.py`.
- What annotations and host ranges does a trace have, and where does one op's host time go down to Python frames? `scripts/trace_events.py`; `tools/torch-profiler.md`.
- Host gaps, stream overlap and NCCL across a whole step with no code change? `tools/nsight-systems.md`.
- Is a collective slower than its links allow (NIC choice, NCCL version) or should process groups share a communicator (memory, queueing)? `scripts/nccl_comms.py`, `scripts/nic_share_check.py`; `tools/nccl.md`.

Runs, host and compiler:
- How do arms compare on step time, memory and loss (per-run summary, parity step table, lines, fits)? `scripts/run_metrics.py`.
- How much slower is arm B than arm A with an interval from interleaved paired rounds on the same hosts, and how many rounds does a target standard error need? `scripts/paired_rounds.py`.
- Where does the host block on the GPU (syncs, costs, Python file:line, non-torch/pageable copies)? `scripts/find_syncs.py`, `scripts/sync_stacks/`, `scripts/sync_stacks_report.py`, `scripts/join_sync_dumps.py`, `scripts/nsys_syncs.py`; `analysis/cuda-syncs.md`.
- What is allocated at a run's peak GPU memory by allocation site, and which buffers differ between arms? `scripts/memory_history/`, `scripts/memory_peak.py`.
- Did a slow step retry CUDA allocations or call `cudaMalloc`? `scripts/alloc_stats/`, `scripts/run_metrics.py`.
- How much host RAM did a run or phase take against idle (pinned buffers, offloaded tensors, page cache)? `scripts/host_memory.py`.
- Is each rank's pinned or offloaded host memory on its GPU's NUMA node, or does one host finish forward last in every sample? Rule out clocks (`scripts/gpu_clocks.py`, `reporting/bad-nodes.md`), then `scripts/numa_check.py`, `scripts/host_memory.py`, `scripts/node_check.py`.
- What arguments did one Python function or custom op receive on each call per rank, and what was the arrival skew across ranks? `scripts/arg_log/`, `scripts/arg_log_arrivals.py`.
- Did two runs train on exactly the same micro-batches, step by step? `scripts/fingerprint_diff.py`.
- What keeps `torch.compile` recompiling, and at which step? `scripts/recompile_reasons.py`.
- Which rank or node compiled (Dynamo recompile or any JIT cache, including warm-start bundles) in which step, and when was the last compile? `scripts/compile_events.py`, `scripts/run_metrics.py`.
- How much of a cold or warm start's compile time is Dynamo vs backend, per compiled frame and rank? `scripts/compile_metrics.py`.
- Which ATen ops and source lines does each Inductor kernel cover, and which backward kernels replay checkpointed forward? `scripts/inductor_kernels.py`.
- Where does a Slurm job's time go before the application starts? `scripts/slurm_steps.py`; `analysis/startup.md`.
- Which imports cost a process's start (self vs cumulative, per package)? `scripts/importtime.py`; `analysis/startup.md`.
- Why is a launch or relaunch slow up to step 1, and which first guesses should I rule out? `analysis/startup.md`.
- Did two code versions load bit-identical state from one checkpoint on every rank? `scripts/state_hashes/`, `scripts/state_hash_diff.py`; `analysis/startup.md`.
- Does a prime-rl model change move logprobs, step time or peak memory on real weights? `scripts/prime_rl_logprob_ab.py`; `projects/prime-rl.md`.

Inside one kernel:
- Why is one kernel slow (bandwidth, latency stalls, occupancy) and which source lines do warps stall on? `scripts/ncu_source_lines.py`; `tools/nsight-compute.md`.
- A CuTe DSL kernel: JIT cache and host overhead (`tools/cute-dsl.md`), or PTX/SASS dumps, registers and spills (`../kernels/cute-dsl/authoring.md`)?
- A Triton kernel on Hopper: pipelining, spills, flattening, TMA, or lagging a sibling kernel? `../kernels/triton/hopper.md`.
- Did a change alter a kernel's generated code at all, and which instructions changed? `scripts/artifact_diff.py`; `tools/sass.md`.
- Do two kernels (TileLang, CuTe DSL, Triton, CUDA) share a design (MMA, TMA vs `cp.async`, barriers, registers, spills by line)? `scripts/sass_inventory.py`; `tools/sass.md`.
- When does each warp role issue, wait and finish, and which wait gates the next step? `scripts/intra_kernel_events.py`, `scripts/intra_kernel_intervals.py`, `scripts/intra_kernel_ab_figure.py`, `scripts/triton_event_recorder.py`, `scripts/phase_timers.py`; `tools/intra-kernel.md`.

Showing results:
- A before/after timeline figure for a PR? `scripts/timeline_figure.py`; `reporting/figures.md`.
- An ASCII A/B mechanism diagram for chat or a PR? `reporting/ascii-diagrams.md`.
- Viewing a remote trace locally in Perfetto (trim one step, merge arms side by side, serve over ssh)? `scripts/trim_last_step.py`, `scripts/merge_traces.py`; `viewing/remote-perfetto.md`.

Project recipes:
- Read the repo's doc in `projects/` before launching anything: `projects/prime-rl.md` (prime-rl SFT/RL, logprob A/B, Slurm, startup), `projects/dist_moe.md` (dist_moe benchmarks, CuTe/Triton naming, annotations, artifact checks).
- For repos without a doc under `projects/`, capture as in `tools/torch-profiler.md` and pass the repo's step annotation and optimizer kernel to the scripts' step flags (whose defaults follow prime-rl).

## Where artifacts go

One root per investigation, `~/tmp/profiling/<investigation>/` (e.g. `rope-fusion`):

| Path | Contents |
|---|---|
| `traces/<run>/` | Raw per-rank traces; point the capture here |
| `derived/` | Trimmed and merged traces, kernel tables, CSVs, nsys reports and exports |
| `figures/` | Rendered figures |
| `inputs/` | Files scripts take as input: cases files, toy repros |
| `serve/` | Symlinks to what the user views in Perfetto; the CORS server is rooted here |
| `commands.sh` | Every skill-script invocation that produced a result, in order, with all arguments |
| `NOTES.md` | Index: each run's name, job, commit, config, and what each file is |

Per-run compile caches go in `~/tmp/profiling/caches/<run>/` (node-local ones in `/tmp/$USER/<run>/`). Leave tool timing metrics (e.g. a prime-rl run dir) where the tool writes them. When an investigation is done, report `du -sh` per path and delete only with approval (usually safe: other ranks' raw traces, regenerable nsys `.sqlite` exports, decompressed `.json.gz` copies, filled compile caches; keep rank-0 raw traces, `derived/`, `figures/` and `NOTES.md` until the PR merges).

## 2. Work in layers, diff arms at every layer

1. **Op timing**: fast to iterate, but only covers the code you chose to include.
2. **Op kernel breakdown**: shows which kernels inside the op changed (casts vs GEMMs, launch counts).
3. **End-to-end trace diff**: the only layer that catches costs in code the op benchmark never runs.

An op-level win that disappears end to end is a finding, not noise: go to layer 3 and find what cancels it.

## 3. A/B hygiene

- Freeze each arm's code in its own worktree or commit; never time against a tree you are editing.
- Change one thing: identical config, data, seed, step count and rank across arms, and validate numerics before timing.
- Use fresh compile caches per arm (`TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `TILELANG_CACHE_DIR`, `CUTE_DSL_CACHE_DIR`) and per concurrent process.
- Time ops and regions with CUDA events (`scripts/bench_ops.py`, `scripts/cuda_timer.py`), never host clocks around `torch.cuda.synchronize()`.
- Take step time from untraced runs (median over steady-state steps); traces are for attribution only.
- Read `analysis/ab-hygiene.md` before any A/B (decision metrics, real inputs, control arms, multi-layer extrapolation, clocks, memory peaks, host CPU/NUMA confounds); for multi-agent investigations, read `tools/agents.md`.

## 4. Report hard evidence

- A results table with medians, spread (min/max), and the exact configs and commits of both arms.
- Name each statistic: a paired difference of run means (`scripts/paired_rounds.py`) is not a difference of run medians. When a run ends early, report the step window every run completed first, and label any wider subset.
- An ASCII diagram of what differs between the arms: `reporting/ascii-diagrams.md`.
- A trace figure when the mechanism is visual (a removed gap, new overlap): `reporting/figures.md`.
- Say what was measured where: scaled-down proxy vs full model, traced vs untraced, which rank and step.
- Single runs are single runs; say so rather than implying statistics you did not collect.
- State every throughput number as a percentage of a back-of-the-envelope roofline (speed of light) for that workload on that hardware, at the measured operating point (`scripts/roofline.py` for ops and steps): one agent writes the roofline with every input and assumption named, and a second agent, from another model family where possible, reviews it for accuracy and reasonableness before the number is reported. A result far below 10% or near 100% is a reason to recheck the model or the measurement before publishing.

## Layout

- `tools/do-bench.md`: isolated and distributed op timing, power-cap clocks, CUDA-event timers, correctness gates.
- `tools/torch-profiler.md`: `torch.profiler` chrome trace capture, op/step diffs, side-stream transfer stalls.
- `tools/nsight-systems.md`: Nsight Systems whole-step timelines and SQLite exports.
- `tools/nsight-compute.md`: Nsight Compute counters, source-line stalls and counter permissions.
- `tools/nccl.md`: collective rates, NIC selection, NCCL versions and communicator memory/queueing.
- `tools/exposed-comm.md`: decomposing hidden vs exposed communication in fused or overlapped kernels.
- `tools/intra-kernel.md`: per-warp intra-kernel tracing (IKET, CUDA C++ phase timers, Triton event recorder).
- `tools/sass.md`: cubin inspection and PTX/TTIR/SASS diffs across compilers or arms.
- `tools/cute-dsl.md`: CuTe DSL compile vs launch cost, executor caching and TVM-FFI host overhead.
- `tools/agents.md`: coordinating subagents on a shared GPU cluster during perf investigations.
- `analysis/ab-hygiene.md`: full A/B methodology, control arms, numerics gates and hardware/host confounds.
- `analysis/top-kernels.md`: ranking kernels by total and per-call time with call-site attribution.
- `analysis/cuda-syncs.md`: finding host-GPU blocking syncs, their costs and Python call sites.
- `analysis/startup.md`: startup and relaunch bottlenecks (GC, NFS, checkpoint load, compile, process groups, Slurm).
- `reporting/figures.md`: generating, laying out, captioning and embedding PR trace figures.
- `reporting/ascii-diagrams.md`: structure and timeline ASCII diagrams explaining A/B mechanisms.
- `reporting/bad-nodes.md`: confirming faulty nodes and writing admin-ready reports with reproducers.
- `viewing/remote-perfetto.md`: trimming, merging and serving remote traces to local Perfetto over ssh.
- `projects/prime-rl.md`: prime-rl capture, compile dumps, logprob A/B, proxy sizing, Slurm and caches.
- `projects/dist_moe.md`: dist_moe benchmarking, CuTe/Triton naming, annotations and artifact checks.
- `scripts/`: standalone CLI analysis scripts and `sitecustomize.py` capture hooks.
