# torch.profiler traces

Covers capturing and analyzing `torch.profiler` chrome traces for op-level breakdowns, end-to-end step diffs and side-stream transfer stalls; read this when capturing traces or explaining why an op win misses end to end.

## Op-level kernel breakdown

`scripts/bench_ops.py CASES.py --trace DIR` runs each implementation of an op 10 times (`--trace-iters`) under the profiler after timing it. Then, per implementation, `scripts/top_kernels.py DIR/<case>__<label>.json.gz --whole-trace --decimals 3 --csv <label>.csv`, and `scripts/kernel_diff.py a.csv b.csv --decimals 3` (divide totals by the iteration count). This separates, for example, cast overhead from GEMM time, with launch counts. `prof.key_averages().table()` truncates kernel names, so templated elementwise kernels all look alike there.

### Several ranks (`scripts/bench_ops.py --distributed --trace`)

Each rank writes `DIR/<case>__<label>__rank<r>.json.gz`, one file per arm and rank, with `--trace-iters` calls each. Per-category accounting over all ranks treats each call as a step:

- `scripts/step_accounting.py --trace "A=DIR/<case>__A__rank*.json.gz" --trace "B=DIR/<case>__B__rank*.json.gz" --step-boundary "<A's per-call kernel>|<B's per-call kernel>"`: pick a kernel each arm launches exactly once per call (e.g. a D2H copy, a planner kernel); one alternation serves both arms.
- Boundary kernels closer than `--cluster-gap-ms` (default 20) merge into one cluster. Back-to-back calls shorter
  than that collapse into one window, so set it below the call length (2 to 5 ms for 4 to 25 ms calls).
- The profiler starts at a different moment on each rank, so the first traced call can hold one huge barrier or
  collective wait (36 ms in an 18 ms call). Drop it with `--steps 1:`.
- `--per-rank` must show one window fewer than `--trace-iters` on every rank (10 calls gave 9); fewer means the
  boundary regex or the cluster gap is wrong.
- Only the first label traced in a process is clean: later labels ran 12 to 25% slower in their traces, and their
  timing up to 14% slower on a 3.4 ms step (reversing the label order moves the slowdown with the position, not the
  arm). Trace each arm first in its own process and account each arm from that trace.

## Capture

- Wrap the training loop in `torch.profiler.profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], schedule=schedule(wait=1, warmup=2, active=3, repeat=1), record_shapes=True, on_trace_ready=lambda p: p.export_chrome_trace(f"{out}/trace_{rank}.json.gz"))` and call `prof.step()` at the end of every step. Each step becomes a CPU-side `ProfilerStep#<n>` range: pass `--launched-in ProfilerStep` to `scripts/top_kernels.py` (see the window pitfall below), `--step-launched-in ProfilerStep` to `scripts/step_accounting.py` (its `--step-annotation ProfilerStep` window drops the backward, which autograd's thread launches), `--annotation ProfilerStep` to `scripts/trim_last_step.py`, and `--step-marker ProfilerStep` to `scripts/timeline_figure.py`. Without `repeat=1` the schedule cycles and each cycle's export overwrites the last. Projects with their own annotation pass their step annotation and optimizer kernel to the scripts' step flags (`--annotation`, `--step-marker`, `--step-boundary`), whose defaults, where they have one, follow prime-rl (`forward`, once per micro-batch; see `projects/prime-rl.md`).
- To trace an arm without editing its tree (e.g. when the project's profiler config refuses the step a late-checkpoint resume starts at), put a `sitecustomize.py` hook on `PYTHONPATH` that starts the profiler at the target step, as the capture hooks under `scripts/` do (e.g. `scripts/cuda_phases/`).
- `record_shapes` puts `Input Dims` on CPU ops, which identifies call sites and shapes. `with_stack=True` adds Python frames, for `scripts/trace_events.py --include-python`.
- For a step-time reconciliation (`scripts/step_accounting.py --untraced`) of a host-bound path, capture without `record_shapes` and average 6 or more steps. On a copy-engine MoE layer with host syncs (one layer, 44 to 49 ms steps), shapes and 3 averaged steps left traced-minus-untraced residuals of -1.0 to +1.4 ms per arm pair; without shapes and 7 steps, -0.05 ms. Without shapes the `--category-context` text has no `[dims]`, so write regexes as `op( \[[^:]*)? : kernel` to match either capture.
- Keep captures short (a handful of steps) and analyze only a steady-state step: early steps include
  compile, autotuning, and allocator warmup.
- Prefer a scaled-down model that reproduces the full-scale behavior (same per-GPU tokens and context,
  fewer layers). Validate the proxy first: its step-time ratio between arms should match the full model's.
- Capture every arm the same way: same config, steps, and ranks.

## Analysis recipe

For "why doesn't my op-level win show up in step time?", run these on both arms. The answer is usually one of:
the op is a small share of GPU busy time; the GPU idles (host-bound), so saved kernel time becomes idle time;
other kernels got slower or new launches appeared; or the saving is on a rank or stream that does not set the
step time.

1. **Step window.** `scripts/top_kernels.py` windows on the last step marker (`--annotation`, `--annotation-index`). Check the window length against the logged step time before trusting any number derived from it. `scripts/trace_events.py <trace> --list-annotations ""` lists the annotation names a trace has.
2. **Busy vs idle.** `scripts/top_kernels.py`'s header gives GPU busy time, the union of kernel intervals across all streams. Near 100% busy means host overhead and syncs are not the bottleneck; go to kernels. If not, look at host gaps (`scripts/trace_events.py`, `scripts/timeline_figure.py --annotate-gaps`, `scripts/step_accounting.py`).
3. **Per-kernel diff.** `scripts/top_kernels.py --csv` per arm, then `scripts/kernel_diff.py before.csv after.csv`. Same count with more time means the op got slower; a count change means launches were added or removed.
4. **Call sites.** `scripts/top_kernels.py --by both --csv` per arm, then `scripts/kernel_diff.py --key label`, splits each kernel by the op that launched it, with `Input Dims`.
5. **Sync cost.** Blocking calls (`cudaStreamSynchronize`, `.item()`, a D2H copy into pageable memory) and the GPU idle they cause: `scripts/find_syncs.py`, see `analysis/cuda-syncs.md`.

## Transfers the compute stream waits for (copy engines, peer copies, collectives on side streams)

Applies to torch 2.14+ with `scripts/stream_stalls.py` (copy-engine all-to-all, peer copies, and side-stream collectives).

- A `cuMemcpyBatchAsync` call shows up as one `gpu_memcpy` event, `Memcpy PtoP (Device -> Device)`, on the issuing stream, with the call's total `bytes` and the first copy's `fromDevice`, not one event per copy. The driver call itself is not recorded, so its `correlation` joins no launch; `args["External id"]` names the cpu_op that issued it.
- Stream memory operations (`cuStreamBatchMemOp` waits and writes) and `cudaStreamWaitEvent` leave no GPU event. A wait shows only as a gap on the waiting stream that ends when the awaited copy ends; a transfer that waits for its peers shows as a delay between its producer kernel's end and the copy's start.
- Measure the cost as stalls on the compute stream, not as transfer time outside a busy union: a long collective beside it (an FSDP all-gather ring kernel runs for tens of ms) makes a union-based "exposed" metric book the wait as exposed collective time and the copy as hidden. On a 128-GPU FSDP + EP8 trace, a union metric read 4 ms of exposed copies where the compute stream waited 357 ms on them, 355 ms of it beside FSDP kernels. `scripts/stream_stalls.py` splits each gap into host time and the side-stream activity it waited for, labeled by op and pass, and `--during` shows how much of it overlapped a given collective.
- A small collective on the compute stream (e.g. an all-to-all of counts) lasts until the slowest peer arrives, so it times load imbalance, not the transfer. Compare against a run with equal work per rank (one document per row there: 19 ms per call fell to 7 us) before calling it communication.

## Trace format (for extending the scripts)

`trace_events.read_trace(path)` loads `.json` or `.json.gz`; complete events (`ph == "X"`) carry `cat`:
`kernel` (also `gpu_memcpy`, `gpu_memset`), `cpu_op`, `user_annotation` (a `record_function` range; torch
also projects it onto the GPU stream as `gpu_user_annotation`), `cuda_runtime` (`cudaLaunchKernel`, ...), and
`cuda_driver` (`cuLaunchKernel`/`cuLaunchKernelEx`, used by cuBLASLt's `nvjet` GEMMs and JIT kernels such as
TileLang's). A kernel's `args["correlation"]` matches its `cuda_runtime` or `cuda_driver` launch, so
launch-to-kernel mapping must follow both categories; the `cpu_op` events on the launch's thread that enclose
it name the call site.

## Pitfalls

- Categorizing kernels by regex is fragile (shared prefixes, cryptic template names). Print raw top names
  alongside any categories.
- Communication kernels run on side streams and their durations include waiting. Report their deltas
  separately; they may not be on the critical path.
- Rank 0 is representative only under balanced work; otherwise also check the slowest rank.
- Traced step times are inflated, most for host-bound steps. Quote untraced medians for timing. The
  profiler's host overhead also lowers the traced busy fraction: a toy loop was 56% busy in its trace (3.1 ms
  window) while its untraced step was 1.88 ms for 1.7 ms of kernels.
- CPU-side step windows (`scripts/top_kernels.py --annotation`, `scripts/timeline_figure.py --step-marker`) select kernels by GPU start time. When the host runs ahead of the GPU this misplaces them: in a GPU-bound toy loop with 44.5 ms of kernels per step, the last three `ProfilerStep` windows held 4.5, 3.5 and 203 ms. `scripts/top_kernels.py --launched-in ProfilerStep` (by launch) or `--from-annotation ProfilerStep --from-index -2 --to-annotation ProfilerStep` (GPU-side) gave 44 to 45 ms. A step that syncs the host each iteration, as prime-rl's does, is not affected.
