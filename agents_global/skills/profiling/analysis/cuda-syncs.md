# Finding CUDA host syncs

Covers finding every point in a steady-state step where the host blocks on the GPU (op, Python file:line, count and cost); read this when checking a code path for host syncs or attributing host-bound GPU idle. Applies to PyTorch 2.13+ (`torch.profiler` chrome traces and `set_sync_debug_mode("warn")` / CUDA trace callbacks). Starting on a code path's speed, especially a new or ported one under `torch.compile` or across ranks: before tuning kernels, check it for host syncs and host-bound gaps (`scripts/find_syncs.py`, `scripts/host_ops.py`); a blocking copy or a per-item `.item()`/`.tolist()` per layer can cost more than the kernels being tuned.

## Which method answers what

| Method | Gives | Misses |
|---|---|---|
| Trace pass: `scripts/find_syncs.py` | Every blocking CUDA call, host blocked time, GPU idle, op chain | Python lines |
| Stack pass: `scripts/sync_stacks/` | Python stack per sync, per step, per thread | Costs; syncs outside torch |
| `scripts/find_syncs.py --stacks` on the hooked run | Python site per trace sync point | Hook overhead inflates costs |
| `scripts/join_sync_dumps.py` | Python sites (hooked run) on costs (unhooked trace) | Needs identical sequences |
| `scripts/nsys_syncs.py` | Blocking calls, pageable copies per rank, every thread | Python lines |

Start with the trace pass on an existing trace (no rerun). Rerun with the stack hooks only when you need lines,
then join the two. nsys was not needed here: `cuda_api_sum` counts the same runtime calls, and
`--cudabacktrace=sync` attributes them only to C++ frames in its SQLite export (see `tools/nsight-systems.md`).
To cover every thread and rank of a run (NCCL, ctypes launches), capture a few steady steps under nsys with the
hook's `SYNC_STACKS_PROFILER_STEPS` and `SYNC_STACKS_WARN=0`, then `scripts/nsys_syncs.py --steps N`. Its
`sync-activity` rows count `cudaEventQuery` polls as "Event sync" (CUPTI does): only the `via
cudaEventSynchronize` rows block.

## 1. Trace pass

`uv run --script scripts/find_syncs.py trace_0.json.gz [--steps N] [--anchor forward] [--list] [--dump rows.json]` on a
`torch.profiler` chrome trace (plain `.json` or `.gz`). The window runs between the last two CPU-side `forward`
annotations (`--anchor` names another `record_function` that opens each step in your loop);
`--steps N` widens it to the last N such intervals, and its "per step" counts are per interval. prime-rl SFT
annotates every micro-batch, so with M micro-batches per step the default window is one micro-batch with no
optimizer: `--steps M` covers M micro-batches plus one optimizer step, and `--to-end` covers the final
micro-batch plus the optimizer. What it treats as blocking, checked against the event names in real traces:

- `cudaStreamSynchronize`, `cudaDeviceSynchronize`, `cudaEventSynchronize`, synchronous `cudaMemcpy*` (runtime
  `cat == "cuda_runtime"` and driver `cuda_driver` names).
- `cudaMemcpyAsync` whose host call returned after its GPU copy (matched by `args["correlation"]`) finished:
  `Memcpy DtoH (Device -> Pageable)`. `.tolist()` and `.cpu()` copy through `memcpy_and_sync`
  (`cudaMemcpyAsync` then `cudaStreamSynchronize`), and the wait lands in the memcpy. `.item()` and `nonzero`
  copy into pinned memory (`Device -> Pinned`), so their wait lands in the `cudaStreamSynchronize`. Grouping by
  innermost CPU op makes each pair one sync point.
- Not blocking: `cudaEventQuery` (polling, mostly the NCCL watchdog thread), `cudaStreamWaitEvent` (device-side),
  D2H into pinned memory with `non_blocking=True`.

Costs per sync point:
- **host**: blocked time in the calls. Hundreds of ms per step is normal when the host runs far ahead; it only
  costs step time when the GPU then waits for the host.
- **idle@ret**: the GPU idle gap (union of kernels, memcpys, memsets on all streams) containing the return.
- **exposed**: GPU idle from the drain before the return until the host is ahead again (first kernel launched
  after the return that starts more than 50 us after its launch call). After a sync the queue is empty, so the
  launch-bound gaps that follow belong to it; idle@ret misses those (e.g. the forward-to-backward transition).
- Check GPU busy % first. At 98% busy, syncs cannot buy much step time however many there are.
- Exposed idle is an upper bound on what removing a sync saves, measured in a traced run. Claim step time only
  from an untraced A/B (`scripts/step_accounting.py --untraced` reconciles traced idle with untraced step time).

Attribution is the enclosing `cpu_op` chain on the calling thread plus the nearest `user_annotation`, found by
walking a parent array (not a fixed lookback: step-level annotations start thousands of ops earlier). Backward
syncs run on the autograd thread, which has its own `tid` and no `forward`/`backward` annotation. Common chains:

| Op chain | Usual source |
|---|---|
| `aten::item > aten::_local_scalar_dense` | `.item()`, `int(t)`, `float(t)`, f-string formatting of a tensor |
| `aten::is_nonzero > aten::item` | `if t:`, `bool(t)`, `assert t` |
| `aten::to > aten::_to_copy > aten::copy_` (D2H pageable) | `.tolist()`, `.cpu()` |
| `aten::to > aten::_to_copy > aten::copy_` (H2D, tiny) | `torch.tensor(python_scalar, device="cuda")`, `torch.as_tensor(int, device="cuda")`, indexing a CUDA tensor with a Python list |
| `aten::copy_` (H2D, scalar) | `cuda_tensor[i] = python_number` (e.g. `cu_seqlens[0] = 0`) |
| `aten::index > aten::nonzero` | Boolean-mask indexing `x[mask]` |
| `IndexBackward0 > aten::_index_put_impl_ > aten::nonzero` | Backward of `x[mask]` |
| `aten::repeat_interleave > aten::item` | `repeat_interleave` without `output_size` (two syncs) |
| `aten::bincount` (min/max reduce, then D2H copy) | `torch.bincount`, even with `minlength`; use `scatter_add_` |
| `<custom op> > aten::to > ... copy_` | A sync inside a `torch.library.custom_op`; the stack pass names the line |

## 2. Stack pass: Python file:line without editing the project

`scripts/sync_stacks/sitecustomize.py` is imported by every Python process that has its directory on
`PYTHONPATH`, so it reaches torchrun workers without touching the repo, venv, or launcher. It appends one JSON
line per sync (full Python stack, native thread id, wall time, step, autograd node in the autograd thread). Env vars
are in its docstring. It does nothing unless `SYNC_STACKS_OUT` names a directory (created if missing), the command line contains
`SYNC_STACKS_MATCH` (default `prime_rl.trainer`) and `RANK` is in `SYNC_STACKS_RANKS` (default `0`; set `RANK=0` by
hand for a single process). It starts recording at the first call of the step hook (default
`torch.cuda.reset_peak_memory_stats`, which prime-rl calls once at the top of each SFT and RL training step), so a
script of your own must call that once per step. Records are appended to `syncs_rank<RANK>.jsonl`, so give each run
a fresh directory. Two sources, compared in a probe (`x` on GPU):

| Case | `set_sync_debug_mode("warn")` | GPU-trace sync callbacks |
|---|---|---|
| `.item()`, `bool(t)`, `.tolist()`, `.cpu()`, `nonzero`, `x[mask]`, `masked_select`, `unique` | yes | yes |
| `repeat_interleave` without `output_size` (two syncs), `Stream.synchronize()` | yes | yes |
| Pageable CPU tensor `.to("cuda")` | yes | yes |
| `torch.cuda.synchronize()`, `Event.synchronize()` | **no** | yes |
| `.to("cpu", non_blocking=True)`, copy into pinned with `non_blocking=True` | no (not a sync) | no |
| Sync in a Python `autograd.Function.backward` | yes, autograd thread | yes, autograd thread |
| Sync in a C++ autograd node (`IndexBackward0`) | replayed at `.backward()` | yes, no Python frames |

- **Warn mode** is the default. There is no env var for it in torch 2.13 (only the Python call). A warning is
  recorded when the Python-level call returns, so one call with two syncs gives two records after both.
- **Callbacks** (`SYNC_STACKS_CALLBACKS=1`, the CUDA sanitizer hooks) are more complete but activating GPU trace
  calls into Python on every allocation and event. In prime-rl SFT with selective activation checkpointing the
  first backward crashed (`cuda trace hook execution failed: SystemError` inside `torch/utils/checkpoint.py`
  `unpack_hook`). Use them only without activation checkpointing. Before the crash they did show 174
  `torch.cuda.synchronize()` calls from Triton autotuning in step 1, which warn mode never reports.
- Neither sees syncs outside torch's sync paths: NCCL, raw CUDA calls from extensions, library host code. The
  trace pass sees those; compare counts per step between the two passes.
- For a C++ autograd node, use the node name and the forward op of the same site (`IndexBackward0` of dims
  `[1, 32768]` is the backward of the `x[mask]` whose forward sync has the stack).
- Hook cost: the first version (`traceback.extract_stack` plus a flushed write per sync) added about 0.35 ms per
  sync with spikes to 9 ms, and exposed GPU idle went from 29 to 95 ms per step. The current version walks frames
  and flushes once per step: about 5 us per sync in a probe (8 us with callbacks too), not yet measured in a full
  run. Either way take costs from an unhooked trace.

### prime-rl recipe

Dry-run to write the resolved config, then launch it the way the rendered sbatch does, with the hook directory on
`PYTHONPATH` and the output directory outside the run directory (compile caches as in `projects/prime-rl.md`):

```bash
T=~/tmp/profiling/<investigation>/traces
uv run sft @ cfg.toml --run.name $R --max-steps 5 --trace-path $T/$R --dry-run
RUN=$PRL_OUTPUT_DIR/$R
PRL_ATTEMPT_CONFIG_DIR=$RUN/configs/attempt_1/resolved PRL_ATTEMPT_LOG_DIR=$RUN/logs/attempt_1 \
PYTHONPATH=<skill>/scripts/sync_stacks SYNC_STACKS_OUT=$T/$R-stacks \
  uv run --no-sync sft @ $RUN/configs/attempt_1/resolved/sft.json --dry-run False
```

The resolved config keeps `dry_run = true`, hence the override. For the unhooked trace that supplies the costs, run
the same two commands with run name `$U` instead of `$R` and without `PYTHONPATH` and `SYNC_STACKS_OUT`. Then, with
M micro-batches per step:

```bash
uv run --script scripts/sync_stacks_report.py $T/$R-stacks/syncs_rank0.jsonl
uv run --script scripts/find_syncs.py $T/$R/trace_0.json.gz --steps M --stacks $T/$R-stacks/syncs_rank0.jsonl --dump hooked.json
uv run --script scripts/find_syncs.py $T/$U/trace_0.json.gz --steps M --dump unhooked.json
uv run --script scripts/join_sync_dumps.py unhooked.json hooked.json
```

`scripts/sync_stacks_report.py` numbers steps by step-hook calls (step 1 is the first training step), counts per training step, and by default skips steps 1, 2 and the last. `scripts/find_syncs.py` counts per `forward` interval, so multiply its counts by M to compare with a training step.

`--stacks` matches records to trace sync points on the same thread (record wall time minus the trace's
`baseTimeNanoseconds`): a callback record to the next sync point, a warn record to the latest one that returned
before it, dropped as a duplicate when that point already has a callback record. It prints the match rate and
records with no blocking call. Syncs on a `threading.Thread` the profiler records no ops for carry a different
`tid` in the trace and stay unmatched; the autograd thread matches. The join requires equal per-thread counts and
reports op chain mismatches.

## Pitfalls

- Compare steps 3 to N-1: step 1 has compile and autotuning syncs, and the last step also covers post-loop work.
- Removing the sync that drains the queue moves the drain, and its exposed idle, to the next sync in the same stretch of host code: judge a fix by the window's total, and remove every sync of such a run together (two data-path syncs at a forward start fell from 5.7 to 0 ms only when both went).
- Two `.tolist()` in a row: only the first waits (tens to hundreds of ms of host time), the second takes about
  20 us, yet the second often has more exposed idle, because the host then has to refill an empty queue.
- If the process crashes, loguru-style tracebacks that print tensor values add thousands of syncs to the record.
- Under `torch.compile`, `.tolist()` or `int()` on a tensor inside a compiled region becomes one `aten::item` per element (about 3 us each) in the compiled host timeline, where an eager profile shows a single call: look for runs of `aten::item` (`scripts/trace_events.py --min-us 0`). Seen as 64 item calls (about 0.2 ms) per MoE dispatch. When only a size is needed, reduce on the tensor first (`int(t.sum())`, one item): a 256-element `.tolist()` right after a sync cost about 1 ms per call of GPU idle in an FP8 MoE dispatcher.
