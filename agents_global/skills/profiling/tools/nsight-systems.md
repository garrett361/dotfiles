# Nsight Systems (nsys)

Covers capturing and exporting Nsight Systems (nsys) timelines for whole-step CPU/CUDA/NCCL attribution with no code change; read this when you need multi-process timelines, low-overhead host/GPU gaps or stream overlap outside `torch.profiler`. Recipes require `nsys` 2025.3.2 or newer (checked with torch 2.13+).

## When to use

- Whole-timeline view with lower overhead than `torch.profiler`: CPU threads, CUDA API, kernels, memcpys,
  NCCL, and OS runtime on one timeline.
- Host gaps, launch overhead, synchronization stalls, and stream overlap across a full step.
- Multi-process (per-rank) captures under a launcher such as `srun` or `torchrun`.

## Binary

- Check `nsys --version` on a compute node (login and compute nodes can have different installs). Recipes below
  use 2025.3.2 or newer; when `PATH` has an older install, set `N` to the newest `nsys` binary by absolute path
  (otherwise `N=nsys`).
- Older `nsys` (e.g. 2025.1.3) still captures, but warns that device-side CUDA event trace is on (disable with
  `--cuda-event-trace=false`).
- `nsys stats` and `nsys export` need no GPU, so a CPU-only allocation is enough; never run them on the login node.

## Verified recipes

Run from the project dir so `uv run` resolves the venv; nsys follows child processes.

Full capture (single GPU):

```bash
$N profile -t cuda,nvtx,osrt -s none --cpuctxsw=none -o out --force-overwrite true uv run python toy.py
```

Steady-state only, via CUDA profiler API. Call `torch.cuda.profiler.start()` / `.stop()` around the
iterations to keep:

```bash
$N profile -t cuda,nvtx,osrt -s none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop -o out --force-overwrite true uv run python toy.py
```

Steady-state only, via an NVTX range. Wrap the iterations in `torch.cuda.nvtx.range_push("capture")` /
`range_pop()`; the env var is required (see Gotchas):

```bash
NSYS_NVTX_PROFILER_REGISTER_ONLY=0 $N profile -t cuda,nvtx,osrt -s none --cpuctxsw=none \
  --capture-range=nvtx --nvtx-capture=capture --capture-range-end=stop -o out --force-overwrite true \
  uv run python toy.py
```

Both captured exactly the 10 intended iterations (10 instances of each kernel and NVTX range).

One report per rank under torchrun (`--no-python` lets torchrun launch nsys; `%q{RANK}` expands per rank):

```bash
uv run torchrun --nproc-per-node 2 --no-python $N profile -t cuda,nvtx,osrt -s none --cpuctxsw=none \
  -o "out_rank%q{RANK}" --force-overwrite true python dist.py
```

Wrapping the launcher instead (`$N profile ... uv run torchrun --nproc-per-node 2 dist.py`) gives one
report with both ranks. Both showed `ncclDevKernel_AllReduce_Sum_bf16_RING_LL` in the kernel summary.

## Summaries and export

- `$N stats -r cuda_gpu_kern_sum,nvtx_sum out.nsys-rep` prints kernel and NVTX tables (writes
  `out.sqlite` next to the report on first use). Add `-f csv` for CSV, `-q` to drop the progress lines.
  `osrt_sum` gives OS runtime call totals.
- `$N export --type sqlite --force-overwrite true -o out.sqlite out.nsys-rep` for scripted analysis.
- Kernel totals from the sqlite, per device and per step: `scripts/nsys_kernels.py <out>.sqlite --device 0 --step-boundary <regex of the kernels that end a step>` (see `analysis/top-kernels.md`). `--group short` groups by `shortName`, which merges templated kernels (GELU and mul both become `vectorized_elementwise_kernel`). It counts kernels only, not the memcpys and memsets that `scripts/top_kernels.py` includes. `--device` takes the CUDA ordinal the process saw (0 under `CUDA_VISIBLE_DEVICES=4`).

- Compute-stream waits on side-stream transfers (copy engines, NCCL's stream) without torch.profiler's host overhead:
  `scripts/stream_stalls.py <out>.sqlite --device 0 --tail-ms <window>`. A `cuMemcpyBatchAsync` call is one
  `CUPTI_ACTIVITY_KIND_MEMCPY` row (`copyKind` 10 for peer-to-peer) with the call's total bytes, as in torch traces.

## Gotchas

- CPU sampling and context-switch tracing need `perf_event_paranoid` at 2 or below. Check with `nsys status -e`:
  when it reports OK, CPU and Python sampling work; where it reports Fail (e.g. `perf_event_paranoid` above 2
  without root), add `-s none --cpuctxsw=none` (the recipes above include them).
- NVTX capture range with `torch.cuda.nvtx` silently produced "No reports were generated" until
  `NSYS_NVTX_PROFILER_REGISTER_ONLY=0` was set: torch pushes unregistered NVTX strings.
- With `--capture-range-end=stop`, the app blocks inside the stop call (6 to 12 s) while nsys flushes. Don't time
  across the stop point.
- `osrt` on the rank that hosts the TCPStore (rank 0) traced about 900k `accept` calls: 12 MB report vs
  1.2 MB for rank 1. Drop `osrt` from `-t` if OS runtime calls aren't the question.
- `nvtx_sum` reports CPU-side range durations: `iter0` included cuBLAS init (628 ms vs about 30 us for
  later iterations). Skip warmup iterations when reading it.
- After re-capturing to the same `-o`, `nsys stats` refuses to run ("Existing SQLite export found ... older than
  input file"). Add `--force-export=true`.
- Overhead: for GPU-bound loops, steady-state per-iteration time changes little (~2% on a BF16 matmul + GELU),
  while first-iteration cost and whole-command wall time grow substantially (tens of seconds) from nsys startup and
  report generation after exit. Startup also dominates small reports (~0.7 MB for 20 to 200 short iterations, ~0.1 MB
  with a capture range).
- `-t cuda,nvtx -s none` is not overhead-free when the host is the bottleneck: step time can rise 10 to 15% (more
  with higher launch counts, e.g. 652 to 718 ms in BF16 and 698 to 806 ms in FP8 with 13% more launches). Kernel
  durations match `torch.profiler` within a few ms per category, but idle and exposed NCCL time do not, so take
  those from untraced step time minus kernel time (`scripts/step_accounting.py --untraced`).
- When `perf_event_paranoid <= 2`, `-t none -s none --python-sampling=true --python-sampling-frequency=1000` adds
  about 6% equally across arms, a usable low-overhead host check.
- Python stacks (`--python-sampling`, `--python-backtrace=cuda`) export to SQLite only as payload-free
  `NVTX_EVENTS` rows (eventType 34), so per-function host time needs the GUI. `-s cpu --cudabacktrace=sync:0`
  stores a native backtrace per sync call in the SQLite export (`CUPTI_ACTIVITY_KIND_RUNTIME.callchainId` joined
  to `CUDA_CALLCHAINS`): C++ frames such as `at::native::copy_kernel_cuda`, no Python lines. For Python file:line
  of syncs, use `analysis/cuda-syncs.md`.

## Not yet verified

- Per-rank capture under `srun` (multi-node) rather than torchrun, e.g. `%q{SLURM_PROCID}` in `-o`.
- Real training runs: overhead and report size at full model scale, and `--cuda-graph-trace` for graphs.
- `nvtx_gpu_proj_sum` (NVTX ranges projected onto GPU time) and `--gpu-metrics-devices` sampling.
