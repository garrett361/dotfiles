# Most expensive kernels

Covers ranking kernels by total and per-call time and attributing templated kernels to their launching ops from `torch.profiler` or `nsys` captures; read this when answering "where should I optimize?". Templated names such as `elementwise_kernel<128, 4, MulFunctor<float>>` hide their caller, so attribute them to call sites before drawing conclusions.

## torch.profiler route: `scripts/top_kernels.py`

Works on any `torch.profiler` chrome trace, `.json` or `.json.gz` (stdlib only, run with `uv run --script`). The default
window runs from the last CPU-side `user_annotation` named `forward` to the last GPU event, as in
`scripts/trim_last_step.py`. prime-rl emits one `forward` per micro-batch, so with K micro-batches per step the
default is only the last micro-batch: pass `--annotation-index -K --annotation-span K` for the whole step (a
2-micro-batch SFT step: 500 ms default window, 720 ms with `-2`/`2`, matching `time/step`). Load time scales
with size: about 9 s for a 22 MB trace, 41 s for 83 MB.

`uv run --script scripts/top_kernels.py trace_0.json.gz` prints tables by kernel name; `--by site` groups by the launching
op and its `Input Dims`. Every flag is in the script's docstring. Choosing the window is the part that needs care:

- `--annotation NAME --annotation-index N --annotation-span K` opens the window at the Nth CPU-side marker and
  widens it to K markers (one per micro-batch in prime-rl RL, and in SFT when
  `data.batch_size * cp > world_size * micro_batch_size`).
- A `torch.profiler.schedule` loop has no `forward` marker: use `--launched-in ProfilerStep` (see
  `tools/torch-profiler.md`, since CPU-timed windows misplace kernels when the GPU lags the host).
- `--from-annotation` / `--to-annotation` window on GPU-side annotations, e.g. one layer; `--whole-trace` for op
  benchmarks.

Output: a header (window length, GPU busy time as the union of kernel intervals, NCCL vs non-NCCL sums,
kernel time per stream), then three tables: non-NCCL by total, non-NCCL by mean time per call, and NCCL by
total. Each row has total ms, % of GPU busy, % of window, calls, mean and median ms. Labels longer than the
name column are listed under the table by rank, up to 160 characters (the CSV has them whole).

Call sites follow the kernel's `args["correlation"]` to its `cuda_runtime` / `cuda_driver` launch, then take
the `cpu_op` events enclosing the launch on the same thread. A custom op is shown by itself
(`prime_rl::dsv4_sparse_attn_backward [dims]`); an `aten::` op gets its nearest non-aten ancestor, such as an
autograd node, a compiled region, or a custom autograd Function
(`MulBackward0 > aten::mul [1,32768,4,4096],...`); an NCCL kernel is shown as the collective that issued it
plus the tensor dims (`prime_rl_collectives::all_to_all_single [196608,4096]`).

## Reading the tables

- Check the window against the logged step time, and busy/window before anything else: near 100% busy means
  kernels, not host gaps, set the step time.
- NCCL durations include waiting for peers. Compare NCCL and compute totals across ranks: the rank with the
  most compute and the least NCCL is the critical path, and the others' extra NCCL time is waiting. For example,
  under causal context parallelism (cp 8), rank 0 had 1729 ms compute and 322 ms NCCL while rank 7 had 1854 ms and
  194 ms because causal work grew from 11 ms on CP rank 0 to 114 ms on CP rank 7.
- NCCL kernels on the main compute stream serialize with compute; side-stream ones may overlap.
- Selective activation checkpointing recomputes forward ops inside the backward node that first needs them.
  The same op and shapes then appear twice, for example `compiled 0/0 > aten::cat [...]` (forward) and
  `prime_rl_dsv4_mhc_post_bda (bwd) > aten::cat [...]` (recompute) with equal time: add both for the op's
  real cost.
- A site can launch several kernels, so its mean and median mix them; use `--by both` for per-kernel rows.
- Conversely, one kernel name can serve several modes (e.g. one Triton GEMM for forward and for the input gradient). Name-only `--category` regexes cannot split it; `--by both` splits it by launching op, and `--category-context` matches the regexes against the launching host stack and dims as well as the name. When unrelated ops share a kernel name, require the enclosing op in the regex and check each category's call count per step, by launch grid (`--grid`), against the launches you expect.
- Kernel names can mislead. The profiler can report a custom op's hand-written Triton kernel under an Inductor kernel's name (e.g. `triton_poi_fused_ones_like_scatter_add_view_zeros_12`), so a name-only `^triton_` rule misattributes custom-op time as Inductor's. Classify by launching op: `--category-context` (also in `scripts/step_accounting.py`), `--by both`, or `scripts/layer_inventory.py`'s classes.
- `--minmax` adds min and max per row. A minimum near 1 us on a heavy kernel means some launches exit at once
  (work predicated off on the device), e.g. a recompute that is launched but skipped; check call counts before
  reading the mean.
- Rows group raw kernel names. Distinct kernels can shorten to the same label; those get `#2`, `#3`, and the
  CSV has the raw names.
- `--whole-trace` includes compile and autotuning: `@triton.autotune`d kernels (thousands of tuning launches
  over the trace against tens per step) can top the table.

## nsys route: `cuda_gpu_kern_sum`

Requires `nsys` 2025.3.2 or newer (check with `nsys --version`; if `PATH` has an older install, set `N` to the
newer binary's absolute path).
A prime-rl config with `deployment.type = "single_node"` and no `[slurm]` section runs torchrun locally, so
inside a one-node allocation (e.g. an sbatch script with `--gres=gpu:8 --exclusive --time=00:20:00`), nsys
can wrap the entrypoint and follows all 8 ranks into one report:

```bash
N=nsys   # or /path/to/newer/nsys if PATH has an older version
cd <prime-rl worktree>
$N profile -t cuda,nvtx -s none --cpuctxsw=none -o <out> --force-overwrite true \
  uv run sft @ <config.toml> --run.name <unique name> --max-steps 5
```

- `$N stats -q -r cuda_gpu_kern_sum <out>.nsys-rep` gives total, instances, avg, median, min, max per
  kernel, summed over every rank and the whole capture. Unwindowed it is dominated by step-1 autotuning
  (autotuned kernels can dominate the top rows), so restrict it.
- `--filter-time <start_ns>/<end_ns>` keeps events overlapping the window, still summed over all GPUs
  (e.g. 6 launches per rank on 8 GPUs show as 48 instances). The times are the `start` /
  `end` values of `CUPTI_ACTIVITY_KIND_KERNEL` in the sqlite export that `stats` writes next to the report.
- Per rank and per step, use `scripts/nsys_kernels.py`. prime-rl emits no NVTX ranges, but each SFT step
  ends with a cluster of fused AdamW kernels, so the last step runs from the end of the second-to-last
  cluster to the end of the last one:

```bash
uv run --script scripts/nsys_kernels.py <out>.sqlite --device 0 --step-boundary FusedAdamMathFunctor --top 20
```

Boundary kernels less than `--cluster-gap-ms` (default 100) apart merge into one cluster, so for steps shorter
than that, lower it (a 3 ms toy step needed `--cluster-gap-ms 1`).

Agreement with torch.profiler (same commit, config, rank and step): kernel counts match and non-NCCL top kernels
agree within a few percent in total and median. NCCL differs more between runs because its time is mostly waiting.

## Which route

- torch.profiler: per-rank traces with step annotations and call sites with shapes, which name the op
  behind templated kernels. In prime-rl it needs only `--trace-path`.
- nsys: no code or config change, every rank in one report, and CPU/CUDA API rows on the same timeline, but
  kernel names only (no op or shape context without NVTX) and it needs manual windowing. Expect heavier compile-step
  overhead and large reports on multi-rank runs (hundreds of MB for `.nsys-rep` plus `.sqlite`).
- For GPU-bound steps, steady-state step time is barely affected by either tool, though timing claims still come from
  untraced runs.
