# Nsight Compute (ncu)

Covers collecting and reading Nsight Compute (ncu) hardware counters, source-line stall attribution (`scripts/ncu_source_lines.py`) and counter permissions for single kernels; read this when an op is slow and you need to know whether it is bandwidth-, latency- or occupancy-bound. Recipes cover `ncu` 2025.3.1+ (and 2026.4.1+ where noted) on Hopper (`sm90`) and Blackwell (`sm100`+). Performance counters require non-admin profiling permissions on the driver (see "Counter permissions and versions" below).

## When to use

- Why a single kernel is slow: achieved bandwidth and FLOPs against peak, occupancy, stalls, cache behavior.
- Comparing one kernel's metrics before and after a change.
- Op-level scripts only. Replay-based measurement makes whole training runs impractical.

## Verified recipes

- Binaries: check `ncu --version` on a compute node (login and compute nodes can have different installs).
  Recipes below need `ncu` 2025.3.1 or newer (2026.4.1+ for unprivileged counters when `RmProfilingAdminOnly` is 1).
  When `PATH` points to an older CUDA toolkit's `ncu`, invoke the newest install by absolute path (CUDA toolkit
  `ncu` wrappers often forward to the newest installed Nsight Compute, so verify with `--version`).
- Check counter permissions on a compute node before planning any ncu work:
  `grep RmProfilingAdminOnly /proc/driver/nvidia/params`. A value of `1` means only admins can profile.
- `ncu --list-sections` works without counters and maps each display name to the identifier `--section`
  takes: `SpeedOfLight`, `MemoryWorkloadAnalysis`, `Occupancy`, `LaunchStats`, `WarpStateStats` (Warp
  State Statistics), `SourceCounters`, `ComputeWorkloadAnalysis`, `SchedulerStats`, `SpeedOfLight_RooflineChart`.
- Run on one GPU, wrapping `uv run` directly; ncu attaches to the Python child process. Inside an existing
  allocation, add a step: `srun --jobid=<job> --overlap bash -lc 'export CUDA_VISIBLE_DEVICES=<gpu>; ncu ... uv run
  --no-sync python script.py'`. Without one: `srun -p <partition> -N1 --gpus=1 --time=00:20:00 bash -lc 'ncu ...'`.

## Collecting and reading counters

Recipes below require counter access (`ncu` 2025.3.1+):

- One kernel, one launch, with per-line source counters:
  `ncu --target-processes all -k regex:<name> -s 1 -c 1 --section SpeedOfLight --section SourceCounters --section LaunchStats --import-source yes -o out -f uv run --no-sync python script.py`.
  `uv run` starts Python as a child; `--target-processes all` is the default (`ncu --help`), and a child
  was profiled without it. `-s 1` skipped the first matching launch and `-c 1` stopped after one. These
  three sections took 13 replay passes; `--set full` took 38 on every kernel tried.
- Source correlation needs a kernel built with line info (CUDA `-lineinfo`, CuTe DSL `CUTE_DSL_LINEINFO=1`).
  Triton emits it by default (`TRITON_DISABLE_LINE_INFO=1` turns it off) and maps to the kernel's `.py`.
  `ncu -i out.ncu-rep --page source --print-source cuda,sass --csv` prints one row per source line
  (metrics summed over its instructions) followed by its SASS rows. `--print-source cuda` alone prints
  the file with no metric columns. `--import-source yes` embeds the source file in the report.
  Rank lines with `scripts/ncu_source_lines.py` (one table row per line and launch, `--view sass` per instruction).
- A `long_sb` (long scoreboard) stall is charged to the instruction that waits for a global or local load's
  result, not to the load: in a gather `v = x[idx]; out = exp(v)`, most `long_sb` samples sat on the `exp` line.
- ncu locks clocks to base by default (`--clock-control base`): the report showed `SM Frequency 1.50 GHz`
  on an H200 whose maximum is 1.98 GHz. Only the SM clock is locked: DRAM stayed at 3.20 GHz, and a
  memory-bound gather ran 259 us with and without `--clock-control none` (SM 1.96 GHz), with the same
  DRAM and L2 throughput %. SM-side percentages (L1, Compute) are per SM cycle, so they read higher at base
  clock (L1 38% vs 29%), and compute-bound kernels run longer under ncu. Take timings from events, and the
  why from ncu.
- Launch Statistics "Registers Per Thread" is the cubin's `REG:` (`cuobjdump --dump-resource-usage`) but
  never below 16: `REG:12` and `REG:14` kernels showed 16, a `REG:27` Triton kernel 27. The 8-register
  allocation is the raw metric `launch__registers_per_thread_allocated` (32 for that kernel).
- Triton kernels keep the Python function's name (`-k regex:gather_scale` matched `gather_scale_kernel`).
  An autotuned kernel launches every config under that name during tuning (44 matching launches in a run with 3 configs), so
  `-s`/`-c` counts can land on a tuning launch. Wrap the steady-state calls in
  `torch.cuda.nvtx.range_push("steady")` / `range_pop()` and select with
  `--nvtx --nvtx-include "steady]" -k regex:<name> -c 1` (the `]` marks a push/pop range). Do not profile
  every launch (`-c` large): profiling the tuning launches changed the chosen config (BLOCK 4096 vs 256).
- `ncu -i out.ncu-rep --print-summary per-kernel` prints min/max/average per kernel over launches.
- To keep multi-launch replay fast on head-parallel kernels, profile a single independent slice (e.g. one KV head)
  and scale by the slice count after verifying one full launch matches within 1%.

### TileLang kernels

- Full set on a TileLang kernel at a production shape (e.g. a sparse attention forward kernel):
  `ncu --target-processes all -k regex:^main_kernel$ -c 1 --set full --import-source yes -o out -f uv run --no-sync python bench.py ...`.
  - It took 38 replay passes on a kernel that ran 3.42 ms under ncu. The SM frequency showed 1.36 GHz in this
    collection.
  - ncu warned that 6 `ctc__*` metrics were unavailable. The rest of the report was complete.
  - The Memory Workload Analysis, Warp State Statistics and Occupancy sections print with
    `ncu -i out.ncu-rep --page details --section <id>`.
  - `SpeedOfLight_RooflineChart` prints "No metrics to show" as text; it is a chart for the GUI.
  - `ncu -i out.ncu-rep --page raw --csv` exports one row per kernel with every metric (2238 columns here).
- TileLang names every kernel `main_kernel`, forward and backward alike. Select by launch order, and confirm the
  pick from the grid in the report header (`main_kernel (8192, 1, 1)x(256, 1, 1)`: one block per query).
- TileLang always compiles with `-lineinfo`. The source it compiles is a temporary,
  `/tmp/tmp*/tvm_kernels.cu`, deleted after the build, so `--import-source yes` warns
  `Failed to import the following source files` and the report has no source text.
  - The same source is kept in TileLang's disk cache as
    `$TILELANG_CACHE_DIR/<version>/<platform>/kernels/<key>/device_kernel.cu`. The default cache dir is
    `~/.tilelang/cache`.
  - Find the entry by grepping the `device_kernel.cu` files for the kernel's parameter names. Copy it, then pass
    the copy to `ncu -i ... --resolve-source-file <copy>` or to
    `scripts/ncu_source_lines.py --resolve-source-file <copy>`.
  - With that, lines resolve to the generated CUDA: the hottest stall line was the guarded KV gather
    `tl::cp_async_gs_conditional<16>(...)`. CuTe headers (`intrin.h`, `common.h`) resolve without help.

## Reading a report: bandwidth, latency or occupancy

- SpeedOfLight first. DRAM or L2 Throughput near 80% or more of peak: bandwidth-bound; fix bytes moved
  (fusion, coalescing, reuse). Memory Workload Analysis gives hit rates; an "uncoalesced global accesses"
  note in Source Counters names excessive sectors.
- Both Memory and Compute throughput well below peak: latency-bound. WarpStateStats says which stall
  dominates; `scripts/ncu_source_lines.py` says where. `long_sb` means waiting on global/local memory,
  `barrier` on `__syncthreads`, `mio`/`lg` on full load/store queues, `wait` on fixed-latency dependencies.
- For gathers and other indirect reads, compare DRAM bytes with compulsory traffic (the unique sectors touched), not with requested bytes: repeated indices can hit in L2, so a no-reuse traffic estimate is a lower bound only once reuse is ruled out.
- Occupancy: compare Achieved with Theoretical Occupancy, and read the "Block Limit" rows (registers, shared memory, warps) for what caps it. Low occupancy matters most when latency-bound. Report it as either a residency limit or measured active warps, and name the source; when computing it with the driver's `cuOccupancyMaxActiveBlocksPerMultiprocessor`, pass the compiled function, the launch's threads per block and its actual dynamic shared memory.
- These cutoffs are rules of thumb, not ncu outputs; the OPT notes under each section also estimate a speedup.

## Gotchas

- `ERR_NVGPUCTRPERM` on every collection means counters are admin-only (`RmProfilingAdminOnly: 1`); see
  "Counter permissions and versions" below for the fix and unprivileged workaround. The target still runs to
  completion, but ncu exits with code 1, so the script's own success output does not mean profiling worked.
- `--launch-skip` counts only launches that match the `--kernel-name` filter;
  `--launch-skip-before-match` counts all launches (from `ncu --help`).
- Cross-rank kernels are unreliable under ncu (Hopper, NVLink): with one `ncu --target-processes all` wrapping torchrun, profiling two ranks whose kernels read each other's memory failed with `==ERROR== UnknownError` for the NVLink (`nvlrx__*`) and peer-aperture L2 (`lts__t_sectors_srcunit_tex_aperture_peer*`) metrics; basic metrics on one rank sometimes succeeded. Fall back to timing (`tools/do-bench.md`, `scripts/bench_ops.py --distributed`).

## Counter permissions and versions

- When the driver sets `RmProfilingAdminOnly: 1` (`grep RmProfilingAdminOnly /proc/driver/nvidia/params`),
  `ncu` 2025.x fails every collection with `ERR_NVGPUCTRPERM` even when `ncu --list-chips` and `--query-metrics`
  recognize the GPU.
- Only an admin can enable full counter access: set the `nvidia` kernel module option
  `NVreg_RestrictProfilingToAdminUsers=0` (in modprobe config, then reload the module or reboot), or grant sudo for
  `ncu`. Otherwise fall back to `torch.profiler`, `do_bench`, or unprivileged `ncu` 2026.4.1+ below.
- With `RmProfilingAdminOnly: 1`, `ncu` 2026.4.1+ succeeds unprivileged for memory, duration, and throughput
  counters (`dram__*`, `lts__*`, `sm__throughput*`, `gpu__time_duration.sum`) with
  `--config-file off --clock-control none --cache-control none`. Warp-stall ratio metrics
  (`smsp__warps_issue_stalled_*`) still return `n/a`, CSV reports use short unit `"ns"` (not `"nsecond"`), and
  default output files use `.ncu-repz`.

## Not yet verified

- Before/after comparison of one kernel, and replay overhead.
