---
name: kernels
description: Write and structure GPU kernels in Triton or CuTe DSL, with the compiled code checked at every step. Use when writing, porting, fusing or tuning a GPU kernel; deciding whether and where to fuse an op or a communication step into a GEMM (prologue, epilogue, operand loads); or reading compiled artifacts while writing it (TTGIR, PTX, SASS, register and spill counts, shared memory) to find a pipelining, register or spill regression. To measure whether a change helped, use the profiling skill.
---

# Kernels

Paths in this skill are relative to this skill's directory. Scripts live in the profiling skill (`../profiling/scripts/`); run them as their module docstrings say.

When adding to this skill, write only general advice that holds on any machine: state a fact by the condition it depends on (GPU architecture, driver setting, tool or library version, symptom). Never record hostnames or node names, job ids, machine-specific install paths, paths to one investigation's files, private repo or workload names, the user's personal setup, or dated session notes.

## Rule: inspect the compiled kernel after every structural change

Many kernel regressions are silent: the kernel stays correct and only gets slower. After every structural change (a new fusion, a moved pointer computation, a new epilogue op, a different tile or stage count), check the compiled artifacts before timing: pipelining and MMA counts in the IR, vector widths in PTX, `n_regs`, `n_spills` and shared memory. When the change should not alter arithmetic, check outputs bitwise (`torch.equal`) against the unfused or previous kernel. Then measure with the profiling skill (`../profiling/SKILL.md`): op timing with `bench_ops.py`, the A/B hygiene rules, ncu for why.

## Rule: compute the floor before building a kernel

Before writing a new kernel or producer design, do the arithmetic: bytes over the link or memory rate, the per-SM rate times the SMs the design can spare, and how many SMs stay co-resident for the rest of the work. Stop when a lower bound exceeds the current kernel time. Use isolated CUDA or CuTe DSL controls to test the assumptions behind that bound. For indirect loads, preserve the production addresses and working set. For tensor cores, keep the production MMA instruction shape and distinguish useful FLOPs from issued FLOPs including padding. A slower control rules out that implementation. Using its time to rule out the design requires a bound on the achievable rate.

For data that crosses nodes, the floor uses the per-GPU network rate measured with every GPU of the node sending at once in the production group pattern, not one GPU's line rate or a solo benchmark: NIC sharing can halve it (`../profiling/tools/nccl.md`). A kernel with its own transport (NVSHMEM or IBGDA, as in DeepEP) picks NICs itself, outside NCCL: map GPU to NIC by PCIe topology and confirm the mapping in the transport's trace log.

## Pick the doc by the question

Read only what the matching line names.

Triton on Hopper (`triton/hopper.md`):
- Is the kernel still pipelined, using WGMMA, overlapping MMAs, flattened, loading 128 bits per thread, and spill-free? "Inspect the compiled kernel".
- The kernel is correct but slower after a change (strides, `tl.where` on pointers, base pointers loaded from device memory, per-tile reductions, epilogue spills, `num_stages`)? "Silent slowdowns".
- TMA descriptors, transposed shared-memory operands, or warp specialization from Triton? "Hopper features from Triton".
- A persistent GEMM pays a pipeline refill and an exposed epilogue per output tile? "Flattening a persistent loop".
- Programs signal each other through global flags: release/acquire recipes, a spin loop that must exit uniformly across the CTA, a watchdog that traps instead of hanging? "Cross-CTA flags, claims and spin loops".

CuTe DSL (`cute-dsl/authoring.md`):
- PTX/SASS/IR dumps, line info, stable kernel names, register counts, spills and register caps, DSL 4.8 on Blackwell, copies into swizzled shared memory, TMA copy hangs, per-row bulk copies from raw (peer) addresses on sm90.
- A warp-specialized SM90 GEMM that is wrong only at some stage counts, misses a CUDA kernel's bits, hangs at `setmaxnreg`, lost its WGMMAs in an ablation, or needs inline PTX, `stmatrix.trans` staging or multi-result asm: "Warp-specialized SM90 GEMM pitfalls".
- Compile vs launch cost, executor caching and host overhead per call are measurement: `../profiling/tools/cute-dsl.md`.

Fusion (`fusion.md`):
- Should a peer gather or scatter (NVLink, symmetric memory) go inside a GEMM, and where?
- How to overlap a gather with the GEMM that consumes it in one launch (producer and consumer roles, ticket claiming, forward progress), and which producer (pull, push, copy engine, cluster multicast, a side-stream bulk-copy kernel) is fastest? Side-stream producer placement, lazy-load deadlock and host cost?
- Cross-rank counters and flags that stay correct under CUDA graph replay; symmetric-memory addresses across processes?
- Removing or adding a shape guard on a fused kernel?
- Should an elementwise op go in a GEMM's prologue or epilogue?
- How to fuse an op that needs two separated halves of the GEMM output along N (SwiGLU), without changing MMA arithmetic?
- A new epilogue op made the kernel spill?

CUDA C++ through `torch.utils.cpp_extension.load`:
- A ported `.cu` file fails with "no suitable conversion function from `__nv_bfloat16` to `float`": the extension build adds `-D__CUDA_NO_HALF_OPERATORS__`, `-D__CUDA_NO_HALF_CONVERSIONS__`, `-D__CUDA_NO_BFLOAT16_CONVERSIONS__` and `-D__CUDA_NO_HALF2_OPERATORS__` to every nvcc command, which a standalone build of the same source may not. Undo the ones the code needs with matching `-U...` entries in `extra_cuda_cflags` instead of rewriting its casts.
- Hopper `wgmma` PTX requires `-gencode arch=compute_90a,code=sm_90a` (under CUDA 12.9, `-arch=sm_90a` can fall back to `.target sm_90` and reject `wgmma` instructions). When `ninja` is absent, compiling directly with `nvcc -shared -Xcompiler -fPIC -gencode arch=compute_90a,code=sm_90a` and loading via `ctypes` works cleanly; serialize builds under multi-rank `torchrun` with `fcntl.flock` on a lockfile beside the output `.so`.
- When a Hopper SM90 kernel writes a tile to shared memory via generic `st.shared` (for example staging an intermediate operand) and reads it via `wgmma.mma_async` (async proxy), `__syncthreads()` alone is insufficient: issue `fence.proxy.async.shared::cta;` before `__syncthreads()`, or 1-warpgroup/2-CTA-per-SM kernels can read stale shared memory intermittently (and the bug often disappears under `compute-sanitizer`).

Compiled code, any compiler:
- Did a change alter a kernel's generated code at all, and which instructions changed? `../profiling/scripts/artifact_diff.py`; `../profiling/tools/sass.md`.
- Do two kernels (TileLang, CuTe DSL, Triton, CUDA) share a design: MMA flavor, TMA vs `cp.async`, barriers, registers, spills by source line? `../profiling/tools/sass.md` (`../profiling/scripts/sass_inventory.py`).

Measuring the result: did the change help, by how much, and why is it still slow? The profiling skill (`../profiling/SKILL.md`).
