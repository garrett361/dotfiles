---
name: kernels
description: Write and structure GPU kernels in Triton or CuTe DSL, with the compiled code checked at every step. Use when writing, porting, fusing or tuning a GPU kernel; deciding whether and where to fuse an op or a communication step into a GEMM (prologue, epilogue, operand loads); or reading compiled artifacts while writing it (TTGIR, PTX, SASS, register and spill counts, shared memory) to find a pipelining, register or spill regression. To measure whether a change helped, use the profiling skill.
---

# Kernels

Paths in this skill are relative to this skill's directory. Scripts live in the profiling skill (`../profiling/scripts/`); run them as their module docstrings say. This skill covers writing, porting, fusing and tuning GPU kernels (Triton, CuTe DSL, CUDA C++); measuring whether a change helped, by how much, and why it is still slow belongs to the profiling skill (`../profiling/SKILL.md`).

When adding to this skill, write only general advice that holds on any machine: state a fact by the condition it depends on (GPU architecture, driver setting, tool or library version, symptom). Never record hostnames or node names, job ids, machine-specific install paths, paths to one investigation's files, private repo or workload names, the user's personal setup, or dated session notes.

## Rule: inspect the compiled kernel after every structural change

Many kernel regressions are silent: the kernel stays correct and only gets slower. After every structural change (a new fusion, a moved pointer computation, a new epilogue op, a different tile or stage count), check the compiled artifacts before timing: pipelining and MMA counts in the IR, vector widths in PTX, `n_regs`, `n_spills` and shared memory. When the change should not alter arithmetic, check outputs bitwise (`torch.equal`) against the unfused or previous kernel; the other correctness gates (atomics and repeatability, selectors such as top-k, poisoned destinations) are in `../profiling/tools/do-bench.md`, "Correctness first". Then measure with the profiling skill (`../profiling/SKILL.md`): op timing with `../profiling/scripts/bench_ops.py`, the A/B hygiene rules, ncu for why.

## Rule: compute the floor before building a kernel

Before writing a new kernel or producer design, do the arithmetic: bytes over the link or memory rate, the per-SM rate times the SMs the design can spare, and how many SMs stay co-resident for the rest of the work. Stop when a lower bound exceeds the current kernel time. Use isolated CUDA or CuTe DSL controls to test the assumptions behind that bound. For indirect loads, preserve the production addresses and working set. For tensor cores, keep the production MMA instruction shape and distinguish useful FLOPs from issued FLOPs including padding. A slower control rules out that implementation. Using its time to rule out the design requires a bound on the achievable rate.

For data that crosses nodes, the floor uses the per-GPU network rate measured with every GPU of the node sending at once in the production group pattern, not one GPU's line rate or a solo benchmark: NIC sharing can halve it (`../profiling/tools/nccl.md`). A kernel with its own transport (NVSHMEM or IBGDA, as in DeepEP) picks NICs itself, outside NCCL: map GPU to NIC by PCIe topology and confirm the mapping in the transport's trace log.

## Pick the doc by the question

Read only what the matching line names.

Triton on Hopper (`triton/hopper.md`):
- Is the kernel still pipelined, using WGMMA, overlapping MMAs, flattened, loading 128 bits per thread, spill-free, or accounting for sparse-tile FLOPs? `triton/hopper.md`, "Inspect the compiled kernel".
- The kernel is correct but slower after a change (strides, `tl.where` on pointers, base pointers loaded from device memory, per-tile reductions, epilogue spills, `num_stages`, `evict_first`)? `triton/hopper.md`, "Silent slowdowns".
- TMA descriptors, transposed shared-memory operands, or warp specialization from Triton? `triton/hopper.md`, "Hopper features from Triton".
- A persistent GEMM pays a pipeline refill and an exposed epilogue per output tile? `triton/hopper.md`, "Flattening a persistent loop".
- Programs signal each other through global flags: release/acquire recipes, a spin loop that must exit uniformly across the CTA, a watchdog that traps instead of hanging, or producer-role pipelining and registers? `triton/hopper.md`, "Cross-CTA flags, claims and spin loops".

CuTe DSL (`cute-dsl/authoring.md`):
- PTX/SASS/IR dumps, line info, `compiled.__ptx__`/`__cubin__`, stable kernel names (`set_name_prefix`), or `CUTE_DSL_DUMP_DIR` errors? `cute-dsl/authoring.md`, "Dumps and line info".
- Register counts, ptxas spill remarks, spill source lines (`../profiling/scripts/sass_inventory.py`), register caps (`--maxrregcount`), or warp-specialized `REG:` counts? `cute-dsl/authoring.md`, "Registers and spills".
- DSL 4.8 on Blackwell (`nvdisasm` version errors or local fallback, dump filename overwrites, `sm_103a` cubins, TMA gather4 arch limit, `CUTE_DSL_CACHE_DIR`, `../profiling/scripts/artifact_diff.py`)? `cute-dsl/authoring.md`, "Blackwell and DSL 4.8".
- A warp-specialized SM90 GEMM that fails IR verification, is wrong only at some stage counts, misses a CUDA kernel's bits, hangs or ignores `setmaxnreg`, lost its WGMMAs in an ablation, or needs inline PTX, `stmatrix.trans` staging or multi-result asm? `cute-dsl/authoring.md`, "Warp-specialized SM90 GEMM pitfalls".
- Copies into swizzled shared memory, predicated `CopyG2SOp` zero-fill, register-starved producers, TMA copy hangs (`elect.sync`), or debugging hangs with `cute.printf`? `cute-dsl/authoring.md`, "Copies and swizzled shared memory".
- Per-row bulk copies from raw (peer) addresses on sm90, async-proxy flag publication, or `SmemAllocator`? `cute-dsl/authoring.md`, "Bulk copies from raw addresses (sm90, DSL 4.8)".
- Compile vs launch cost, executor caching and host overhead per call (measurement)? `../profiling/tools/cute-dsl.md`.

Fusion (`fusion.md`):
- Should a peer gather (NVLink, symmetric memory) go inside a GEMM's re-read operand? `fusion.md`, "Peer gathers: do not fuse into a re-read operand".
- How to overlap a peer gather with the GEMM that consumes it in one launch (producer/consumer roles, units and flags, ticket claiming, self-help forward progress, tile order, power-cap limits)? `fusion.md`, "Peer gathers: gather once in the same launch (role split)".
- Which gather producer (pull, push, copy engine, cluster multicast) is fastest? `fusion.md`, "Choosing the gather producer: pull, push, copy engine, multicast".
- Running a gather producer on a side stream on the SMs the GEMM leaves (placement, lazy-load deadlock, throughput, SM share, host cost)? `fusion.md`, "Side-stream producer on the SMs the GEMM leaves".
- Cross-rank counters and flags that stay correct under CUDA graph replay, or symmetric-memory addresses across processes? `fusion.md`, "Cross-rank flags and counters under CUDA graphs".
- Fusing a peer scatter into a GEMM epilogue? `fusion.md`, "Peer scatters: fuse into the epilogue".
- How to fuse an op that needs two separated halves of the GEMM output along N (SwiGLU), without changing MMA arithmetic? `fusion.md`, "Two halves of the output along N (SwiGLU)".
- A new elementwise epilogue op made the kernel spill? `fusion.md`, "Heavy epilogue math spills".
- Should an elementwise op go in a GEMM's prologue or the previous GEMM's epilogue? `fusion.md`, "Prologue fusion recomputes per N tile".
- Removing or adding a shape guard or checking a claimed aliasing hazard on a fused kernel? `fusion.md`, "Shape guards on fused kernels".

CUDA C++ (`cuda-cpp.md`):
- Porting a `.cu` file through `torch.utils.cpp_extension.load` (BF16/FP16 conversion macro flags, Hopper `wgmma` `-gencode` flag, direct `nvcc` without `ninja`, multi-rank lockfile)? `cuda-cpp.md`, "Extension build flags and nvcc".
- Hopper SM90 shared-memory writes via generic `st.shared` read by `wgmma.mma_async` (stale reads, `fence.proxy.async.shared::cta`)? `cuda-cpp.md`, "SM90 async proxy fence".

Compiled code and measurement (profiling skill):
- Did a change alter a kernel's generated code at all, and which instructions changed? `../profiling/scripts/artifact_diff.py`; `../profiling/tools/sass.md`.
- Do two kernels (TileLang, CuTe DSL, Triton, CUDA) share a design: MMA flavor, TMA vs `cp.async`, barriers, registers, spills by source line? `../profiling/tools/sass.md` (`../profiling/scripts/sass_inventory.py`).
- Measuring the result: did the change help, by how much, and why is it still slow? `../profiling/SKILL.md`.

## Supporting files

- `fusion.md`: GEMM fusion patterns for NVLink peer gathers and scatters, CUDA-graph flags, elementwise prologue/epilogue ops, and shape guards.
- `triton/hopper.md`: Triton on Hopper compiled-kernel checks, silent slowdowns, Hopper features, persistent loop flattening, and cross-CTA synchronization.
- `cute-dsl/authoring.md`: CuTe DSL dumps, registers and spills, Blackwell and DSL 4.8 notes, SM90 warp-specialized GEMM pitfalls, swizzled copies, and raw-address bulk copies.
- `cuda-cpp.md`: CUDA C++ `cpp_extension` build flags, Hopper `nvcc` compilation, and SM90 shared-memory async proxy fencing.
