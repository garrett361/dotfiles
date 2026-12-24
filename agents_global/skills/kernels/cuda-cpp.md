# CUDA C++ kernels (`torch.utils.cpp_extension` and `nvcc`)

Covers CUDA C++ kernel build flags for `torch.utils.cpp_extension.load` and direct `nvcc` compilation, plus Hopper SM90 shared-memory async proxy fencing; read when building or porting `.cu` kernels.

## Extension build flags and nvcc

- A ported `.cu` file fails with "no suitable conversion function from `__nv_bfloat16` to `float`": the extension build adds `-D__CUDA_NO_HALF_OPERATORS__`, `-D__CUDA_NO_HALF_CONVERSIONS__`, `-D__CUDA_NO_BFLOAT16_CONVERSIONS__` and `-D__CUDA_NO_HALF2_OPERATORS__` to every nvcc command, which a standalone build of the same source may not. Undo the ones the code needs with matching `-U...` entries in `extra_cuda_cflags` instead of rewriting its casts.
- Hopper `wgmma` PTX requires `-gencode arch=compute_90a,code=sm_90a` (under CUDA 12.9, `-arch=sm_90a` can fall back to `.target sm_90` and reject `wgmma` instructions). When `ninja` is absent, compiling directly with `nvcc -shared -Xcompiler -fPIC -gencode arch=compute_90a,code=sm_90a` and loading via `ctypes` works cleanly; serialize builds under multi-rank `torchrun` with `fcntl.flock` on a lockfile beside the output `.so`.

## SM90 async proxy fence

- When a Hopper SM90 kernel writes a tile to shared memory via generic `st.shared` (for example staging an intermediate operand) and reads it via `wgmma.mma_async` (async proxy), `__syncthreads()` alone is insufficient: issue `fence.proxy.async.shared::cta;` before `__syncthreads()`, or 1-warpgroup/2-CTA-per-SM kernels can read stale shared memory intermittently (and the bug often disappears under `compute-sanitizer`).
