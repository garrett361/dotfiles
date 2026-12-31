# Unsafe code and FFI

## Units

- **Pointer offsets count elements of the pointer's type.** `ptr.add(n)` on a `*const u8` moves `n` bytes; on a `*const f32` it moves `4 * n`. Cast to the real element type before offsetting, or name the offset in bytes and use a byte pointer throughout. One wrong cast silently writes into a neighbor and leaves the target untouched.
- **Keep element counts and byte counts apart** in names (`n_elems`, `n_bytes`) or types, and apply the element width exactly once. Watch the width itself: bf16 is 2 bytes, not 4.

## Contracts

- **Every `unsafe fn` documents its contract** in a `# Safety` section: what the caller must guarantee (alignment, length, lifetime, no aliasing, thread rules).
- **Every `unsafe` block carries a `// SAFETY:` comment** that names the invariant it relies on and where it is established.
- **Soundness is a property of the module, not the block** (The Rustonomicon, "Working with unsafe"). An `unsafe` block depends on invariants that safe code in the same module maintains; changing a `<` to `<=` in a safe bounds check can break it. Keep the fields those invariants depend on private, and review the whole module when touching either side.
- **Validate before crossing into `unsafe` or foreign code.** Counts, indices, dtypes and shapes from files or the network are checked first (`errors.md`, "Boundaries"); an out-of-range index handed to a kernel reads or writes out of bounds with no panic.
- **Memory that a device or a remote peer may still write is not a Rust slice.** A DMA or RDMA target, or a buffer whose transfer was abandoned after a timeout, can change at any moment, so forming `&[u8]` over it is a data race and the compiler may re-read it after you checked it. Copy out with raw-pointer or volatile reads into memory only you own, then verify and use the copy.
- Know the list of undefined behavior in the Rust Reference (data races, dangling or misaligned access, invalid values such as a `bool` that is not 0 or 1, aliasing violations); "it worked in the test" proves nothing about undefined behavior.

## FFI

- Structs passed to C are `#[repr(C)]`. A `#[repr(...)]` on an enum fixes its layout only: a C value that is not a valid discriminant is undefined behavior the moment it becomes the Rust enum. Accept the matching integer type across the boundary and validate it before converting.
- Raw declarations live in one module (often `sys`), written `unsafe extern "C" { ... }` in the 2024 edition, with naming-lint exceptions (`non_camel_case_types`, `non_snake_case`) allowed once for that module; the rest of the crate sees safe wrappers.
- Types that hold raw pointers get explicit decisions about `Send` and `Sync`, with a compile-time test asserting the intended ones (Rust API Guidelines, C-SEND-SYNC).
- **Panics and the C boundary:** a Rust panic escaping an `extern "C"` function aborts the process. To report an error to C instead, catch the unwinding panic inside the wrapper with `std::panic::catch_unwind` and translate it (with `panic = "abort"` there is nothing to catch). A foreign exception unwinding into Rust through `extern "C"` is undefined behavior; use the `"C-unwind"` ABI where unwinding across the boundary is intended.
