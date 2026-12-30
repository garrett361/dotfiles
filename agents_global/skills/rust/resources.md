# Standard references

All links checked on 2026-12-30. Read the section a question needs, not whole books.

## Conventions and style

- **Rust API Guidelines, checklist** (https://rust-lang.github.io/api-guidelines/checklist.html): the Rust library team's checklist for public APIs. Most useful items: naming (C-CASE, C-CONV for `as_`/`to_`/`into_`, C-ITER), traits to implement (C-COMMON-TRAITS, C-CONV-TRAITS), error types (C-GOOD-ERR), newtypes (C-NEWTYPE), documenting errors, panics and safety (C-FAILURE), and `Send`/`Sync` assertions for pointer-holding types (C-SEND-SYNC).
- **Rust Style Guide** (https://doc.rust-lang.org/style-guide/): the default formatting that rustfmt implements. Running rustfmt with defaults gets it; the guide explains the choices.
- **Rust Design Patterns** (https://rust-unofficial.github.io/patterns/): community idioms and anti-patterns. Read the anti-patterns: cloning to satisfy the borrow checker, `#![deny(warnings)]` in source, `Deref` for inheritance. Idiom worth knowing: borrowed argument types (`&str`, `&[T]`).
- **Effective Rust**, David Drysdale (https://effective-rust.com/): 35 items on idiomatic Rust, free online. Strong on error types (item 4, https://effective-rust.com/errors.html), newtypes and builders, iterator style, visibility, dependencies, listening to Clippy, and documentation.

## Language and tools

- **The Rust Book** (https://doc.rust-lang.org/book/): the official introduction, 2024 edition. Two chapters agents need most: when to panic (https://doc.rust-lang.org/book/ch09-03-to-panic-or-not-to-panic.html) and how tests run, in parallel threads sharing the environment and working directory (https://doc.rust-lang.org/book/ch11-02-running-tests.html).
- **Rust by Example** (https://doc.rust-lang.org/rust-by-example/): runnable examples of idioms; examples, not rules.
- **The Rust Reference** (https://doc.rust-lang.org/reference/): the normative language description. Pages worth knowing: lint attributes including `#[expect]` and `#[must_use]` (https://doc.rust-lang.org/reference/attributes/diagnostics.html), visibility (https://doc.rust-lang.org/reference/visibility-and-privacy.html), and the list of undefined behavior (https://doc.rust-lang.org/reference/behavior-considered-undefined.html).
- **Clippy** (https://doc.rust-lang.org/clippy/, lint list https://clippy.rust-lang.org/stable/index.html, configuration https://doc.rust-lang.org/clippy/configuration.html): lint groups and their default levels; never enable `restriction` as a group; set levels in `Cargo.toml` with group priorities.
- **The Cargo Book**: workspaces (https://doc.rust-lang.org/cargo/reference/workspaces.html), the manifest including `[lints]` and `rust-version` (https://doc.rust-lang.org/cargo/reference/manifest.html), and features, designed to add functionality because Cargo unifies requested features (https://doc.rust-lang.org/cargo/reference/features.html).
- **rustup overrides** (https://rust-lang.github.io/rustup/overrides.html): `rust-toolchain.toml` and the precedence of toolchain overrides. This, not the Cargo Book, documents toolchain pinning.
- **The rustc book, tests** (https://doc.rust-lang.org/rustc/tests/index.html): test harness flags (`--test-threads`, `--show-output`, `--ignored`; `--shuffle` is nightly-only).
- **The rustdoc book, writing documentation** (https://doc.rust-lang.org/rustdoc/how-to-write-documentation.html): summary line, details, examples, `# Panics`.
- **Edition guide, 2024: newly unsafe functions** (https://doc.rust-lang.org/edition-guide/rust-2024/newly-unsafe-functions.html) and `std::env::set_var` (https://doc.rust-lang.org/std/env/fn.set_var.html): why changing the environment can be unsound in a multithreaded process on non-Windows platforms.

## Errors

- **thiserror** (https://github.com/dtolnay/thiserror) and **anyhow** (https://github.com/dtolnay/anyhow): the author's own guidance is `thiserror` for code that designs its own error types (library-like) and `anyhow` for code that only needs to report errors (application-like). This is convention, not an official Rust rule.

## Unsafe, async, performance

- **The Rustonomicon** (https://doc.rust-lang.org/nomicon/): the official guide to unsafe Rust. Start with "Working with unsafe" (https://doc.rust-lang.org/nomicon/working-with-unsafe.html): soundness depends on the whole module, so privacy at the module boundary is what contains it.
- **Tokio tutorial** (https://tokio.rs/tokio/tutorial), especially "Shared state" (https://tokio.rs/tokio/tutorial/shared-state): `std` versus `tokio` mutexes, never holding a `std` guard across `.await`, what Tokio is not for (CPU-bound work).
- **The Async Book** (https://rust-lang.github.io/async-book/): official, but says it is being rewritten and has unfinished chapters; prefer the Tokio tutorial for practice.
- **The Rust Performance Book**, Nicholas Nethercote (https://nnethercote.github.io/perf-book/): measure release builds, optimize only what profiling shows, algorithms before micro-tuning (https://nnethercote.github.io/perf-book/general-tips.html).
