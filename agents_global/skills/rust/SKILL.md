---
name: rust
description: Write and review clean, conventional Rust. Use when writing, testing, reviewing or preparing to ship Rust code, including async services, CLIs, libraries, FFI, Cargo workspaces and lint configuration. Covers what coding agents most often get wrong in Rust and links the standard references.
---

# Rust

Paths in this skill are relative to this skill's directory. It holds general Rust practice that holds in any repository. A repository's own conventions (its `rustfmt.toml`, lint baseline, warning policy, crate layering, CI scripts) win where they differ; read them first. Notes about one project belong with that project, not here.

Most rules below come from mistakes coding agents made repeatedly in real Rust work; the rest from the standard references (`resources.md`). Each sub-document expands its area.

## Improving this skill

Keep this skill growing from real work. When a Rust mistake costs a review round, a fix commit or a failed run, and the same mistake could happen in another repository, add or sharpen the rule here in the same session: a correction or a cut beats an addition, and a new rule goes in the sub-document that covers its area, with a one-line rule in this file only if agents keep missing it. Write only general advice: state a fact by the condition it depends on (crate and version, platform, symptom), and never record repository, project, host or workload names, paths to one task's files, or dated session notes.

This skill directory is a symlink into the dotfiles git repo (`readlink -f` on it shows where). Commit each improvement there right away with a conventional commit such as `docs(rust): ...`, staging only the files you changed, because other sessions may hold uncommitted edits in the same repo.

## Rule: run the repository's gates on the whole workspace before calling it done

From the workspace root: `cargo fmt --check`, `cargo clippy --workspace --all-targets --locked` and `cargo test --workspace --locked`, under the repository's pinned toolchain and warning policy, plus any build variant the repository supports with optional native code turned off. Checking one crate does not compile its siblings' tests, and unformatted commits followed by "fmt" fixups were the most common churn. `tooling.md`.

## Rule: validate at the boundary, and cap what you buffer

Check types, ranges, empty strings, `null`, URLs and binary metadata where data enters, before storing it, forwarding it or handing it to `unsafe` code. Reject a declared length above an independent limit before buffering, and enforce that limit as bytes arrive, including for bodies without a declared length. `errors.md`, "Boundaries".

## Rule: size arithmetic is checked, and NaN is checked explicitly

Use checked arithmetic and checked conversions for sizes, offsets and counts, and reject zero divisors; clamp or saturate only where the contract says to. Validate a float after narrowing it. `f32::max(x, NAN)` returns `x`, so an error check built on `max` passes on NaN: test `is_finite()` first. `errors.md`, "Numbers".

## Rule: return errors on recoverable paths; panic only on broken invariants

Empty collections, missing optional components, malformed external input and races with cancellation are recoverable: return `Result` or `Option`. Keep `unwrap`, `expect`, direct indexing and `assert!` for invariants you can state, and tests. `errors.md`.

## Rule: tie every acquired resource or counter to a `Drop` guard owned by the work

An early return, a `?`, a panic or a dropped future (caller hung up, `select!` lost, timeout) skips cleanup written as a later statement, while a spawned task can keep running after its handle is dropped. Put the guard in the future, task or response body that owns the work. `async.md`, "Cancellation".

## Rule: release synchronous lock guards before awaiting

Document the acquisition order on any struct that owns more than one lock. End a `std::sync::Mutex` guard's scope with a block before any `.await`. Do fallible or panicking work outside the lock: a panic while holding it poisons it, and recovered data may be half-updated. `async.md`, "Locks".

## Rule: tests share one process, so they share no mutable global state

cargo runs a binary's tests as parallel threads in one process. Never change environment variables or the working directory in a test; library code takes configuration as arguments or reads the environment once. Synchronize async tests with events (`tokio::sync::Notify`, channels), never `sleep`. Skipped tests must be visible as skips. `testing.md`.

## Rule: `unsafe` and FFI state their units and their contracts

Offset a pointer only after casting it to its real element type, and keep element counts and byte counts apart. Every `unsafe fn` has a `# Safety` section and every `unsafe` block a `// SAFETY:` comment naming the invariant it relies on. `unsafe.md`.

## Rule: plain data and short docs

Prefer `pub(crate)` fields to trivial getters, borrowed argument types (`&str`, `&[T]`) to owned ones, and deliberate clones to clones that silence the borrow checker. Doc comments say what an item promises and why, not what its signature already says or how it came to be. `style.md`.

## Pick the doc by the question

- Lint levels and baselines, `#[expect]` versus `#[allow]`, toolchain pinning, workspaces, features, checking every commit of a stack: `tooling.md`.
- Error types and `thiserror` versus `anyhow`, `serde` pitfalls, integer and float safety: `errors.md`.
- `std` versus `tokio` mutexes, mutex poisoning, cancellation guards, shared ownership with `Arc`, concurrent fan-out: `async.md`.
- Test isolation, determinism, visible skips, testing for retained references: `testing.md`.
- Raw pointers, FFI layout, panics across `extern "C"`: `unsafe.md`.
- API naming and traits, visibility, `#[must_use]`, rustdoc: `style.md`.
- The standard books and guides, with what each is good for: `resources.md`.
