# Tooling: format, lint, build, toolchain

## The gates

Run from the workspace root, so rustfmt and Cargo see every member.

- **Format with the repository's `rustfmt.toml`.** Run `cargo fmt` before every commit and `cargo fmt --check` in the gate. Without a config, rustfmt applies the Rust Style Guide (4-space indent, 100 columns).
- **Lint the whole workspace with all targets.** `cargo clippy --workspace --all-targets --locked`. Without `--all-targets`, tests, benches and examples go unlinted; without `--workspace`, Cargo checks only the default members. Follow the repository's warning policy (for example `-- -D warnings` in CI).
- **Test the whole workspace, locked.** `cargo test --workspace --locked` fails instead of silently updating `Cargo.lock` (and fails if the lockfile is missing, so drop `--locked` where the repository does not track one). Checking one crate's tests does not compile its siblings' tests.
- **Build every supported variant.** If the repository can build without optional native code (a GPU toolkit, a C library), build that variant too: code that compiles only when the native pieces are present breaks the other build silently.
- **Mark test-only helpers `#[cfg(test)]`** from the start; `dead_code` on helpers left outside it was the most frequent lint fixup. Keep `mod tests` last in the file (`items_after_test_module`).

## Every commit of a stack

If the repository wants every commit to build, for example so that bisection works, check each revision in isolation (a detached worktree per commit, running the repository's build), and do not let a commit enable a feature before the commit that implements it. `cargo check` stops before code generation and linking, so it can pass where a real build fails.

## Lint levels and baselines

- **Do not put `#![deny(warnings)]` in source.** New compiler or Clippy versions add lints and break the build for everyone (Rust Design Patterns, anti-patterns). Deny warnings in CI, or deny specific lints by name.
- **Set levels in `Cargo.toml`.** A group needs a lower priority than the single lints that override it:

  ```toml
  [lints.clippy]
  pedantic = { level = "warn", priority = -1 }
  ```

  To share across a workspace, put the table under `[workspace.lints.clippy]` in the root manifest and `workspace = true` under each member's `[lints]`.
- **Clippy's default groups** (correctness, suspicious, style, complexity, perf) are the bar. `pedantic` and `nursery` are opt-in and noisy; never enable `restriction` as a group, only single lints from it (for example `unwrap_used`).
- **Prefer `#[expect(lint, reason = "...")]` to `#[allow]`** for a lint that fires in every build the attribute applies to: `expect` warns once the lint stops firing, so stale suppressions surface. Where the lint legitimately varies by build (a function unused in the library but used by tests), an `expect` becomes unfulfilled in one build; use `cfg_attr` or a narrow `#[allow]` there.
- **Lint counts drift with the toolchain.** A newer Clippy adds lints, so a repository that compares warning counts against a recorded baseline reports extra warnings on a newer toolchain even when your change added none. Prove it by running the same toolchain on the base commit and comparing lint, file and line; do not fix unrelated new lints in your change, and do not raise the baseline without saying why.

## Toolchain and dependencies

- **Pin the toolchain** with `rust-toolchain.toml` (documented in the rustup book, not the Cargo book), checked in, with a full release for an exact pin:

  ```toml
  [toolchain]
  channel = "1.101.0"
  components = ["clippy", "rustfmt"]
  profile = "minimal"
  ```

  Commit `Cargo.lock` for binaries and services.
- **Workspaces** share one `Cargo.lock` and one `target/`; `[profile]` and `[patch]` only take effect in the root manifest; a virtual workspace sets `resolver` explicitly. Members inherit shared dependencies with `dep.workspace = true`.
- **Design features to add functionality**, because Cargo can unify the features requested by different dependents into one build: name a feature `std`, never `no_std`, and avoid mutually exclusive features. Hide optional dependencies behind `dep:`.
- **Builds on shared machines:** limit parallel jobs (`cargo build -j N`) and put `CARGO_TARGET_DIR` on local disk when the home directory is a network filesystem.
