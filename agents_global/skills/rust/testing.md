# Testing

## One process, many threads

By default `cargo test` runs a test binary's tests as parallel threads of one process, scheduled alphabetically but interleaved unpredictably (The Rust Book, "Controlling how tests are run"; the rustc book's test harness chapter). Anything process-wide is shared between tests.

- **No `std::env::set_var`, `remove_var` or `set_current_dir` in tests.** Two tests that set and clear the same variable race. On non-Windows platforms changing the environment while other threads read it can be unsound (even std reads it, for DNS resolution), which is why the 2024 edition made `set_var` `unsafe`. Pass configuration explicitly. If a behavior truly depends on the environment, run it in a child process with the environment set before launch (`std::process::Command::env`).
- **Library code should not re-read the environment on every call.** Read it once at startup into a config value (or a `OnceLock`) and pass that down; tests then construct the config directly. A `OnceLock` keeps its first value, so a later change to the variable is not seen.
- **Shared files and directories:** each test gets its own temporary directory, and never one that another test globs.
- `--test-threads=1` serializes tests; use it to diagnose a race, not to hide one.

## Determinism

- **No `sleep` to order events.** In async tests, gate mock servers with events: the handler calls `entered.notify_one()` on arrival and waits on `release.notified().await` before answering, so the test controls the interleaving exactly. Bound every wait with a generous timeout so a broken test fails instead of hanging.
- **Randomized structures break replay.** `HashMap`'s default hasher changes iteration order per run. For a stress test that must replay from a seed, use ordered maps (`BTreeMap`) or a fixed hasher under `#[cfg(test)]`, and a manually advanced clock. Keep the randomized hasher in production.
- Avoid ephemeral ports or other run-dependent inputs in assertions about routing or hashing.

## Tests that prove something

- **Test through real constructors and real call paths.** A test that builds internal state by hand, or switches off the feature under test, passes while the real path is broken.
- **Name a test after the behavior it proves** (`rejects_frame_longer_than_cap`), and assert outputs, state changes or errors, not just that a call returned.
- **Skips must be visible.** A test that returns early counts as a pass, and the harness hides its printed output by default. Prefer `#[ignore = "reason"]` and a separate `cargo test -- --ignored` run where the requirement is met; for runtime skips, print a marker, run with `--show-output`, and have CI count the markers.
- **Testing for retained strong references:** keep `Arc::downgrade(&x)`, replace `x`, and assert `upgrade().is_none()` to show that nothing still holds a strong reference. This does not prove a resource was released (a weak handle keeps the allocation, and `Arc::make_mut` can detach weak handles while the value lives on); if the test promises release, observe the cleanup itself (a file closed, a `Drop` counter).
- **Test boundaries with hostile input:** an oversized frame, a truncated frame, an empty string, `null`, NaN, a zero divisor.
