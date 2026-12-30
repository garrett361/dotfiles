# API design and style

## Data and APIs

- **Prefer fields to trivial getters.** Inside a crate, a `pub(crate)` field reads better than a one-line method returning it. Use a method when it enforces an invariant, computes something, or hides representation in a public API.
- **Take borrowed, general argument types:** `&str` over `&String`, `&[T]` over `&Vec<T>`, `&T` over `&Box<T>` (Rust Design Patterns, idioms).
- **Clone deliberately.** A `.clone()` added to silence the borrow checker is usually a sign the ownership design is wrong (Rust Design Patterns, anti-patterns); fix the lifetimes or restructure first.
- **Do not imitate inheritance with `Deref`.** `Deref` is for smart pointers; use traits or explicit delegation.
- **Newtypes for distinctions the compiler should check** (a byte offset versus an element index, a validated value versus a raw one).
- **Name conversions by cost and ownership:** `as_` is a cheap borrow, `to_` is expensive or works on a `Copy` value, `into_` consumes `self`; iterator methods are `iter`, `iter_mut`, `into_iter` (API Guidelines, C-CONV, C-ITER).
- **Implement the common traits eagerly** on public types (`Debug`, `Clone`, `Default`, `PartialEq`, `Display` where meaningful), and implement `From` and `TryFrom` rather than `Into` and `TryInto` (C-COMMON-TRAITS, C-CONV-TRAITS).
- **Mark results that must not be ignored `#[must_use]`** (types like `Result` already are; do not repeat it on functions returning them). Discarding with `let _ = f();` drops the value immediately, which releases a returned guard on the spot and never runs an unawaited future, so do it only when that is what you mean.
- **Minimal visibility:** private by default, then `pub(super)` or `pub(crate)`, and `pub` only for the real API. Avoid wildcard imports outside preludes and tests.

## Leftovers to cut

Unreachable match arms, duplicate formulas computed in two places, test-only constants or helpers in production modules (move them under `#[cfg(test)]`), struct fields nothing reads, and redundant attributes, for example `#[serde(default)]` on a plain derived `Option` field (keep it where the field uses `deserialize_with` or `with`, or where a container default differs).

## Comments and rustdoc

- **Public items are documented** (the rustdoc book): a one-line summary, then details, then an example a reader can paste. Add `# Errors`, `# Panics` and `# Safety` sections where they apply (API Guidelines, C-FAILURE).
- **Say what the signature cannot:** the promise, the invariant, the reason. Do not paraphrase the types, narrate test steps, or record how the code came to be; history belongs in commit messages.
- Crate and module docs use `//!` and say in their first sentence what the crate or module is for.
- Comments in optimized code name the measurement that justified the optimization (Rust Performance Book).
