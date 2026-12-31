# Errors, panics, boundaries and numbers

## Result or panic

- **Return `Result` by default**; panic only when a stated invariant or contract is broken (The Rust Book, "To panic! or not to panic!"). Recoverable cases that agents turned into panics: an empty worker or candidate list, an optional component compiled out, a malformed frame from a peer, and a request cancelled between two steps that an `assert!` assumed were atomic.
- **`unwrap` and `expect` belong in tests, examples and provable invariants.** Where you use `expect`, its message says why the `Err` cannot happen. Prefer `slice.get(i)` and `first()` to `slice[i]` on data you did not build.
- **Validate once, in a constructor of a type with private fields**, so later code cannot hold an invalid value (the Book's `Guess` pattern; a newtype). A constructor that stores an unparsed URL and parses it at use time panics far from the cause: parse it in the constructor.

## Error types

- **Libraries define their own error types**, usually an enum, implementing `std::error::Error + Send + Sync` and overriding `source()` for wrapped errors. `Display` messages are lowercase without trailing punctuation; never use `()` as an error type (Rust API Guidelines, C-GOOD-ERR).
- **Convention: `thiserror` for library-like code, `anyhow` for application-like code** (sources in `resources.md`). With `anyhow`, add context at each layer (`.context("reading config")`, `.with_context(|| ...)`) so the final error says what was being done.

## Boundaries

Everything that crosses a process, network or file boundary is untrusted until checked.

- **Cap what you buffer.** Reject a declared length above an independent byte limit before allocating (`vec![0; len]` from a length prefix lets a 10-byte frame claiming `u32::MAX` exhaust memory), and enforce the limit as bytes arrive, including for HTTP bodies without a declared length (answer 413). Reading in chunks that grow as bytes arrive also protects against truncated frames. Test both an oversized frame and a truncated in-limit frame. Codec libraries have this built in (for example a maximum frame length in Tokio's length-delimited codec).
- **Check binary metadata before using it:** dtype, shape and byte counts against the file size, indices against table sizes, and every count or offset you will hand to `unsafe` code or a GPU kernel.
- **Compare secrets in constant time.**
- **Parse identifiers in canonical form only.** `str::parse::<u32>` accepts `"+5"` and `"05"` as 5, so two spellings of one label can name the same key, or a label another program rejects can be stored. Where a string is an identifier, accept ASCII digits with no sign and no leading zero (except `"0"`), then parse.
- **An empty environment variable is set.** `std::env::var("X")` returns `Ok("")` for `X=`, which a launcher produces from an unset shell variable. Filter empty values (`.ok().filter(|v| !v.is_empty())`) wherever empty must mean unset, and fail at startup where the variable is required.
- **Only `NotFound` means absent.** Mapping every I/O error to "missing" turns a transient error (`ESTALE` on NFS, `EIO`) into a wrong answer, such as reading an older record as the newest. Match `ErrorKind::NotFound` (or the specific errno) for absence; retry or return everything else.
- **`serde` pitfalls seen in practice:**
  - Missing, `null` and present can deserialize differently than expected, and normally both a missing field and an explicit `null` give `None` for an `Option`. Test the three cases separately; if the API must distinguish missing from `null`, use a field deserializer that preserves the distinction.
  - With `serde_urlencoded` (the usual query-string decoder), `?id=` decodes to `Some("")` for an `Option<String>` field. Reject empty strings where the API requires a value.
  - Rewriting a JSON document another program owns through `serde_json::Value` changes it unless you enable the right features: without `float_roundtrip`, a parsed float can come back with a different last digit (`-1849.1083537826473` became `-1849.108353782647`), and integers beyond 64 bits need `arbitrary_precision`. A changed digit breaks anything that compares or hashes the record. Test that a document survives a read and a write unchanged except for the fields you meant to change.
  - Tightening a field's type (for example to `Option<i64>`) breaks existing callers that send another JSON type (`true`); accept `serde_json::Value` and validate in the code path that uses the field, or version the API.

## Numbers

- **Sizes and offsets use checked arithmetic and checked conversions** (`checked_add`, `checked_mul`, `u32::try_from`). `offset + len` near the top of the range wraps and passes a limit check; unsigned `a - b` with `b > a` panics with overflow checks on (Cargo's default for dev builds) and wraps with them off (the default for release). Saturating or clamping turns an invalid length into an accepted one, so use it only where the contract calls for clipping. Widening to `usize` gains nothing over `u32` on 32-bit targets.
- **Reject zero before `%` or `/`**, and check computed slice bounds before indexing.
- **Narrow first, then validate.** Check a float's range and finiteness in the type you will store it in: `1e-50_f64 > 0.0` but `1e-50_f64 as f32 == 0.0`, and `1e39_f64 as f32` is infinite.
- **`f32::max(x, NAN)` returns `x`** (only two NaNs give NaN). A running maximum of errors silently skips NaN, so a tolerance check passes on garbage. Check `is_finite()` on the values before reducing them.
