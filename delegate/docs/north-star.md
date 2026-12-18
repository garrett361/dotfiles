# North Star

## Principles

1. Mechanisms over workflows: general primitives for launching, messaging, waiting and stopping; personas, strategies and review habits stay with the caller.
2. Verbatim transport: carry the caller's brief and the worker's result as is; provenance and control data travel separately.
3. Facts over directives: report state, ids, paths and runnable commands; never tell the caller how to manage its turn or whom to ask.
4. One vocabulary and one data contract across CLI and JSON.
5. One effect per operation: honor the request exactly or refuse with a runnable remedy; no implicit adoption, mode shifts or timing-dependent fallbacks.
6. Smallest useful answer by default, with narrowing, one verbosity option and file paths for large payloads.
7. Help is the single, concise source of truth for semantics; no workflow prose.
8. Pure functions decide from facts and return closed values. I/O code gathers those facts, rechecks any that can change across an unlock, and applies the decision under the required locks.
9. One command, one behavior: no option whose meaning or validity depends on another option or a mode; split such a command instead.
10. Predictable output: each command has one record schema. State changes values, cardinality changes record count, and payload size never changes where to read it; content that can grow without bound is always a file path.

## Keep

- Immediate launch with validation before fan-out.
- Explicit queue versus steer.
- Separate cancel and close.
- Wait timeouts versus task deadlines.
- Non-consuming status and message slices.
- Field projection and immutable payload files.
- Measured output cost.
- No built-in roles.
- Fail-fast refusals with runnable next steps.
- Pure state machine with a thin supervisor.
- Caller-chosen working directories.
