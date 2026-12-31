# Concurrency and async

## Locks

- **One acquisition order, written down.** If a struct owns more than one lock, list them on the struct in the order they may be taken, mark which may be held across `.await` and which are leaves taken innermost. Two code paths that take the same pair of locks in opposite orders deadlock under load.
- **`std::sync::Mutex` unless a lock must be held across `.await`** (the Tokio tutorial, "Shared state"). `tokio::sync::Mutex` costs more; it is for holding a lock across an await, and its acquisition yields to other tasks when contended. Under heavy contention, shard the lock or give the state to one task that others reach over a channel.
- **End a `std` guard's scope before awaiting.** Put the critical section in its own block, `{ let mut s = state.lock()...; ... }`, then await. `drop(guard)` releases the lock, but Clippy can still warn (`await_holding_lock`) and the future can still fail a `Send` bound; use a block. Do not work around the `Send` error.
- **No fallible or panicking work under a lock.** Returning `Err` does not poison a mutex, but a panic that unwinds through a `std::sync::Mutex` guard does, and every later `.lock().unwrap()` then panics, which can take a whole server down. Compute first, then lock briefly to publish. `PoisonError::into_inner` recovers the guard but not the invariants: use the recovered data only where the operation tolerates partial state (diagnostics, shutdown) or after validating or repairing it, and clear the poison only after restoring the invariants.

## Cancellation

A future can be dropped at any `.await`: the client disconnects, a `select!` branch loses, a timeout fires. Code after that await never runs. Dropping a `tokio` `JoinHandle` does not stop its task, so the work may outlive its caller.

- **Undo every side effect in a `Drop` guard owned by the work**, not in a statement after the await: in-flight counters, reservations, entries in a waiter map, "in progress" flags, leases. Put the guard in the future, spawned task or response body that owns the work; it runs on drop and on unwinding, covering early returns and `?` as well.
- **For a streamed response, the in-flight guard lives in the body**, so it drops when streaming ends or the client hangs up, not when the handler returns.
- **Admission against a drain needs a real ordering argument.** A single atomic increment cannot decide what a concurrent drain sees: the flag write, the flag read and the counter read all matter. Serialize admission and the switch to draining under the same lock, or show the ordering on both sides.
- **Late results for callers who left must not accumulate.** Register the waiter before dispatching and discard replies that match no waiter; if replies can arrive before registration, bound the results map itself.
- Blocking work (file reads, CPU-heavy loops) does not belong on the async runtime's threads: use `spawn_blocking` or a separate pool.
- **A deadline checked between awaits cannot stop work blocked inside one.** A loop that checks elapsed time after each step never fires while a read hangs, and `spawn_blocking` work cannot be cancelled at all (aborting its handle only detaches it). Bound each await with `tokio::time::timeout` on the remaining budget, and where the process must stop at a limit whatever the blocked work does, use a watchdog that does not depend on it (an OS thread or a timer on another runtime that exits the process).
- **A handler returning does not mean its response was written.** The server can still be writing the body to a slow client. To stop cleanly, close admission, use the server's graceful shutdown (for example axum's `with_graceful_shutdown`) so outstanding responses finish, then await the background task whose result decides the exit status before returning from `main`; returning when the server stops skips its result.

## Shared ownership

- **Replacing copy-on-write state must release the old parts.** Cloning a `Vec<Arc<T>>` and pushing new entries keeps every superseded `Arc` alive (and any memory map or file descriptor inside it). Rebuild the collection from only what is still referenced. `testing.md` covers testing for retained references.
- **Identity, not equality, when releasing into a pool that can be swapped.** If workers can be removed and replaced while leases are out, a lease holds the `Arc<Worker>` it took and the release checks `Arc::ptr_eq`, so a stale lease never touches the replacement's counters.

## Fan-out

- Query independent peers concurrently (`join_all`, `JoinSet`), not one after another in a loop.
- When any one good answer decides (a health check, a lookup with replicas), race the calls and take the first decisive result, so one stalled peer cannot hold the verdict until a timeout.
