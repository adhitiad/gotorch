# Tensor and Memory Rules

- Specify shape, strides, dtype, layout, device/placement, and storage ownership.
- Distinguish owning tensors from views; define aliasing and mutation semantics.
- Check `numel` and byte-size arithmetic for integer overflow.
- Keep persistent parameters separate from temporary execution buffers.
- A buffer may be reused only after all consumers have completed.
- Never expose an arena or pool buffer beyond its lease/lifetime.
- Define zero-sized tensor behavior and scalar/rank-0 behavior explicitly.
- Test non-contiguous views, negative/invalid dimensions, and overlapping aliases.

## Ownership, borrowing, lifetime, and drop (mandatory, explicit)

Every API that returns, accepts, stores, or hands off a `*tensor.Tensor` (or a handle sharing its storage: views, parameters, buffers, cache entries, graph/execution inputs and outputs) must declare, in its doc comment, exactly one ownership class per tensor:

- **Owned** — the caller owns the handle and must drop it (`Close`) exactly once; the callee must not close it and must not retain it beyond the call.
- **Borrowed** — the caller borrows the owner's tensor for the duration of the call only; the borrower must never close it, never store it into longer-lived state, and never extend its lifetime past the owner's. Typical: `Parameter.Value()`, `Buffer.Value()`, cache `Layer()` accessors, caller-supplied execution inputs.
- **Transferred** — ownership moves to the receiver at the documented point; the receiver drops it, including on error paths unless the contract explicitly returns it. State what happens to in-flight tensors when the operation fails halfway (no partial commit, no leaked handles).
- **Retained-shared** — storage is refcounted (`Retain`/`Close` pairs); every holder drops exactly its own retain, and the storage lives until the last drop. Views retain their source dependency.

Additional mandatory rules:

- **Drop is explicit.** Releasing memory means the documented drop (`Close`/retain release) ran — never "the GC will get it eventually" for tensors, device buffers, or pooled blocks. Define and test double-close and use-after-close behavior for each handle type.
- **Lifetime must cover every consumer.** A tensor's lifetime must extend until all consumers finish, including asynchronous kernels, device streams/queues, goroutines, and graph steps scheduled later. Ending a lifetime early (closing an owner while borrowers or in-flight work still reference the storage) is a correctness bug, not an optimization.
- **Reuse only after lifetime end.** A pooled/arena/slot buffer may be reused only after the previous lifetime ended for every consumer and any required synchronization completed. `MemoryPlan` live ranges are the contract for CPU graph values; device placements need the equivalent stream/event guarantee.
- **Borrowed inputs are never dropped by the callee.** Engines, sessions, and kernels must leave caller-supplied tensors open and unmutated (except where the contract explicitly says in-place), on success and on failure alike.
- **Configuration/state capture is ownership too.** Caching a compiled graph, plan, or session must never silently convert borrowed/runtime values (parameters, cache tensors, token inputs) into owned compile-time constants; if a value is snapshotted, the doc must say so, who drops the snapshot, and that later owner mutations are invisible.
- **Tests must pin the contract**, not just values: borrowed tensors remain valid and open after the call; owned outputs survive closing the inputs; failed calls drop exactly the tensors they created and nothing else; closing an owner after retaining a view behaves as documented.
