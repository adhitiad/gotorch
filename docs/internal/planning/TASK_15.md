# TASK 15 — Off-Heap Memory, Mapped Storage & Model Residency

> **Status:** Planned  
> **Target branch:** main  
> **Target implementation phase:** P19  
> **Dependencies:** TASK_4 tensor/memory semantics; TASK_9 inference lifecycle; TASK_14 model reader/runtime contracts; TASK_13 resource-safety and security policy.

## 1. Objective

Evolve GoTorch's memory system so large read-only model weights can be accessed through OS-managed mapped storage while activations, workspaces and mutable state remain explicitly budgeted. Provide predictable ownership and cleanup across Windows AMD64, Linux AMD64 and Linux ARM64.

“Off-heap” in this task means memory-mapped or OS-allocated regions whose backing storage is not an ordinary Go heap allocation. It does not mean zero RAM usage, permanently pinned pages, or immunity from operating-system memory pressure. A mapped file is demand-paged by the OS and may still occupy resident physical memory.

## 2. Main-branch baseline and known gaps

The repository already has:

- storage.Storage and storage.Allocator contracts with ReaderAt/WriterAt, retain and release operations.
- Heap-backed storage and deterministic memory pool/arena/workspace implementations.
- storage.MmapReadOnly implementations for Linux and Windows, plus an unsupported-platform implementation.
- A mapped-file implementation that is currently read-only and uses explicit release; the Windows implementation confines unsafe address handling to the platform boundary.

The current mmap implementation needs a contract audit: Storage.Retain() promises a new independently releasable handle, while the current mapped storage returns the same object and maintains a shared reference count. The existing mapped reader is also not yet a model-residency manager, model-weight window mapper, or complete memory budget system.

## 3. Design constraints

- Preserve heap storage as the portable default and correctness baseline.
- Keep mapped model weights read-only unless a separate mutable mapping contract is justified.
- Do not expose raw mapped slices or pointers through the public API. Any internal borrow must be scoped and must not outlive its handle.
- Every mapping has explicit ownership, independent handles, deterministic unmap/close, checked offsets and bounded file sizes.
- Account separately for Go heap, active storage, cached buffers, mapped virtual bytes, mapped file bytes and OS-reported residency where available. Never label mapped bytes as resident RAM without measurement.
- A process must remain correct when the OS evicts mapped pages; page faults and I/O latency are operational behavior, not correctness failures.
- No CGo or foreign-language memory manager is allowed in the core path. Platform-specific system calls may be isolated in Go files/build tags using approved Go dependencies such as golang.org/x/sys.
- Mapping is optional. Unsupported platforms and mapping failures must fall back to a bounded heap/read-at strategy or return an explicit error according to caller policy.

## 4. Work breakdown

### T15.0 — Storage and memory implementation audit

- [ ] Audit storage, memory, tensor storage access, compiler memory planning, generation KV cache and current mmap tests.
- [ ] Document the actual allocator classes and which bytes are counted by each statistics API.
- [ ] Add regression tests that demonstrate the mapped Retain/independent-handle contract gap before changing implementation.
- [ ] Define supported mapping modes for Windows and Linux, including empty files, large files, offset alignment and truncation behavior.

**Acceptance:** a storage ownership and platform matrix identifies every current guarantee and gap.

### T15.1 — Correct mapped-storage handle semantics

- [ ] Refactor mapped storage around one shared mapping allocation and distinct per-caller handles.
- [ ] Make every Retain return a separately releasable handle, consistent with the storage.Storage contract.
- [ ] Define concurrent ReadAt, Retain, Release and final-unmap ordering; prevent reads from accessing an unmapped region.
- [ ] Make release failures observable and retry-safe without double-unmapping or leaking file/map handles.
- [ ] Ensure no mapped view, pointer or slice can escape after final release.
- [ ] Add race tests, repeated-release tests, retained-handle tests and close/read stress tests.

**Acceptance:** mapped storage passes the same lifecycle contract tests as heap storage, including race-enabled tests.

### T15.2 — Bounded mapped-file regions and large-file access

- [ ] Add an explicit mapped reader/region abstraction that uses checked int64 offsets and bounded windows.
- [ ] Support model files larger than a single platform mapping/view limit by mapping aligned windows or by using bounded ReaderAt windows.
- [ ] Align mapping offsets to platform allocation granularity and validate the visible subrange separately from the mapped base.
- [ ] Define behavior for file replacement, truncation, deletion, sharing and close on Windows and Linux.
- [ ] Keep split model artifacts and shard sets behind a manifest that validates names, sizes and integrity before opening.

**Acceptance:** large-file access is bounded, deterministic and tested at window boundaries on all declared platforms.

### T15.3 — Model residency and storage integration

- [ ] Define ModelStore/ModelResidency contracts for immutable model artifacts, weight regions, model references and unload.
- [ ] Allow TASK_14 model loaders to read weights from heap storage, mapped storage or a bounded ReaderAt without format-specific mmap code.
- [ ] Add lazy/on-demand tensor materialization and explicit prefetch policy; do not eagerly duplicate all mapped weights into heap storage.
- [ ] Keep packed quantized weights mapped where kernels can consume them safely; materialize only where the declared kernel requires conversion.
- [ ] Define safe cache eviction based on live sessions, KV-cache/model references and explicit memory budgets.
- [ ] Add model load/unload/reload tests with concurrent inference and active sessions.

**Acceptance:** model storage may be unloaded only after all sessions and storage handles release their references.

### T15.4 — Memory budgets and pressure management

- [ ] Extend the memory budget contract to distinguish heap allocation, mapped virtual size, cache bytes, temporary workspace, KV cache and request staging.
- [ ] Add per-model and per-request budgets with admission control before allocation or session creation.
- [ ] Define memory-pressure behavior: reject, queue, evict idle cache, or use bounded materialization according to policy.
- [ ] Expose high-water marks, failed reservations, cache evictions, mapped bytes, open mappings and outstanding handles.
- [ ] Keep OS-resident-page reporting best-effort and platform-specific; do not use it as a portable correctness invariant.
- [ ] Add overflow, budget exhaustion, cancellation, OOM-simulation and cleanup tests.

**Acceptance:** allocation and admission decisions are bounded and observable; no subsystem silently bypasses the configured budget.

### T15.5 — Tensor, KV-cache and runtime lifecycle integration

- [ ] Define how immutable mapped weights interact with tensor metadata, kernel access and model parameter ownership.
- [ ] Keep mutable activations, attention outputs and KV-cache growth in explicitly owned/budgeted storage unless an independently safe mapped-write design is approved.
- [ ] Ensure request cancellation and session shutdown release temporary workspaces and KV caches.
- [ ] Add tests for model unload during queued requests, cancellation during prefill/decode and shutdown with retained storage handles.
- [ ] Benchmark startup latency, cold page faults, warm inference, heap allocations and peak resident memory separately.

**Acceptance:** model sessions cannot observe use-after-unmap, and memory accounting distinguishes heap from mapped storage.

### T15.6 — Platform, reliability and documentation

- [ ] Run native Windows AMD64, Linux AMD64 and Linux ARM64 tests for supported mapped paths.
- [ ] Add fuzz/property tests for mapping offsets, window sizes, reference counts and file metadata.
- [ ] Add long-running load/unload and parallel-read stress tests.
- [ ] Document OS paging, file locking/sharing, cleanup, resource limits and fallback behavior.
- [ ] Update MEMORY_MODEL.md, KNOWN_LIMITATIONS.md and storage API docs only after verification.

**Acceptance:** mapping is a verified optional storage capability with truthful platform-specific limits.

## 5. Dependencies and downstream mapping

P19 maps to TASK_15 and depends on the public storage ownership contract plus TASK_14's bounded model-reader boundary. It feeds model residency to the agent/RAG runtime and inference gateway. It does not replace the existing heap allocator, pool, arena or workspace.

## 6. Definition of Done

- [ ] Mapped storage follows the independent-handle Storage contract.
- [ ] Large model files can be accessed without mandatory full-file heap copies.
- [ ] Model residency, sessions and KV-cache references have deterministic release semantics.
- [ ] Budgets and statistics distinguish heap and mapped storage.
- [ ] Windows and Linux platform behavior is tested and documented.
- [ ] No public unsafe mapped pointer/slice API is exposed.

**Guardrail:** memory mapping is an I/O and address-space strategy, not a guarantee that model weights remain outside physical RAM.
