# ADR-0024: Opt-in Flat C ABI Export for FFI Consumers

- **Status:** Accepted
- **Date:** 2026-12-19
- **Decision owners:** GoTorch maintainers
- **Amended by:** ADR-0025 (C ABI v2: float64, broadcasting, graph
  execution). The v1 surface freeze in decision 2 is superseded before any
  release; all other decisions (build model, handles/ownership, error/panic
  model, thread safety, limits, evidence requirements) remain in force.

## Context

ADR-0016 decision 4 establishes that optional language integrations prefer
process boundaries first, and that in-process FFI "is not the default; it
requires a separate design review, explicit lifetime/ABI rules and evidence
that its end-to-end benefit justifies additional safety and portability
costs." The ADR's compatibility section further requires that any future
in-process FFI implementation carry a separate ADR with ABI, memory,
panic/error, thread-safety and platform guarantees.

Repository roadmap item 5 ("ABI Export: flat C ABI so the GoTorch library can
be re-imported by other languages or FFI") requests exactly such an export so
Python, C#, Rust, C and C++ consumers can call GoTorch tensor operations
without standing up a process boundary or a service protocol. This ADR is that
separate design review. It does not supersede ADR-0016: process boundaries
remain the default integration path, and the C ABI export is a bounded,
opt-in exception for numeric kernel calls.

## Constraints

- The core module remains zero-CGO: default `go build ./...`, tests, and all
  existing build tags must not require a C toolchain.
- Pure Go reference computation stays the correctness baseline; the C ABI
  exports reference-backend kernels only (portable, deterministic).
- C caller memory and Go memory must never share ownership or lifetime.
- No panic, Go error, or Go runtime pointer may cross the ABI boundary.
- Windows AMD64 is the primary target; Linux AMD64/ARM64 must build with a
  standard cgo toolchain (gcc/clang) without GoTorch-specific tooling.
- Every exported entry point must be safe for concurrent calls from multiple
  OS threads.

## Decision

1. **Build model.** The export is a separate build target behind the
   `gotorch_cabi` build tag:
   `go build -tags gotorch_cabi -buildmode=c-shared ./cmd/gotorch-cabi`.
   Without the tag, `cmd/gotorch-cabi` builds as a no-op stub and the core
   build graph is unchanged. The tag requires cgo; it is never required by
   the core, tests, or default CI verification.
2. **Surface (v1).** A flat, scalar-argument C API (no struct parameters, no
   callbacks, no varargs): ABI version query; float32 tensor lifecycle
   (create from caller buffer with explicit dimension array, query ndim/shape/
   element count, free handle); and numeric ops `add`, `sub`, `mul`, `div`,
   `relu`, `sigmoid`, `tanh` (identical-shape inputs) and rank-2 `matmul`,
   each returning a new tensor handle or an error code. Graph construction,
   compiled execution, other dtypes, broadcasting, and cancellation are out of
   scope for v1 and are documented as such.
3. **Handles and memory ownership.** Tensor handles are opaque `uint64`
   values; `0` is the null handle. GoTorch owns the `*tensor.Tensor` behind a
   handle from creation until `gotorch_tensor_free`; the caller owns every
   buffer it passes and every buffer it reads into. All tensor data is copied
   across the boundary — no aliasing, no borrowed pointers, no shared-memory
   transfer in v1. Every non-zero handle returned to the caller must be freed
   exactly once with `gotorch_tensor_free`; double-free and use-after-free of
   an unknown handle return `GT_ERR_INVALID_HANDLE` and never crash.
4. **Error and panic model.** Every exported function returns `int32`:
   `GT_OK` (0) or a negative `GT_ERR_*` code. A process-wide last-error
   message is retrievable via `gotorch_last_error(buf, cap)` (caller-owned
   buffer, truncated safely). Each entry point wraps its body in `recover`:
   a panic becomes `GT_ERR_PANIC` with the recovered value as the message;
   panics never propagate across the ABI.
5. **Thread safety.** The handle table and last-error store are mutex-guarded.
   Concurrent calls from multiple threads are safe. Ops execute on the Pure Go
   reference backend with bounded workers; calls are synchronous. v1 exposes no
   cancellation or timeout; a call runs to completion.
6. **Untrusted-input limits.** Element counts, shape rank, and dimension values
   from C are validated before allocation: `1 <= ndim <= 32`, every dimension
   `>= 1`, element count `>= 1` and `<= GT_MAX_TENSOR_ELEMENTS` (2^28).
   Violations return `GT_ERR_SIZE_LIMIT` or `GT_ERR_INVALID_ARGUMENT` without
   allocating.
7. **ABI versioning.** `gotorch_abi_version()` returns a packed
   `major*10000 + minor*100 + patch` integer; v1 is `10000` (1.0.0). Within
   major version 1, changes are additive only (new functions/codes may be
   added; existing signatures and semantics never change). Breaking changes
   require major version 2 and a superseding ADR. The checked-in header
   `src/cabi/gotorch.h` is the stable consumer contract.
8. **Evidence requirements.** Differential correctness (C-ABI results vs the
   float64 scalar reference), handle lifecycle/error-path tests, a concurrency
   smoke test, and an end-to-end run of a C harness compiled against
   `gotorch.h` and linked to the built shared library. Recorded platform
   evidence must state the exact toolchain; Linux qualification is required
   before claiming Linux support. Windows AMD64 evidence is recorded at
   implementation time (`zig cc` toolchain). A dedicated Linux CI job
   (`cabi-export` in `.github/workflows/ci.yml`: c-shared build with gcc plus
   the same e2e harness, Linux AMD64 and ARM64) plus a WSL2 Ubuntu
   simulation (gcc 15.2.0, Go 1.27.4 linux/amd64, 2026-12-19: c-shared build,
   harness compile/link, 34/34 e2e checks, and the zero-CGO `go build ./...`
   guard all passed) provide pre-qualification evidence; official Linux
   qualification is established by the first green run of that job, and Linux
   support is not claimed until then.

## Alternatives considered

- **Process/service boundary only (ADR-0016 default):** kept as the default
  for full model/runtime workloads, but it adds serialization, startup, and
  protocol cost that is disproportionate for single tensor-op calls from a
  host application.
- **cgo in the core module:** rejected — violates the zero-CGO core contract
  and would make every core build depend on a C toolchain.
- **Struct-based or callback-rich API:** rejected — struct packing and
  callback re-entrancy are the main sources of FFI defects; a scalar-only flat
  ABI keeps the boundary auditable.
- **Exposing the compiled graph engine via C in v1:** rejected — graph
  construction/serialization surface is large; tensor-op FFI is the foundational
  slice, and IR interchange already has a documented format (ADR-0017).

## Consequences

- Python/C#/Rust/C/C++ consumers can call GoTorch float32 tensor ops through
  the shared library without Go runtime embedding or a service hop.
- The core stays zero-CGO; only the explicitly built export target needs a C
  toolchain. Consumers on platforms without a qualified cgo toolchain simply
  do not build the export.
- The handle table introduces process-global mutable state; it is contained
  behind a mutex and documented, and it makes "free exactly once" a caller
  responsibility enforced by error codes rather than crashes.
- Synchronous, non-cancellable v1 calls can run long for large tensors;
  cancellation/timeout is tracked as future work.
- Claiming Linux support requires CI evidence with gcc/clang. The
  `cabi-export` job (Linux AMD64 + ARM64) provides per-run evidence. Its
  first green run (workflow run 50551674417, 2026-12-19, commit 68ec993:
  both legs completed every step — c-shared build, e2e harness, zero-CGO
  guard) qualified Linux AMD64 and ARM64; the WSL2 Ubuntu simulation
  (gcc 15.2.0) had pre-qualified the same paths.

## Security impact

C-supplied pointers, lengths, and dimensions are untrusted input: all are
bounds-validated before allocation, copies are length-explicit, and allocation
failure is an error code, never a panic. The handle table rejects unknown and
already-freed handles. No file, network, or process access is added by the
export; the attack surface is memory safety at the FFI boundary plus the
reference compute kernels, which are already covered by the core test suite.

## Compatibility and migration

- No existing Go API, build, or test behavior changes; the tag-off stub keeps
  `go build ./...` green.
- v1 ABI is frozen per decision 7; the header file is versioned with the
  library and shipped alongside it.
- Artifact and IR interchange (ADR-0017, TASK_38–43 contracts) remain the
  durable interchange path; the C ABI complements it for live tensor calls.

## Validation evidence

Implementation evidence is recorded in `src/cabi` tests (differential vs
float64 reference, lifecycle, error paths, concurrency smoke), the C e2e
harness run (`src/cabi/testdata/e2e/main.c` against the built shared
library), and the guide section in `docs/public/guides/POLYGLOT_INTEROPERABILITY.md`. Toolchain
and platform for each recorded run are stated next to the evidence. Linux
qualification was established by the first green run of the `cabi-export`
CI job (`.github/workflows/ci.yml`): workflow run 50551674417 (2026-12-19,
commit 68ec993) completed both legs (Linux AMD64 on ubuntu-latest, Linux
ARM64 on ubuntu-24.04-arm) with every step green — c-shared build, e2e
harness, and zero-CGO guard. A WSL2 Ubuntu simulation (gcc 15.2.0,
Go 1.27.4 linux/amd64, 2026-12-19) had pre-qualified the same paths.