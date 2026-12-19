# Polyglot interoperability and optional backend adapters

GoTorch is a Go-native framework. External languages may supply inputs or
optional adapters, but they never replace the Go-owned runtime, and the
supported local path never requires Python or Rust to be installed. This
guide states that policy as a versioned, machine-checkable contract in
`src/polyglot` (`ContractVersion = 1`).

## Responsibility matrix

Each capability area assigns one role per language. The shipped matrix is
available as data via `polyglot.Responsibilities()` and validated by
`polyglot.ValidateResponsibilities`.

| Area | Go core | Python tooling | Rust adapter |
| --- | --- | --- | --- |
| Tensor semantics | Required — owns semantics | Unsupported | Unsupported |
| Model loading and inference | Required — owns lifecycle | Unsupported (no subprocess/interpreter) | Unsupported |
| Memory, scheduling, orchestration | Required | Unsupported | Unsupported |
| Distributed control | Required — owns trust boundary | Unsupported | Unsupported |
| Dataset preparation | Required | Optional (external preparation) | Unsupported |
| Training and fine-tuning | Required | Optional (external export only) | Unsupported |
| Artifact conversion and export | Required — validates/imports | Optional (external producer) | Unsupported |
| Compute kernels | Required — Pure Go reference | Unsupported | Experimental (bounded, benchmark-qualified subset only) |
| Adapter protocol and transport | Required — host side | Unsupported | Experimental (worker side) |
| Agent and RAG orchestration | Required | Unsupported | Unsupported |

The matrix enforces three invariants on every entry: the Go role is never
`unsupported`, the Python role is never `required`, and the Rust role is
never `required`. A matrix that violates them fails validation instead of
being silently accepted.

## Integration levels

An integration level states how much the supported core depends on an
integration; it is a different axis from support maturity.

- **Required** — the supported path does not work without it. Only the Go
  core may be required.
- **Optional** — useful when present, never needed for core behavior.
- **Experimental** — contract exists but may change; do not build stable
  assumptions on it.
- **Unsupported** — deliberately rejected, with an explicit failure.

## Adapter discovery and negotiation

External adapters advertise themselves with a `polyglot.Advertisement`:
adapter identity, language (`python` or `rust`), protocol version,
implementation version, and declared operations with their levels.
Advertisements are untrusted input and are fully validated before use.

The host states `polyglot.HostRequirements`: the protocol versions it
supports (a non-empty, sorted list — an empty list is a configuration
error, not "accept everything"), the operations it requires, whether
experimental operations may satisfy them, and the fallback mode. Host
requirements are local trusted configuration; invalid requirements are
returned as errors.

`polyglot.Negotiate` then returns a `NegotiationResult` — a struct, never
an error, for any advertisement problem:

- Compatible results carry the agreed protocol version and no reasons.
- Incompatible results carry closed-set reason codes
  (`invalid-advertisement`, `unsupported-language`,
  `protocol-version-mismatch`, `missing-operation`,
  `experimental-operation-not-allowed`), details naming the offending
  operations, no protocol version, and the host-declared fallback.
- A `go` advertisement is incompatible by definition: the Go core path is
  not negotiated as an external adapter.

`polyglot.Discover` assesses a whole advertisement source against one set
of host requirements. Each advertisement is judged independently, only
the first occurrence of a duplicated adapter identity is judged normally,
results are sorted by adapter identity, and a source that exceeds the
advertisement bound fails the whole discovery instead of returning a
partial assessment.

## Fallback

Every result carries an explicit fallback mode:

- `pure_go` — the host proceeds with the Pure Go reference kernel. This is
  the correct choice only where a Pure Go reference exists for the
  operation, which is every operation supported by the CPU path.
- `fail_closed` — the operation is unavailable and requests for it fail
  with an explicit error.

There is no silent downgrade: a caller that ignores the fallback field is
ignoring a stated part of the contract.

## Go-only guarantee

The default Go build, the test suite, and supported local CPU inference
require no Python interpreter, no Rust toolchain, and no other foreign
runtime. `src/polyglot` itself depends only on `src/errs` and the Go
standard library, so registry, gateway, and fleet code can consume this
policy without import cycles. Optional external workflows (dataset
preparation, training, export, and any future compute worker) are
separately installed, separately versioned, and separately reported;
their absence changes nothing in the default build.

## Opt-in flat C ABI export (ADR-0024, surface v2 per ADR-0025)

As a bounded exception to the process-boundaries-first rule, GoTorch ships an
opt-in flat C ABI so host applications written in C, C++, Python (ctypes/cffi),
C# (P/Invoke), Rust, and other FFI consumers can call GoTorch tensor
operations and compiled graphs in-process without a service hop. ADR-0016
process boundaries remain the default for full model/runtime workloads; the
C ABI is for live numeric kernel calls and graph execution.

Build (requires a cgo C toolchain; the GoTorch core itself stays zero-CGO and
the default `go build ./...` never needs one):

```
go build -tags gotorch_cabi -buildmode=c-shared -o gotorch_cabi ./cmd/gotorch-cabi
```

The stable consumer contract is the checked-in header `src/cabi/gotorch.h`;
all logic lives in the pure-Go `src/cabi` package behind a thin `//export`
shim. Version 2 surface (packed ABI version `20000`, additive-only within
major 2; v1 was never released and is superseded by v2 at first ship):

- Tensor lifecycle: `gotorch_tensor_from_f32`/`_f64` (copy from caller
  buffer with explicit dims), `gotorch_tensor_to_f32`/`_f64`,
  `gotorch_tensor_free`, plus dtype-agnostic `gotorch_tensor_ndim`/`_shape`/
  `_size` queries. Handles are opaque `uint64`; `0` means failure.
- Elementwise ops in float32 and float64 variants (results are new handles):
  `gotorch_add_f32`/`_f64`, `sub`, `mul`, `div` (IEEE-754 division
  semantics), `relu`, `sigmoid`, `tanh`, and rank-2 `matmul`. Binary ops
  follow the compute broadcast contract (right-aligned shapes, every
  dimension equal or one of them 1; the output is the broadcast result).
  All execute on the Pure Go reference backend.
- Graphs: `gotorch_graph_new`, `gotorch_graph_add_value` (dtype code +
  dims), `gotorch_graph_add_node` (closed `GT_OP_*` set: add/sub/mul/div/
  matmul/relu/sigmoid/tanh/exp/log/sqrt/sum/mean plus the `GT_OP_OUTPUT`
  marker), `gotorch_graph_execute` (binds caller tensor handles to graph
  inputs — dtype/shape must match the declaration — and returns each
  requested output as a new tensor handle), and `gotorch_graph_free`. The
  first execute compiles the graph once (plan + executor cached per graph
  handle); mutations invalidate the cache; executes on one graph handle are
  serialized internally while distinct graphs may execute concurrently. v2
  compiles at `MaxWorkers=1` without memory-plan slot reuse (documented
  performance follow-ups).
- Errors: every entry returns `GT_OK`/negative `GT_ERR_*` codes (including
  `GT_ERR_DTYPE_MISMATCH`); `gotorch_last_error` copies the process-wide
  last message into a caller-owned buffer. A Go panic never crosses the ABI
  (it becomes `GT_ERR_PANIC`).

Guarantees (ADR-0024 decisions 3–6, extended by ADR-0025): the caller owns
every buffer and every handle it receives — free each non-zero handle
exactly once (graph values are freed with their graph and reject direct
free); double-free and use-after-free return `GT_ERR_INVALID_HANDLE` without
crashing. All data is copied across the boundary (no aliasing, no shared
memory); execute borrows input tensors for the duration of the synchronous
call and closes intermediate produced tensors internally after extraction.
The handle table and error store are mutex-guarded and safe for concurrent
calls; calls are synchronous with no cancellation. C-supplied counts, ranks,
dimensions, array counts, and names are untrusted and bounds-validated
before any allocation (`GT_MAX_TENSOR_ELEMENTS` = 2^28, rank ≤ 32,
`GT_MAX_GRAPH_NODES`/`GT_MAX_GRAPH_VALUES`, `GT_MAX_GRAPH_NAME_BYTES` =
1024).

Not in v2 (explicit boundaries): dtypes other than float32/float64 (no
float16/bfloat16/integer), matmul broadcasting, graph constants or node
attributes, `MaxWorkers>1` or slot-reuse graph execution, cancellation/
timeouts, and GPU-backed kernels. IR interchange keeps using the ADR-0017
serialized format.

Recorded evidence: differential Go tests (`src/cabi` — f32/f64 elementwise
and matmul against float64 scalar references, broadcast shape rules, graph
construction/execution/cache/mutation/error paths, concurrency smoke), and an
end-to-end C harness (`src/cabi/testdata/e2e/main.c`, 63 checks covering
numerics against hand-computed references, f64, broadcasting, graphs, and
every error path) run on Windows AMD64 (2026-12-19) with the DLL built by
`go build -tags gotorch_cabi -buildmode=c-shared` under the `zig cc`
toolchain and linked directly against the DLL. Linux pre-qualification
evidence (WSL2 Ubuntu simulation, 2026-12-19): the c-shared build, harness
compile/link, the same 63-check e2e, and a zero-CGO `go build ./...` guard
all passed under gcc 15.2.0 and Go 1.27.4 linux/amd64. A dedicated CI job
(`cabi-export`, Linux AMD64 + ARM64, gcc) in `.github/workflows/ci.yml`
provides per-run qualification; its first green run (workflow run
50551674417, 2026-12-19, commit 68ec993) completed both legs with every
step green — official Linux AMD64/ARM64 qualification is thereby claimed.

## Boundaries of this contract

The versioned artifact interchange profile that producers export is the
registry model manifest (schema version 2, including tensor schemas,
operator requirements with opsets, tokenizer interchange metadata, and
the producer conversion report); see the
[model registry guide](MODEL_REGISTRY.md). A format name alone never
implies compatibility: support is declared per format subset, operator,
dtype, and architecture, and unsupported combinations fail explicitly.

The policy package defines policy, not machinery. The wire protocol for
optional compute workers is `src/adapterproto` (protocol version 1):
length-framed messages with a closed header, an authenticated handshake
that exchanges the polyglot advertisement above, negotiated operation
calls with explicit deadlines, cancellation frames, chunked payloads
with digest verification, bounded concurrency, an idempotency cache keyed
by request ID for completed calls, structured error codes, and a graceful
shutdown exchange. Authentication is a callback supplied by the
application, so deployments bind the protocol to the existing gateway or
fleet credential checks instead of a second token store; a server without
an authenticator rejects every handshake. Version 1 carries contiguous
row-major tensors only; strided tensors are rejected explicitly. The optional
Rust worker currently listens on plain TCP and does not implement TLS itself.
Its shared-secret handshake authenticates a peer but does not encrypt tensor
payloads; deployment over an untrusted network requires a TLS-terminating
proxy or tunnel in front of the worker. Keep the proxy-to-worker plaintext
connection on a trusted local host or network.

No adapter, worker, or operation is qualified by declaring support here:
qualification requires conformance tests, differential parity against the
Pure Go reference, and end-to-end cost evidence for the specific
versioned combination. Registering a remote worker as a compute backend
is a separate step from speaking this protocol.

## Ownership, memory, and security boundaries

Every boundary crossing is a copy with an explicit owner; no zero-copy
or shared-memory semantics are assumed anywhere in this stack:

- **Artifacts**: the producer owns its files until registry import
  copies them into staging/CAS and verifies digests; afterwards the
  registry copy is authoritative and the published
  `registry-manifest.json` preserves provenance. Manifest values are
  cloned deeply at every API boundary (`Clone` copies slices, shapes,
  maps, and the conversion report).
- **Wire payloads**: the client copies tensor bytes out of caller
  storage at encode time; the server reassembles chunks into its own
  buffer and handler inputs are owned by the server for the call
  duration; results are copied into the result blob and then into the
  caller's output storage by the backend. Tensor data on the wire is
  little-endian contiguous (protocol version 1); alignment is never
  assumed (decoders use unaligned reads), and big-endian hosts are
  rejected by the remote backend into fallback.
- **Bounds before allocation**: manifest size and field limits,
  registry import file/byte limits, frame header and payload limits,
  chunk/total payload limits, tensor count/rank/dimension limits,
  pending-call and concurrency limits, handshake/call durations, and
  the idempotency cache's entry/byte caps are all enforced before the
  corresponding allocation or execution. Malformed, oversized,
  stale, or unauthorized messages fail closed with structured errors.
- **Identity, tenant, audit**: worker authentication is the
  handshake credential checked by the application's authenticator
  callback (gateway/fleet credential systems remain the source of
  truth; a nil authenticator rejects everything). Tenant and
  correlation identifiers propagate from the caller's observability
  context for attribution only — they never grant authorization, and
  the idempotency cache is scoped by authenticated identity plus
  tenant so one principal's completed result is never served to
  another. Credentials and tensor payloads are never logged or echoed
  in errors; handler error text is replaced with a generic message.
  Cancellation and connection loss cancel in-flight handlers and
  release pending state without cross-request or cross-tenant
  exposure.

## Optional Rust compute worker

`tools/rust-adapter-worker/` contains a process-isolated Rust worker
(standard library only, no FFI) speaking protocol version 1 for exactly
one bounded operation family: contiguous rank-2 float32 and float64 matmul. The recorded end-to-end performance measurement is for float32; float64 has differential evidence only. On the recorded host
(Windows AMD64, AMD Ryzen 5 5600G, Go 1.27.4, rustc 1.100.1) its
end-to-end latency through loopback TCP — framing, chunked transfer,
and digest verification included — was roughly 34–46 ms/op at n=512
versus 73–84 ms/op for the direct Pure Go reference across repeated
samples (about 2x); at n=256 it was only marginally faster (about
9 ms/op versus about 10 ms/op), and at n=128 it was slower (about
1.5 ms vs 1.3 ms) because transfer overhead dominates. The subset is
therefore kept only where the measured workload benefits; small calls
stay on the local path.

On the Go side, `compute.RemoteBackend` (kind `BackendRemoteProcess`)
delegates that subset over the protocol and falls back to a configured
backend — typically the Pure Go reference — whenever the worker is
absent, unreachable, incompatible, or fails a call. Differential tests
compare its output against the reference under the documented matmul
tolerances. The default registry never selects the remote backend
implicitly, builds without the worker are unaffected, and results stay
correct with the worker disabled. Any in-process FFI variant would be a
separate, opt-in experiment requiring its own portability and ABI
review; it is not part of this contract.

## Compatibility matrices

Support is published per exact combination, never by format or language
label alone:

| Surface | Version / pin | Go consumption subset | Status |
| --- | --- | --- | --- |
| Python producer (`tools/polyglot-python-export`) | CPython 3.14.5, PyTorch 2.12.0, safetensors 0.7.0, NumPy 2.4.6 | Registry manifest schema 2 validate/resolve/import; Safetensors float32 contiguous read | Fixture `experimental`; workflow reference, regenerated byte-identically under the pin |
| Registry manifest | Schema 2 current, schema 1 legacy-readable | Closed-field parse, digest verification, operator/opset resolution | Current |
| Safetensors / ONNX / GGUF / native / HF metadata | Declared subsets in the model interoperability guide | Bounded readers and closed operator/dtype registries | Per-subset; anything outside the matrices fails explicitly |
| Checkpoint pickle (`.pt`, `.pth`, `.bin`, `.pkl`, …) | — | Never deserialized by the core | Unsupported; external trusted conversion only |
| Adapter protocol (`src/adapterproto`) | Wire version 1 | Contiguous little-endian tensor payloads; handler-defined operations | Experimental |
| Remote compute backend | `tensor.matmul.f32` / `tensor.matmul.f64` | Pure Go fallback whenever the worker is absent, incompatible, or failing | Qualified only where measured (see Rust section) |
| Rust worker | rustc 1.100.1, crate 0.1.0, std-only | Matmul float32/float64 rank-2; Windows AMD64 (f32 benchmark-measured, f64 differential-verified) | Experimental; other platforms not yet built or measured |

Platforms: the Go module toolchain (see `go.mod`) is verified by
cross-building for Windows AMD64, Linux AMD64, and Linux ARM64 with
`CGO_ENABLED=0`, and by native execution on Windows AMD64 on the
reference host; native Linux execution evidence is the CI gate. The
Rust worker's narrower platform support above is intentional until a
measured build exists for other targets.

## Python-produced artifacts

The reference external workflow lives in
`tools/polyglot-python-export/`: a pinned Python toolchain (CPython
3.14.5, PyTorch 2.12.0, safetensors 0.7.0, NumPy 2.4.6) produces a small fixture
artifact — Safetensors weights, a tokenizer file, and a schema-version-2
registry manifest whose conversion report lists dropped producer state
before activation. The checked-in fixture under
`src/registry/testdata/polyglot-python/` is consumed by ordinary Go
tests: manifest parsing and resolution, registry import with digest
verification, and exact float32 parity through the bounded Safetensors
reader. No Python interpreter, subprocess, or pickle deserialization is
involved on the Go side at any point, and the exporter is never invoked
by Go builds or tests; regenerating the fixture is an optional,
separately pinned step.
