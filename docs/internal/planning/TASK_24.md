# TASK 24 — Polyglot Interoperability & Optional Backend Adapter Contracts

> **Status:** Complete (T24.0–T24.7 selesai; audit evidence dikonsolidasikan di [TASK_24_AUDIT_T24.0_T24.7.md](../audit/TASK_24_AUDIT_T24.0_T24.7.md))
> **Target branch:** main
> **Target implementation phase:** P28
> **Dependencies:** TASK_11 interoperability and compatibility policy; TASK_14 model runtime; TASK_15 memory/residency; TASK_17 gateway and worker protocol; TASK_19 artifact registry; TASK_20 serving benchmarks/scheduling; TASK_23 worker lifecycle; existing `src/interop`, compute backend, accelerator and extension contracts.

## 1. Objective

Define a language-neutral interoperability layer that lets GoTorch consume artifacts produced by Python-based research/training workflows and optionally delegate selected compute workloads to Rust adapters, while keeping the first-party framework, runtime and Pure Go correctness path fully usable without either language.

This workstream makes language boundaries explicit. It is not a plan to rewrite GoTorch in Python/Rust, wrap an external runtime as the core, or provide drop-in compatibility with PyTorch or another framework.

## 2. Scope and non-goals

- Go remains the implementation language for GoTorch-owned tensor semantics, model loading, inference lifecycle, memory management, scheduling, agent/RAG orchestration and distributed control.
- Pure Go remains the correctness reference and portable fallback for every supported core operation.
- Python is an optional external authoring/tooling ecosystem for research, training, fine-tuning, dataset preparation, conversion and artifact export. The Go core must not embed Python, load Python object serialization, or require Python subprocesses to execute supported local inference.
- Rust may provide an optional, explicitly registered compute adapter or isolated worker for a measured subset of operations. A Rust toolchain, runtime, shared library or worker must never be required for the default core build or the Pure Go CPU path.
- Prefer validated, versioned artifact and process-protocol boundaries. In-process FFI/shared-memory paths require a separate review and reproducible evidence that their benefit exceeds their portability, safety and maintenance costs.
- Reuse the existing model interoperability, artifact registry, compute backend, extension, gateway and worker lifecycle contracts. Do not create a competing plugin or model registry system.
- Support claims are limited to explicit format, operator, dtype, architecture, backend, runtime and platform combinations.
- This workstream does not promise support for every Python package, model exporter, Rust backend, accelerator, model architecture or serialization format.

## 3. Work breakdown

### T24.0 — Existing interoperability and boundary audit

- [x] Inventory current `src/interop`, model descriptors, tokenizer/quantization metadata, registry manifests, backend registration, accelerator capability and distributed worker contracts.
- [x] Map existing artifact formats and identify which fields are preserved, transformed, validated or unsupported on import/export.
- [x] Identify overlap with TASK_11, TASK_14, TASK_15, TASK_17, TASK_19 and TASK_23 before proposing new abstractions. (Bukti: `docs/internal/audit/TASK_24_AUDIT_T24.0_T24.7.md`.)

**Acceptance:** a written contract map identifies reuse points, missing semantics and unsupported paths; no duplicate registry, protocol or backend abstraction is introduced without a documented reason.

### T24.1 — Language roles and compatibility policy

- [x] Define a versioned responsibility matrix for Go core, external Python tooling and optional Rust compute adapters.
- [x] Specify required, optional, experimental and unsupported integration levels separately.
- [x] Define adapter discovery, capability negotiation, version compatibility and explicit fallback behavior.
- [x] Verify the default GoTorch build, tests and local CPU inference do not require Python or Rust to be installed. (Bukti: `docs/internal/audit/TASK_24_AUDIT_T24.0_T24.7.md` — paket leaf `src/polyglot` `ContractVersion=1`, `CGO_ENABLED=0` + cross-build 3 platform, suite penuh lulus, dependensi modul tanpa Python/Rust.)

**Acceptance:** language roles and compatibility guarantees are unambiguous; a clean Go-only environment can build and run the supported local path.

### T24.2 — Versioned artifact interchange contract

- [x] Define the canonical model/artifact descriptor fields needed across producers and consumers: architecture, tensor names/shapes/dtypes/layouts, tokenizer and special tokens, quantization, adapters, operator requirements, provenance, license and source revision.
- [x] Reuse declared profiles for formats already owned by TASK_11/TASK_14/TASK_19 (including the supported subsets of ONNX, Safetensors and GGUF); do not imply that a format name alone guarantees complete compatibility.
- [x] Define validation, required/optional metadata, unknown-field handling, conversion reports and deterministic failure behavior.
- [x] Preserve artifact immutability, digest verification and provenance through registry import and publication. (Bukti: `docs/internal/audit/TASK_24_AUDIT_T24.0_T24.7.md` — `registry.ModelManifest` skema 2 aditif dengan legacy v1 tetap terbaca, resolusi opset gagal-tertutup untuk field baru, dan impor lokal/remote kini mempersist `registry-manifest.json` yang ditunjuk `Entry.Manifest`.)

**Acceptance:** a producer can export a versioned artifact that GoTorch validates and resolves without executing producer-language code; unsupported metadata or operators fail explicitly.

### T24.3 — Adapter and worker protocol

- [x] Define a versioned, typed protocol for optional external compute workers, including handshake, operation IDs, tensor metadata, payload framing and capability advertisements.
- [x] Define deadlines, cancellation, streaming/chunk behavior, idempotency, bounded retries, structured errors and graceful shutdown.
- [x] Bind remote adapter use to authenticated worker identity and the existing gateway/fleet trust boundaries.
- [x] Reject incompatible protocol versions, unsupported operations, oversized payloads and stale or unauthorized worker messages. (Bukti: `docs/internal/audit/TASK_24_AUDIT_T24.0_T24.7.md` — paket `src/adapterproto` protokol v1: handshake terautentikasi + negosiasi `polyglot`, payload terchunk terverifikasi digest, cache idempotensi (operasi, requestID), retry transport berbatas, error terstruktur berkode tertutup, shutdown teratur; authentikator nil menolak semua handshake dan test mengikat callback ke `gateway.StaticTokenAuthenticator`.)

**Acceptance:** a local test worker can negotiate capabilities and execute a declared operation through a bounded protocol without exposing arbitrary command execution or weakening the local fast path.

### T24.4 — Python research, training and export workflow

- [x] Document a reference external workflow for dataset preparation, training/fine-tuning, conversion and export using a declared artifact profile.
- [x] Provide small, licensed fixtures produced by a pinned Python toolchain for import, metadata and numerical parity tests.
- [x] Verify GoTorch validates exported artifacts and reports conversion losses or unsupported features before activation.
- [x] Keep Python environment setup and optional workflow tests outside the required Go core test/build path. (Bukti: `docs/internal/audit/TASK_24_AUDIT_T24.0_T24.7.md` — exporter ter-pin CPython 3.14.5/PyTorch 2.12.0/safetensors 0.7.0/NumPy 2.4.6 di `tools/polyglot-python-export`, fixture MIT di-check-in ke `src/registry/testdata/polyglot-python`, regenerasi byte-identik, konsumsi Go terbukti tanpa Python pada PATH.)

**Acceptance:** a reproducible Python-produced artifact can be validated and consumed by the declared GoTorch subset; no Python runtime or Python object deserialization is needed at GoTorch inference time.

### T24.5 — Optional Rust compute adapter

- [x] Define the adapter contract against the existing compute/backend and worker capability model before selecting a Rust implementation or crate.
- [x] Select one bounded operation subset only where a benchmark identifies a material bottleneck and the Rust implementation demonstrates a measurable end-to-end benefit.
- [x] Provide a process-isolated reference worker first, with explicit setup, version, resource and failure behavior.
- [x] Preserve differential tests against Pure Go and make adapter absence, crash or incompatibility fall back safely where semantics permit.
- [x] Keep any in-process FFI experiment separate, opt-in and subject to a dedicated portability, safety and ABI review. (Bukti: `docs/internal/audit/TASK_24_AUDIT_T24.0_T24.7.md` — kontrak `compute.RemoteBackend` kind `BackendRemoteProcess` sebelum Rust dipilih; subset tunggal matmul f32 rank-2 dengan manfaat end-to-end sekitar 2x pada n=512 pada host yang tercatat; remote lebih lambat pada n=128 dan hanya marginal pada n=256; worker Rust std-only proses-terpisah di `tools/rust-adapter-worker`; differential + fallback teruji; FFI tidak dikerjakan sama sekali.)

**Acceptance:** the optional worker improves a documented workload after serialization/transfer/startup costs are included; Go-only builds and Pure Go results remain correct when the worker is absent or disabled.

### T24.6 — Data ownership, memory and security boundaries

- [x] Specify tensor payload ownership, mutability, dtype, layout, alignment, byte order, lifetime and copy/borrow rules across process boundaries.
- [x] Bound artifact size, tensor count, rank, dimensions, payload chunks, queues, worker concurrency, memory reservations and execution time.
- [x] Treat artifact metadata, worker messages and external outputs as untrusted; validate before allocation or execution.
- [x] Define credential scope, tenant identity propagation, redaction and audit behavior for external adapters.
- [x] Do not assume zero-copy or shared-memory semantics; measure and document copies and mapped/resident memory separately. (Bukti: `docs/internal/audit/TASK_24_AUDIT_T24.0_T24.7.md` — kepemilikan copy eksplisit di setiap batas, wire little-endian contiguous v1 dengan guard host di backend remote, propagasi tenant/correlation dari observability sebagai atribusi bukan izin, kunci cache idempotensi terikat (identitas, tenant, operasi, requestID) menutup kebocoran lintas-principal, batas pending client baru, kredensial tidak pernah ter-echo di error.)

**Acceptance:** malformed, oversized, stale or unauthorized inputs fail closed; cancellation and worker failure release all owned resources without cross-request or cross-tenant data exposure.

### T24.7 — Conformance, parity and performance qualification

- [x] Build a conformance suite for artifact validation, capability negotiation, error semantics, cancellation, ownership and version compatibility.
- [x] Compare supported adapter outputs against Pure Go references with operation-specific absolute/relative tolerances and determinism expectations.
- [x] Benchmark cold start, serialization, data transfer, queueing, execution and end-to-end latency separately; report throughput, percentiles, allocations and memory.
- [x] Verify the core Go-only path on Windows AMD64, Linux AMD64 and Linux ARM64; publish narrower adapter platform support when necessary.
- [x] Publish tested producer/exporter, artifact, adapter, protocol and runtime compatibility matrices. (Bukti: `docs/internal/audit/TASK_24_AUDIT_T24.0_T24.7.md` — suite `src/polyglot/conformance_*_test.go` satu pintu artefak→registry→negosiasi→protokol→backend, benchmark terpisah dengan `-benchmem` + pengukuran persentil/cold-start opt-in, cross-build tiga platform, matriks terbit di guide polyglot dengan dukungan Rust yang lebih sempit dinyatakan eksplisit.)

**Acceptance:** each interoperability claim has reproducible conformance, numerical, security and performance evidence; no adapter is promoted based only on successful compilation or a capability declaration.

## 4. Dependency and sequencing rules

P28 formalizes boundaries used by earlier runtime phases; it does not block the Go-only implementation of P18–P27. The artifact contract depends on TASK_11/TASK_14/TASK_19, memory ownership on TASK_15, process serving on TASK_17, benchmark methodology on TASK_20, and remote worker lifecycle on TASK_23. Adapter implementation must wait for the corresponding contracts to stabilize.

Python export fixtures may be developed independently as optional test inputs. A Rust worker prototype may be explored independently, but it must remain experimental until the measured workload and Pure Go differential path are established.

## 5. Definition of Done

- [x] Go, Python-tooling and Rust-adapter responsibilities are documented with explicit support levels.
- [x] Versioned artifact and adapter protocol contracts reuse existing GoTorch ownership boundaries.
- [x] A Python-produced artifact fixture is validated and consumed by a declared GoTorch subset without Python at inference time.
- [x] An optional Rust adapter is implemented only for a measured operation subset, or the evidence-backed decision to defer it is recorded.
- [x] Pure Go remains the correctness reference and a working fallback when optional integrations are unavailable.
- [x] Ownership, resource limits, cancellation, authentication, compatibility and failure behavior pass relevant conformance tests.
- [x] End-to-end benchmarks include all interoperability overhead and no unsupported performance claim is published.
- [x] Public documentation lists exact supported formats, operations, adapter versions and platform boundaries.

**Guardrail:** P28 is not permission to move GoTorch's core into Python/Rust or to make language interoperability a prerequisite for normal local execution. Optional adapters must remain replaceable, bounded and evidence-driven.
