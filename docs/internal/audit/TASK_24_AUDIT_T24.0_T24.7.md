# Polyglot Interoperability Audit — T24.0 to T24.7

> **Status:** Consolidated audit evidence for T24.0–T24.7.
> **Reviewed:** 9 December 2026
> **Branch and baseline:** main, commit 5b45e593d8d079ead5b92bfccfd89b989aba20ab
> **Scope:** language responsibility policy, artifact interchange, Go adapter protocol, external Python exporter, optional Rust worker, ownership/security boundaries, conformance tests, parity, benchmarks, and platform qualification.

## 1. Executive summary

GoTorch keeps its required framework, tensor semantics, model lifecycle, inference runtime, scheduling, memory management, workflow/RAG orchestration, and distributed control in Go. Python is an optional external producer and training/export toolchain. Rust is an optional process-isolated compute adapter for a measured rank-2 matrix-multiplication subset. Pure Go remains the required correctness and fallback path.

The implementation exists for the declared subsets. It does not provide drop-in PyTorch API compatibility, arbitrary Python package interoperability, a Rust rewrite of GoTorch, general Rust acceleration, in-process FFI, or zero-copy shared-memory transport.

This document consolidates evidence that was previously referenced as eight separate audit files that were not present in the repository.

## 2. T24.0 — Existing interoperability and boundary audit

The implementation reuses the existing model interoperability, registry, compute backend, extension, gateway, credential, and worker boundaries. The main source areas are:

- [interop](../../../src/interop/)
- [registry](../../../src/registry/)
- [compute](../../../src/compute/)
- [extension](../../../src/extension/)
- [gateway](../../../src/gateway/)
- [adapterproto](../../../src/adapterproto/)
- [polyglot](../../../src/polyglot/)

The audit outcome is that artifact metadata belongs in the versioned registry manifest; adapter responsibility and capability policy belong in polyglot; process messages belong in adapterproto; kernel execution remains behind compute backend contracts. This avoids introducing a second model registry, a second credential authority, or a competing backend selection system.

The public architecture decision is recorded in [ADR-0016](../../public/adr/0016-polyglot-interoperability-and-optional-backend-adapters.md).

## 3. T24.1 — Language roles and compatibility policy

The policy implementation in [src/polyglot](../../../src/polyglot/) defines language identifiers, integration levels, fallback modes, language responsibility entries, advertisement validation, host requirements, negotiation, and bounded discovery.

The responsibility matrix keeps Go required for GoTorch-owned core capabilities, Python optional only for external authoring/training/export tasks, and Rust optional/experimental for declared compute operations. Negotiation rejects unsupported languages, incompatible protocol versions, missing operations, and experimental capabilities when the host disallows them. Fallback is explicit: use Pure Go when a reference path exists, or fail closed.

Relevant tests:

- TestResponsibilityMatrixIsValid
- TestResponsibilityEntryRejectsGuaranteeViolations
- TestValidateResponsibilitiesRejectsEmptyAndDuplicate
- TestNegotiateCompatible
- TestNegotiateProtocolMismatchFallsBackExplicitly
- TestNegotiateMissingOperation
- TestNegotiateExperimentalOperationGating
- TestNegotiateRejectsGoAndInvalidAdvertisements
- TestDiscoverSortsAndFlagsDuplicates

The package is a policy and negotiation boundary; it does not itself make a worker executable or qualified.

## 4. T24.2 — Versioned artifact interchange contract

The registry model manifest is the interchange contract. Schema v2 adds declared tensor schemas, operator requirements with opsets, tokenizer vocabulary metadata, and a conversion report. Schema v1 remains legacy-readable. Import persists the manifest with the published artifact so digest and provenance metadata remain available to the consumer.

Relevant implementation:

- [model_manifest.go](../../../src/registry/model_manifest.go)
- [model_manifest_interchange.go](../../../src/registry/model_manifest_interchange.go)
- [model_manifest_validate.go](../../../src/registry/model_manifest_validate.go)
- [import.go](../../../src/registry/import.go)
- [import_remote.go](../../../src/registry/import_remote.go)

Relevant evidence tests:

- TestModelManifestValidateAndRoundTrip
- TestModelManifestRejectsUnknownField
- TestModelManifestRejectsMissingMandatoryFields
- TestConformanceArtifactValidationCases
- TestConformanceLegacyManifestVersion
- TestPythonFixtureManifestValidatesAndReportsConversionLoss
- TestPythonFixtureImportsThroughRegistry

Format names do not imply complete compatibility. The manifest is evaluated against the declared runtime capability and the exact format/operator/dtype/architecture subset.

## 5. T24.3 — Adapter and worker protocol

The Go-side protocol implementation in [src/adapterproto](../../../src/adapterproto/) provides protocol version 1, an authenticated handshake, polyglot capability negotiation, typed operation calls, bounded framing, chunked payload assembly, SHA-256 payload verification, explicit tensor metadata, deadlines, cancellation, bounded concurrent calls, idempotency for completed requests, structured errors, and graceful shutdown.

Authentication is injected by the application. A server with no authenticator rejects handshakes. The protocol does not create a separate credential store.

Relevant tests:

- TestCallExecutesDeclaredOperation
- TestCallIdempotentReplayDoesNotReexecute
- TestCallUnauthorizedCredentialRejected
- TestCallNilAuthenticatorRejectsHandshake
- TestCallNegotiationIncompatible
- TestCallCancellationReachesHandler
- TestCallTimeout
- TestCallOversizedPayloadRejectedLocally
- TestCallChunkedLargePayload
- TestCacheIsolationAcrossIdentitiesAndTenants
- TestPendingCallLimitRejectsOverflow
- TestCredentialNotEchoedInAuthError
- TestCloseIsGracefulAndIdempotent
- TestFrameRoundTripAndHeaderLimit
- TestAssemblerEnforcesOrderTotalAndDigest
- TestTensorMetaValidation
- TestEncodeDecodeTensorsRejectsCorruption

Version 1 carries contiguous row-major tensor payloads. Strided tensors and unsupported host endianness are rejected rather than silently reinterpreted.

## 6. T24.4 — Python research, training, and export workflow

The optional producer workflow is in [tools/polyglot-python-export](../../../tools/polyglot-python-export/). Its pinned fixture-generation environment is:

| Component | Pin |
| --- | --- |
| CPython | 3.14.5 |
| PyTorch | 2.12.0 CPU wheel |
| Safetensors | 0.7.0 |
| NumPy | 2.4.6 |

The checked-in fixture under [polyglot-python testdata](../../../src/registry/testdata/polyglot-python/) contains a small synthetic tensor artifact, tokenizer JSON, and a schema-v2 manifest. The fixture is intentionally synthetic: it validates deterministic export, declared tensor metadata, conversion-loss reporting, import, digest verification, resolution, and exact float32 fixture values. It is not a real pretrained model and does not demonstrate a full training run.

The Go consumer tests do not invoke Python or deserialize pickle:

- TestPythonFixtureTokenizerUsesCanonicalLF
- TestPythonFixtureManifestValidatesAndReportsConversionLoss
- TestPythonFixtureWeightsMatchDeclaredSchemasNumerically
- TestPythonFixtureResolvesAndRejectsUnsupportedMutations
- TestPythonFixtureImportsThroughRegistry

The exporter and its dependencies are optional tooling. Ordinary Go builds and tests consume the committed fixture as data.

## 7. T24.5 — Optional Rust compute worker

The optional worker at [tools/rust-adapter-worker](../../../tools/rust-adapter-worker/) is a standard-library-only Rust process that speaks adapter protocol version 1. Its declared execution subset is contiguous row-major rank-2 float32 and float64 matrix multiplication. The Go compute layer exposes a remote-process backend and uses the configured Pure Go fallback when the worker is absent, incompatible, unreachable, or fails.

The reference benchmark is from Windows AMD64 with an AMD Ryzen 5 5600G, Go 1.27.4, and rustc/cargo 1.100.1. It includes loopback framing, transfer, and digest verification rather than comparing only isolated kernel time:

| Matrix size | Pure Go reference | Rust worker | Interpretation |
| --- | ---: | ---: | --- |
| n=128 | about 1.33 ms/op | about 1.4–1.7 ms/op | Transfer and protocol overhead make the remote path slower. |
| n=256 | about 9.8–11.0 ms/op | about 8.6–9.6 ms/op | Marginal advantage; some samples overlap normal host variation. |
| n=512 | about 73–84 ms/op | about 34–46 ms/op | Approximately 2x end-to-end improvement in the recorded samples. |

The result is workload- and host-specific. It does not establish a general Rust advantage or justify dispatching every matrix operation remotely.

Relevant Go tests:

- TestRemoteBackendMatMulDifferential
- TestRemoteBackendMatMulF64Differential
- TestRemoteBackendFallsBackWhenWorkerAbsent
- TestRemoteBackendFallsBackWhenWorkerFails
- TestRemoteBackendRustWorkerDifferential (opt-in through GOTORCH_RUST_ADAPTER_BIN)
- TestRemoteBackendSupportsOnlyDeclaredSubset

The Rust crate contains unit tests for its local helpers and kernels. The optional Rust differential test is not part of the default Go CI run unless the worker binary is supplied through its environment variable. The measured worker evidence is Windows AMD64 only; Linux and ARM64 worker builds/runs are not claimed.

The worker itself listens on plain TCP and uses a shared-secret handshake. It does not implement TLS in the Rust process. Deployments must place a TLS-terminating proxy or tunnel in front of the worker before using it across an untrusted network, and keep the proxy-to-worker plaintext connection on a trusted local host or network. A token handshake alone does not encrypt tensor payloads.

## 8. T24.6 — Ownership, memory, and security boundaries

The implementation documents and tests explicit copies at producer, registry, protocol, and backend boundaries. It does not claim zero-copy or shared-memory operation.

Security and lifecycle controls include:

- Manifest, artifact, tensor, frame, chunk, pending-call, and concurrency limits before unbounded allocation.
- Path containment, digest verification, explicit schema validation, and rejection of malformed or unsupported tensor metadata.
- Authenticated worker identity supplied by the application authenticator; nil authentication fails closed.
- Tenant and correlation metadata propagated for attribution, not as authorization.
- Idempotency cache scope bound to authenticated identity and tenant.
- Cancellation and connection failure release pending calls and handler state.
- Credentials, tensor payloads, and sensitive values are not echoed into protocol error messages.

Relevant evidence is covered by the adapterproto authentication, limit, tenant-isolation, digest, cancellation, and credential-redaction tests listed above, plus TestRemoteBackendFallsBackWhenWorkerFails and the registry import/verification tests.

## 9. T24.7 — Conformance, parity, performance, and platform qualification

The conformance path exercises artifact validation, runtime capability resolution, worker negotiation, protocol calls, and backend execution. It includes differential comparison against the Pure Go reference and benchmarks that separate handshake, payload size, concurrency, and end-to-end costs.

Relevant tests and benchmarks:

- TestConformanceArtifactValidationCases
- TestConformanceArtifactMatchesSafetensorsContent
- TestConformanceLegacyManifestVersion
- TestConformanceNegotiationCases
- TestConformanceEndToEndChain
- TestConformanceCancellationReleasesCall
- TestConformancePerfEvidence
- BenchmarkConformanceEchoSmall
- BenchmarkConformanceEchoLarge
- BenchmarkConformanceHandshake
- BenchmarkConformanceConcurrentEcho
- TestRemoteBackendMatMulDifferential
- TestRemoteBackendMatMulF64Differential

[Go CI run #320](https://github.com/adhitiad/gotorch/actions/runs/48252706204) passed the native Go verification matrix on Windows AMD64, Linux AMD64, and Linux ARM64. This verifies the default Go core and its test suite on those targets. It does not run the Python exporter or qualify the optional Rust binary on every platform.

## 10. Compatibility limits and conclusion

1. Go owns the required runtime and Pure Go remains the correctness/fallback path.
2. Python is an optional external producer. The checked-in fixture is synthetic, not a pretrained-model benchmark or a full training pipeline.
3. Rust is an optional process worker for rank-2 float32/float64 matmul, not a general backend for all operations.
4. The optional Rust worker's recorded benchmark/build evidence is Windows AMD64 only. Its process listener is plain TCP unless a TLS-terminating proxy or tunnel is placed in front of it.
5. The protocol is version 1 and carries contiguous tensors only. Unsupported layouts, operations, protocol versions, and payloads fail explicitly.
6. There is no PyTorch Python API compatibility, Python pickle loader, embedded Python runtime, general Rust FFI, or zero-copy interop path.

The consolidated audit substantiates the declared interoperability subsets and corrects the missing audit references. It does not expand their compatibility scope.