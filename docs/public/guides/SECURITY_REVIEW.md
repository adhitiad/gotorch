# Security review: model and distributed boundaries

## Scope

This document describes the threat model and the checks enforced at the boundaries that consume untrusted data: model files, checkpoints, datasets, manifests, tensor serialization, graph definitions, extension descriptors, CLI/file inputs, and distributed messages. It is a guide for users and operators; maintainer evidence and findings are not published here.

GoTorch treats model files, checkpoints, datasets, graphs and remote messages as untrusted input. Local tensor operations do not open network connections. Distributed components are used only when an application explicitly wires a transport and a world membership.

## Trust boundaries

| Boundary | Untrusted input | Main risk | Enforced control |
|---|---|---|---|
| Model interoperability | ONNX, native model files, safetensors indexes, Hugging Face metadata, compatibility manifests, artifact adapter locators | Oversized allocation, malformed structure, duplicate or unknown fields, remote-fetch assumptions | Per-adapter byte/count/dimension/metadata/depth/read-time budgets, field-by-field validation, canonical clone and verify paths, local-only locators |
| Tensor serialization | Binary tensor payloads | Invalid dtype/shape, overflow, aliasing | Header validation before allocation, checked shape math, canonical decoded storage |
| Graph definitions | Nodes, values and producer links | Cycles, forged producer links, nil dereference | Identity and registration checks, acyclic DFS, bounded validation |
| Distributed wire | Encoded messages from peers | Truncated fields, huge declared payload, unknown message types | Bounded chunk reads, payload limit before allocation, strict trailing-byte rejection |
| Membership and collectives | Registration, rank changes, sequence numbers | Rank collision, stale routing, sequence races | Rank remapping, duplicate rejection, synchronized sequence allocation |
| Checkpoints | Training/distributed checkpoint files, optimizer and scheduler state | Oversized or malformed binary state, format-version confusion | File-size limits before decode, versioned schemas rejected when unknown, bounded state decoding |
| Datasets | JSONL/CSV and streaming sources, dataset manifests, tokenizer assets | Oversized records, decompression bombs, malicious manifest limits/keys | Streaming reads with record/field/depth limits, manifest byte and count caps, validated shard keys (path safety), bounded tokenizer-config reads |
| Extensions | Extension descriptors and in-process registrations | Capability escalation, validation bypass by third-party code | Descriptor validation only — registration is trusted in-process code, **not a sandbox**; untrusted code requires process isolation |
| CLI and local file inputs | Flags, paths, registry/inspect arguments | Traversal through artifact paths, oversized arguments | Downstream bounded loaders for every opened file; bounded text arguments in the CLI; same-principal local input still never bypasses parser limits |
| MCP runtime tools (opt-in) | Runtime MCP config, model registry entries, prompts, bearer tokens, trusted identity headers | Arbitrary model load by caller path/URL, unauthorized inference, queue/memory exhaustion, credential or prompt leakage | Disabled by default; operator allowlist of opaque aliases to immutable revisions; startup-only contained GGUF loading; verified per-caller principals with per-tool roles; bounded input/output/time/concurrency/workspace and rate limits; redacted metadata-only audit records |
| MCP observability tools (opt-in, TASK_47) | Runtime MCP config including declared SLOs, verified caller principals, in-process metrics/audit retention | Cross-caller run/event disclosure, allowlist bypass via metric/label/log queries, sensitive-content leakage, unbounded monitoring cost | Read-only projections of TASK_21 contracts only; per-tool roles with default deny; run summaries and events strictly caller-scoped with generic denials; fixed metric allowlist with closed labels and no query syntax; bounded retention (in-memory, clamped) and pagination; unavailable reported explicitly, never as zero; memory collection only for declared memory SLOs |

## Model files and manifests

Parsers reject unknown fields, duplicate fields, negative sizes, inconsistent counts and trailing JSON. Limits are applied before decoded containers are allocated. Native model files additionally verify length fields, payload boundaries and digests. Hugging Face and safetensors metadata are parsed independently of file loading, so a metadata file cannot request arbitrary code execution.

Manifest helpers return defensive clones. Mutation of a parsed manifest or index does not change the parser's internal state.

## Artifact contract boundaries

The universal artifact contract treats every model, checkpoint, manifest and remote artifact as untrusted. `ArtifactContractLimits` bounds header and manifest bytes, strings, files, tensors, rank, per-dimension size, element count, total bytes, metadata bytes and JSON parser depth. `ArtifactAdapter.Limits` reports the budgets an adapter actually enforces; registration rejects invalid budgets and inconsistent decompression declarations (`Decompresses` requires a positive `MaxDecompressedBytes`, and a non-decompressing adapter must declare zero). The SafeTensors adapter reports the intersection of its contract and parser limits rather than a larger decorative promise.

`ArtifactLocator` accepts local paths only. URL schemes are rejected with `errs.ErrUnsupportedOperation`; the contract performs no network I/O, and a remote artifact must be downloaded and verified by the caller first. Read-time budgets become cooperative `context.Context` deadlines; an adapter that ignores its context is not preemptively stopped, so this is a bounded-work control, not a sandbox. If a handle arrives after its budget expired, `OpenArtifact` closes it and publishes nothing.

Diagnostics use stable codes and bounded messages. Messages containing a path separator, URL, credential or oversized text are rejected; adapter errors are passed through `newArtifactDiagnosticError`, which replaces an unsafe message with a redacted diagnostic. Provenance `source_url` values must be `http(s)` URLs without embedded credentials, and digests are integrity checks, not authentication or signatures.

GoTorch core does not deserialize pickle or arbitrary Python objects. External PyTorch conversion is a separate workflow requiring explicit operator trust acknowledgement and a pinned converter version; that acknowledgement is not an OS sandbox, and converter process isolation remains the operator's responsibility.

## Tensor serialization

Binary tensor decoding validates magic, version, dtype, rank, dimensions and byte length before allocating storage. Shape arithmetic is overflow-checked. A rejected payload does not partially initialize the receiver. Successful decoding produces canonical contiguous storage; non-contiguous views are materialized into owned buffers.

## Graph definitions

Every node and value must belong to the graph that validates it. Validation rejects nil inputs, unregistered values, nil nodes, unregistered outputs and producer links that do not match the node's declared outputs. A producer link is followed only after the node is confirmed to exist in the graph. Cycle detection uses a three-state traversal and reports an acyclic-graph error rather than recursing through untrusted pointers.

Each graph receives a non-zero identifier for its lifetime. The identifier is process-local; applications that need a cross-process key must derive it from their own versioned model identity.

## Distributed messages and membership

Message decoding reads each field through a checked chunk before advancing the offset. The declared payload length is compared with the configured maximum before allocation. Unknown message types, invalid version bytes, trailing bytes and malformed identifiers are rejected. Run and worker identifiers are copied out of the receive buffer and validated as bounded UTF-8 without control characters, so later mutation of the input buffer cannot change a decoded message.

Registration requires matching run, epoch and world size. Re-registering a known worker with a new rank updates the rank index instead of leaving a stale mapping, and a rank already held by another worker is rejected. Worker lifecycle transitions reject activation of terminal workers and heartbeats from workers that have left or failed.

Collective sequence numbers are allocated under a mutex and stop at exhaustion. Nil tensors are rejected before any dereference. The in-memory transport used for local testing closes through a separate signal so concurrent send, receive and close do not close a channel that other goroutines are still using.

## Checkpoints and datasets

Checkpoint decoders read through a byte limit before decoding and reject unknown serialization versions instead of guessing a layout; optimizer/scheduler/RNG state is decoded with the same bounded, version-checked paths as tensor state. Dataset ingestion is streaming-first: JSONL/CSV sources, manifest-driven limits (compressed/uncompressed bytes, record count and size, field size, nesting depth, image pixels), and shard-key path validation bound the work before records are materialized. Tokenizer assets are read under an explicit byte limit. A manifest can declare stricter limits than the defaults; it cannot widen the parser's own caps.

## Extensions and CLI inputs

Extension descriptors are validated as data (fields, versions, declared capabilities), but registering an extension executes Go code supplied by the calling application. That is a trusted-code boundary, not a sandbox: never register third-party code you would not run in-process, and isolate untrusted extensions in a separate process. CLI flags and paths are same-principal local input, yet everything opened through them still passes the bounded parsers above, and path-valued inputs go through the same relative-path validation as archive entries.

## MCP runtime tools

When the operator explicitly enables them (`-runtime-config`), the `cmd/gotorch-mcp` server additionally exposes bounded inspection tools and one synchronous bounded inference tool. The trust boundary is the operator configuration, not the caller: model selection uses opaque allowlisted aliases bound to immutable registry revisions, artifacts load only at startup from inside the registry directory, and no tool accepts paths, URLs, loader options, backend overrides, shell, or code. Registry digests remain integrity checks, not authenticity, so the registry directory stays a trusted-writer boundary.

Authorization is per verified caller principal (bearer tokens resolved from environment at startup, or a proxy-set trusted header that the operator explicitly configured) with per-tool roles and default deny; the legacy single transport token alone grants no runtime access. Inference admission additionally enforces prompt/output/context, timeout, concurrency, queue, workspace, and per-caller rate budgets, propagates MCP cancellation to the model, and isolates backend panics. Results mark model text as untrusted (`output_trust: untrusted_model_output`). One redacted TASK_21 audit record per runtime call keeps metadata only (tool, decision, principal, allowlisted alias, reason category, duration, token count); prompts, completions, tokens, headers, and paths are never audited. See the `cmd/gotorch-mcp` usage page for enablement, budgets, and incident shutdown.

The same enablement also exposes five read-only observability tools (TASK_47) that project existing TASK_21 signals — a `CollectHealth` health snapshot, the three metrics this process actually records, caller-owned inference-run summaries, caller-owned redacted audit events, and evaluation of operator-declared SLOs only. Health, metrics, and SLO summaries are process aggregates gated by tool role; run summaries and events are strictly scoped to the verified caller, with unknown, expired, malformed, and other callers' identifiers indistinguishable. No observability tool accepts metric names, label selectors, expressions, log filters, or trace IDs, and none can mutate metrics, SLOs, policy, or profiles. Retention is bounded and in-memory (restart clears it); prompt, completion, document, credential, and path canaries seeded in tests do not appear in any observability response.

## Fuzz coverage

The following native Go fuzz harnesses bound their own input sizes and do not use the network or filesystem:

64 tracked targets across 23 `src/` packages plus `app/serving` at the time of writing. Keep this table in the same change as any fuzz target addition or removal (`git grep "func Fuzz" -- "src/*/*_test.go" "app/*/*_test.go"` re-derives it):

| Package | Targets |
|---|---|
| `src/audio` | `FuzzDecodeWAVBytes` |
| `src/audit` | `FuzzAuditRecordJSON` |
| `src/autograd` | `FuzzAutogradBinaryOps`, `FuzzAutogradGraphLifetime`, `FuzzTensorMetadataShapes` |
| `src/compiler` | `FuzzGraphValidate`, `FuzzUnmarshalIR` |
| `src/compute` | `FuzzPackedQ6KDecode`, `FuzzSIMDBinaryDifferential` |
| `src/credential` | `FuzzAuthenticateSecret` |
| `src/data` | `FuzzJSONLSourceNext`, `FuzzCSVSourceNext`, `FuzzTokenizerConfigLoad`, `FuzzReadManifest`, `FuzzSamplerStates`, `FuzzDataDecodeImage`, `FuzzCompressedReaderStream` |
| `src/distributed` | `FuzzMessageUnmarshalBinary`, `FuzzDecodeCollectivePayload`, `FuzzDistributedCheckpointUnmarshalBinary`, `FuzzParseManifest`, `FuzzDistributedSamplerState`, `FuzzCollectiveAssembler` |
| `src/fleet` | `FuzzParseBootstrapConfig`, `FuzzObservedFromJSON` |
| `src/hub` | `FuzzParseModelCard` |
| `src/interop` | `FuzzParseModelCompatibilityManifest`, `FuzzParseNative`, `FuzzParseSafetensors`, `FuzzParseSafetensorsIndex`, `FuzzParseHuggingFaceConfig`, `FuzzParseHuggingFaceGeneration`, `FuzzParseONNX`, `FuzzParseONNXExternalData`, `FuzzGGUFParse`, `FuzzDequantizeGGMLTensor`, `FuzzReadModelBundlePlan`, `FuzzValidateOperator`, `FuzzValidateDType`, `FuzzValidateHuggingFaceArchitecture`, `FuzzArtifactContractParsers` |
| `src/metering` | `FuzzEventJSON` |
| `src/nn` | `FuzzStateDictUnmarshalBinary` |
| `src/optim` | `FuzzDecodeState`, `FuzzDecodeSchedulerState` |
| `src/quantization` | `FuzzDoubleQuantParamsUnmarshalBinary`, `FuzzNF4BlockedRoundTrip`, `FuzzQuantParamsUnmarshalBinary` |
| `src/ragged` | `FuzzRaggedUnmarshalBinary` |
| `src/registry` | `FuzzParseRegistry`, `FuzzParseModelManifest` |
| `src/shape` | `FuzzShapeNew` |
| `src/sparse` | `FuzzCOOUnmarshalBinary`, `FuzzCSRUnmarshalBinary` |
| `src/storage` | `FuzzMmapReadOnlyRegion` |
| `src/tensor` | `FuzzTensorUnmarshalBinary`, `FuzzTensorViewIndexNoPanic`, `FuzzTensorStridedMixedReadWrite`, `FuzzTensorCastRoundtripFloat32Float64`, `FuzzShapeStrideInvariants` |
| `src/training` | `FuzzTrainingCheckpointUnmarshalBinary`, `FuzzLossScalerUnmarshalState` |
| `src/vision` | `FuzzDecodeImageBytes` |
| `app/serving` | `FuzzDecodeInferRequest` |

Run one target with:

```text
go test ./src/<package> -run '^$' -fuzz '<Target>' -fuzztime 30s
```

Short smoke runs are suitable for local iteration. Longer runs belong in a dedicated fuzz job; resource limits in the harness keep individual executions bounded.

## Residual risks

- Authentication is an interface contract. A deployment must provide a real authenticator and secure transport before exposing a worker endpoint; the no-op authenticator and transport are for local tests only. The secure TCP transport enforces this fail-closed: with `AllowInsecure` disabled it rejects a nil or no-op authenticator (and `DefaultSecureTransportConfig` no longer supplies one), so an accept-all authenticator cannot be enabled silently on the authenticated path. The explicit opt-in remains `AllowInsecure` for loopback/local tests.
- The local `CollectiveEngine` is a deterministic single-process simulation; `NetworkCollectiveEngine` runs real collectives over a caller-provided transport and is multi-process tested over TCP loopback. Multi-host ordering, retry and recovery behavior on independent physical hosts must still be validated by the deployment (TASK_31); no physical multi-host qualification is claimed.
- Graph identifiers are unique within one process but are not a content hash. Use versioned model artifacts for cross-process identity.
- Fuzzing finds reachable malformed-input failures; it does not prove absence of faults. Regression seeds are kept beside the corresponding package and run as ordinary tests.
- Peer identity binding is a deployment responsibility: `AuthenticatePeer` receives only the remote address, and the TCP transport does not derive a `WorkerID` from the peer certificate. mTLS authenticates the channel and collective validation binds a claimed sender to the roster, but issuing per-worker certificates and any certificate-to-worker mapping remain the deployment's job — a holder of any CA-valid certificate must be treated as a cluster insider.
- Checkpoint and registry digests are integrity checks, not authenticity: an unkeyed SHA-256 can be recomputed by whoever can write the checkpoint/registry directory (legacy distributed checkpoint v1 is also accepted without a checksum for compatibility). Treat those directories as a trusted-writer boundary; sign artifacts elsewhere if writers are untrusted.
- `app/serving` ships no built-in authentication or per-client rate limiting: the `Auth`/`RateLimit` hooks must be wired by the integrator (or by an external gateway), and the bundled limiter is global, not per-client. Integrator errors are no longer reflected to clients (generic messages only), but hook absence is a deployment decision, not a package guarantee.
- Declared-size collective assembly allocates up to the configured tensor limits before all chunks arrive, and future-sequence buffering is byte-bounded by the lookahead window times the tensor limit. Integrators raising `MaxTensorBytes` raise that bound with it; size limits are the control.

See [Security model](SECURITY.md), [Distributed computing](DISTRIBUTED.md), [Model interoperability](MODEL_INTEROP.md) and [Testing and benchmarks](TESTING_BENCHMARKS.md).
