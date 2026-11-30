# Security review: model and distributed boundaries

## Scope

This document describes the threat model and the checks enforced at the boundaries that consume untrusted data: model files, manifests, tensor serialization, graph definitions, and distributed messages. It is a guide for users and operators; maintainer evidence and findings are not published here.

GoTorch treats model files, checkpoints, datasets, graphs and remote messages as untrusted input. Local tensor operations do not open network connections. Distributed components are used only when an application explicitly wires a transport and a world membership.

## Trust boundaries

| Boundary | Untrusted input | Main risk | Enforced control |
|---|---|---|---|
| Model interoperability | ONNX, native model files, safetensors indexes, Hugging Face metadata, compatibility manifests | Oversized allocation, malformed structure, duplicate or unknown fields | Byte limits, field-by-field validation, canonical clone and verify paths |
| Tensor serialization | Binary tensor payloads | Invalid dtype/shape, overflow, aliasing | Header validation before allocation, checked shape math, canonical decoded storage |
| Graph definitions | Nodes, values and producer links | Cycles, forged producer links, nil dereference | Identity and registration checks, acyclic DFS, bounded validation |
| Distributed wire | Encoded messages from peers | Truncated fields, huge declared payload, unknown message types | Bounded chunk reads, payload limit before allocation, strict trailing-byte rejection |
| Membership and collectives | Registration, rank changes, sequence numbers | Rank collision, stale routing, sequence races | Rank remapping, duplicate rejection, synchronized sequence allocation |

## Model files and manifests

Parsers reject unknown fields, duplicate fields, negative sizes, inconsistent counts and trailing JSON. Limits are applied before decoded containers are allocated. Native model files additionally verify length fields, payload boundaries and digests. Hugging Face and safetensors metadata are parsed independently of file loading, so a metadata file cannot request arbitrary code execution.

Manifest helpers return defensive clones. Mutation of a parsed manifest or index does not change the parser's internal state.

## Tensor serialization

Binary tensor decoding validates magic, version, dtype, rank, dimensions and byte length before allocating storage. Shape arithmetic is overflow-checked. A rejected payload does not partially initialize the receiver. Successful decoding produces canonical contiguous storage; non-contiguous views are materialized into owned buffers.

## Graph definitions

Every node and value must belong to the graph that validates it. Validation rejects nil inputs, unregistered values, nil nodes, unregistered outputs and producer links that do not match the node's declared outputs. A producer link is followed only after the node is confirmed to exist in the graph. Cycle detection uses a three-state traversal and reports an acyclic-graph error rather than recursing through untrusted pointers.

Each graph receives a non-zero identifier for its lifetime. The identifier is process-local; applications that need a cross-process key must derive it from their own versioned model identity.

## Distributed messages and membership

Message decoding reads each field through a checked chunk before advancing the offset. The declared payload length is compared with the configured maximum before allocation. Unknown message types, invalid version bytes, trailing bytes and malformed identifiers are rejected. Run and worker identifiers are copied out of the receive buffer and validated as bounded UTF-8 without control characters, so later mutation of the input buffer cannot change a decoded message.

Registration requires matching run, epoch and world size. Re-registering a known worker with a new rank updates the rank index instead of leaving a stale mapping, and a rank already held by another worker is rejected. Worker lifecycle transitions reject activation of terminal workers and heartbeats from workers that have left or failed.

Collective sequence numbers are allocated under a mutex and stop at exhaustion. Nil tensors are rejected before any dereference. The in-memory transport used for local testing closes through a separate signal so concurrent send, receive and close do not close a channel that other goroutines are still using.

## Fuzz coverage

The following native Go fuzz harnesses bound their own input sizes and do not use the network or filesystem:

| Package | Targets |
|---|---|
| `src/interop` | `FuzzParseModelCompatibilityManifest`, `FuzzParseNative`, `FuzzParseSafetensorsIndex`, `FuzzParseHuggingFaceConfig`, `FuzzParseHuggingFaceGeneration`, `FuzzParseONNX` |
| `src/tensor` | `FuzzTensorUnmarshalBinary` |
| `src/shape` | `FuzzShapeNew` |
| `src/compiler` | `FuzzGraphValidate` |
| `src/distributed` | `FuzzMessageUnmarshalBinary` |

Run one target with:

```text
go test ./src/<package> -run '^$' -fuzz '<Target>' -fuzztime 30s
```

Short smoke runs are suitable for local iteration. Longer runs belong in a dedicated fuzz job; resource limits in the harness keep individual executions bounded.

## Residual risks

- Authentication is an interface contract. A deployment must provide a real authenticator and secure transport before exposing a worker endpoint; the no-op authenticator and transport are for local tests only.
- Collective engines in this repository use deterministic single-process simulations. Multi-process ordering, retry and recovery behavior must be validated by the deployment's transport layer.
- Graph identifiers are unique within one process but are not a content hash. Use versioned model artifacts for cross-process identity.
- Fuzzing finds reachable malformed-input failures; it does not prove absence of faults. Regression seeds are kept beside the corresponding package and run as ordinary tests.

See [Security model](SECURITY.md), [Distributed computing](DISTRIBUTED.md), [Model interoperability](MODEL_INTEROP.md) and [Testing and benchmarks](TESTING_BENCHMARKS.md).
