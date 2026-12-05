# ADR-0014: Go-Native AI Runtime and Orchestration Plane

- Status: Accepted
- Date: 2026-12-05

## Context

GoTorch is already structured as a Go-native full deep-learning and numerical-computing framework. Its next strategic layer is to make supported models and framework primitives directly useful to Go applications through a model runtime, deterministic agent/RAG workflows and a distributed inference gateway.

The repository has several relevant foundations: tensor/storage contracts, compiler and inference sessions, generation/KV cache, quantization, ONNX parsing/validation, distributed worker/transport primitives and read-only memory-mapped storage. Those foundations do not yet amount to a complete GGUF loader, a quantized ONNX execution runtime, an agent/RAG engine or a production distributed inference gateway.

## Decision

1. **Keep GoTorch a full framework and add a first-party AI runtime/orchestration layer.** Training, autograd, tensor, compiler and numerical-compute capabilities remain part of the project.
2. **Keep the required runtime path Go-native.** Format readers, architecture assembly, operators, quantized CPU kernels, workflow control, retrieval, serving and routing are implemented in Go. The supported core path must not require Python, CGo, Rust, C/C++ inference runtimes or an external inference process.
3. **Treat model format and model architecture as separate compatibility dimensions.** GGUF and ONNX readers expose validated artifacts; architecture builders, tokenizer bindings, quantization types and executable operators are independently registered and tested.
4. **Preserve quantized representations where practical.** GGUF/GGML block types and ONNX QDQ/QOperator semantics have distinct registries and exact decoding rules. No silent conversion to a generic INT4 representation is allowed.
5. **Make mapped memory an explicit storage class.** Immutable model weights may be accessed through OS-managed mappings and bounded file regions. Heap memory remains available for activations, workspaces and mutable state. Mapping never implies zero RAM usage or pinned residency.
6. **Build a bounded local-first agent and RAG engine.** Typed workflow graphs, tool allowlists, state/checkpoints, budgets, document provenance and retrieval permissions are core contracts. Local execution must not require a gateway.
7. **Build distributed inference as a serving plane, not as a rewrite of distributed training.** Initial routing targets compatible model replicas/workers. Local inference remains a direct fast path; multi-host support requires separate-host verification.
8. **Promote support feature by feature.** Every model, quantizer, operator, workflow node and topology needs its own compatibility and test evidence. A parser, interface, mock or loopback test is not production evidence.

## Alternatives considered

- **Wrap llama.cpp or ONNX Runtime as the required engine:** rejected because it would make a foreign runtime a mandatory dependency and would move core inference outside the Go-native implementation boundary. Optional external adapters may be considered separately, but they do not satisfy this decision.
- **Eagerly dequantize every model into Go heap memory:** rejected as the only loading strategy because it can multiply peak memory usage and defeats mapped model residency. Explicit conversion remains allowed when a kernel requires it and the memory budget admits it.
- **Start with an autonomous agent loop and unrestricted tools:** rejected because it lacks deterministic limits, permission boundaries and reproducible failure behavior.
- **Require a remote gateway for local applications:** rejected because a single-process Go application must be able to load a supported model and run a workflow without network overhead.

## Consequences

- The detailed engineering workstreams are documented in TASK_14–TASK_18, with implementation checklists maintained in the repository's internal task register.
- GGUF support begins with a bounded version and tensor-type subset; new quantization identifiers require fixtures and kernels.
- ONNX quantized support begins with an explicit QDQ/QOperator subset. Existing ONNX parsing does not become execution support automatically.
- The current storage.MmapReadOnly implementation must be brought into conformance with the independent-handle Storage contract before it becomes a foundation for long-lived model residency.
- Agent workflows and gateway requests share typed cancellation, budgets, tracing and error conventions but remain separate packages.
- Security review must cover model files, mapped storage, prompt injection, tool invocation, tenant isolation, worker identity, streaming and resource exhaustion.
- Existing optional SIMD/BLAS and accelerator adapter policies remain unchanged; they are not prerequisites for the Go-native CPU runtime.

## Compatibility and migration

- New exported runtime, workflow, memory and gateway APIs require API-stability review and SemVer classification.
- Model manifests, workflow definitions, checkpoints and gateway schemas must be versioned and reject unknown mandatory fields/versions.
- Existing tensor, storage and inference APIs must not be silently redefined. Changes to the mapped-storage Retain behavior must conform to the documented Storage contract and include regression tests.
- Public support statements are updated only after the corresponding implementation acceptance criteria have passed.

## Security impact

All model and document artifacts are untrusted. Parsers must validate sizes, offsets, dimensions, quantization metadata, external-data paths and graph complexity before allocation. Agent tools require allowlists, scoped capabilities, deadlines and output limits. Retrieval must apply tenant/document permissions before exposing content to model context. Gateways must authenticate clients and workers, protect remote control traffic and redact sensitive payloads from logs.

No sandbox claim is made for arbitrary Go extensions. No runtime path may enable shell execution or unrestricted network/file access by default.

## Validation evidence

This ADR records the accepted target architecture. It does not claim that the capabilities described by TASK_14–TASK_18 are implemented. The current state and support boundaries remain authoritative in docs/public/guides/KNOWN_LIMITATIONS.md and the repository's task register.
