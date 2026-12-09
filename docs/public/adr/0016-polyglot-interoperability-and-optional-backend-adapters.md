# ADR-0016: Polyglot Interoperability and Optional Backend Adapters

- **Status:** Accepted
- **Date:** 2026-12-05
- **Decision owners:** GoTorch maintainers

## Context

GoTorch can benefit from the Python machine-learning ecosystem for research, dataset preparation, training, fine-tuning and model export. Some bounded compute workloads may also benefit from an optional Rust implementation. These benefits do not justify turning GoTorch into a thin wrapper around a foreign runtime or making either language a prerequisite for the Go framework.

The project already commits to Go-native model/runtime behavior, Pure Go reference kernels, optional optimized backends, explicit artifact compatibility and authenticated distributed worker contracts. The interoperability design must reinforce those commitments rather than create a second runtime architecture.

## Constraints

- GoTorch-owned tensor semantics, model loading, inference lifecycle, memory, scheduling and orchestration remain implemented in Go.
- Pure Go remains the correctness reference and the portable CPU fallback.
- The default core build and supported local inference path must not require Python, Rust, CGo, a foreign inference runtime or a vendor toolchain.
- Model artifacts and worker messages are untrusted input and must be validated with explicit resource limits.
- Windows AMD64 remains the primary production target; Linux AMD64 and Linux ARM64 remain compatibility targets for the core path.
- Existing `src/interop`, compute backend, extension, registry, gateway and worker lifecycle contracts must be reused where applicable.

## Decision

1. **Go owns the runtime.** GoTorch's first-party runtime, memory lifecycle, scheduling, agent/RAG orchestration, gateway and distributed control remain Go-native. External languages may provide inputs or optional adapters but do not replace these systems.
2. **Python is an external authoring and training ecosystem.** Python workflows may prepare data, train/fine-tune models, convert checkpoints and export declared artifacts. GoTorch consumes validated files or versioned service/worker protocols; it does not deserialize Python objects, embed a Python interpreter or require Python subprocesses during normal inference.
3. **Rust is an optional compute implementation.** A Rust adapter may implement a narrow operation subset only after profiling establishes a material bottleneck and differential tests show parity with the Pure Go reference. Rust is not mandatory for core builds or supported CPU execution.
4. **Prefer process boundaries first.** Optional language adapters use typed, versioned and authenticated process/worker protocols by default. In-process FFI or shared-memory transfer is not the default; it requires a separate design review, explicit lifetime/ABI rules and evidence that its end-to-end benefit justifies additional safety and portability costs.
5. **Artifacts are the durable interchange boundary.** Reuse supported ONNX, Safetensors, GGUF and existing manifest contracts rather than introducing language-specific object serialization. Support is defined by exact versions, operators, dtypes, quantization schemes, architecture metadata and tokenizer requirements—not by a format label alone.
6. **Capabilities and fallback are explicit.** Adapters advertise versioned capabilities; GoTorch rejects incompatible combinations and retains the Pure Go/reference path where semantics permit. Adapter availability never implies that a physical GPU or other accelerator is supported.
7. **Measure full-system cost.** Conformance and performance evaluation include startup, serialization, transfer, queueing, execution, memory and failure-recovery costs. A faster isolated kernel is insufficient evidence for an end-to-end performance claim.

## Alternatives considered

- **Go-only with no external integration:** rejected as the sole ecosystem strategy because it would discard useful external training/export workflows and optional specialization opportunities.
- **Make Python the primary runtime:** rejected because it would weaken the Go-native runtime requirement and introduce a mandatory interpreter/runtime dependency.
- **Rewrite the core in Rust:** rejected because it would replace the project's Go language commitment and increase migration and contributor costs without a demonstrated need.
- **Require Rust FFI for performance:** rejected because ABI, memory ownership, platform and debugging costs are not justified before an end-to-end benchmark proves the benefit.
- **Use arbitrary Python/Rust object serialization:** rejected because it couples GoTorch to language-specific runtime behavior and unsafe deserialization surfaces.
- **Build a new independent plugin, registry or worker system:** rejected because the existing backend, artifact, gateway and worker contracts should remain the source of truth.

## Consequences

- GoTorch can consume artifacts produced by external research/training pipelines without owning or embedding those pipelines.
- Python tooling compatibility and Rust adapter compatibility must be published separately from core GoTorch compatibility.
- Artifact manifests and adapter protocols become versioned compatibility surfaces requiring explicit evolution and conformance tests.
- Process isolation improves portability and fault containment but may add serialization and transfer overhead; the total cost must be measured.
- Rust implementations add maintenance and platform burden, so only narrowly scoped, benchmark-supported adapters should be accepted.
- Some operations or formats will remain unsupported until there is a verified Go implementation or a qualified optional adapter.
- The roadmap must not imply that Python/Rust integration has shipped until acceptance evidence exists in the repository planning records.

## Security impact

Artifact files, conversion outputs, worker metadata and tensor payloads are untrusted. Parsers and protocol handlers must enforce size, count, shape, offset, nesting, time and memory limits before allocation. External workers require authenticated identities, scoped credentials, bounded retries, deadlines, replay protection where relevant and redacted audit events. Neither model output nor artifact metadata can grant permissions. Python workflow execution remains outside the privileged GoTorch runtime and is not implicitly trusted.

## Compatibility and migration

- Existing Go APIs and default build behavior remain unchanged.
- Optional adapter protocols and artifact manifests are versioned; unknown mandatory fields or incompatible major protocol versions fail explicitly.
- Core CI does not install Python or Rust as mandatory toolchains. Optional integration jobs are isolated and separately reported.
- Existing Go-only applications continue to run without registry connectivity, telemetry exporters, Python tools, Rust workers or remote controllers.
- Any future in-process FFI implementation requires a separate ADR or a superseding decision with ABI, memory, panic/error, thread-safety and platform guarantees.

## Validation evidence

This ADR records the architectural decision; implementation evidence is maintained separately. As reviewed on 9 December 2026, the repository contains a pinned external Python exporter and synthetic Safetensors fixture, the Go polyglot responsibility/negotiation policy, adapter protocol version 1, and an optional Rust process worker for rank-2 float32/float64 matmul. These implementations cover only their declared subsets. The Rust worker is experimental and its recorded build/benchmark evidence is Windows AMD64 only; its listener is plain TCP unless protected by an application-provided TLS transport. None of this establishes PyTorch Python API compatibility, a general Python runtime, a general Rust backend, or cross-platform Rust support. See the consolidated internal audit record for source and test evidence.
