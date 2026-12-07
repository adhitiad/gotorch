# GoTorch public documentation

This directory contains documentation intended for publication. It describes shipped APIs, contracts, guides, usage examples and accepted architecture decisions. It does not carry internal planning status.

## API references
- [Tensor API](api/TENSOR_API.md)
- [Autograd API](api/AUTOGRAD_API.md)
- [Linear algebra API](api/LINALG_API.md)
- [Neural networks and adapters](api/NEURAL_NETWORKS.md)
- [Data engine contracts](api/DATA_ENGINE.md)

## Guides
- [Architecture](guides/ARCHITECTURE.md)
- [Architecture review](guides/ARCHITECTURE_REVIEW.md)
- [Core contracts](guides/CORE_CONTRACTS.md)
- [CPU compute](guides/CPU_COMPUTE.md)
- [Compiler IR and passes](guides/COMPILER.md)
- [Optional GPU backend](guides/GPU_BACKEND.md)
- [TPU adapter](guides/TPU_ADAPTER.md)
- [NPU adapter](guides/NPU_ADAPTER.md)
- [Accelerator parity and benchmark evidence](guides/ACCELERATOR_EVIDENCE.md)
- [Distributed computing](guides/DISTRIBUTED.md)
- [Memory model](guides/MEMORY_MODEL.md)
- [Security model](guides/SECURITY.md)
- [Security review: model and distributed boundaries](guides/SECURITY_REVIEW.md)
- [Platform support](guides/PLATFORMS.md)
- [Glossary](guides/GLOSSARY.md)
- [Model interoperability](guides/MODEL_INTEROP.md)
- [Direct Go model workflows](guides/GO_MODEL_WORKFLOWS.md)
- [Serving API contract](guides/SERVING_API.md)
- [Testing and benchmarks](guides/TESTING_BENCHMARKS.md)
- [Stress and resource leak testing](guides/STRESS_TESTING.md)
- [Performance baselines](guides/PERFORMANCE_BASELINES.md)
- [CLI contract](guides/CLI_CONTRACT.md)
- [Inspection and registry](guides/INSPECTION_REGISTRY.md)
- [Extension policy](guides/EXTENSION_POLICY.md)
- [Profiler](guides/PROFILER.md)
- [Progressive tutorials](guides/PROGRESSIVE_TUTORIALS.md)
- [Versioning and public API compatibility](guides/API_STABILITY.md)
- [Known limitations](guides/KNOWN_LIMITATIONS.md)
- [Support policy](guides/SUPPORT_POLICY.md)
- [Upgrade and migration notes](guides/MIGRATION.md)
- [Dependency and license inventory](guides/DEPENDENCIES.md)
- [Supply-chain policy](guides/SUPPLY_CHAIN.md)
- [Publishing on pkg.go.dev](guides/PUBLISHING.md)
- [Release engineering](guides/RELEASE_ENGINEERING.md)
- [Operability: diagnostics, structured logs, and runbooks](guides/OPERABILITY.md)
- [Go AI ecosystem](guides/AI_ECOSYSTEM.md)

## Usage guides
- [Bahasa Indonesia](usage/id/README.md)
- [English](usage/en/README.md)
- [日本語](usage/jp/README.md)
- [中文](usage/zh/README.md)

## Architecture decisions
- [Decision index](adr/README.md)

## Publication rule

A file in `docs/public/` must not contain internal planning identifiers or words that describe planning stages. Maintainer material is not published. The documentation checker enforces this separation.
