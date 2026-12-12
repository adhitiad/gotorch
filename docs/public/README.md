# Dokumentasi Publik GoTorch

Direktori ini berisi dokumentasi yang dimaksudkan untuk diterbitkan. Ini mendeskripsikan API yang telah dikirim, kontrak, panduan, contoh penggunaan, dan keputusan arsitektur yang diterima. Tidak berisi status perencanaan internal. Catatan maintainer tidak diterbitkan ke dalam direktori ini.

---

## Referensi API

| Dokumen | Deskripsi |
|---------|-----------|
| [Tensor API](api/TENSOR_API.md) | API tensor, ownership, view, strides, dan aliasing |
| [Autograd API](api/AUTOGRAD_API.md) | Otomatisasi diferensiasi, tape, backward, dan gradient |
| [Linear algebra API](api/LINALG_API.md) | Operasi aljabar linear, faktorisasi, dan solusi |
| [Neural networks and adapters](api/NEURAL_NETWORKS.md) | Modul NN, layer, loss, optimizer, dan adapter PEFT |
| [Data engine contracts](api/DATA_ENGINE.md) | Kontrak engine data, tokenizer, DataLoader, dan batcher |
| [Compute ops](api/COMPUTE_OPS.md) | Operasi komputasi CPU dan kernel referensi |

## Panduan (Guides)

| Kategori | Dokumen |
|----------|---------|
| Arsitektur | [Architecture](guides/ARCHITECTURE.md) · [Architecture Review](guides/ARCHITECTURE_REVIEW.md) · [Core Contracts](guides/CORE_CONTRACTS.md) |
| Komputasi | [CPU Compute](guides/CPU_COMPUTE.md) · [Compiler IR and Passes](guides/COMPILER.md) |
| Akselerator | [GPU Backend](guides/GPU_BACKEND.md) · [TPU Adapter](guides/TPU_ADAPTER.md) · [TPU Support Matrix](guides/TPU_SUPPORT_MATRIX.md) · [NPU Adapter](guides/NPU_ADAPTER.md) · [NPU Support Matrix](guides/NPU_SUPPORT_MATRIX.md) · [Accelerator Evidence](guides/ACCELERATOR_EVIDENCE.md) |
| Terdistributed | [Distributed Computing](guides/DISTRIBUTED.md) |
| Memori & Sumber daya | [Memory Model](guides/MEMORY_MODEL.md) · [Profiler](guides/PROFILER.md) · [Performance Baselines](guides/PERFORMANCE_BASELINES.md) · [Stress Testing](guides/STRESS_TESTING.md) |
| Keamanan | [Security Model](guides/SECURITY.md) · [Security Review](guides/SECURITY_REVIEW.md) |
| Platform | [Platform Support](guides/PLATFORMS.md) · [Glossary](guides/GLOSSARY.md) |
| Model | [Model Interoperability](guides/MODEL_INTEROP.md) · [Graph Exchange Compatibility](guides/GRAPH_COMPATIBILITY.md) · [Model Artifact Compatibility](guides/MODEL_ARTIFACT_COMPATIBILITY.md) · [Model Registry](guides/MODEL_REGISTRY.md) · [Direct Go Model Workflows](guides/GO_MODEL_WORKFLOWS.md) |
| Polyglot | [Polyglot Interoperability](guides/POLYGLOT_INTEROPERABILITY.md) |
| Serving | [Serving API Contract](guides/SERVING_API.md) · [Scheduler Operations](guides/SCHEDULER_OPERATIONS.md) · [Fleet Qualification](guides/FLEET_QUALIFICATION.md) |
| Operasional | [Testing and Benchmarks](guides/TESTING_BENCHMARKS.md) · [CLI Contract](guides/CLI_CONTRACT.md) · [Inspection and Registry](guides/INSPECTION_REGISTRY.md) · [Extension Policy](guides/EXTENSION_POLICY.md) · [Extension Developer Guide](guides/EXTENSION_DEVELOPER_GUIDE.md) · [Extension Starter](guides/EXTENSION_STARTER.md) · [Tenant Governance](guides/TENANT_GOVERNANCE.md) · [Operability](guides/OPERABILITY.md) · [Go AI Ecosystem](guides/AI_ECOSYSTEM.md) |
| Rilis & Kebijakan | [Versioning and Public API Compatibility](guides/API_STABILITY.md) · [Known Limitations](guides/KNOWN_LIMITATIONS.md) · [Support Policy](guides/SUPPORT_POLICY.md) · [Upgrade and Migration Notes](guides/MIGRATION.md) · [Dependency and License Inventory](guides/DEPENDENCIES.md) · [Supply Chain](guides/SUPPLY_CHAIN.md) · [Publishing on pkg.go.dev](guides/PUBLISHING.md) · [Release Engineering](guides/RELEASE_ENGINEERING.md) |

## Panduan penggunaan (Usage guides)

Panduan penggunaan tersedia dalam beberapa bahasa:

- [Bahasa Indonesia](usage/id/README.md)
- [English](usage/en/README.md)
- [日本語](usage/jp/README.md)
- [中文](usage/zh/README.md)

## Keputusan Arsitektur (ADR)

- [Decision Index](adr/README.md)

---

## Aturan Publikasi

Berkas di `docs/public/` **tidak boleh** mengandung pengidentifikasi perencanaan internal atau kata-katadeskripsi tahapan perencanaan. Materi maintainer tidak diterbitkan. Pemeriksa dokumentasi memaksa pemisahan ini.