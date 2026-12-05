# TASK 10 — Developer Ecosystem & Model Hub

> **Status:** Planned
> **Target branch:** `main`
> **Related published contracts:** `docs/public/guides/CLI_CONTRACT.md`, `INSPECTION_REGISTRY.md`, `EXTENSION_POLICY.md`, `PROFILER.md`, `MODEL_INTEROP.md`, `API_STABILITY.md`
> **Dependencies:** TASK_6 model compatibility; TASK_8 data manifests; TASK_9 runtime packaging; TASK_13 governance/security.

## 1. Objective

Make GoTorch practical to discover, install, inspect, extend, reproduce, and contribute to. Develop the developer ecosystem around documented Go APIs, CLI tooling, extensions, model artifacts, and a model registry/Hub.

The main branch already has CLI contracts, model inspection/environment diagnostics, profiler output, extension/plugin policy, a local model registry, examples, tutorials, and documentation checks. TASK_10 extends these into a coherent ecosystem; it must not recreate shipped tooling or claim a remote Hub exists merely because a local registry exists.

## 2. Principles

- First-party core interfaces remain Go-native and vendor-neutral.
- Extensions cannot bypass core validation, file limits, capability checks, or security boundaries.
- Model and dataset artifacts are versioned, bounded, and verifiable.
- API compatibility follows the published SemVer policy.
- A model hub is a distribution/metadata layer, not permission to execute arbitrary code in an artifact.

## 3. Work breakdown

### T10.0 — Developer experience audit

- [ ] Audit CLI, registry, inspector, profiler, extension descriptor, API docs, examples, templates, and contributor workflow.
- [ ] Map current behavior to public contracts and identify drift.
- [ ] Test fresh install, first model inspect, local registry push/pull, and extension loading in clean environments.
- [ ] Identify missing developer tools without duplicating existing CLI commands.

**Acceptance:** all existing commands and public examples have automated smoke tests and current docs.

### T10.1 — Stable developer API and package ergonomics

- [ ] Audit naming, error messages/sentinels, configuration objects, context usage, ownership, and zero-value behavior.
- [ ] Provide consistent constructors/options and typed configuration validation.
- [ ] Publish API examples for tensor, autograd, training, inference, data, compiler, and distributed use.
- [ ] Keep advanced/internal APIs out of the supported surface until contracts are stable.
- [ ] Add migration notes for public API changes.

**Acceptance:** new developer workflows use documented APIs and pass API compatibility checks.

### T10.2 — CLI and inspection experience

- [ ] Extend CLI only for concrete workflows: inspect, validate, convert, benchmark, profile, registry, and serve.
- [ ] Keep stable machine-readable JSON envelopes, error codes, exit codes, and stdout/stderr behavior.
- [ ] Add inspectable backend/runtime/model compatibility snapshots.
- [ ] Add structured diagnostics for unsupported model/operator/backend paths.
- [ ] Verify command help and examples on Windows and Linux.

**Acceptance:** CLI automation is stable and all commands have tests for valid/invalid inputs.

### T10.3 — Extension and custom operator ecosystem

- [ ] Audit existing extension descriptor and API-version contract.
- [ ] Define custom operator registration, validation hooks, dtype/shape inference, kernel backend registration, and lifecycle.
- [ ] Sandboxing/process isolation is required for untrusted third-party code; do not claim in-process extension loading is a security sandbox.
- [ ] Add permission/capability model and dependency/license checks.
- [ ] Add extension conformance suite and compatibility matrix.
- [ ] Provide starter template and minimal working examples.

**Acceptance:** extensions cannot skip core checks and incompatibilities fail during load/registration rather than during arbitrary execution.

### T10.4 — Local Model Hub evolution

- [ ] Extend local model registry with immutable revisions, manifests, tags, aliases, metadata, and checksums.
- [ ] Define content-addressed artifact identity and integrity verification.
- [ ] Support model bundles with config, tokenizer, weights, compatibility manifest, and optional runtime/cache files.
- [ ] Add bounded import/export, deduplication, cache policy, and eviction.
- [ ] Track architecture, tokenizer, dtype, artifact format, license, revision, and supported runtime.
- [ ] Never treat a checksum as identity authentication or a signature.

**Acceptance:** registry revisions are reproducible and bundle manifests validate before loading.

### T10.5 — Remote Hub and artifact distribution

- [ ] Define an optional provider-neutral Hub client interface.
- [ ] Add authentication providers only through explicit adapters and safe token handling.
- [ ] Support resumable download, cache, revision pinning, checksum verification, and bounded retries.
- [ ] Add model-card/metadata validation and license display.
- [ ] Add remote storage limits and protection against path traversal/decompression bombs.
- [ ] Keep provider-specific features out of core packages.

**Acceptance:** a pinned revision can be downloaded, verified, cached, and loaded reproducibly; no unverified mutable latest reference is used by default.

### T10.6 — Documentation, examples, and tutorials

- [ ] Create progressive examples that are executable in CI.
- [ ] Provide one complete workflow from model discovery to load, infer, fine-tune, export, and serve as features become supported.
- [ ] Add architecture-specific examples with explicit compatibility status.
- [ ] Add extension developer guide and troubleshooting/reference pages.
- [ ] Keep published docs free of internal planning IDs and status language.

**Acceptance:** examples run with declared dependencies on supported platforms; public docs only describe shipped behavior.

### T10.7 — Contributor tools and community integration

- [ ] Ensure issue templates, PR template, CODEOWNERS, contribution guide, governance, and release process are current.
- [ ] Add contributor-friendly task labels and package ownership mapping.
- [ ] Define extension/model submission requirements and review criteria.
- [ ] Automate docs, example, license, and artifact validation.
- [ ] Avoid creating duplicate governance documentation with inconsistent rules.

**Acceptance:** a new contributor can build/test, find a scoped issue, implement a change, and submit a reviewable PR using documented workflow.

## 4. Dependencies and mapping

TASK_10 consumes TASK_6 architecture manifests, TASK_8 dataset metadata, TASK_9 bundles and runtime interfaces, and TASK_13 security/governance policy. It supports TASK_11 compatibility workflows and TASK_12 reproducible artifact benchmarks.

## 5. Definition of Done

- [ ] Public APIs, CLI, and extension contracts are versioned and tested.
- [ ] Local registry supports immutable and verifiable model revisions.
- [ ] Remote Hub support is optional, revision-pinned, bounded, and secure.
- [ ] Examples/tutorials execute in CI.
- [ ] Third-party extensions cannot bypass core validation.
- [ ] Contributor process and public docs match current main branch behavior.

## 6. Progress

| Area                    | Main baseline                             | Required gap closure                        |
| ----------------------- | ----------------------------------------- | ------------------------------------------- |
| CLI                     | Existing command groups and JSON contract | Complete workflow coverage and diagnostics  |
| Profiler/inspector      | Existing tooling                          | Unified runtime/model reports               |
| Extension API           | Existing policy contract                  | Custom op/backend conformance and security  |
| Local model registry    | Existing metadata/artifact verification   | Immutable revisions and full model bundles  |
| Remote model hub        | Not assumed                               | Optional client, cache and revision pinning |
| Documentation/tutorials | Existing published guides                 | Complete executable workflows               |
| Community governance    | Existing repo policies                    | Model/extension contribution process        |

**Guardrail:** external libraries or remote model listings are not GoTorch capabilities until they are integrated, tested, versioned, and documented.
