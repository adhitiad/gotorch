# Versioning and public API compatibility

GoTorch follows [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html) for module tags from the first published preview onward. This document defines the public API surface and the version change required for each kind of modification. The tagging procedure is in [Publishing GoTorch on pkg.go.dev](PUBLISHING.md); release evidence is tracked in the repository release process.

## Version tags

- Tags use `vMAJOR.MINOR.PATCH` with an optional prerelease suffix such as `-alpha.1`, `-beta.1` or `-rc.1`.
- `gotorch.Version` must match the release version without the leading `v`.
- Tags are immutable. A published version must not be moved, deleted, replaced or reused.
- The module path is `github.com/adhitiad/gotorch`. A `v2.0.0` or later release therefore requires a new module path ending in `/v2`; do not tag `v2+` on the current path.
- The current release is `v0.2.7`, on the pre-1.0 line: minor releases may introduce additive or breaking supported changes, and no backward-compatibility guarantee is made within the `v0.x` line. From `v1.0.0` onward, backward compatibility is guaranteed within the `v1.x` line: patch and minor releases do not introduce breaking supported changes, and breaking changes require a new major version and module path.
- A release tag must point at a commit where native CI, documentation validation and the release checklist pass.

## Version change rules

| Change | Version bump |
|---|---|
| Prerelease iteration on the same base version | increment the prerelease suffix |
| Backward-compatible fix on a `v0.x` patch | increment `PATCH` |
| Additive or breaking supported API change before `v1.0.0` | increment `MINOR` and reset `PATCH` |
| Backward-compatible fix after `v1.0.0` | increment `PATCH` |
| Backward-compatible feature after `v1.0.0` | increment `MINOR` and reset `PATCH` |
| Breaking supported API change after `v1.0.0` | increment `MAJOR` with the `/vN` module path rule |
| Emergency security fix that must change a contract | use the smallest allowed bump, publish an advisory and document the migration step |

A `v1.x` minor release may add supported APIs. Patch releases must remain backward compatible unless a documented security exception applies.

## Public API surface

The public API consists of:

- exported identifiers in the root `gotorch` package and packages under `src/` when they are documented in `docs/public/api/`, `docs/public/guides/` or the published usage guides;
- their signatures, method sets, constants, struct fields, zero values, accepted input domains and documented contracts;
- sentinel errors and `errors.Is`/`errors.As` behavior described in the published contracts;
- command names, global flags, JSON envelope fields, error codes and exit codes in the [CLI contract](CLI_CONTRACT.md);
- versioned binary and text formats, manifests, checkpoint schemas and schema versions described in published documents;
- extension descriptor fields, API versions, declared capability names, permission/dependency/license policy fields, operator descriptors, registry limits, compatibility matrix fields and conformance report fields in the [extension policy](EXTENSION_POLICY.md).

An exported identifier that is not documented as a contract is internal for compatibility purposes, even though Go's export rules make it reachable.

The following are not part of the public API: unexported identifiers, `package main` internals, test helpers, undocumented implementation details, specific goroutine counts or backend-selection heuristics, benchmark numbers, and error message strings that are not tied to a documented sentinel. Capabilities labeled experimental, planned or unsupported are governed by the compatibility classes below.

## Constructors, options, and typed validation

Supported packages follow one configuration convention:

- A required constructor is `New<Type>` and returns `(T, error)` when it must reject invalid inputs. Invalid configuration and arguments wrap `errs.ErrInvalidArgument`; state errors wrap `errs.ErrInvalidState`.
- An explicit default constructor is `Default<Type>` or `Default<Type>Config` and returns a populated value equivalent to the documented zero value.
- A configuration struct documents which zero values select defaults. Its `Validate() error` method checks the typed configuration only: it does not allocate, open a listener or connection, start a worker, or read a file, so callers can validate before construction.
- Constructors that accept a configuration either call its `Validate()` method or normalize only the documented zero values. An invalid non-zero value is not silently accepted.
- Resource-owning values document `Close` or `Stop`. Values that contain a mutex or worker state document that they must not be copied after first use.

Runnable examples for the core workflows are Go example functions rendered by pkg.go.dev: `tensor.From`, `autograd.Tape`, `training.NewTrainLoop`, `inference.NewSession`, `data.NewSample`, `compiler.LowerGraph`, and `distributed.ShardRanges`.

## Advanced and internal surface

The following surfaces are deliberately outside the supported public API until their contracts stabilize:

- The accelerator packages in the table below are Experimental. They are opt-in, build-tagged where noted, and never required by the Pure Go CPU path.
- `compiler` graph placement that consumes accelerator registrations, backend-selection heuristics, worker-count tuning, and plan fingerprints beyond their documented contracts are internal for compatibility purposes.
- Unexported identifiers, `app/` composition and adapters, `cmd/` internals, test helpers, `testdata/` fixtures, and `package main` code are not a public contract.
- Concrete remote Hub transports and authentication adapters are supplied by applications; only the provider-neutral `src/hub` interfaces documented in the registry guide are part of the published surface.
- In-process extension loading validates descriptors but is not a security sandbox for untrusted third-party code. Extension execution isolation is not a supported guarantee.
- `src/extension` custom operator registration (`OperatorDescriptor`, `TensorType`, `OperatorRegistry`, `OperatorLifecycle`, `CurrentCompatibility`, `RunConformance`) is Experimental under [ADR-0018](../adr/0018-extension-operator-registration.md). It runs compile-time inference and lifecycle hooks in-process and never claims OS sandbox isolation.
- `src/extension` process-isolated metadata boundary (`IsolationMode`, `ProcessRequest`, `ExecRunner`, `DescribeProcess`, `ConformanceProcess`) is Experimental under [ADR-0019](../adr/0019-extension-process-isolation.md). It provides a separate-process JSON boundary for metadata/conformance only; it does not load untrusted code in-process and does not provide OS sandboxing.

## Compatibility classes

| Class | Meaning | Change rule |
|---|---|---|
| Supported | Documented, tested and presented as a usable contract | Source and behavior compatibility rules apply |
| Experimental | Exported and documented but explicitly labeled experimental | May change or be removed in a prerelease or minor release; patch releases avoid breaking changes unless required for correctness or security |
| Deprecated | Still supported but scheduled for removal | Kept for at least one later minor release, or one major release after `v1.0.0`, with a documented replacement |
| Internal | Not documented as a contract | No compatibility guarantee |

All supported APIs follow SemVer versioning; the guarantee level depends on the release line (`v0.x` before `v1.0.0`, `v1.x` from `v1.0.0` onward) as described above. The class label controls how a change is released; it does not turn a contract into a long-term compatibility promise beyond the stated version support windows.

## Accelerator API status

The optional accelerator packages are opt-in reference and adapter surfaces and are **Experimental**:

| Package | Documented surface | Build tag | Class |
|---|---|---|---|
| `src/accelerator` | device and capability selection, backend and adapter registration, coverage matrix, placement, resource budget, transfer receipt and error taxonomy | none (contract only) | Experimental |
| `src/gpu` | reference GPU discovery, bounded transfer, device tensor, precision policy and reference kernel set | `gotorch_gpu` | Experimental |
| `src/tpu` | reference TPU adapter and registration | `gotorch_tpu` | Experimental |
| `src/npu` | reference NPU adapter and registration | `gotorch_npu` | Experimental |

The following rules apply to every surface in the table:

- Before `v1.0.0`, the `v0.x` minor rules above apply: a minor release may change an experimental accelerator surface without a major version.
- After `v1.0.0`, a breaking change or removal of an experimental accelerator surface requires a `MINOR` release and a release-note entry. Patch releases avoid breaking changes unless correctness or security requires one.
- Adding a device kind, capability bit, operator or coverage entry is additive. Removing or renaming one, narrowing accepted dtypes or shapes, or changing a documented tolerance is breaking for that surface.
- Build-tag behavior is part of the contract. Without `gotorch_gpu`, `gotorch_tpu` or `gotorch_npu`, the corresponding surface is absent as documented: `gpu.Discover` returns an empty result, and `NewTPUAdapter` and `NewNPUAdapter` return `nil`. Changing that behavior is breaking.
- Declared capability bits, coverage entries and support-matrix labels are metadata. A status of `experimental` or `unsupported` is not an execution guarantee, and a passing fixture does not promote a mapping.

Promotion from Experimental to Supported requires published parity and benchmark evidence for the affected surface, a support matrix naming versions, dtypes and operations, hardware-free CI coverage, and an explicit update to this document and the release notes. Removing an experimental label without that promotion is a breaking change.

The Pure Go CPU path remains Supported and never depends on an accelerator package, build tag or vendor library. Graph placement in `compiler` that consumes accelerator registrations is not yet documented as a public contract and is internal for compatibility purposes.

Recorded evidence for these surfaces is in [accelerator parity and benchmark evidence](ACCELERATOR_EVIDENCE.md). Version support windows are in the [support policy](SUPPORT_POLICY.md).

## Breaking and compatible changes

A change is breaking when it:

- removes or renames an exported identifier, constant, field, command, flag or schema field;
- changes a function signature, method set, interface, type, zero value or documented default;
- narrows accepted inputs, rejects previously valid values or changes ownership, aliasing, lifetime or cancellation semantics;
- changes `errors.Is`/`errors.As` identity for a documented error or changes an exit code or CLI error code;
- changes a serialized format so that a previously valid artifact is rejected without an explicit compatibility path;
- changes a documented numerical tolerance, shape or dtype rule, or a published interoperability boundary;
- removes an experimental label without promoting the contract through this policy.

Compatible changes include adding an exported identifier, adding an optional field that older readers ignore under a documented schema rule, adding a command or flag without changing existing output, widening accepted inputs without changing prior results, and fixing behavior to match its documented contract.

## Deprecation procedure

Deprecating a supported contract is a release activity, not a code-only edit:

1. Announce in the changelog of the release that introduces the deprecation: the successor (or the explicit statement that there is none), the last version that will carry the surface, and the migration step.
2. Mark every exported identifier in the deprecated surface with a `Deprecated:` doc comment naming the replacement and the removal release.
3. Keep behavior and tests intact for the published window in the compatibility-class table (at least one later minor release, or one major release after `v1.0.0`), and keep compatibility tests exercising the deprecated path until removal.
4. Remove only in the first release after the window closes, at the version bump its class requires, with a changelog entry and migration notes in the same change.

There is no deprecation register file: the changelog announcement plus `Deprecated:` markers are the register. At the `v0.2.7` baseline no supported API carries a `Deprecated:` doc marker; any future entry must appear in both places.

## Experimental promotion and removal

The accelerator rules above are the instance; the general procedure for every experimental surface is:

- **Promotion to Supported** requires: parity/differential evidence against the Pure Go reference path where a reference exists, a support matrix naming versions/dtypes/operations/platforms, hardware-free CI coverage for the surface, benchmark evidence where performance is claimed, and an explicit update to this document and the release notes in the same change. A capability bit, coverage entry, or passing fixture alone never promotes a surface.
- **Removal or breaking change** of an experimental surface after `v1.0.0` requires at least a `MINOR` release and a release-note entry; patch releases avoid it unless correctness or security requires it, in which case the advisory/migration rules below apply.
- Before `v1.0.0`, experimental surfaces follow the `v0.x` minor rules. Removing an experimental *label* without the promotion evidence is a breaking change at the promoted class.

## Change process

- Every change that touches the public API must state its compatibility class and version impact in the change description.
- Fundamental cross-package contract changes require an architecture decision record and must update this document, the affected API page and tests in the same change.
- Breaking changes require a CHANGELOG entry and migration notes before the tag is created.
- Serialization and CLI contract changes require compatibility tests with fixtures from the previous published format.
- Every pull request runs the API compatibility gate (`.github/scripts/check-api-compat.ps1`, diffing normalized `go doc -all` declarations against the PR base). Flagged candidates must be triaged by a reviewer as compatible (for example call-compatible variadic additions or documented format-version constant bumps whose readers still accept the previous version) or the change carries the `api-breaking-approved` label and the required version bump; a breaking change cannot enter a patch release silently.
- Documentation validation, native platform CI and the release checklist must pass before a version is tagged.
- Security fixes that cannot wait for the normal deprecation cycle are published with an advisory, the smallest safe version bump and an explicit migration step.

Current gaps are listed in [known limitations](KNOWN_LIMITATIONS.md). Version maintenance rules are in [support policy](SUPPORT_POLICY.md), and the procedure for applying a change is in [upgrade and migration notes](MIGRATION.md). See [ADR-0009](../adr/0009-versioning-and-api-compatibility.md) for the decision record and [Publishing GoTorch on pkg.go.dev](PUBLISHING.md) for tagging steps.
