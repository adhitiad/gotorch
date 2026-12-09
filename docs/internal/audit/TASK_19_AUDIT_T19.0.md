# Registry and Artifact Supply-Chain Audit — T19.0

> **Status:** T19.0 audit evidence complete. This record inventories the implementation and tests; it is not a declaration that every external registry provider or model format is supported.
> **Reviewed:** 9 December 2026
> **Branch and baseline:** main, commit 5b45e593d8d079ead5b92bfccfd89b989aba20ab
> **Scope:** model manifest, registry interfaces, local provider, content-addressed storage, import, integrity/signature verification, capability resolution, lifecycle, tenant boundaries, and tests.

## 1. Executive summary

The repository has a usable local-first model registry implementation. Its supported reference provider is a local filesystem provider backed by a metadata registry and SHA-256 content-addressed storage. It can import bounded artifacts, persist a versioned manifest, verify artifact digests, optionally apply an Ed25519 signature policy, resolve immutable model revisions against declared runtime capabilities, and manage aliases, pins, retention, and garbage collection.

This evidence supports the implementation claims in the registry guide. It does not establish a hosted registry service, a general remote object-storage provider, KMS/HSM integration, or compatibility with every model artifact that can be described by the manifest.

## 2. Source inventory

| Concern | Implementation | Observed contract |
| --- | --- | --- |
| Registry interfaces | [store.go](../../../src/registry/store.go) | Typed ArtifactStore and ModelRegistry boundaries. |
| Metadata and limits | [registry.go](../../../src/registry/registry.go) | Bounded registry entries, lookup, resolve, parse, and atomic file persistence. |
| Versioned model manifest | [model_manifest.go](../../../src/registry/model_manifest.go), [model_manifest_validate.go](../../../src/registry/model_manifest_validate.go), [model_manifest_interchange.go](../../../src/registry/model_manifest_interchange.go) | Closed-field parsing and schema validation. Schema v2 carries interchange metadata; legacy schema v1 remains readable. |
| Local provider | [local_provider.go](../../../src/registry/local_provider.go) | Safe local root, lookup/list/publish, context checks, tenant removal, and artifact-path resolution. |
| Content-addressed storage | [cas.go](../../../src/registry/cas.go), [content.go](../../../src/registry/content.go) | SHA-256 content identity, bounded writes/opens, verification, and corruption detection. |
| Local manifest import | [import.go](../../../src/registry/import.go) | Staging directory, bounded copy, path containment, digest checks, and atomic publication. |
| Remote manifest import seam | [import_remote.go](../../../src/registry/import_remote.go), [hub_adapter.go](../../../src/registry/hub_adapter.go) | BlobDownloader abstraction and HubBlobDownloader adapter; it is not a general hosted registry provider. |
| Digest and signature policy | [verification.go](../../../src/registry/verification.go) | Artifact digest verification, optional Ed25519 verification, trust roots, revocation policy, and activation decision. |
| Capability resolution | [resolve.go](../../../src/registry/resolve.go) | Compatible, unsupported, and policy-rejected outcomes against runtime capabilities. |
| Alias and retention lifecycle | [lifecycle.go](../../../src/registry/lifecycle.go) | Alias promotion/rollback, revision pins, and garbage collection aware of active revisions. |
| Tenant boundaries | [tenant.go](../../../src/registry/tenant.go) | Tenant-owned lookup, publish checks, and tenant offboarding behavior. |

## 3. Manifest and validation

The model manifest is a typed, versioned contract. The schema describes model identity and immutable revision, architecture, tokenizer, tensor artifacts, dtypes, quantization, adapter dependencies, operator requirements, context limits, runtime requirements, source, publisher, license, and provenance.

Schema v2 adds tensor schemas, operator/opset requirements, conversion reports, and tokenizer vocabulary metadata. Parsing rejects unknown or malformed fields according to the manifest contract. Validation covers identity, revision, artifact declarations, digests, tokenizer metadata, and schema invariants before the registry uses the manifest.

Relevant implementation and tests:

- Implementation: [model_manifest.go](../../../src/registry/model_manifest.go), [model_manifest_validate.go](../../../src/registry/model_manifest_validate.go), [model_manifest_interchange.go](../../../src/registry/model_manifest_interchange.go).
- Tests: [model_manifest_test.go](../../../src/registry/model_manifest_test.go).
- Interchange fixture: [manifest.json](../../../src/registry/testdata/polyglot-python/manifest.json) and [polyglot_fixture_test.go](../../../src/registry/polyglot_fixture_test.go).

## 4. Provider, content store, and import

The local provider keeps registry metadata in its configured root and stores artifact bytes in a content-addressed store. Paths are resolved under the provider root; unsafe traversal and symlink escapes are rejected. Artifact reads and writes are bounded by configured limits.

Local manifest import stages files away from the published model directory. Publication occurs only after the declared files pass validation and digest checks. The remote import method consumes a caller-supplied BlobDownloader and an origin policy; the included HubBlobDownloader delegates downloads to the hub fetcher. This is a remote retrieval adapter, not a hosted model-registry service or a remote object-store provider.

Relevant tests:

- Local provider: TestLocalProviderPublishLookupResolveList, TestLocalProviderImportAndRetrieveArtifact, TestLocalProviderRejectsUnsafePathAndBadContext.
- Local import: TestImportLocalManifestSuccessAndAtomic, TestImportLocalManifestDigestMismatchNoPublish, TestImportLocalManifestBoundsAndDuplicateRevision, TestImportLocalManifestPathEscapeAndSizeLimit.
- Remote import: TestImportRemoteManifestEndToEnd.
- CAS: TestCASPutVerifyOpenHas, TestCASDetectsTamperAndLimit, TestCASRejectsInvalidAddress.

## 5. Integrity, provenance, and activation

The verification path checks the digest and declared size of every artifact component before activation. Signature enforcement is policy-controlled. The built-in signature verifier supports Ed25519 and configured trust roots; activation is denied when the configured verification policy is not satisfied.

A SHA-256 digest establishes byte integrity against the expected manifest value. It is not, by itself, publisher authentication. Signature verification remains optional unless the application configures a policy requiring it. No KMS/HSM service integration or automatic remote trust-root distribution is claimed.

Relevant implementation and tests:

- Implementation: [verification.go](../../../src/registry/verification.go).
- Tests: TestVerifyManifestArtifactDigestsAndActivation, TestAuthorizeActivationSignaturePolicy, TestNewProvenanceRecordAndSecretGuard, TestVerifyManifestBundleDetectsTamper.

## 6. Capability-aware resolution and immutable lifecycle

ResolveManifest evaluates a manifest against declared runtime capabilities, including runtime version, architecture, tokenizer, dtype, operator/opset, features, and context limits. The result distinguishes compatible, unsupported, and policy-rejected outcomes. BindResolvedManifest carries the validated manifest into an immutable resolved-model value so mutable aliases do not silently replace the revision selected for a running request.

The local lifecycle supports aliases, promotion and rollback, pin/unpin, and garbage collection that accepts active revisions and respects pins and references.

Relevant implementation and tests:

- Resolver: [resolve.go](../../../src/registry/resolve.go); TestResolveManifest.
- Alias and lifecycle: [lifecycle.go](../../../src/registry/lifecycle.go); TestLocalProviderAliasPinAndGC; TestResolveByNameAliasAndRevision; TestImmutableRevisionAddConflict.

## 7. Tenant isolation

Tenant ownership is part of registry entries and provider operations. Tests cover lookup and resolution filtering, publish-owner mismatch, tenant offboarding, and metadata round-trip. The registry tenant checks are one boundary in the larger governance model; they do not replace application authorization or the credential and audit policies used by serving endpoints.

Relevant implementation and tests:

- Implementation: [tenant.go](../../../src/registry/tenant.go).
- Tests: TestTenantOwnedLookupIsolation, TestResolveAndListFilterByTenant, TestPublishPresetOwnerMismatchDenied, TestRemoveTenantOffboarding, TestOwnerSurvivesFileRoundtrip.

## 8. Test evidence and native platform verification

The repository includes parser fuzz targets, manifest validation tests, path and size-limit tests, digest-mismatch tests, import atomicity tests, signature-policy tests, resolver tests, lifecycle tests, tenant tests, and a Python-produced artifact fixture test suite. The ordinary Go test command executes fuzz seed cases; this audit does not claim a long-duration fuzz campaign.

Native Go CI verification:

- [Go CI run #319](https://github.com/adhitiad/gotorch/actions/runs/48252365286) completed successfully. Its native Windows AMD64, Linux AMD64, and Linux ARM64 test jobs passed.
- [Go CI run #320](https://github.com/adhitiad/gotorch/actions/runs/48252706204) completed successfully. Its native Windows AMD64, Linux AMD64, and Linux ARM64 release-verification jobs passed.
- These runs execute the repository's Go test suite, including registry package tests. They do not test an external hosted registry deployment.

## 9. Residual limits and accurate support statement

1. The local filesystem provider is the required reference implementation. A general hosted registry or remote object-storage provider is not implemented.
2. Remote manifest import is an adapter seam over BlobDownloader/HubBlobDownloader. It should not be described as a complete remote registry service.
3. Ed25519 and trust-root policy are available, but KMS/HSM and automated trust-root lifecycle integration are not present.
4. A valid manifest or digest does not imply a model can execute. ResolveManifest and the model-format compatibility guides define the supported subset.
5. Fuzz targets and seed cases are part of the test suite; no long-running fuzz campaign is claimed by this record.

## 10. Audit conclusion

T19.0's inventory and migration-path evidence is present. The implementation covers the local registry lifecycle and its declared bounded import/verification paths. The native Go CI matrix on Windows AMD64, Linux AMD64, and Linux ARM64 passed on the reviewed baseline, which supplies the platform evidence required by the current T19.8 checklist.

This audit closes the missing T19.0 evidence document. It does not broaden model-format support or introduce a hosted registry guarantee.