# TASK_38 Audit — T38.4 Security, Resource Budgets and Extension Boundary

> **Audit date:** 2026-12-12
> **Repository:** `adhitiad/gotorch`
> **Audited HEAD:** `afa140b` (branch `main`) plus the uncommitted T38.4 working-tree change; no commit or push was made.
> **Stable package baseline:** `v0.2.7`; repository marker `VERSION=1.0.1-dev` is not a published release and is not changed by this task.
> **Environment:** `go1.27.4 windows/amd64`, Windows AMD64 host.
> **Status:** T38.4 implemented and verified. T38.5 adapter conformance/migration remains open; no GGUF/ONNX/native adapter support is claimed by this audit.

## 1. Executive result

T38.4 closes the contract-level security gap left by T38.0–T38.3:

- every adapter now declares the resource budget it actually enforces;
- the contract and parser budgets are reconciled instead of one overstating the other;
- SafeTensors dimension and metadata budgets are enforced before payload work;
- manifest parser depth is a limit error, not a generic serialization error;
- adapter read time is a cooperative context deadline with late-handle rollback;
- remote locators are rejected rather than implied;
- diagnostic messages reject paths/URLs and unsafe messages are redacted;
- external PyTorch conversion states explicitly that operator trust is not an OS sandbox;
- pickle prohibition remains enforced by the existing compatibility audit;
- adversarial, limit, redaction and fuzz coverage was added.

No new format parser, loader, registry or downloader was introduced. T38.4 is additive to the T38.0–T38.3 contract and does not migrate GGUF/ONNX/native adapters.

## 2. Threat model and boundaries

| Boundary | Untrusted input | Enforced control |
|---|---|---|
| Artifact locator | Caller-supplied path | Local path only; any `://` scheme returns `errs.ErrUnsupportedOperation`; no network I/O |
| Detection | File header bytes | Bounded prefix read; contract header/rank/dimension/element/metadata/depth limits passed to the SafeTensors header decoder |
| Artifact manifest | JSON bytes | Byte limit, strict unknown/duplicate-key rejection, parser-depth budget, file/count/total-byte/string limits, digest and provenance rules |
| Canonical tensor manifest | JSON bytes and tensor declarations | Same manifest limits plus rank, per-dimension, element-count and byte-range checks |
| Adapter registration | Adapter limits/capabilities | Budget validation; decompression capability requires a positive decompressed-byte budget, and a non-decompressing adapter must declare zero |
| Adapter read | `Inspect`/`Open` | `context.WithTimeout` from `ArtifactAdapter.Limits().MaxReadTime`; expired budget closes any returned handle and publishes nothing |
| Diagnostics | Messages and formatted values | Max 512 bytes, no path separators, no URLs; unsafe formatted diagnostics are replaced by a redacted diagnostic |
| External converter | PyTorch pickle payload | Never unpickled in core; separate converter workflow requires explicit `TrustedExecutionAcknowledged` and a pinned version; acknowledgement is not a sandbox |
| Provenance/integrity | Manifest provenance and digests | `source_url` must be `http(s)` without userinfo; digest syntax validated; digests are integrity checks, not authentication |

## 3. Budget model

### 3.1 Contract defaults (`DefaultArtifactContractLimits`)

| Limit | Default | Meaning |
|---|---|---|
| `MaxHeaderBytes` | 1 MiB | Maximum detection/container header prefix |
| `MaxManifestBytes` | 1 MiB | Maximum manifest JSON bytes |
| `MaxStringBytes` | 4096 | Maximum individual string field |
| `MaxFiles` | 1024 | Maximum manifest file entries |
| `MaxTensors` | 100000 | Maximum manifest tensor entries |
| `MaxRank` | 16 | Maximum tensor rank |
| `MaxDimension` | 1<<40 | Maximum single dimension |
| `MaxElements` | 1<<40 | Maximum elements per tensor |
| `MaxTotalBytes` | 1<<40 | Maximum declared file bytes |
| `MaxMetadataBytes` | 64 KiB | Maximum accumulated metadata key+value bytes |
| `MaxParserDepth` | 32 | Maximum JSON nesting depth in 1..256 |
| `MaxDecompressedBytes` | 0 | Zero means no decompression |
| `MaxReadTime` | 5 minutes | Cooperative per-operation read deadline |

`ArtifactContractLimits.Validate` rejects zero/negative size and count limits, parser depth outside `1..256`, a negative decompression budget, and a non-positive read budget.

### 3.2 SafeTensors parser defaults (`DefaultSafetensorsLimits`)

| Limit | Default |
|---|---|
| `MaxFileBytes` | 1 GiB |
| `MaxHeaderBytes` | 1 MiB |
| `MaxTensors` | 4096 |
| `MaxShapeRank` | 8 |
| `MaxDimension` | 1<<40 |
| `MaxElements` | 1<<26 |
| `MaxStringBytes` | 4096 |
| `MaxMetadataBytes` | 64 KiB |

`MaxMetadataBytes` counts accumulated `len(key)+len(value)` bytes across metadata entries. It is enforced during decode and write before entries are stored. `MaxDimension` is checked before shape construction and element-count math.

### 3.3 Effective SafeTensors adapter budget

`NewSafetensorsArtifactAdapter` reports the intersection of contract and parser budgets through `Limits()`:

- header 1 MiB;
- tensors 4096;
- rank 8;
- dimension 1<<40;
- elements 1<<26;
- strings 4096;
- metadata 64 KiB;
- total bytes limited to the 1 GiB parser file cap;
- decompressed bytes 0 (`Decompresses` false);
- read time 5 minutes.

The adapter rejects a non-zero `MaxDecompressedBytes` at construction. Registration independently rejects `Decompresses == true` with a zero budget and a zero budget with `Decompresses == false`.

## 4. Implementation map

| Concern | Source | Notes |
|---|---|---|
| Extended limits | `src/interop/artifact_contract.go` | Dimension, elements, metadata bytes, parser depth, decompressed bytes, read time |
| Decompression capability | `src/interop/artifact_contract.go` | `ArtifactCapabilities.Decompresses` and consistency validation |
| Diagnostic redaction | `src/interop/artifact_contract.go` | Path/URL rejection plus redaction fallback in `newArtifactDiagnosticError` |
| Adapter budget declaration | `src/interop/artifact_adapter.go` | `ArtifactAdapter.Limits`; registration validation |
| Read-time budget | `src/interop/artifact_adapter.go` | `artifactAdapterReadContext`; `OpenArtifact`/`InspectArtifact`; late handle closed |
| Remote locator rejection | `src/interop/artifact_adapter.go` | `validateArtifactLocalPath` rejects `://` |
| SafeTensors effective limits | `src/interop/artifact_safetensors_adapter.go` | Contract/parser intersection; no decompression |
| SafeTensors parser budgets | `src/interop/safetensors.go`, `safetensors_reader.go`, `safetensors_writer.go` | Dimension and metadata bytes on read and write |
| Detection budgets | `src/interop/artifact_detect.go` | Uses contract limits instead of hardcoded element cap |
| Manifest parser depth | `src/interop/artifact_json.go` | `ResourceLimitError{Limit: "artifact_parser_depth"}` |
| Canonical tensor budgets | `src/interop/artifact_tensor.go` | Dimension and element limits |
| Converter trust wording | `src/interop/pytorch_conversion.go` | Acknowledgement is operator trust, not an OS sandbox |
| Pickle guardrail | `src/interop/compatibility_audit_test.go` | `TestCompatibilityAuditNoPickleUnpickleInCore` scans core source for gob/pickle/torch load tokens |

## 5. Adversarial and limit evidence

New or extended tests in `src/interop/artifact_security_test.go`, `src/interop/safetensors_test.go`, `src/interop/artifact_manifest_test.go` and `src/interop/fuzz_test.go`:

| Test | Proves |
|---|---|
| `TestArtifactContractLimitsRejectInvalidExtendedBudgets` | Zero dimension/element/metadata/depth/read budgets, depth > 256, and negative decompression budgets are rejected |
| `TestArtifactAdapterLimitDeclarationValidation` | Invalid adapter budgets and decompression/budget mismatches are rejected atomically at registration |
| `TestArtifactAdapterReadTimeBudgetIsCooperative` | An adapter blocking on `ctx.Done()` returns `context.DeadlineExceeded`; a handle produced after expiry is closed and not published |
| `TestSafetensorsAdversarialBudgetsRejectBeforePayload` | A header declaring a 1024-element tensor with no payload is rejected by `MaxDimension`; metadata over budget is rejected; writer paths enforce the same budgets |
| `TestArtifactManifestParserDepthBudget` | Deep JSON returns `ResourceLimitError` for artifact and canonical tensor manifests at both custom and default depth limits |
| `TestCanonicalTensorManifestRejectsDimensionAndElementBudgets` | Canonical tensors reject per-dimension and element-count overruns |
| `TestArtifactDiagnosticRedaction` | Paths and credential-bearing URLs are rejected as diagnostics; formatted unsafe values are redacted; a real truncated-file inspection diagnostic leaks neither the temp directory nor the file basename |
| `TestArtifactRemoteLocatorAndTrustBoundary` | `https://`, `s3://` and `file://` locators are rejected with `ErrUnsupportedOperation` |
| `TestDefaultArtifactAdapterDeclaresHonestBudgets` | Default SafeTensors adapter declares no decompression and no budget larger than the parser can enforce |
| `FuzzArtifactContractParsers` | Detection, `ParseArtifactManifest` and `ParseCanonicalTensorManifest` stay bounded under arbitrary input; successful parses re-marshal successfully |
| `TestSafetensorsRejectsMalformedHeaders` / `TestSafetensorsReadFileEnforcesFileLimit` | Existing header/file limits still return `ResourceLimitError` after the budget changes |
| `TestCompatibilityAuditNoPickleUnpickleInCore` | Core `src/interop` source still contains no gob/pickle/torch-load call sites |

Rejection ordering: SafeTensors checks file/header length, tensor count, shape rank, each dimension and element count before `shape.New`/payload allocation; metadata bytes are accumulated before insertion. A failing contract or parser check returns before a handle or tensor file is published. The adapter `Open` inspects first and only then reads payload; `OpenArtifact` closes any handle that arrives after its read deadline or fails inspection verification.

## 6. Verification record

Commands run from the repository root on the audited working tree:

| Command | Result |
|---|---|
| `gofmt -l .` | no output (clean) |
| `go test ./src/interop` | pass |
| `go test ./...` | pass (all packages) |
| `go vet ./...` | pass |
| `go test ./src/interop -run '^$' -fuzz '^FuzzArtifactContractParsers$' -fuzztime 15s` | pass; 89,108 executions, 127 new interesting inputs, no crash |
| `GOOS=windows GOARCH=amd64 go build ./...` | pass |
| `GOOS=linux GOARCH=amd64 go build ./...` | pass |
| `GOOS=linux GOARCH=arm64 go build ./...` | pass |
| `powershell -NoProfile -ExecutionPolicy Bypass -File .github/scripts/validate-docs.ps1` | pass (`Validasi dokumentasi dan cakupan API lulus.`) |
| `go test -race ./src/interop` | **not run to completion**: the local Windows race link failed in the zig/`synchronization` toolchain before tests started. CI runs race on Linux; this is an environment limitation, not a test failure. |

Focused package tests were also exercised through `go test ./...`; no test was skipped or suppressed.

## 7. Residual risks and explicit non-claims

- **Read time is cooperative.** An adapter that ignores `ctx` is not preemptively stopped. The deadline bounds well-behaved adapters and prevents publishing a late handle; it is not a sandbox.
- **No decompression is implemented in `src/interop`.** `MaxDecompressedBytes` exists so future adapters must declare a budget; the SafeTensors adapter declares zero. There is no gzip/zlib/zip payload decoder in this package.
- **Remote artifacts are caller-managed.** The contract rejects URL locators and performs no network I/O. Downloading, transport authentication, TLS, and post-download verification remain the caller's responsibility; a downloaded file is still untrusted.
- **Integrity is not authenticity.** SHA-256 digest syntax and byte-range consistency are checked, but an unkeyed digest does not prove who produced an artifact. Signing is outside this contract.
- **Converter isolation is not provided.** `TrustedExecutionAcknowledged` records operator trust and a pinned converter version; it does not sandbox the converter process, restrict filesystem/network access, or make pickle payloads safe to parse in core.
- **Only the SafeTensors adapter is registered by default.** GGUF/ONNX/native remain content-detectable but `not_registered` until T38.5 migration; this audit claims no adapter conformance for them.
- **Fuzzing is bounded smoke evidence.** A 15-second run found no crash but does not prove absence of faults.

## 8. Conclusion

T38.4 is complete: the contract now states and enforces per-adapter file/tensor/rank/dimension/element/byte/metadata/decompression/depth/read-time bounds, treats local and remote artifacts as untrusted, keeps pickle out of core, separates converter trust from sandboxing, and redacts unsafe diagnostics. T38.5 remains the next open workstream for reusable adapter conformance tests and incremental GGUF/ONNX/native migration.
