# TASK_38 Audit — T38.5 Adapter Conformance and Migration

> **Audit date:** 2026-12-12
> **Repository:** `adhitiad/gotorch`
> **Audited HEAD:** `afa140b` (branch `main`) plus the uncommitted T38.4+T38.5 working-tree change; no commit or push was made.
> **Stable package baseline:** `v0.2.7`; repository marker `VERSION=1.0.1-dev` is not a published release and is not changed by this task.
> **Environment:** `go1.27.4 windows/amd64`, Windows AMD64 host.
> **Status:** T38.5 implemented; local verification is recorded in §5 (race-detector run limited by the Windows host linker). TASK_38 is complete through T38.5. No support is claimed beyond the four migrated parsers and the subsets below.

## 1. Executive result

T38.5 migrates the four existing format paths onto the shared artifact contract without a flag-day rewrite:

- `NewDefaultArtifactAdapterRegistry` now registers SafeTensors, GGUF, native, and ONNX thin adapters.
- Direct parsers/loaders/executors are unchanged: `ReadSafetensorsFile`, `ParseGGUFFile`/`GGUFModelLoader`, `ReadNativeFile`/`StateDict`/`Checkpoint`, and `ImportONNX`/`ONNXExecutor` keep their APIs and tests.
- One reusable registry-level conformance harness drives all four built-in adapters through `InspectArtifact`/`OpenArtifact`.
- `ArtifactAdapterRegistry.Statuses()` reports a normalized compatibility status and local evidence links for every registered adapter/version range.
- All built-in adapter statuses remain `experimental`. Registration is not promoted to `supported`, and adapter readability is not reported as model assemblability or executability.

## 2. Migration map (no parser rewritten)

| Adapter | Existing parser reused | Loading | Read semantics | Explicit non-claims |
|---|---|---|---|---|
| SafeTensors (`SafetensorsArtifactAdapter`) | `decodeSafetensorsHeader`, `ReadSafetensorsFile` | Eager-copy | Header inspection without payload; owned tensor copies | Assemblable/executable/trainable false; assembly remains the decoder-only builder |
| GGUF (`GGUFArtifactAdapter`) | `ParseGGUFFile`, `GGUFFile.TensorFloat32`, `DequantizeGGMLTensor` | On-demand | Canonical manifest with reversed logical dims and nested `ggml-*` quantization; owned float32 tensors for decodable GGML types | Packed/lazy inference stays in `src/inference`; size-only GGML types inspect but reads fail `ErrUnsupportedOperation`; F16 materializes to float32 on read |
| Native (`NativeArtifactAdapter`) | `ReadNativeFile`, `NativeFile.StateDict`, `NativeFile.Checkpoint` | Eager | Digest-verified container inspection; owned tensor copies from decoded StateDict/checkpoint model | No canonical tensor manifest (payload offsets are internal); unknown payload kinds are rejected by the container/payload decoders |
| ONNX (`ONNXArtifactAdapter`) | `ImportONNX`, `ONNXModel` accessors | Eager | Full bounded parse for inspect/open; borrowed validated graph from the handle; initializer copies via `ONNXModel.Initializer` | External-data models rejected at adapter construction (direct importer remains the path); executable/assemblable/trainable false; execution remains `ONNXExecutor` |

Shared adapter helpers in `artifact_adapter_helpers.go` centralize locator validation, single-file inspection construction, parser-error-to-diagnostic mapping, shape-budget enforcement, and metadata accounting so the four adapters do not drift into four manifest/error dialects. `artifactAdapterParserError` preserves `ResourceLimitError` and context errors unwrapped, and maps parser failures to redacted `ArtifactDiagnosticError` codes otherwise.

GGUF specifics worth pinning:

- GGUF dimensions are stored fastest-axis-first. Canonical shapes reverse them into logical Go order; the flat element order is unchanged. The conformance fixture stores `[3,2]` and reads shape `[2,3]` with values `1..6`.
- Quantized tensors carry `StorageEncoding: "ggml-block"` plus per-tensor `ArtifactQuantization{Encoding: "ggml-<type>", Bits, GroupSize: block elements, WeightDType: <type>, ComputeDType: "float32"}`. Raw F32/F16 tensors carry canonical `float32`/`float16` dtypes with `raw` storage.
- `ReadTensor` is the Pure Go dequantized-float32 reference path. It is not the packed GGML dot/matvec path and does not claim kernel execution.

Native specifics worth pinning:

- Inspection validates magic/version/header digest/payload digest and metadata budget, but deliberately does not decode the payload.
- Open decodes only the known payload kinds (`nn.StateDict`, `training.Checkpoint` model state). The handle owns the decoded `nn.StateDict`; `ReadTensor` returns `StateDict.Get` copies (owned) after rank/dimension/element budget checks, and closes the copy on any rejection.

ONNX specifics worth pinning:

- There is no header-only importer, so adapter inspection performs the same bounded full parse as open and immediately closes that model. This is slower than SafeTensors header inspection and is documented as such.
- `GraphArtifactHandle.ReadGraph` is borrowed: the borrower must not close the model or retain it past handle close. The handle owns initializer tensors and releases them on `Close`.
- Constructing the adapter with `AllowExternalData: true` is an explicit `ErrUnsupportedOperation`, not a silent downgrade.

## 3. Compatibility status and evidence model

`artifact_status.go` adds:

- `ArtifactAdapterStatus` — format, kind, version range, `SupportStatus`, capabilities, effective limits, and sorted local evidence references.
- `ArtifactAdapterStatusProvider` — optional adapter interface (`AdapterStatus()`) for declaring status/evidence.
- `ArtifactAdapterRegistry.Statuses()` — one normalized status per registered adapter, in the same deterministic order as `Adapters()`.

Normalization is deliberate: format/kind/version/capabilities/limits always come from the adapter itself. A provider declaration is honored only for status (`experimental`/`supported`) and sanitized evidence; mismatched formats, planned/unsupported claims for a registered adapter, URL/backslash evidence, duplicate evidence, or any other invalid declaration fall back to `experimental` with generic registration/lifecycle evidence. `Validate()` additionally rejects supported-without-evidence, decompression/budget inconsistency, out-of-known-range versions, and unsorted/duplicate/non-local evidence.

Built-in statuses (all `experimental`, each with doc/test evidence links):

| Format | Version range | Evidence anchors |
|---|---|---|
| GGUF | 2..3 | MODEL_INTEROP universal-contract section, `TestGGUFParseGoldenFile`, `TestArtifactAdapterConformance` |
| Native | 1 | MODEL_INTEROP universal-contract section, `TestNativeStateRoundTrip`, `TestArtifactAdapterConformance` |
| ONNX | IR 7..10 | MODEL_INTEROP universal-contract section, `TestT113ONNXShapeInference`, `TestArtifactAdapterConformance` |
| SafeTensors | 1 | MODEL_INTEROP universal-contract section, `TestSafetensorsArtifactAdapterOpenReadAndLifecycle`, `TestArtifactAdapterConformance` |

`TestDefaultArtifactAdapterRegistryStatuses` pins count/order/range/status/evidence and that status capabilities/limits equal the registered adapters. `TestArtifactAdapterStatusNormalizeAndValidate` proves a bogus provider (wrong format, supported, no evidence) is normalized back to the adapter's real fields, and that direct status validation rejects URL evidence and supported-without-evidence.

## 4. Reusable conformance harness

`runArtifactAdapterConformance` (`artifact_conformance_test.go`) is format-agnostic: a case supplies an adapter, valid/malformed locators, expected kind/version, and optional tensor/graph verifiers. For every case it proves, through the public registry helpers:

1. Registration succeeds and `Statuses()` yields exactly one valid status derived from the adapter with non-empty evidence.
2. `InspectArtifact(valid)` identifies the expected format/kind/version (or adapter range), manifest format/kind agree, capabilities equal the adapter declaration, diagnostics validate, and any tensor manifest validates under adapter limits.
3. Pre-cancelled contexts fail `InspectArtifact`/`OpenArtifact` with `context.Canceled` and publish no handle.
4. Malformed fixtures fail both inspect and open with no handle; structured diagnostics remain valid/redacted.
5. Three open/read/close cycles: handle inspection matches direct inspection; storage reads verify values, missing-tensor errors are `ErrMissingWeights`, cancelled reads are `context.Canceled`; four concurrent reads succeed; graph reads return the identical borrowed model.
6. Ownership/lifetime: the storage tensor read in cycle 0 is retained, verified again after handle close, then closed by the test (owned); graph models are never closed by the borrower.
7. Double `Close` is idempotent; `Inspection`, storage reads, and graph reads after close fail with `ErrInvalidState`.

Built-in cases (`artifact_conformance_adapters_test.go`, `TestArtifactAdapterConformance`):

| Case | Valid fixture | Tensor/graph proof | Malformed fixture |
|---|---|---|---|
| SafeTensors | `WriteSafetensorsFile` fixture, `a.weight` float32 `[2,2]` | Values `[1,2,3,4]` | Truncated payload |
| GGUF | `buildGGUF` v3 golden tensors | `a.f32` read as shape `[2,3]`, values `1..6` | Truncated payload |
| Native | `WriteNativeStateFile` with `weight` | float32 `[1.5,-2,3]` | Truncated container |
| ONNX | Built `Add` graph (IR 8/opset 13) exported with `MarshalONNX` | Borrowed graph: one Add node, initializer `w = [1,2,3,4]` | Non-protobuf bytes with ONNX override |

Additional adapter guards: `TestGGUFArtifactAdapterRejectsOversizedCanonicalDimension` (contract `MaxDimension` rejects a 2048-wide GGUF tensor as `ResourceLimitError`) and `TestONNXArtifactAdapterRejectsExternalDataDeclaration`.

## 5. Verification record

Commands run from the repository root on the audited working tree:

| Command | Result |
|---|---|
| `go test ./src/interop -run 'TestArtifactAdapterConformance|TestArtifactAdapterStatus|TestDefaultArtifactAdapter|TestGGUFArtifactAdapter|TestONNXArtifactAdapter' -count=1 -v` | pass (SafeTensors/GGUF/Native/ONNX conformance subtests + status tests) |
| `go test ./src/interop -count=1` | pass |
| `gofmt -l .` | clean |
| `go test ./...` | pass |
| `go vet ./...` | pass |
| `powershell -NoProfile -ExecutionPolicy Bypass -File .github/scripts/validate-docs.ps1` | pass (`Validasi dokumentasi dan cakupan API lulus.`) |
| `GOOS=windows GOARCH=amd64 go build ./...` | pass |
| `GOOS=linux GOARCH=amd64 go build ./...` | pass |
| `GOOS=linux GOARCH=arm64 go build ./...` | pass |
| `go test -race ./src/interop -run TestArtifactAdapterConformance -count=1` | not completed on this Windows host: the local zig linker fails before tests start (`unable to find dynamic system library "synchronization"`). CI runs race on Linux; treat local race as not run, not as a pass. |

## 6. Residual risks and explicit non-claims

- **Statuses stay experimental.** Conformance proves lifecycle/contract behavior on synthetic fixtures and existing parser golden files; it does not promote any format mapping to `supported` or prove parity against external producers.
- **GGUF read subset.** Only GGML types with a Pure Go decoder can be read as tensors. Size-only K-quant types (except Q6_K, which has a decoder) inspect and appear in canonical manifests but fail `ReadTensor` explicitly. F16 tensors materialize as float32 on read; the canonical manifest still records storage dtype `float16`.
- **Native opacity.** Because native payload offsets are internal to the StateDict/checkpoint binary formats, native inspections carry no canonical tensor manifest and no outer-file byte ranges. Consumers needing ranges must use SafeTensors/GGUF canonical manifests.
- **ONNX inspection cost and external data.** ONNX adapter inspection is a full parse (no header-only path), and external-data models are rejected by the adapter. Registry selection still requires an explicit ONNX override because ONNX has no magic header.
- **Read-time budgets remain cooperative.** T38.5 does not change T38.4 semantics: deadlines use `context.Context`, are not preemptive timers, and are not a sandbox.
- **Registry default changed.** `NewDefaultArtifactAdapterRegistry` now returns four adapters instead of one. Callers needing the old SafeTensors-only surface can register `NewDefaultSafetensorsArtifactAdapter` themselves; direct `OpenArtifact` on GGUF/native/ONNX now succeeds (subject to the subsets above) instead of returning `not_registered`.
- **Race evidence is CI-owned.** Concurrent-read conformance ran without the race detector locally due to the Windows linker limitation above.

## 7. Addendum 2026-12-12 — bug-hunt follow-up (T38.5 code)

A whole-codebase bug hunt after T38.5 found and fixed three issues in the
new adapter code; the historical sections above are kept as written at
T38.5 completion:

- `GraphArtifactHandle.ReadGraph` now returns an **owned** model
  re-imported per call instead of a borrowed pointer into the handle.
  The borrowed design let a concurrent handle `Close` race a legitimate
  borrower (`ONNXModel.Close` deleting initializers while the borrower
  reads them). Callers must close models returned by `ReadGraph`;
  handle `Close` no longer touches already-issued models.
- Adapter constructors now clamp parser limits into internally-valid
  intersections (ONNX message/file, native header/file), and the
  SafeTensors adapter stores the intersected parser limits so
  `Limits()` is enforced on the direct inspect/open path, not only
  reported.
- Detection and adapter entry points stat before opening and reject
  non-regular files (FIFO/device paths could block `os.Open` forever
  outside the read-time budget), and stat/open errors are sanitized to
  `fs.ErrNotExist`/`fs.ErrPermission` without local paths.

## 8. Conclusion

T38.5 is complete: all four existing parsers are migrated as thin, honestly-scoped adapters behind one registry; every registered adapter/version has a normalized status with evidence links; and one reusable conformance harness proves lifecycle, malformed-input, ownership, concurrency, and repeated-cycle behavior without regressing existing format paths. TASK_32 T32.1 can consume the completed T38.0–T38.5 contract.
