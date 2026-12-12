# `interop` package

> Status: `Implemented` — the compatibility matrix, Safetensors/native/ONNX exchange, Hugging Face metadata and sharded weight loading, decoder-only assembly with model-bundle export/load, compatibility manifests, and the shared artifact/tensor manifests with built-in SafeTensors/GGUF/native/ONNX adapters are available · Import: `github.com/adhitiad/gotorch/src/interop`

## Summary

`interop` defines known formats, the operator/dtype matrix, resource limits, Safetensors readers/writers, the versioned native format, ONNX import/export, Hugging Face config parsing, and the shared model-artifact contract implemented by format adapters. All external files are treated as untrusted data and read with explicit bounds.

## Available usage

```go
package main

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/tensor"
)

func main() {
	if err := interop.ValidateMatrix(); err != nil {
 panic(err)
	}
	fmt.Println(interop.Summary())

	if err := interop.ValidateDType(interop.FormatSafetensors, "F32"); err != nil {
 panic(err)
	}
	mapping, ok := interop.LookupOperator("Add", 13)
	fmt.Println(ok, mapping.Status, mapping.SupportsDType(dtype.Float32))

	limits := interop.DefaultSafetensorsLimits()
	weight, err := tensor.From([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
 panic(err)
	}
	defer weight.Close()

	path := filepath.Join(os.TempDir(), "gotorch-contoh.safetensors")
	entries := []interop.SafetensorsWriteEntry{{Name: "fc.weight", Tensor: weight}}
	if err := interop.WriteSafetensorsFile(path, entries, map[string]string{"format": "contoh"}, limits); err != nil {
 panic(err)
	}

	file, err := interop.ReadSafetensorsFile(path, limits)
	if err != nil {
 panic(err)
	}
	meta, found := file.Metadata("fc.weight")
	fmt.Println(file.Names(), meta, found)
	restored, err := file.Tensor("fc.weight")
	if err != nil {
 panic(err)
	}
	defer restored.Close()

	var limitErr *interop.ResourceLimitError
	small := limits
	small.MaxTensors = 0
	if err := interop.WriteSafetensorsFile(path, entries, nil, small); errors.As(err, &limitErr) {
 fmt.Println("ditolak:", limitErr.Limit)
	}
}
```
### ONNX import/export

The example below creates a small ONNX graph, writes it, imports it again, and then exports it.

```go
package main

import (
	"fmt"
	"os"
	"path/filepath"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/tensor"
)

func main() {
	model, err := interop.NewONNXModel(8, 13, "contoh")
	if err != nil {
 panic(err)
	}
	defer model.Close()

	weight, err := tensor.From([]float32{2, 3}, 2)
	if err != nil {
 panic(err)
	}
	defer weight.Close()
	if err := model.SetInitializer("w", weight); err != nil {
 panic(err)
	}
	if err := model.AddInput(interop.ONNXValueInfo{Name: "x", DType: dtype.Float32, Shape: []int64{2}}); err != nil {
 panic(err)
	}
	if err := model.AddOutput(interop.ONNXValueInfo{Name: "y", DType: dtype.Float32, Shape: []int64{2}}); err != nil {
 panic(err)
	}
	if err := model.AddNode(interop.ONNXNode{Name: "add", OpType: "Add", Inputs: []string{"x", "w"}, Outputs: []string{"y"}}); err != nil {
 panic(err)
	}

	data, err := interop.MarshalONNX(model)
	if err != nil {
 panic(err)
	}
	path := filepath.Join(os.TempDir(), "gotorch-contoh.onnx")
	if err := os.WriteFile(path, data, 0o644); err != nil {
 panic(err)
	}

	imported, err := interop.ImportONNX(path, interop.DefaultONNXLimits())
	if err != nil {
 panic(err)
	}
	defer imported.Close()
	exportPath := filepath.Join(os.TempDir(), "gotorch-contoh-ekspor.onnx")
	if err := interop.ExportONNX(exportPath, imported); err != nil {
 panic(err)
	}
	fmt.Println("onnx nodes:", len(imported.Nodes), "exported:", filepath.Base(exportPath))
}
```

## Current contracts

- Known `Format` values: `FormatONNX`, `FormatSafetensors`, `FormatNative`, `FormatHuggingFace`. `SupportStatus` values: `StatusPlanned`, `StatusExperimental`, `StatusSupported`, `StatusUnsupported`.
- `ValidateMatrix` ensures the internal matrix is consistent; `Summary` summarizes the number of entries per format and status.
- `LookupOperator` and `ValidateOperator` use operator name, opset, and dtype; `OpsetOpen` means there is no upper bound.
- `DefaultSafetensorsLimits` bounds file/header size, tensor count, rank, elements, and strings. `ResourceLimitError` can be recognized with `errors.As` or `IsResourceLimit`.
- The reader rejects malformed headers, duplicate names, unknown dtypes, and ranges outside the file. `Tensor(name)` returns a new tensor owned by the caller.
- The writer emits JSON metadata with the same bounds; user metadata is stored under the `__metadata__` key.
- `MarshalNative`, `ParseNative`, `ReadNativeFile`, and `WriteNativeFile` provide the versioned native format with integrity digests.
- `NewONNXModel`, `SetInitializer`, `AddInput`, `AddOutput`, `AddNode`, `MarshalONNX`, `ImportONNX`, and `ExportONNX` are available with `ONNXLimits` and explicit bounds.
- `ReadHuggingFaceConfigFile`, `ParseHuggingFaceConfig`, and `ResolveHuggingFacePlan` map config/generation metadata to registered architectures.
- `ParseSafetensorsIndex`, `ReadSafetensorsIndexFile`, and `LoadSafetensorsWeights` provide the sharded Safetensors index and bounded weight loading with missing/unexpected-key diagnostics and deterministic mapping.
- `BuildAndLoadDecoderOnlyModel`, `BuildAndLoadDecoderOnlyModelFromDirectory`, `ExportDecoderOnlyModel`, and `LoadModelBundle` assemble and round-trip a decoder-only model bundle (config, weights, tokenizer assets, optional LoRA adapter, `model-manifest.json`) for the declared llama/mistral/qwen2 layout.
- `ParseModelCompatibilityManifest`, `ReadModelCompatibilityManifestFile`, and `VerifyManifestFixtures` parse and verify the versioned compatibility manifest (`ManifestVersion = 2`) with digest-checked parity fixtures.
- `ArtifactManifest`, `CanonicalTensorManifest`, `DetectArtifactHeader`, `DetectArtifactFile`, `OpenArtifact`, `InspectArtifact`, and `ArtifactAdapterRegistry.Statuses` implement the shared artifact contract (`ArtifactSchemaVersion = 1`). `NewDefaultArtifactAdapterRegistry` registers built-in SafeTensors, GGUF, native, ONNX, NPY, NPZ, and raw-manifest adapters as thin wrappers over the existing parsers or documented subset parsers (TASK_39).

## Model bundles, manifests and the artifact contract

- `ExportDecoderOnlyModel(plan, model, dir, ExportOptions)` writes a reloadable bundle: `config.json`, `generation_config.json`, `model.safetensors`, the requested tokenizer assets, and `model-manifest.json`. `LoadModelBundle(ctx, dir, injectOpts)` validates the manifest, rebuilds the shard index from it, strict-loads the weights, and re-injects a LoRA adapter when the bundle contains one. Round-trip parity is covered by tests using synthetic checkpoints written by GoTorch's own writer.
- `ParseModelCompatibilityManifest` and `ReadModelCompatibilityManifestFile` accept the closed manifest subset at contract version `2`; `VerifyManifestFixtures` requires a digest-checked fixture for every declared parity dimension and returns `interop.ErrIntegrityMismatch` on a mismatch. Registry statuses remain `experimental`, so a manifest cannot declare `supported`.
- `DetectArtifactHeader`, `DetectArtifactFile`, `OpenArtifact` and `InspectArtifact` resolve adapters through `ArtifactAdapterRegistry`. The contract is additive and the direct parsers remain available: GGUF tensor reads are dequantized float32 for decodable GGML types only, native tensor reads come from decoded StateDict/checkpoint payloads, and the ONNX adapter reads embedded graphs only (external data stays on the direct importer).

## Limitations

- ONNX matrix entries have `StatusExperimental`; the status describes mapping coverage, not a guarantee of full numerical parity.
- There is no automatic weight conversion from other formats; shard loading accepts validated Safetensors only.
- Decoder-only assembly and model-bundle export/load are bounded to the `llama`/`mistral`/`qwen2` layout and stay `experimental`; exactly one pinned SmolLM2 checkpoint is qualified locally behind an environment gate, and no checkpoint, tokenizer or generation support beyond that subset is claimed.
- The shared artifact contract has seven built-in adapters, all `experimental` in `Statuses()`: SafeTensors (single-file and indexed-shard), GGUF (decodable GGML subset including BF16 storage decoding), native (StateDict/checkpoint payloads), ONNX (embedded graphs only), NPY (documented NumPy subset), NPZ (bounded plain-`.npy` zip entries), and raw-manifest (explicit schema-1 manifest only). Registration alone is not a support claim beyond those subsets.
- Files from untrusted sources must still have their checksums and bounds verified by the application.

## See also

- [Model interoperability](../../guides/MODEL_INTEROP.md)
- [Model interoperability](../../README.md)
- [`tensor` package](tensor.md)
