# `interop` package

> Status: `Partial` — compatibility matrix (P11-001), Safetensors (P11-002), the versioned native format (P11-003), ONNX import/export (P11-004/P11-005), parity tests and limits documentation (P11-006/P11-007), Hugging Face config (P11-008), and the Safetensors sharded index (P11-009) are available; the model manifest and Go-native conversion workflow (P11-010–P11-011) are still planned · Import: `github.com/adhitiad/gotorch/src/interop`

## Summary

`interop` defines known formats, the operator/dtype matrix, resource limits, Safetensors readers/writers, the versioned native format, ONNX import/export, and Hugging Face config parsing. All external files are treated as untrusted data and read with explicit bounds.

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
- `ValidateMatrix()` ensures the internal matrix is consistent; `Summary()` summarizes the number of entries per format and status.
- `LookupOperator` and `ValidateOperator` use operator name, opset, and dtype; `OpsetOpen` means there is no upper bound.
- `DefaultSafetensorsLimits()` bounds file/header size, tensor count, rank, elements, and strings. `ResourceLimitError` can be recognized with `errors.As` or `IsResourceLimit`.
- The reader rejects malformed headers, duplicate names, unknown dtypes, and ranges outside the file. `Tensor(name)` returns a new tensor owned by the caller.
- The writer emits JSON metadata with the same bounds; user metadata is stored under the `__metadata__` key.
- `MarshalNative`, `ParseNative`, `ReadNativeFile`, and `WriteNativeFile` provide the versioned native format with integrity digests.
- `NewONNXModel`, `SetInitializer`, `AddInput`, `AddOutput`, `AddNode`, `MarshalONNX`, `ImportONNX`, and `ExportONNX` are available with `ONNXLimits` and explicit bounds.
- `ReadHuggingFaceConfigFile`, `ParseHuggingFaceConfig`, and `ResolveHuggingFacePlan` map config/generation metadata to registered architectures.
- `ParseSafetensorsIndex`, `ReadSafetensorsIndexFile`, and `LoadSafetensorsWeights` provide the sharded Safetensors index and bounded weight loading with missing/unexpected-key diagnostics and deterministic mapping.

## Planned contracts (P11-010–P11-011)

Still `[ ]` in `docs/TASK.md`: `P11-010` model manifest and `P11-011` Go-native conversion workflow. There are no stable public APIs for these two features in this commit.

**NOT AVAILABLE / NOT COMPILABLE** — the example below is hypothetical and not compilable in this commit. Do not copy it into production code.

```go
// BELUM TERSEDIA / TIDAK DAPAT DIKOMPILASI — kontrak rencana P11-010/P11-011.
// manifest, err := interop.NewModelManifest("...", nil)
// if err := interop.ConvertGoNative(manifest, outputDir); err != nil { return err }
```

## Limitations

- ONNX matrix entries have `StatusExperimental`; the status describes mapping coverage, not a guarantee of full numerical parity.
- There is no automatic weight conversion from other formats; shard loading accepts validated Safetensors only.
- Files from untrusted sources must still have their checksums and bounds verified by the application.

## See also

- [Model interoperability](../../MODEL_INTEROP.md)
- [P11 task list](../../TASK.md#p11--model-interoperability)
- [`tensor` package](tensor.md)
