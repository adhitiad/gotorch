# `interop` 包

> 状态：`部分实现` — 兼容性矩阵（the interoperability matrix）、Safetensors（the Safetensors reader and writer）、带版本的原生格式（the native container）、ONNX 导入/导出（ONNX import and export）、一致性测试与限制文档（byte-level fixtures and the compatibility boundary）、Hugging Face config（Hugging Face metadata parsing）以及 Safetensors 分片索引（sharded weight loading）可用；模型 manifest 和 Go 原生转换工作流（compatibility manifests and the direct Go workflow）仍在规划中 · 导入路径：`github.com/adhitiad/gotorch/src/interop`

## 概述

`interop` 定义已知格式、算子/dtype 矩阵、资源限制、Safetensors 读写器、带版本的原生格式、ONNX 导入/导出以及 Hugging Face config 解析器。所有外部文件都按不可信数据处理，并使用显式限制读取。

## 可用用法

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

func main {
	if err := interop.ValidateMatrix; err != nil {
 panic(err)
	}
	fmt.Println(interop.Summary)

	if err := interop.ValidateDType(interop.FormatSafetensors, "F32"); err != nil {
 panic(err)
	}
	mapping, ok := interop.LookupOperator("Add", 13)
	fmt.Println(ok, mapping.Status, mapping.SupportsDType(dtype.Float32))

	limits := interop.DefaultSafetensorsLimits
	weight, err := tensor.From([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
 panic(err)
	}
	defer weight.Close

	path := filepath.Join(os.TempDir, "gotorch-contoh.safetensors")
	entries := []interop.SafetensorsWriteEntry{{Name: "fc.weight", Tensor: weight}}
	if err := interop.WriteSafetensorsFile(path, entries, map[string]string{"format": "contoh"}, limits); err != nil {
 panic(err)
	}

	file, err := interop.ReadSafetensorsFile(path, limits)
	if err != nil {
 panic(err)
	}
	meta, found := file.Metadata("fc.weight")
	fmt.Println(file.Names, meta, found)
	restored, err := file.Tensor("fc.weight")
	if err != nil {
 panic(err)
	}
	defer restored.Close

	var limitErr *interop.ResourceLimitError
	small := limits
	small.MaxTensors = 0
	if err := interop.WriteSafetensorsFile(path, entries, nil, small); errors.As(err, &limitErr) {
 fmt.Println("ditolak:", limitErr.Limit)
	}
}
```
### ONNX 导入/导出

下面的示例创建一个小型 ONNX graph，将其写入文件，重新导入，然后再次导出。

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

func main {
	model, err := interop.NewONNXModel(8, 13, "contoh")
	if err != nil {
 panic(err)
	}
	defer model.Close

	weight, err := tensor.From([]float32{2, 3}, 2)
	if err != nil {
 panic(err)
	}
	defer weight.Close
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
	path := filepath.Join(os.TempDir, "gotorch-contoh.onnx")
	if err := os.WriteFile(path, data, 0o644); err != nil {
 panic(err)
	}

	imported, err := interop.ImportONNX(path, interop.DefaultONNXLimits)
	if err != nil {
 panic(err)
	}
	defer imported.Close
	exportPath := filepath.Join(os.TempDir, "gotorch-contoh-ekspor.onnx")
	if err := interop.ExportONNX(exportPath, imported); err != nil {
 panic(err)
	}
	fmt.Println("onnx nodes:", len(imported.Nodes), "exported:", filepath.Base(exportPath))
}
```

## 已生效契约

- 已知 `Format`：`FormatONNX`、`FormatSafetensors`、`FormatNative`、`FormatHuggingFace`。`SupportStatus`：`StatusPlanned`、`StatusExperimental`、`StatusSupported`、`StatusUnsupported`。
- `ValidateMatrix` 确保内部矩阵一致；`Summary` 按格式和状态汇总条目数量。
- `LookupOperator` 和 `ValidateOperator` 使用算子名称、opset 和 dtype；`OpsetOpen` 表示没有上限。
- `DefaultSafetensorsLimits` 限制文件/header 大小、张量数量、rank、元素数量和字符串。`ResourceLimitError` 可通过 `errors.As` 或 `IsResourceLimit` 识别。
- reader 拒绝畸形 header、重复名称、未知 dtype 和超出文件范围的区间。`Tensor(name)` 返回属于调用方的新张量。
- writer 在相同限制下写入 JSON 元数据；用户元数据存放在 `__metadata__` 键下。
- `MarshalNative`、`ParseNative`、`ReadNativeFile` 和 `WriteNativeFile` 提供带完整性摘要的版本化原生格式。
- `NewONNXModel`、`SetInitializer`、`AddInput`、`AddOutput`、`AddNode`、`MarshalONNX`、`ImportONNX` 和 `ExportONNX` 可用，使用 `ONNXLimits` 与显式限制。
- `ReadHuggingFaceConfigFile`、`ParseHuggingFaceConfig` 和 `ResolveHuggingFacePlan` 将 config/generation 元数据映射到已注册架构。
- `ParseSafetensorsIndex`、`ReadSafetensorsIndexFile` 和 `LoadSafetensorsWeights` 提供 Safetensors 分片索引与带限制的权重加载，包含缺失/意外键诊断和确定性映射。

## 计划中的契约（compatibility manifests and the direct Go workflow）

`the project checklist` 中仍为 `[ ]` 的任务：compatibility manifests 模型 manifest、the direct Go workflow Go 原生转换工作流。当前 commit 中这两项尚无稳定的公开 API。

以下示例在当前 commit 中**尚不可用 / 无法编译**（假设性代码）。请勿复制到生产代码。

```go
// BELUM TERSEDIA / TIDAK DAPAT DIKOMPILASI — kontrak rencana compatibility manifests and the direct Go workflow.
// manifest, err := interop.NewModelManifest("...", nil)
// if err := interop.ConvertGoNative(manifest, outputDir); err != nil { return err }
```

## 限制

- ONNX 矩阵条目为 `StatusExperimental`；该状态表示映射覆盖范围，不保证完整的数值一致性。
- 不支持从其他格式自动转换权重；分片加载只接受经过校验的 Safetensors。
- 来自不可信来源的文件仍必须由应用校验 checksum 和限制。

## 参见

- [模型互操作](../../guides/MODEL_INTEROP.md)
- [模型互操作](../../README.md)
- [`tensor` 包](tensor.md)
