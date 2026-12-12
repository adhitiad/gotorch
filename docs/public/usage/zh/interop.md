# `interop` 包

> 状态：`Implemented（已实现）` — 兼容性矩阵、Safetensors/原生/ONNX 交换、Hugging Face 元数据与分片权重加载、decoder-only 组装与模型 bundle 导出/加载、兼容性 manifest，以及带内置 SafeTensors/GGUF/原生/ONNX 适配器的共享 artifact/tensor manifest 均可用 · 导入路径：`github.com/adhitiad/gotorch/src/interop`

## 概述

`interop` 定义已知格式、算子/dtype 矩阵、资源限制、Safetensors 读写器、带版本的原生格式、ONNX 导入/导出、Hugging Face config 解析器，以及由格式适配器实现的共享模型 artifact 契约。所有外部文件都按不可信数据处理，并使用显式限制读取。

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
- `BuildAndLoadDecoderOnlyModel`、`BuildAndLoadDecoderOnlyModelFromDirectory`、`ExportDecoderOnlyModel` 和 `LoadModelBundle` 针对声明的 llama/mistral/qwen2 布局组装并往返 decoder-only 模型 bundle（config、权重、tokenizer 资源、可选 LoRA 适配器、`model-manifest.json`）。
- `ParseModelCompatibilityManifest`、`ReadModelCompatibilityManifestFile` 和 `VerifyManifestFixtures` 解析并校验版本化兼容性 manifest（`ManifestVersion = 2`），并使用带摘要校验的一致性 fixture。
- `ArtifactManifest`、`CanonicalTensorManifest`、`DetectArtifactHeader`、`DetectArtifactFile`、`OpenArtifact`、`InspectArtifact` 和 `ArtifactAdapterRegistry.Statuses` 实现共享 artifact 契约（`ArtifactSchemaVersion = 1`）。`NewDefaultArtifactAdapterRegistry` 将内置的 SafeTensors、GGUF、原生、ONNX、NPY、NPZ 和 raw-manifest 适配器注册为现有解析器或文档化子集解析器的薄包装（TASK_39）。

## 模型 bundle、manifest 与 artifact 契约

- `ExportDecoderOnlyModel(plan, model, dir, ExportOptions)` 写出可重新加载的 bundle：`config.json`、`generation_config.json`、`model.safetensors`、请求的 tokenizer 资源以及 `model-manifest.json`。`LoadModelBundle(ctx, dir, injectOpts)` 校验 manifest，据此重建分片索引，严格加载权重，并在 bundle 内含 LoRA 适配器时重新注入。往返一致性由使用 GoTorch 自身 writer 写出的合成 checkpoint 测试覆盖。
- `ParseModelCompatibilityManifest` 和 `ReadModelCompatibilityManifestFile` 接受契约版本 `2` 的封闭 manifest 子集；`VerifyManifestFixtures` 要求每个声明的一致性维度都有带摘要校验的 fixture，不匹配时返回 `interop.ErrIntegrityMismatch`。registry 状态保持 `experimental`，因此 manifest 不能声明 `supported`。
- `DetectArtifactHeader`、`DetectArtifactFile`、`OpenArtifact` 和 `InspectArtifact` 通过 `ArtifactAdapterRegistry` 解析适配器。该契约是增量的，直接解析器仍可用：GGUF 张量读取仅支持可解码 GGML 类型的 float32 反量化，原生张量读取来自已解码的 StateDict/checkpoint 载荷，ONNX 适配器仅读取嵌入图（外部数据仍使用直接导入器）。

## 限制

- ONNX 矩阵条目为 `StatusExperimental`；该状态表示映射覆盖范围，不保证完整的数值一致性。
- 不支持从其他格式自动转换权重；分片加载只接受经过校验的 Safetensors。
- decoder-only 组装与模型 bundle 导出/加载仅限 `llama`/`mistral`/`qwen2` 布局且保持 `experimental`；只有固定版本的单个 SmolLM2 checkpoint 在环境开关后于本地完成资格验证，不声称该子集之外的 checkpoint、tokenizer 或 generation 支持。
- 共享 artifact 契约包含七个内置适配器，在 `Statuses()` 中均为 `experimental`：SafeTensors（单文件和索引分片）、GGUF（可解码 GGML 子集，包括 BF16 存储解码）、原生（StateDict/checkpoint 载荷）、ONNX（仅嵌入图）、NPY（文档化的 NumPy 子集）、NPZ（有界的纯 `.npy` zip 条目）和 raw-manifest（仅限显式 schema-1 清单）。注册本身并不构成超出这些子集的支持声明。
- 来自不可信来源的文件仍必须由应用校验 checksum 和限制。

## 参见

- [模型互操作](../../guides/MODEL_INTEROP.md)
- [模型互操作](../../README.md)
- [`tensor` 包](tensor.md)
