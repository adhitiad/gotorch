# `quantization` 包

> 状态：`Implemented（已实现）` · 导入路径：`github.com/adhitiad/gotorch/src/quantization` · 迭代：quantization

## 概述

`quantization` 包含 float16/bfloat16 转换、INT8/INT4 量化、NF4/Fthe scheduler 块、校准、量化 matmul、混合精度、8-bit optimizer 和 QLoRA 层。所有路径都有 Pure Go 参考实现和经过校验的参数。

## 用法

```go
package main

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/quantization"
	"github.com/adhitiad/gotorch/src/tensor"
)

func main {
	values, err := tensor.From([]float32{1.0, -2.0, 3.0, -4.0, 5.0}, 5)
	if err != nil {
 panic(err)
	}
	defer values.Close

	params := quantization.QuantParams{
 Scheme: quantization.SchemePerTensor,
 Scales: []float64{0.1},
 ZeroPoints: []int64{0},
 Rounding: quantization.RoundingNearest,
	}
	if err := params.Validate; err != nil {
 panic(err)
	}

	quantized, err := quantization.QuantizeInt8(values, params)
	if err != nil {
 panic(err)
	}
	defer quantized.Close
	qvalues, err := tensor.Read[int8](quantized)
	if err != nil {
 panic(err)
	}
	fmt.Println(qvalues) // [10 -20 30 -40 50]

	restored, err := quantization.DequantizeInt8(quantized, params)
	if err != nil {
 panic(err)
	}
	defer restored.Close

	half, err := quantization.ConvertTensorToFloat16(values)
	if err != nil {
 panic(err)
	}
	defer half.Close

	observer, err := quantization.NewCalibrationObserver("activations", quantization.CalibrationMinMax)
	if err != nil {
 panic(err)
	}
	if err := observer.Observe(values); err != nil {
 panic(err)
	}
	calibrated, err := observer.CalibrateLayer(0)
	if err != nil {
 panic(err)
	}
	fmt.Println(calibrated.Scheme, observer.Stats.Min, observer.Stats.Max)
}
```

## 契约

- `SchemeNone`、`SchemePerTensor`、`SchemePerChannel`、`SchemePerBlock` 决定 scale 分组数量。`QuantParams.Validate` 检查 `Scales`/`ZeroPoints` 的长度、`Axis`、`BlockSize` 和 `Rounding`。
- `QuantizeInt8`/`DequantizeInt8` 与 `QuantizeInt4`/`DequantizeInt4` 对成对操作使用相同参数。
- `QuantizeNF4Tensor`、`QuantizeFthe schedulerTensor`、`QuantizeNF4Blocked` 和 `QuantizeFthe schedulerBlocked` 以块表示保存值；请使用对应的反量化方法。
- `QuantizedMatMul`、`QuantizedAdd` 和 `QuantizedMul` 接受两个操作数的参数；精度以 float32 参考实现为准进行测试。
- `CalibrationObserver` 在明确的内存限制下收集统计信息；`Reset` 将其清空。
- `Optim8State` 和 `MixedPrecisionExecutor` 以带版本格式保存/累积 optimizer state。
- `QLoRALayer` 将量化基础权重与 LoRA adapter 结合；`Merge`/`Unmerge` 不在此说明，参见 `peft`。

## 限制

- 没有必需的 SIMD kernel；快速路径是可选的，必须通过差分测试。
- 低精度转换是显式的：`tensor` 中不会自动提升。
- 量化参数的二进制格式仍为 1.0 之前版本，不是永久 checkpoint 格式。

## 参见

- [`tensor` 包](tensor.md)
- [`peft` 包](peft.md)
- [`compute` 包](compute.md)
