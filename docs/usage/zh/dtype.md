# `dtype` 包

> 状态：`Implemented（已实现）` · 导入路径：`github.com/adhitiad/gotorch/src/dtype` · 阶段：P0

## 概述

`dtype.DType` 是张量元素表示的身份：`Invalid`、`Bool`、`Int8`–`Int64`、`Uint8`–`Uint64`、`Float16`、`BFloat16`、`Float32`、`Float64`、`Complex64`、`Complex128`。本包只包含类型元数据；值的转换位于 `src/tensor` 和 `src/quantization`。

## 用法

```go
package main

import (
	"errors"
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

func main() {
	d := dtype.Float32
	fmt.Println(d, d.Valid(), d.IsFloat(), d.IsNumeric())

	size, err := d.Size() // 4 byte
	if err != nil {
		panic(err)
	}
	fmt.Println(size)

	if _, err := dtype.Invalid.Size(); !errors.Is(err, errs.ErrUnsupportedDType) {
		fmt.Println("unexpected error:", err)
	}
}
```

## 契约

- `Valid()` 仅对 `dtype.Invalid` 返回 false；列表之外的值也视为无效。
- `Size()` 返回每个元素固定的字节宽度；对没有受支持尺寸的 dtype 返回 `errs.ErrUnsupportedDType`。
- `IsFloat`、`IsInteger`、`IsComplex`、`IsNumeric` 的分类仅依据 dtype 身份，与张量值无关。
- `Float16Bits` 和 `BFloat16Bits` 是 `src/tensor` 中的原始 16-bit payload；它们并非可直接计算的 `dtype.Float16`/`BFloat16`。

## 限制

- dtype 之间没有自动提升或转换。不支持某 dtype 的操作必须用 `errs.ErrUnsupportedDType` 拒绝。
- dtype 列表对 P0 是稳定的，但 API 仍为 1.0 之前版本。

## 参见

- [`tensor` 包](tensor.md)
- [`errs` 包](errs.md)
- [核心契约](../../CORE_CONTRACTS.md)
