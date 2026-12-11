# `tensor` 包

> 状态：`Implemented（已实现）` · 导入路径：`github.com/adhitiad/gotorch/src/tensor` · 迭代：

## 概述

`Tensor` 是具有 dtype、shape、stride、layout 和共享所有权 storage 句柄的 CPU 值。带类型的构造函数（`From`、`Read`、`At`、`Set`、`Write`）使用 Go 泛型类型 `Element`；`NewTensor` 在运行时使用 `dtype.DType`。

## 用法

```go
package main

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/tensor"
)

func main() {
	t, err := tensor.From([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
 panic(err)
	}
	defer t.Close()

	values, err := tensor.Read[float32](t)
	if err != nil {
 panic(err)
	}
	v, err := tensor.At[float32](t, 1, 0)
	if err != nil {
 panic(err)
	}
	fmt.Println(values, v) // [1 2 3 4] 3

	row, err := t.Slice(0, 1, 2, 1) // view baris kedua
	if err != nil {
 panic(err)
	}
	defer row.Close()

	transposed, err := t.Transpose(0, 1)
	if err != nil {
 panic(err)
	}
	defer transposed.Close()

	metadata, err := t.Metadata()
	if err != nil {
 panic(err)
	}
	fmt.Println(metadata.Shape, metadata.Strides, metadata.IsContiguous())
}
```

## 契约

- `Close` 释放一个句柄；`Retain` 创建独立句柄。`Copy` 和 `Contiguous` 生成拥有独立 storage 的新张量。
- `ReplaceStorage` 原地交换后备存储（同一张量指针、经校验的大小、新存储被 retain 后释放旧存储）；这是变异操作，不得与并发读取竞态。
- `Slice`、`Narrow`、`Select`、`Reshape`、`Transpose` 和 `BroadcastTo` 是 view，仍持有底层存储。用完请关闭 view。
- 相互重叠的 view 不得批量写入；`Write` 返回 `errs.ErrOverlappingWrite`。
- `Reshape` 要求输入是 contiguous，且不支持负 stride。
- `MarshalBinary`/`UnmarshalBinary` 使用 1.0 之前版本的二进制格式，不是永久 checkpoint 格式。

## 限制

- 本包还没有 tensor 算术运算；`Add`/`Mul`/`Sum` 位于 `src/autograd`，通用 kernel 位于 `src/compute`。
- `Float16Bits` 和 `BFloat16Bits` 按原始 payload 读取，不会自动转换为 float 值。

## 参见

- [Tensor API](../../api/TENSOR_API.md)
- [`shape` 包](shape.md) · [`storage` 包](storage.md)
- [`autograd` 包](autograd.md)
