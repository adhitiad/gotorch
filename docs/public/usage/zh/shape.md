# `shape` 包

> 状态：`Implemented（已实现）` · 导入路径：`github.com/adhitiad/gotorch/src/shape` · 迭代：foundation and owning Tensor

## 概述

`Shape` 保存不可变的非负维度。零值表示标量（rank 0）。本包提供形状构造、检查以及防溢出的元素总数运算。

## 用法

```go
package main

import (
	"errors"
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/shape"
)

func main() {
	s, err := shape.New(2, 3)
	if err != nil {
 panic(err)
	}
	numel, err := s.Numel()
	if err != nil {
 panic(err)
	}
	fmt.Println(s.Rank, numel, s) // 2 6 [2,3]

	dim, err := s.Dimension(1)
	fmt.Println(dim, err) // 3 <nil>

	scalar := shape.Scalar()
	fmt.Println(scalar.Rank, scalar.Equal(shape.Shape{}))

	_, err = shape.New(-1, 4)
	fmt.Println(errors.Is(err, errs.ErrInvalidShape)) // true
}
```

## 契约

- `New` 用 `errs.ErrInvalidShape` 拒绝负维度。
- `Numel` 在溢出检查下对各维度做乘法；结果无法表示时返回 `errs.ErrShapeOverflow`。
- 对 `[0, Rank)` 之外的 axis，`Dimension(axis)` 返回 `errs.ErrOutOfBounds`。
- `Dims` 返回副本；修改它不会改变 `Shape`。
- 标量（`Rank==0`）与空形状（某一维度为 0）不同：标量的 `Numel==1`，带 0 维度的形状 `Numel==0`。

## 限制

- 本包没有广播操作；请使用 `tensor.BroadcastShapes`。
- `Shape` 中不含 stride 或 layout；它们位于 `tensor.Metadata` 中。

## 参见

- [`tensor` 包](tensor.md)
- [Tensor API](../../api/TENSOR_API.md)
