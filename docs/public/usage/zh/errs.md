# `errs` 包

> 状态：`Implemented（已实现）` · 导入路径：`github.com/adhitiad/gotorch/src/errs` · 迭代：

## 概述

`errs` 包含整个框架共享的哨兵错误。其他包用 `fmt.Errorf("%w: ...", err)` 包装这些哨兵，调用方即可使用 `errors.Is`。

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
	_, err := shape.New(-1, 2)
	if errors.Is(err, errs.ErrInvalidShape) {
 fmt.Println("bentuk ditolak:", err)
	}

	err = fmt.Errorf("membaca checkpoint: %w", errs.ErrInvalidState)
	fmt.Println(errors.Is(err, errs.ErrInvalidState)) // true
}
```

## 契约

- 对哨兵错误使用 `errors.Is`，不要比较字符串消息。
- 通用错误：`ErrInvalidArgument`、`ErrInvalidShape`、`ErrShapeOverflow`、`ErrUnsupportedDType`、`ErrInvalidLayout`、`ErrOutOfBounds`、`ErrStorageReleased`、`ErrInvalidState`。
- 分层专用错误：`ErrOverlappingWrite`（tensor）、`ErrNoGradient` 与 `ErrGradientShapeMismatch`（autograd）、`ErrGraphCycle`、`ErrNodeNotFound`、`ErrValueNotFound`、`ErrInvalidGraph`（compiler）。
- 分布式与后端错误：`ErrInvalidDistributedID`、`ErrUnsupportedOperation`、`ErrUnsupportedBackend`、`ErrInvalidSerialization`、`ErrUnsupportedSerializationVersion`、`ErrOperationAlreadyRegistered`、`ErrDuplicateNodeID`、`ErrDuplicateValueID`。
- 不要对无效用户输入触发 panic；应返回包装了正确哨兵的错误。

## 限制

- `errs` 不定义带附加数据的自定义错误类型。对于资源限制，`distributed` 和 `interop` 包有自己的 `ResourceLimitError`。

## 参见

- [`shape` 包](shape.md)
- [错误处理指引](../../guides/CORE_CONTRACTS.md)
