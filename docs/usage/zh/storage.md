# `storage` 包

> 状态：`Implemented（已实现）` · 导入路径：`github.com/adhitiad/gotorch/src/storage` · 阶段：P0/P1

## 概述

`storage.Storage` 是对一块共享字节分配的、可独立释放的句柄。`HeapAllocator` 是 `tensor` 使用的基于 Go heap 的 CPU 分配器。

## 用法

```go
package main

import (
	"context"
	"errors"
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/storage"
)

func main() {
	ctx := context.Background()
	allocator := storage.NewHeapAllocator()

	handle, err := allocator.Allocate(ctx, 8)
	if err != nil {
		panic(err)
	}
	defer handle.Release()

	if _, err := handle.WriteAt([]byte{1, 2, 3, 4}, 0); err != nil {
		panic(err)
	}
	buf := make([]byte, 4)
	if _, err := handle.ReadAt(buf, 0); err != nil {
		panic(err)
	}
	fmt.Println(buf, handle.Size())

	fmt.Println(storage.ValidateRange(8, 6, 4) != nil) // true: melewati batas

	retained, err := handle.Retain()
	if err != nil {
		panic(err)
	}
	defer retained.Release()
	if err := handle.Release(); err == nil {
		fmt.Println("handle pertama dilepaskan")
	}
	if err := handle.Release(); !errors.Is(err, errs.ErrStorageReleased) {
		fmt.Println("unexpected error:", err)
	}
}
```

## 契约

- `Retain()` 返回独立释放的新句柄；`Release()` 只释放调用方自己的句柄。
- 对同一句柄第二次 `Release()` 会返回 `errs.ErrStorageReleased`。
- `ReadAt`/`WriteAt` 遵循 `io.ReaderAt`/`io.WriterAt` 语义，并拒绝 `Release` 之后的使用。
- `ValidateRange(size, offset, length)` 以防溢出方式检查字节区间。
- 并发读取是安全的。写入必须由调用方协调，避免字节区间重叠。

## 限制

- `HeapAllocator` 分配进程内存；本包没有 NUMA、文件映射或网络分配器。
- `Allocator` 只接受 `context.Context` 和字节大小；没有公开的对齐选项。

## 参见

- [`memory` 包](memory.md)
- [`tensor` 包](tensor.md)
- [内存模型](../../MEMORY_MODEL.md)
