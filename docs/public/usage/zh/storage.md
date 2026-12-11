# `storage` 包

> 状态：`Implemented（已实现）` · 导入路径：`github.com/adhitiad/gotorch/src/storage` · 迭代：foundation and owning Tensor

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
	fmt.Println(buf, handle.Size)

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

- `Retain` 返回独立释放的新句柄；`Release` 只释放调用方自己的句柄。
- 对同一句柄第二次 `Release` 会返回 `errs.ErrStorageReleased`。
- `ReadAt`/`WriteAt` 遵循 `io.ReaderAt`/`io.WriterAt` 语义，并拒绝 `Release` 之后的使用。
- `ValidateRange(size, offset, length)` 以防溢出方式检查字节区间。
- 并发读取是安全的。写入必须由调用方协调，避免字节区间重叠。

## 映射/文件支持的只读存储

- `MmapReadOnly(path)` / `MmapReadOnlyRegion(path, offset, length)` 将只读文件映射为存储。`Retain` 返回独立句柄；当最后一个句柄释放时执行最终 unmap/close。
- `OpenFileReadOnly(path)` 打开一个有界的只读 `ReadAt` 存储句柄。`OpenReadOnly`/`OpenReadOnlyStorage` 先尝试 mmap，失败时回退到文件 `ReadAt`。
- `BoundedReaderAt` 在 `io.ReaderAt` 之上公开经过检查的 `[Offset, Length)` 窗口。
- `Residency` 持有一个不可变存储句柄，`Acquire()` 为会话/使用者返回独立的存储句柄。
- `Stats()` 报告进程全局的 `open_mappings`、`mapped_bytes`（映射的虚拟字节数）和 `outstanding_handles`。`ResidentBytes()` 是尽力而为/平台特定的。
- 懒惰存储（`NewLazyStorage`/`LazyAllocator`）在第一次 `ReadAt` 时（恰好一次，错误被缓存）完成全部内容物化，且为只读；`LazyMaterialized` 无需触发即可报告是否已经物化。懒惰句柄不计入 `Stats()`。

## 限制

- `HeapAllocator` 分配进程内存；本包没有 NUMA 或网络分配器。
- 映射存储是只读的且可选的。映射字节是虚拟/地址空间字节，并不是驻留 RAM 的证据。
- `MmapReadOnly` 映射整个文件；大窗口请使用 `MmapReadOnlyRegion` 或 `BoundedReaderAt`。
- 在未实现 RSS 报告的平台上，`ResidentBytes()` 可能返回 `ErrUnsupportedBackend`。
- `Allocator` 只接受 `context.Context` 和字节大小；没有公开的对齐选项。

## 参见

- [`memory` 包](memory.md)
- [`tensor` 包](tensor.md)
- [内存模型](../../guides/MEMORY_MODEL.md)
