# `storage` パッケージ

> ステータス: `Implemented（実装済み）` · インポート: `github.com/adhitiad/gotorch/src/storage` · フェーズ: P0/P1

## 概要

`storage.Storage` は共有されたバイト割り当てに対する、個別に解放可能なハンドルです。`HeapAllocator` は `tensor` が使用する Go ヒープベースの CPU アロケータです。

## 使い方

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

## 契約

- `Retain()` は個別に解放される新しいハンドルを返します。`Release()` は呼び出し側のハンドルだけを解放します。
- 同じハンドルに対する 2 回目の `Release()` は `errs.ErrStorageReleased` を返します。
- `ReadAt` / `WriteAt` は `io.ReaderAt` / `io.WriterAt` のセマンティクスに従い、`Release` 後の使用を拒否します。
- `ValidateRange(size, offset, length)` はバイト範囲をオーバーフローに対して安全に検証します。
- 同時読み取りは安全です。書き込みはバイト範囲が重なり合わないよう、呼び出し側が調整する必要があります。

## 制限

- `HeapAllocator` はプロセスのメモリを割り当てます。このパッケージには NUMA、ファイル-backed、ネットワークのアロケータはありません。
- `Allocator` は `context.Context` とバイトサイズのみを受け取り、公開されている alignment オプションはありません。

## 関連項目

- [`memory` パッケージ](memory.md)
- [`tensor` パッケージ](tensor.md)
- [メモリモデル](../../MEMORY_MODEL.md)
