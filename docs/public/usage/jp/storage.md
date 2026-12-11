# `storage` パッケージ

> ステータス: `Implemented（実装済み）` · インポート: `github.com/adhitiad/gotorch/src/storage`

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

## 契約

- `Retain` は個別に解放される新しいハンドルを返します。`Release` は呼び出し側のハンドルだけを解放します。
- 同じハンドルに対する 2 回目の `Release` は `errs.ErrStorageReleased` を返します。
- `ReadAt` / `WriteAt` は `io.ReaderAt` / `io.WriterAt` のセマンティクスに従い、`Release` 後の使用を拒否します。
- `ValidateRange(size, offset, length)` はバイト範囲をオーバーフローに対して安全に検証します。
- 同時読み取りは安全です。書き込みはバイト範囲が重なり合わないよう、呼び出し側が調整する必要があります。

## マップされた/ファイル-backed な読み取り専用ストレージ

- `MmapReadOnly(path)` / `MmapReadOnlyRegion(path, offset, length)` は読み取り専用ファイルをストレージにマップします。`Retain` は独立したハンドルを返し、最後のハンドルが解放されたときに最終的な unmap/close が行われます。
- `OpenFileReadOnly(path)` は範囲制限付きの読み取り専用 `ReadAt` ストレージハンドルを開きます。`OpenReadOnly`/`OpenReadOnlyStorage` はまず mmap を試み、失敗時はファイル `ReadAt` にフォールバックします。
- `BoundedReaderAt` は `io.ReaderAt` 上の検証済み `[Offset, Length)` ウィンドウを公開します。
- `Residency` はイミュータブルなストレージハンドルを所有し、`Acquire()` はセッション/ユーザー向けに独立したストレージハンドルを返します。
- `Stats()` はプロセス全体の `open_mappings`、`mapped_bytes`（マップされた仮想バイト数）、`outstanding_handles` を報告します。`ResidentBytes()` はベストエフォート/プラットフォーム固有です。
- Lazy storage（`NewLazyStorage`/`LazyAllocator`）は最初の `ReadAt` で内容全体をマテリアライズし（正確に 1 回、エラーはキャッシュされ）、読み取り専用です。`LazyMaterialized` はマテリアライズをトリガーせずに発生有無を報告します。Lazy ハンドルは `Stats()` にカウントされません。

## 制限

- `HeapAllocator` はプロセスのメモリを割り当てます。このパッケージには NUMA やネットワークのアロケータはありません。
- マップされたストレージは読み取り専用で任意です。マップされたバイトは仮想アドレス空間のバイトであり、常駐 RAM の証拠ではありません。
- `MmapReadOnly` はファイル全体をマップします。大きなウィンドウには `MmapReadOnlyRegion` または `BoundedReaderAt` を使用してください。
- `ResidentBytes()` は RSS 報告が実装されていないプラットフォームでは `ErrUnsupportedBackend` を返す場合があります。
- `Allocator` は `context.Context` とバイトサイズのみを受け取り、公開されている alignment オプションはありません。

## 関連項目

- [`memory` パッケージ](memory.md)
- [`tensor` パッケージ](tensor.md)
- [メモリモデル](../../guides/MEMORY_MODEL.md)
