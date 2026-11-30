# `memory` パッケージ

> ステータス: `Implemented（実装済み）` · インポート: `github.com/adhitiad/gotorch/src/memory` · フェーズ: P4

## 概要

`memory` はキャッシュとバイト上限を持つアロケータ `Pool`、固定容量の `Arena`、複数の名前付きアリーナを管理する `Workspace` を提供します。すべての割り当ては明示的な所有権を持つ `storage.Storage` を生成します。

## 使い方

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/memory"
)

func main() {
	ctx := context.Background()

	pool, err := memory.NewPool(memory.DefaultPoolConfig())
	if err != nil {
		panic(err)
	}
	defer pool.Close()

	handle, err := pool.Allocate(ctx, 1024)
	if err != nil {
		panic(err)
	}
	fmt.Println(handle.Size(), pool.Stats())
	if err := handle.Release(); err != nil {
		panic(err)
	}

	arena, err := memory.NewArena(4096)
	if err != nil {
		panic(err)
	}
	defer arena.Close()

	scratch, err := arena.Allocate(ctx, 64)
	if err != nil {
		panic(err)
	}
	fmt.Println(scratch.Size(), arena.Stats())
	if err := scratch.Release(); err != nil {
		panic(err)
	}
	if err := arena.Reset(); err != nil {
		panic(err)
	}

	workspace := memory.NewWorkspace()
	defer workspace.Close()
	if _, err := workspace.Add("tmp", 2048); err != nil {
		panic(err)
	}
	fmt.Println(workspace.Stats())
}
```

## 契約

- `Pool` は決定論的な `storage.Allocator` です。バイトは再利用前にゼロで埋められます。
- `Arena.Reset()` と `Arena.Close()` は生存中のハンドルが残っている場合に操作を拒否します（`ErrArenaLive`）。
- `Workspace.Close()` が失敗した場合、ワークスペースは開いたままになり、再試行できます。
- 統計には、アクティブバイト数、割り当て済みバイト数、キャッシュ済みバイト数、ピーク値が含まれます。`PoolConfig` の上限が 0 の場合は無制限を意味します。
- エラー: `ErrArenaClosed`、`ErrArenaFull`、`ErrArenaLive`、`ErrMemoryLimit`、`ErrPoolClosed`、`ErrWorkspaceClosed`、`ErrWorkspaceDuplicate`、`ErrWorkspaceMissing`。

## 制限

- アリーナは自動的に成長しません。容量は構築時に選択する必要があります。
- プールはデフラグメンテーションやブロックの結合を行いません。

## 関連項目

- [`storage` パッケージ](storage.md) · [`scheduler` パッケージ](scheduler.md)
- [メモリモデル](../../MEMORY_MODEL.md)
