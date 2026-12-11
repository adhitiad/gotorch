# `memory` パッケージ

> ステータス: `Implemented（実装済み）` · インポート: `github.com/adhitiad/gotorch/src/memory`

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
	fmt.Println(handle.Size, pool.Stats)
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
	fmt.Println(scratch.Size, arena.Stats)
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
	fmt.Println(workspace.Stats)
}
```

## 契約

- `Pool` は決定論的な `storage.Allocator` です。バイトは再利用前にゼロで埋められます。
- `Arena.Reset` と `Arena.Close` は生存中のハンドルが残っている場合に操作を拒否します（`ErrArenaLive`）。
- `Workspace.Close` が失敗した場合、ワークスペースは開いたままになり、再試行できます。
- 統計には、アクティブバイト数、割り当て済みバイト数、キャッシュ済みバイト数、ピーク値が含まれます。`PoolConfig` の上限が 0 の場合は無制限を意味します。
- エラー: `ErrArenaClosed`、`ErrArenaFull`、`ErrArenaLive`、`ErrMemoryLimit`、`ErrPoolClosed`、`ErrWorkspaceClosed`、`ErrWorkspaceDuplicate`、`ErrWorkspaceMissing`。
- `PoolConfig.Budget`（または arena/workspace の `Budget`）により、割り当ては共有 `memory.Budget` に対して入場制御されます。プールのアクティブ割り当てはプールのロック取得前に予約し、アリーナ容量は作成時に全額予約して `Close` 時に解放し、部分的な bounded grant は過少報告せずに拒否されます。設定時は `PoolStats`/`ArenaStats` が予算スナップショットを公開します。

- アクティベーション予算：`BudgetAllocator` は各割り当てを `Budget` から予約し（既定カテゴリは `activations`）、最後のストレージハンドルが閉じたときに解放します。`NewContextWithBudget` で作られた `nn.Context` はop出力、tapeスナップショット、直接の `Context.NewTensor` 割り当てをこれ経由にします。勾配テンソルにも同じ予算を適用するには `Context.BackwardContext` を `Tape.Backward` へ渡してください。プリミティブなautograd演算の一時データはheapのままです（MEMORY_MODEL参照）。

## 制限

- arena/workspace の予算ポリシーは構築時に `queue` にできません（呼び出し側コンテキストが存在しないため）。プールの予算キューはプールのロック取得前に待機するため、解放がデッドロックすることはありません。
- 予算キューの待機者は `BudgetConfig.MaxWaiters` を設定しない限り無制限です。信頼できない呼び出し側に公開する予算では設定してください。
- アリーナは自動的に成長しません。容量は構築時に選択する必要があります。
- プールはデフラグメンテーションやブロックの結合を行いません。

## 関連項目

- [`storage` パッケージ](storage.md) · [`scheduler` パッケージ](scheduler.md)
- [メモリモデル](../../guides/MEMORY_MODEL.md)
