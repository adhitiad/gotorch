# `runtime` パッケージ

> ステータス: `Implemented（実装済み）` · インポート: `github.com/adhitiad/gotorch/src/runtime` · フェーズ: P0

## 概要

`runtime.Manager` は明確な `Start` / `Stop` と逆順のシャットダウンによってコンポーネントのライフサイクルを調整します。これはカーネル実行のスケジューラではなく、ライフサイクルの契約です。

## 使い方

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/runtime"
)

type comp struct{ name string }

func (c comp) Name() string                        { return c.name }
func (c comp) Start(ctx context.Context) error     { fmt.Println("start", c.name); return nil }
func (c comp) Stop(ctx context.Context) error      { fmt.Println("stop", c.name); return nil }

func main() {
	ctx := context.Background()
	manager, err := runtime.NewManager(comp{"scheduler"}, comp{"memory"})
	if err != nil {
		panic(err)
	}
	if err := manager.Start(ctx); err != nil {
		panic(err)
	}
	fmt.Println(manager.State())
	if err := manager.Close(ctx); err != nil {
		panic(err)
	}
	fmt.Println(manager.State())
}
```

## 契約

- `Component.Start` はエラーを返す前に、自身の部分的な処理を片付ける必要があります。
- `Manager.Start` は失敗が発生した場合、起動に成功したコンポーネントを停止します（ロールバック）。
- `Manager.Close` は `Start` とは逆の順序で `Stop` を呼び出し、`context.Context` を尊重します。
- `State()` はライフサイクル上の位置を報告します。ログ出力用に `String()` も利用できます。

## 制限

- `Manager` はタスクをスケジュールせず、ヘルスチェックやホットリロードも持ちません。
- コンポーネントは、起動失敗後に `Stop` が呼ばれても安全でなければなりません。

## 関連項目

- [`scheduler` パッケージ](scheduler.md)
- [アーキテクチャ](../../ARCHITECTURE.md)
