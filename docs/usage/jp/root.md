# ルートパッケージ `gotorch`

> ステータス: `Implemented（実装済み）` · インポート: `github.com/adhitiad/gotorch` · フェーズ: P0（ファサード）

## 概要

モジュールのルートパッケージには定数 `Version` のみが含まれます。フレームワークの実装はすべて `github.com/adhitiad/gotorch/src/...` 配下にあります。このファサードは古いインポートが引き続き機能するように残されています。

## 使い方

```go
package main

import (
	"fmt"

	gotorch "github.com/adhitiad/gotorch"
)

func main() {
	fmt.Println(gotorch.Version) // 0.1.0-alpha.1
}
```

## 契約

- `Version` は使用中のコミットのソースバージョンであり、API 互換性の保証ではありません。プロジェクトはまだ 1.0 より前です。
- ルートパッケージにテンソル操作、カーネル、アプリケーションの配線を追加しないでください。新しいパッケージは `src/<nama>/` に追加します。
- フレームワークの機能を使用するには、該当する `src/` パッケージ（例: `src/tensor`）をインポートしてください。

## 制限

- ファサードにはテンソル操作、autograd、モデルの I/O はありません。
- バージョン定数は実行時に `go.mod` やビルドメタデータを読み取りません。

## 関連項目

- [パッケージ一覧](README.md)
- [`gotorch.go`](../../../gotorch.go)
- [リポジトリ構成](../../TASK.md#2-repository-layout-and-source-code-placement)
