# ルートパッケージ `gotorch`

> ステータス: `Implemented（実装済み）` · インポート: `github.com/adhitiad/gotorch`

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
	fmt.Println(gotorch.Version) // 0.2.7
}
```

## 契約

- `Version` は使用中のコミットのソースバージョンです。API 互換性は [API 安定性ポリシー](../../guides/API_STABILITY.md) に従います。
- ルートパッケージにテンソル操作、カーネル、アプリケーションの配線を追加しないでください。新しいパッケージは `src/<nama>/` に追加します。
- フレームワークの機能を使用するには、該当する `src/` パッケージ（例: `src/tensor`）をインポートしてください。

## 制限

- ファサードにはテンソル操作、autograd、モデルの I/O はありません。
- バージョン定数は実行時に `go.mod` やビルドメタデータを読み取りません。

## 関連項目

- [パッケージ一覧](README.md)
- [`gotorch.go`](../../../../gotorch.go)
- [リポジトリ構成](../../README.md)
