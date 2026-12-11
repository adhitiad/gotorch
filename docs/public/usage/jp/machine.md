# `machine` パッケージ

> ステータス: `Implemented（実装済み）` · インポート: `github.com/adhitiad/gotorch/src/machine`

## 概要

`machine` パッケージは義務のコンピューティングマシンゲートを実装します。サポート外のターゲット、信頼できない CPU 特徴スナップショット、または Pure Go 参照バックエンドの欠落を拒否します。

## 使い方

```go
package main

import (
	"github.com/adhitiad/gotorch/src/machine"
)

func main() {
	if err := machine.Check(); err != nil {
		panic(err)
	}
}
```

## 契約

- `machine.Inspect` はゲートを実行せずにマシン snapshot を返します。
- `machine.Check` はゲートを実行し、失敗を文書化されたセンチネルでラップします。

## 制限

- ゲートはアクセラレータ固有のチェックを行いません。アクセラレータ固有のチェックは各パッケージ側にあります。

## 関連項目

- [`gpu` パッケージ](gpu.md)
- [GPU バックエンドガイド](../../guides/GPU_BACKEND.md)
