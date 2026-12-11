# `tensor` パッケージ

> ステータス: `Implemented（実装済み）` · インポート: `github.com/adhitiad/gotorch/src/tensor`

## 概要

`Tensor` は dtype、shape、stride、レイアウト、共有されたストレージハンドルを持つ CPU 値です。型付きコンストラクタ（`From`、`Read`、`At`、`Set`、`Write`）は Go のジェネリック型 `Element` を使用し、`NewTensor` は実行時に `dtype.DType` を使用します。

## 使い方

```go
package main

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/tensor"
)

func main() {
	t, err := tensor.From([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
 panic(err)
	}
	defer t.Close()

	values, err := tensor.Read[float32](t)
	if err != nil {
 panic(err)
	}
	v, err := tensor.At[float32](t, 1, 0)
	if err != nil {
 panic(err)
	}
	fmt.Println(values, v) // [1 2 3 4] 3

	row, err := t.Slice(0, 1, 2, 1) // view baris kedua
	if err != nil {
 panic(err)
	}
	defer row.Close()

	transposed, err := t.Transpose(0, 1)
	if err != nil {
 panic(err)
	}
	defer transposed.Close()

	metadata, err := t.Metadata()
	if err != nil {
 panic(err)
	}
	fmt.Println(metadata.Shape, metadata.Strides, metadata.IsContiguous())
}
```

## 契約

- `Close` はハンドルを 1 つ解放し、`Retain` は独立したハンドルを作成します。`Copy` と `Contiguous` は独自のストレージを持つ新しいテンソルを生成します。
- `ReplaceStorage` はバッキングストレージをインプレースで交換します（同じテンソルポインタ、検証済みサイズ、新しいストレージを retain した後に古いものを解放）。これは変異操作であり、並行読み取りと競合させてはいけません。
- `Slice`、`Narrow`、`Select`、`Reshape`、`Transpose`、`BroadcastTo` は元のストレージを保持し続けるビューです。使い終わったらビューを閉じてください。
- 重なり合うビューに対して一括書き込みを行ってはなりません。`Write` は `errs.ErrOverlappingWrite` を返します。
- `Reshape` は連続した入力を必要とし、負の stride をサポートしません。
- `MarshalBinary`/`UnmarshalBinary` は 1.0 より前のバージョン付きバイナリ形式であり、永続的なチェックポイント形式ではありません。

## 制限

- このパッケージにはテンソル算術はまだありません。`Add`/`Mul`/`Sum` は `src/autograd` に、汎用カーネルは `src/compute` にあります。
- `Float16Bits` と `BFloat16Bits` は生のペイロードとして読み取られ、自動変換された float 値ではありません。

## 関連項目

- [Tensor API](../../api/TENSOR_API.md)
- [`shape` パッケージ](shape.md) · [`storage` パッケージ](storage.md)
- [`autograd` パッケージ](autograd.md)
