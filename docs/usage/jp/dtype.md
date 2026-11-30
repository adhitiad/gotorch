# `dtype` パッケージ

> ステータス: `Implemented（実装済み）` · インポート: `github.com/adhitiad/gotorch/src/dtype` · フェーズ: P0

## 概要

`dtype.DType` はテンソル要素の表現を表す識別子です: `Invalid`、`Bool`、`Int8`～`Int64`、`Uint8`～`Uint64`、`Float16`、`BFloat16`、`Float32`、`Float64`、`Complex64`、`Complex128`。このパッケージには型メタデータのみが含まれ、値の変換は `src/tensor` と `src/quantization` にあります。

## 使い方

```go
package main

import (
	"errors"
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

func main() {
	d := dtype.Float32
	fmt.Println(d, d.Valid(), d.IsFloat(), d.IsNumeric())

	size, err := d.Size() // 4 byte
	if err != nil {
		panic(err)
	}
	fmt.Println(size)

	if _, err := dtype.Invalid.Size(); !errors.Is(err, errs.ErrUnsupportedDType) {
		fmt.Println("unexpected error:", err)
	}
}
```

## 契約

- `Valid()` が false になるのは `dtype.Invalid` のみです。一覧外の値も無効として扱われます。
- `Size()` は要素あたりの固定バイト幅を返し、サポートされるサイズを持たない dtype に対しては `errs.ErrUnsupportedDType` を返します。
- `IsFloat`、`IsInteger`、`IsComplex`、`IsNumeric` による分類はテンソルの値ではなく、dtype の識別子のみに基づきます。
- `Float16Bits` と `BFloat16Bits` は `src/tensor` における生の 16 ビットペイロードであり、直接計算できる `dtype.Float16` / `BFloat16` ではありません。

## 制限

- dtype 間の自動昇格や自動変換はありません。ある dtype をサポートしない操作は `errs.ErrUnsupportedDType` で拒否しなければなりません。
- dtype の一覧は P0 では安定していますが、API はまだ 1.0 より前です。

## 関連項目

- [`tensor` パッケージ](tensor.md)
- [`errs` パッケージ](errs.md)
- [コア契約](../../CORE_CONTRACTS.md)
