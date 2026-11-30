# `shape` パッケージ

> ステータス: `Implemented（実装済み）` · インポート: `github.com/adhitiad/gotorch/src/shape` · フェーズ: P0/P1

## 概要

`Shape` は不変の非負次元を保持します。ゼロ値はスカラー（ランク 0）を表します。このパッケージは形状の作成、検査、およびオーバーフローに対して安全な要素数計算を提供します。

## 使い方

```go
package main

import (
	"errors"
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/shape"
)

func main() {
	s, err := shape.New(2, 3)
	if err != nil {
		panic(err)
	}
	numel, err := s.Numel()
	if err != nil {
		panic(err)
	}
	fmt.Println(s.Rank(), numel, s) // 2 6 [2,3]

	dim, err := s.Dimension(1)
	fmt.Println(dim, err) // 3 <nil>

	scalar := shape.Scalar()
	fmt.Println(scalar.Rank(), scalar.Equal(shape.Shape{}))

	_, err = shape.New(-1, 4)
	fmt.Println(errors.Is(err, errs.ErrInvalidShape)) // true
}
```

## 契約

- `New` は負の次元を `errs.ErrInvalidShape` で拒否します。
- `Numel()` はオーバーフローをチェックしながら次元を乗算し、結果を表現できない場合は `errs.ErrShapeOverflow` を返します。
- `Dimension(axis)` は `[0, Rank)` の範囲外の axis に対して `errs.ErrOutOfBounds` を返します。
- `Dims()` はコピーを返します。それを変更しても `Shape` は変化しません。
- スカラー（`Rank()==0`）と空の形状（値が 0 の 1 次元）は異なります。スカラーは `Numel()==1`、次元が 0 の形状は `Numel()==0` です。

## 制限

- このパッケージには broadcast 操作はありません。`tensor.BroadcastShapes` を使用してください。
- `Shape` には stride やレイアウトはありません。それらは `tensor.Metadata` にあります。

## 関連項目

- [`tensor` パッケージ](tensor.md)
- [Tensor API](../../TENSOR_API.md)
