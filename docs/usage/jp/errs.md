# `errs` パッケージ

> ステータス: `Implemented（実装済み）` · インポート: `github.com/adhitiad/gotorch/src/errs` · フェーズ: P0

## 概要

`errs` はフレームワーク全体で共有されるセンチネルエラーを格納します。他のパッケージは `fmt.Errorf("%w: ...", err)` でこれらのセンチネルをラップし、呼び出し側が `errors.Is` を使用できるようにします。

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
	_, err := shape.New(-1, 2)
	if errors.Is(err, errs.ErrInvalidShape) {
		fmt.Println("bentuk ditolak:", err)
	}

	err = fmt.Errorf("membaca checkpoint: %w", errs.ErrInvalidState)
	fmt.Println(errors.Is(err, errs.ErrInvalidState)) // true
}
```

## 契約

- センチネルには `errors.Is` を使用し、文字列メッセージを比較しないでください。
- 共通エラー: `ErrInvalidArgument`、`ErrInvalidShape`、`ErrShapeOverflow`、`ErrUnsupportedDType`、`ErrInvalidLayout`、`ErrOutOfBounds`、`ErrStorageReleased`、`ErrInvalidState`。
- レイヤ固有のエラー: `ErrOverlappingWrite`（tensor）、`ErrNoGradient` と `ErrGradientShapeMismatch`（autograd）、`ErrGraphCycle`、`ErrNodeNotFound`、`ErrValueNotFound`、`ErrInvalidGraph`（compiler）。
- 分散・バックエンドのエラー: `ErrInvalidDistributedID`、`ErrUnsupportedOperation`、`ErrUnsupportedBackend`、`ErrInvalidSerialization`、`ErrUnsupportedSerializationVersion`、`ErrOperationAlreadyRegistered`、`ErrDuplicateNodeID`、`ErrDuplicateValueID`。
- 不正なユーザー入力に対して panic を起こさず、適切なセンチネルをラップしたエラーを返してください。

## 制限

- `errs` は追加データを持つカスタムエラー型を定義しません。リソース制限については、`distributed` と `interop` が独自の `ResourceLimitError` を持ちます。

## 関連項目

- [`shape` パッケージ](shape.md)
- [エラーガイドライン](../../CORE_CONTRACTS.md)
