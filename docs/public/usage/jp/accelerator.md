# `accelerator` パッケージ

> ステータス: `Experimental（実験的）` · インポート: `github.com/adhitiad/gotorch/src/accelerator`

## 概要

`accelerator` パッケージは、アクセラレータ契約を定義します。デバイス、能力、バックエンド、カバレッジ、配置、リソース、選択、転送 receipt を含みます。オプトインの GPU バックエンドはこの境界を使用します。

## 使い方

```go
package main

import (
	"context"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/gpu"
)

func main() {
	config := gpu.DefaultConfig()
	config.Enabled = true
	config.Device = accelerator.Device{Kind: accelerator.DeviceKindGPU, ID: "cuda:0"}
	config.Capabilities = accelerator.Capabilities(accelerator.CapabilityFP16)

	discovery, err := gpu.Discover(context.Background(), config)
	if err != nil {
		panic(err)
	}
	_ = discovery
}
```

## 契約

- デバイス識別子、能力要件、バックエンド登録は明示的です。
- 転送リクエストと receipt は実行前に検証されます。
- カバレッジ項目は、未サポート、参照、実験、パリティ検証の状態を区別します。

## 制限

- このパッケージは契約とメタデータのみを定義します。具体的な実行にはアクセラレータ実装が必要です。

## 関連項目

- [`gpu` パッケージ](gpu.md)
- [GPU バックエンドガイド](../../guides/GPU_BACKEND.md)
