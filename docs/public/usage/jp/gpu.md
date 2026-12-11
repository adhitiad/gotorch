# `gpu` パッケージ

> ステータス: `Experimental（実験的）` · インポート: `github.com/adhitiad/gotorch/src/gpu`

## 概要

`gpu` パッケージは、オプトインの GPU バックエンド参照パスを提供します。明示的なデバイス探索、明示的なデバイス選択、そしてバウンダリされた host-to-device と device-to-host のテンソル転送を含みます。ハードウェアのスキャンやベンダーランタイムの読み込み、デバイスメモリの確保、カーネル実行は行いません。

## 使い方

```go
package main

import (
	"context"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/gpu"
	"github.com/adhitiad/gotorch/src/tensor"
)

func main() {
	config := gpu.DefaultConfig()
	config.Enabled = true
	config.Device = accelerator.Device{Kind: accelerator.DeviceKindGPU, ID: "cuda:0"}

	discovery, err := gpu.Discover(context.Background(), config)
	if err != nil {
		panic(err)
	}
	_ = discovery

	source, err := tensor.From([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
		panic(err)
	}
	defer source.Close()

	transferer, err := gpu.NewTransferer(context.Background(), config)
	if err != nil {
		panic(err)
	}

	buffer, receipt, err := transferer.ToDevice(context.Background(), source)
	if err != nil {
		panic(err)
	}
	defer buffer.Close()
	host, _, err := transferer.ToHost(context.Background(), buffer)
	if err != nil {
		panic(err)
	}
	defer host.Close()
	_ = receipt
}
```

## 契約

- 発見には `gotorch_gpu` ビルドタグと有効化された設定の両方が必要です。
- 選択は明示的で、他のデバイスへのフォールバックは行いません。
- 転送はリソース上限、タイムアウト、明示的なフォールバック方針でバウンドされます。

## 制限

- このパッケージは GPU カーネルを実行せず、能力サポートを主張せず、パリティ証跡を提供しません。
- 混合精度と許容値のポリシーは `gpu.PrecisionPolicy` で宣言します。宣言されていないコンピュート dtype は明示的に失敗します。

## 関連項目

- [`accelerator` パッケージ](accelerator.md)
- [GPU バックエンドガイド](../../guides/GPU_BACKEND.md)
