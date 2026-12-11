# `npu` パッケージ

> ステータス: `Experimental（実験的）` · インポート: `github.com/adhitiad/gotorch/src/npu`

## 概要

`npu` パッケージは、オプトインの NPU アダプタプロトタイプを提供します。アクセラレータアダプタレジストリのための参照 `AdapterProvider` です。NPU デバイスの能力（FP16、Int8、Int4、TensorCore、MatrixMultiply、Convolution、QuantizedInt8、QuantizedInt4、NeuralNetwork、VisionAcceleration、AudioAcceleration）を宣言し、`npu:0` と `npu:1` の静的な参照記述子をハードウェアを探索したりベンダー SDK を読み込んだりせずに返します。

## 使い方

```go
package main

import (
	"context"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/npu"
	"github.com/adhitiad/gotorch/src/platform"
)

func main() {
	// NPU アダプタを明示的に登録
	registry := &accelerator.AdapterRegistry{}
	if err := registry.Register(npu.NPURegistration()); err != nil {
		panic(err)
	}

	// オプトインビルドタグで NPU デバイスを探索
	opts := accelerator.AdapterDiscoveryOptions{
		Runtime:               platform.Current(),
		AllowedAdapterBuildTags: []accelerator.AdapterBuildTag{accelerator.AdapterBuildTag("gotorch_npu")},
	}
	result, err := registry.Discover(context.Background(), opts)
	if err != nil {
		panic(err)
	}
	_ = result
}
```

## 契約

- `gotorch_npu` ビルドタグが必要です。これがない場合 `NewNPUAdapter()` は `nil` を返します。
- `Discover` は SDK がなくても失敗しません。空のスライスを返します。
- デバイス記述子は能力を宣言します：FP16、Int8、Int4、TensorCore、MatrixMultiply、Convolution、QuantizedInt8、QuantizedInt4、NeuralNetwork、VisionAcceleration、AudioAcceleration。
- 参照ランタイム/ドライババージョン：`npu-v1` / `ref-1.0`。

## 制限

- このパッケージは NPU カーネルを実行せず、ハードウェアを探索せず、ベンダー runtime を読み込みません。
- アダプタ契約統合をテストするための参照プロトタイプです。
- BF16 と混合精度はこのプロトタイプでは宣言されていません。

## 関連項目

- [`accelerator` パッケージ](../accelerator.md)
- [NPU アダプタガイド](../../guides/NPU_ADAPTER.md)