# `tpu` パッケージ

> ステータス: `Experimental（実験的）` · インポート: `github.com/adhitiad/gotorch/src/tpu`

## 概要

`tpu` パッケージは、オプトインの TPU アダプタプロトタイプを提供します。アクセラレータアダプタレジストリのための参照 `AdapterProvider` です。TPU デバイスの能力（FP16、BF16、Int8、MatrixMultiply、SparseMatMul、EmbeddingLookup、DynamicShapes）を宣言し、ハードウェアを探索したりベンダー SDK を読み込んだりせずに、`tpu:0` と `tpu:1` の静的な参照記述子を返します。

## 使い方

```go
package main

import (
	"context"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/tpu"
	"github.com/adhitiad/gotorch/src/platform"
)

func main() {
	// TPU アダプタを明示的に登録
	registry := &accelerator.AdapterRegistry{}
	if err := registry.Register(tpu.TPURegistration()); err != nil {
		panic(err)
	}

	// オプトインビルドタグで TPU デバイスを探索
	opts := accelerator.AdapterDiscoveryOptions{
		Runtime:               platform.Current(),
		AllowedAdapterBuildTags: []accelerator.AdapterBuildTag{accelerator.AdapterBuildTag("gotorch_tpu")},
	}
	result, err := registry.Discover(context.Background(), opts)
	if err != nil {
		panic(err)
	}
	_ = result
}
```

## 契約

- `gotorch_tpu` ビルドタグが必要です。これがない場合 `NewTPUAdapter()` は `nil` を返します。
- `Discover` は SDK がなくても失敗しません。空のスライスを返します。
- デバイス記述子は能力を宣言します：FP16、BF16、Int8、MatrixMultiply、SparseMatMul、EmbeddingLookup、DynamicShapes。
- 参照ランタイム/ドライババージョン：`tpu-v2` / `ref-1.0`。

## 制限

- このパッケージは TPU カーネルを実行せず、ハードウェアを探索せず、ベンダー runtime を読み込みません。
- アダプタ契約統合をテストするための参照プロトタイプです。
- 混合精度と量子化 dtype（Int4）はこのプロトタイプでは宣言されていません。

## 関連項目

- [`accelerator` パッケージ](../accelerator.md)
- [TPU アダプタガイド](../../guides/TPU_ADAPTER.md)