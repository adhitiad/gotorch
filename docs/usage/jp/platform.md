# `platform` パッケージ

> ステータス: `Implemented（実装済み）` · インポート: `github.com/adhitiad/gotorch/src/platform` · フェーズ: P0

## 概要

`platform.Target` は OS/アーキテクチャの組み合わせを `SupportLevel` にマッピングします。このパッケージは静的な互換性判断に使用され、実行時の SIMD 機能検出には使用されません。

## 使い方

```go
package main

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/platform"
)

func main() {
	target := platform.Current()
	fmt.Println(target.OS, target.Arch, target.SupportLevel(), target.Supported())

	custom := platform.Target{OS: "linux", Arch: "arm64"}
	fmt.Println(custom.Supported(), custom.SupportLevel())
}
```

## 契約

- 主要プラットフォームは Windows AMD64 です。互換性プラットフォームは Linux AMD64 と Linux ARM64 です。
- `SupportLevel` は CI 検証のコミットメントを表すものであり、すべての機能がすべてのターゲットで利用できることを保証するものではありません。
- `Supported()` は検証済みマトリクス内のターゲットに対して true を返します。
- 実行時の CPU 機能検出は `compute.DetectCPUFeatures()` にあります。

## 制限

- コアのプラットフォーム契約には GPU/CUDA/DirectML/CGo のサポートはありません。GPU、TPU、NPU は実行バックエンドではなく、`src/device` は GPU 情報を受動的に報告するだけです。アクセラレーター計画は [`docs/TASK.md`](../../TASK.md) の P0–P13 タスクに含まれていません。
- `Current()` は `runtime.GOOS` / `runtime.GOARCH` を読み取ります。OS バージョンやマイクロアーキテクチャは確認しません。

## 関連項目

- [プラットフォームマトリクス](../../PLATFORMS.md)
- [`compute` パッケージ](compute.md)
