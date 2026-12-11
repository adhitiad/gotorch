# `compute` パッケージ

> ステータス: `Implemented（実装済み）` · インポート: `github.com/adhitiad/gotorch/src/compute`

## 概要

`compute` はカーネルの契約とバックエンドのレジストリを定義します。Pure Go の参照パスは常に利用可能です。SIMD と OpenBLAS は `KernelSpec` と `Invocation` に基づいて選択されるオプションのパスです。

## 使い方

```go
package main

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func main() {
	registry, err := compute.NewDefaultCPURegistry()
	if err != nil {
 panic(err)
	}
	defer registry.Close()

	fmt.Println(registry.Backends()) // urutan pilihan yang deterministik

	spec := compute.KernelSpec{
 Operation: compute.OpAdd,
 DType: dtype.Float32,
 Layout: tensor.LayoutContiguous,
	}
	if err := spec.Validate(); err != nil {
 panic(err)
	}
	backend, err := registry.Select(spec, compute.Invocation{})
	if err != nil {
 fmt.Println("belum ada backend:", err)
 return
	}
	fmt.Println(backend.Name, backend.Kind)

	tolerance, ok := compute.DefaultTolerance(compute.OpAdd, dtype.Float32)
	fmt.Println(tolerance.Close(1.0000001, 1.0), ok)

	policy := compute.DefaultExecutionPolicy()
	fmt.Println(policy.EffectiveBLASThreads(), policy.Validate())
	fmt.Println(compute.DetectCPUFeatures())
}
```

## 契約

- `Run` と `Registry.Execute` は `context.Context` を受け取り、安全な境界でキャンセルを尊重します。
- `Invocation` は `Argument`（メタデータ + ストレージ + オフセット）を借用します。バックエンドは `Execute` が返った後にそれを保持してはなりません。
- `Registry` は決定論的な優先順位順で最初に互換性のあるバックエンドを選択します（明示的なカーネル優先順位、同順位は登録順で決定）。`Close` はディスパッチを停止し、オプションのバックエンドを閉じます。
- SIMD は対応するビルドで `GOEXPERIMENT=simd` により有効化されます。AMD64 は AVX2、ARM64 は ASIMD が必要です。スカラーフォールバックは必須です。
- OpenBLAS はオプトインです。ビルドタグ `gotorch_blas` と、正しいライブラリパスを含む `GOTORCH_OPENBLAS_LIBRARY` が必要です。
- `RemoteBackend`（`BackendRemoteProcess`）はオプトインのバックエンドで、float32/float64 のランク2 matmul のみを `adapterproto` プロトコル経由でプロセス分離したワーカー（例：`tools/rust-adapter-worker/` の Rust ワーカー）に委譲します。デフォルトレジストリが暗黙に選択することは決してありません。リモート呼び出しが失敗するたびに、設定されたフォールバック（通常は Pure Go 参照）が実行されます。エンドツーエンドで測定された利点は大きなサイズでのみ一貫して存在します（記録ホストで n=512 では約2倍、n=256 ではわずか、n=128 では不利）。ポリグロットガイドを参照してください。
- `ExecutionPolicy` は BLAS スレッド数を `min(BLASThreads, max(1, GOMAXPROCS/GoWorkers))` に制限し、プロセスの `GOMAXPROCS` を変更しません。

- Packed GGML カーネル（`PackedDot`/`PackedMatVec`）は、行列全体をデコードせずに packed 重みバイトを直接行ごとに消費します。未対応タイプは明示的に失敗します。

## 制限

- 操作: add、sub、mul、div、neg、exp、log、relu、abs、sqrt、sigmoid、tanh、gt、lt、eq、max、min、sum、mean、sum_axes、mean_axes、matmul、concat、stack、split、where、gather、scatter。compute の matmul は rank-2 で、`linalg.MatMul` はバッチ broadcast にも対応します。
- 二項演算は broadcast に対応します。FP16/BF16 は Pure Go reference バックエンドのみ対応し、SIMD・BLAS・autograd は float32/float64 のままです。任意の LAPACK アダプタ (`LAPACKDense`) が Solve、Cholesky、LeastSquares を提供します。複素数演算の compute パスはありません。

## 関連項目

- [CPU Compute 戦略](../../guides/CPU_COMPUTE.md)
- [`scheduler` パッケージ](scheduler.md) · [`tensor` パッケージ](tensor.md)
