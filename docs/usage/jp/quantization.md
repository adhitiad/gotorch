# `quantization` パッケージ

> ステータス: `Implemented（実装済み）` · インポート: `github.com/adhitiad/gotorch/src/quantization` · フェーズ: P9

## 概要

`quantization` は float16/bfloat16 変換、INT8/INT4 量子化、NF4/FP4 ブロック、キャリブレーション、量子化 matmul、混合精度、8-bit オプティマイザ、QLoRA レイヤーを格納します。すべてのパスに Pure Go の参照実装と検証済みパラメータがあります。

## 使い方

```go
package main

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/quantization"
	"github.com/adhitiad/gotorch/src/tensor"
)

func main() {
	values, err := tensor.From([]float32{1.0, -2.0, 3.0, -4.0, 5.0}, 5)
	if err != nil {
		panic(err)
	}
	defer values.Close()

	params := quantization.QuantParams{
		Scheme:     quantization.SchemePerTensor,
		Scales:     []float64{0.1},
		ZeroPoints: []int64{0},
		Rounding:   quantization.RoundingNearest,
	}
	if err := params.Validate(); err != nil {
		panic(err)
	}

	quantized, err := quantization.QuantizeInt8(values, params)
	if err != nil {
		panic(err)
	}
	defer quantized.Close()
	qvalues, err := tensor.Read[int8](quantized)
	if err != nil {
		panic(err)
	}
	fmt.Println(qvalues) // [10 -20 30 -40 50]

	restored, err := quantization.DequantizeInt8(quantized, params)
	if err != nil {
		panic(err)
	}
	defer restored.Close()

	half, err := quantization.ConvertTensorToFloat16(values)
	if err != nil {
		panic(err)
	}
	defer half.Close()

	observer, err := quantization.NewCalibrationObserver("activations", quantization.CalibrationMinMax)
	if err != nil {
		panic(err)
	}
	if err := observer.Observe(values); err != nil {
		panic(err)
	}
	calibrated, err := observer.CalibrateLayer(0)
	if err != nil {
		panic(err)
	}
	fmt.Println(calibrated.Scheme, observer.Stats().Min, observer.Stats().Max)
}
```

## 契約

- `SchemeNone`、`SchemePerTensor`、`SchemePerChannel`、`SchemePerBlock` はスケールグループの数を決定します。`QuantParams.Validate()` は `Scales` / `ZeroPoints` の長さ、`Axis`、`BlockSize`、`Rounding` を検証します。
- `QuantizeInt8` / `DequantizeInt8` と `QuantizeInt4` / `DequantizeInt4` は、対応する操作ペアで同じパラメータを使用します。
- `QuantizeNF4Tensor`、`QuantizeFP4Tensor`、`QuantizeNF4Blocked`、`QuantizeFP4Blocked` は値をブロック表現で保存します。対応する逆量子化を使用してください。
- `QuantizedMatMul`、`QuantizedAdd`、`QuantizedMul` は両オペランドのパラメータを受け取ります。精度は float32 の参照に対してテストされています。
- `CalibrationObserver` は明確なメモリ上限内で統計を収集します。`Reset()` は統計を空にします。
- `Optim8State` と `MixedPrecisionExecutor` はオプティマイザ状態をバージョン付き形式で保存・累積します。
- `QLoRALayer` は量子化されたベース重みと LoRA アダプタを組み合わせます。`Merge` / `Unmerge` についてはここでは説明しません。`peft` を参照してください。

## 制限

- 必須の SIMD カーネルはありません。高速パスはオプションであり、差分テストに合格しなければなりません。
- 低精度への変換は明示的です。`tensor` に自動昇格はありません。
- 量子化パラメータのバイナリ形式はまだ 1.0 より前であり、永続的なチェックポイント形式ではありません。

## 関連項目

- [`tensor` パッケージ](tensor.md)
- [`peft` パッケージ](peft.md)
- [`compute` パッケージ](compute.md)
