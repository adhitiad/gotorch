# `quantization` package

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/quantization` · Phase: P9

## Summary

`quantization` contains float16/bfloat16 conversion, INT8/INT4 quantization, NF4/FP4 blocks, calibration, quantized matmul, mixed precision, 8-bit optimizers, and QLoRA layers. Every path has a Pure Go reference and validated parameters.

## Usage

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

## Contracts

- `SchemeNone`, `SchemePerTensor`, `SchemePerChannel`, and `SchemePerBlock` determine the number of scale groups. `QuantParams.Validate()` checks `Scales`/`ZeroPoints` lengths, `Axis`, `BlockSize`, and `Rounding`.
- `QuantizeInt8`/`DequantizeInt8` and `QuantizeInt4`/`DequantizeInt4` use the same parameters for each operation pair.
- `QuantizeNF4Tensor`, `QuantizeFP4Tensor`, `QuantizeNF4Blocked`, and `QuantizeFP4Blocked` store values in a blocked representation; use the corresponding dequantization.
- `QuantizedMatMul`, `QuantizedAdd`, and `QuantizedMul` accept parameters for both operands; accuracy is tested against a float32 reference.
- `CalibrationObserver` collects statistics with explicit memory bounds; `Reset()` clears them.
- `Optim8State` and `MixedPrecisionExecutor` store/accumulate optimizer state in a versioned format.
- `QLoRALayer` combines quantized base weights with a LoRA adapter; `Merge`/`Unmerge` are not described here, see `peft`.

## Limitations

- No mandatory SIMD kernels; fast paths are optional and must pass differential tests.
- Low-precision conversion is explicit: there is no automatic promotion in `tensor`.
- The binary format for quantization parameters is still pre-1.0 and is not a permanent checkpoint format.

## See also

- [`tensor` package](tensor.md)
- [`peft` package](peft.md)
- [`compute` package](compute.md)
