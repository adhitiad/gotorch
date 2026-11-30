# Paket `quantization`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/quantization` · Fase: P9

## Ringkasan

`quantization` berisi konversi float16/bfloat16, kuantisasi INT8/INT4, blok NF4/FP4, kalibrasi, matmul terkuantisasi, mixed precision, optimizer 8-bit, dan lapisan QLoRA. Semua jalur memiliki referensi Pure Go dan parameter yang divalidasi.

## Pemakaian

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

## Kontrak

- `SchemeNone`, `SchemePerTensor`, `SchemePerChannel`, `SchemePerBlock` menentukan jumlah grup skala. `QuantParams.Validate()` memeriksa panjang `Scales`/`ZeroPoints`, `Axis`, `BlockSize`, dan `Rounding`.
- `QuantizeInt8`/`DequantizeInt8` dan `QuantizeInt4`/`DequantizeInt4` memakai parameter yang sama untuk pasangan operasi.
- `QuantizeNF4Tensor`, `QuantizeFP4Tensor`, `QuantizeNF4Blocked`, dan `QuantizeFP4Blocked` menyimpan nilai dalam representasi blok; gunakan dekuantisasi yang bersesuaian.
- `QuantizedMatMul`, `QuantizedAdd`, dan `QuantizedMul` menerima parameter untuk kedua operand; akurasi diuji terhadap referensi float32.
- `CalibrationObserver` mengumpulkan statistik dengan batas memori yang jelas; `Reset()` mengosongkannya.
- `Optim8State` dan `MixedPrecisionExecutor` menyimpan/mengakumulasi state optimizer dengan format berversi.
- `QLoRALayer` menggabungkan bobot basis terkuantisasi dengan adapter LoRA; `Merge`/`Unmerge` tidak dijelaskan di sini, lihat `peft`.

## Batasan

- Tidak ada kernel SIMD wajib; jalur cepat bersifat opsional dan harus lolos uji diferensial.
- Konversi presisi rendah bersifat eksplisit: tidak ada promosi otomatis di `tensor`.
- Format biner untuk parameter kuantisasi masih pre-1.0 dan bukan format checkpoint permanen.

## Lihat juga

- [Paket `tensor`](tensor.md)
- [Paket `peft`](peft.md)
- [Paket `compute`](compute.md)
