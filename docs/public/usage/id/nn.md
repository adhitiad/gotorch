# Paket `nn`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/nn`

## Ringkasan

`nn` berisi modul, parameter, buffer, state dictionary, layer (Linear, aktivasi, norm, dropout, Conv2D/Pool2D), operasi diferensial (embedding, RoPE, attention), dan loss (MSE, cross-entropy).

## Pemakaian

```go
package main

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

func main() {
	tape := autograd.NewTape()
	defer tape.Close()

	ctx, err := nn.NewContext(tape)
	if err != nil {
 panic(err)
	}
	if err := nn.RegisterOperations(tape); err != nil {
 panic(err)
	}

	fc, err := nn.NewLinear("fc", nn.LinearConfig{
 In: 2, Out: 1, DType: dtype.Float32, Bias: true, RNG: nn.NewRNG(7),
	})
	if err != nil {
 panic(err)
	}
	defer fc.Close()

	inputTensor, err := tensor.From([]float32{0.5, -0.5}, 1, 2)
	if err != nil {
 panic(err)
	}
	input, err := tape.NewVariable(inputTensor, false)
	if err != nil {
 panic(err)
	}

	output, err := fc.Forward(ctx, input)
	if err != nil {
 panic(err)
	}
	outTensor, err := output.Value()
	if err != nil {
 panic(err)
	}
	defer outTensor.Close()
	values, err := tensor.Read[float32](outTensor)
	if err != nil {
 panic(err)
	}
	fmt.Println(values)
}
```

## Kontrak

- `ModuleBase` membentuk pohon modul; `Parameters` dan `Buffers` mengembalikan nama fully-qualified yang terurut.
- `Context` mengikat satu tape dengan satu leaf Variable per parameter. Satu context dipakai untuk satu siklus forward/backward.
- `Parameter` dan `Buffer` menyimpan tensor milik modul; `Snapshot` mengembalikan salinan, `Update` mengganti nilai secara transaksional.
- `Train(bool)` merambat ke semua child; dropout aktif saat training dan pasif saat eval.
- `StateDictOf` mengambil salinan parameter dan buffer persisten; `LoadStateDict` mengembalikannya dengan validasi nama/bentuk.
- Inisialisasi deterministik bila `*rand.Rand` disuntikkan lewat config.

- `PackedLinear` menjalankan matriks bobot GGML packed tanpa mematerialisasi bobot float (khusus inference; gradien tidak mengalir melalui bobot packed).

## Batasan

- Conv2D/Pool2D hanya untuk layout NCHW. Attention memakai mask aditif dan softmax yang sudah distabilkan.
- Tidak ada automatic mixed precision di paket ini; lihat `training.PrecisionPolicy` dan `quantization`.

## Lihat juga

- [Neural networks](../../api/NEURAL_NETWORKS.md)
- [Paket `optim`](optim.md) · [Paket `transformer`](transformer.md) · [Paket `peft`](peft.md)
