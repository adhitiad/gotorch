# Paket `autograd`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/autograd` · Fase: P2

## Ringkasan

`Tape` merekam graf reverse-mode append-only. `Variable` adalah handle nilai beserta status `requiresGrad`. Operator bawaan yang tersedia: `Add`, `Mul`, `Sum` untuk float32/float64, serta JVP dan finite-difference checker.

## Pemakaian

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/tensor"
)

func main() {
	input, err := tensor.From([]float64{1, 2, 3}, 3)
	if err != nil {
		panic(err)
	}
	defer input.Close()

	tape := autograd.NewTape()
	defer tape.Close()

	x, err := tape.NewVariable(input, true)
	if err != nil {
		panic(err)
	}
	squared, err := tape.Mul(x, x)
	if err != nil {
		panic(err)
	}
	shifted, err := tape.Add(squared, x)
	if err != nil {
		panic(err)
	}
	loss, err := tape.Sum(shifted)
	if err != nil {
		panic(err)
	}
	if err := tape.Backward(context.Background(), loss); err != nil {
		panic(err)
	}

	grad, err := x.Grad()
	if err != nil {
		panic(err)
	}
	defer grad.Close()
	values, err := tensor.Read[float64](grad)
	if err != nil {
		panic(err)
	}
	fmt.Println(values) // [3 5 7]
}
```

## Kontrak

- `NewVariable` menyalin tensor input; menutup tensor asli tidak merusak nilai di graph.
- `Value()` dan `Grad()` mengembalikan salinan tensor baru yang menjadi milik pemanggil.
- `Backward(ctx, target)` menyemai target dengan ones; `BackwardWithGradient(ctx, target, seed)` memakai seed eksplisit yang bentuknya harus sama persis.
- Gradien terakumulasi antar pemanggilan `Backward`. `ZeroGrad()` menghapus semua gradien; `ZeroGrad(v...)` hanya yang dipilih.
- Commit gradien bersifat transaksional: pembatalan atau error VJP tidak mengubah gradien yang sudah ada.
- SATU tape hanya boleh menjalankan satu `Backward`/`JVP` pada satu waktu. Tape berbeda dapat berjalan paralel.
- `RegisterOperation` bersifat per-tape dan memerlukan `Backward`; `Forward` opsional untuk JVP.

## Batasan

- Hanya float32/float64 yang dapat membawa gradien. Add/Mul memerlukan bentuk identik; Sum mereduksi semua elemen menjadi skalar.
- Belum ada broadcasting gradient, matmul, konvolusi, orde turunan lebih tinggi, atau checkpointing aktivasi.

## Lihat juga

- [API Autograd](../../AUTOGRAD_API.md)
- [Paket `nn`](nn.md) · [Paket `tensor`](tensor.md)
