# Paket `optim`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/optim` · Fase: P5

## Ringkasan

`optim` berisi SGD (momentum, Nesterov, coupled weight decay), Adam/AdamW (decoupled decay), pemilihan parameter berbasis glob, learning-rate scheduler, dan serialisasi state optimizer.

## Pemakaian

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

func main() {
	ctxBg := context.Background()
	tape := autograd.NewTape()
	defer tape.Close()
	ctx, err := nn.NewContext(tape)
	if err != nil {
		panic(err)
	}
	if err := nn.RegisterOperations(tape); err != nil {
		panic(err)
	}

	module, err := nn.NewModule("demo")
	if err != nil {
		panic(err)
	}
	defer module.Close()
	value, err := tensor.From([]float32{2}, 1)
	if err != nil {
		panic(err)
	}
	param, err := nn.NewParameter("w", value, true)
	if err != nil {
		panic(err)
	}
	defer param.Close()
	if err := module.RegisterParameter("w", param); err != nil {
		panic(err)
	}

	variable, err := ctx.Variable(param)
	if err != nil {
		panic(err)
	}
	loss, err := tape.Sum(variable)
	if err != nil {
		panic(err)
	}
	if err := tape.Backward(ctxBg, loss); err != nil {
		panic(err)
	}

	optimizer, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01, Momentum: 0.9})
	if err != nil {
		panic(err)
	}
	defer optimizer.Close()

	params := optim.Parameters(module)
	if err := optimizer.Step(ctx, params); err != nil {
		panic(err)
	}
	state, err := optimizer.MarshalState(params)
	if err != nil {
		panic(err)
	}
	fmt.Println(optimizer.Name(), optimizer.LearningRate(), len(state))

	schedule, err := optim.CosineSchedule(0.01, 0.0001, 100)
	if err != nil {
		panic(err)
	}
	if err := schedule.Step(optimizer); err != nil {
		panic(err)
	}
	fmt.Println(schedule.LastLearningRate())
}
```

## Kontrak

- `Param` memasangkan `*nn.Parameter` dengan nama lengkapnya; `SelectParameters(module, "fc.*", "...")` memakai pola glob.
- `Step(ctx, params)` membaca gradien yang sudah di-commit di context; gradien harus mismatch-free dalam bentuk dan dtype.
- State optimizer bersifat versi dan terurut berdasarkan nama; `MarshalState`/`UnmarshalState` memakai urutan parameter yang sama.
- Scheduler mengubah learning rate setelah `Step`; `Reset()` mengembalikan posisi awal.

## Batasan

- Tidak ada optimizer 8-bit di paket ini; implementasinya ada di `quantization.Optim8State`.
- Weight decay SGD bersifat coupled L2; AdamW memakai decay terpisah bila `AdamW: true`.

## Lihat juga

- [Paket `nn`](nn.md) · [Paket `training`](training.md)
- [Paket `quantization`](quantization.md)
