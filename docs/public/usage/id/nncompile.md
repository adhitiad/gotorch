# Paket `nncompile`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/nncompile`

## Ringkasan

`nncompile` menurunkan himpunan operasi `nn` eager yang dipilih secara eksplisit menjadi graph IR compiler bertipe yang dapat dieksekusi jalur compiler yang sudah ada. Ini hanya forward inference: tidak ada graph backward/training, tidak ada capture otomatis eksekusi eager, dan tidak ada operasi di luar matriks yang dinyatakan.

Lowering yang didukung saat ini: `Linear` (via transpose + matmul + add bias opsional), aktivasi `ReLU`, `BiasAdd`, `Softmax` (sumbu terakhir), plus elementwise `Add`/`Mul`, `MatMul`, dan `Relu`. Parameter dapat diturunkan sebagai konstanta graph (snapshot saat lowering) atau disematkan per eksekusi sebagai input parameter bertanda. Aktivasi dan tensor yang tidak didukung ditolak pada waktu lowering dengan error eksplisit; dynamic shape tidak didukung.

## Penggunaan

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/nncompile"
	"github.com/adhitiad/gotorch/src/tensor"
)

func main {
	layer, err := nn.NewLinear("fc", nn.LinearConfig{In: 3, Out: 2, DType: dtype.Float64, Bias: true})
	if err != nil {
	panic(err)
	}
	defer layer.Close

	b := nncompile.NewBuilder("fc")
	x := b.Input(dtype.Float64, []int64{2, 3})
	y := b.Linear(layer, x)
	b.Output(y)
	graph, err := b.Build
	if err != nil {
	panic(err)
	}

	xt, err := tensor.From([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	if err != nil {
	panic(err)
	}
	defer xt.Close
	outs, err := compiler.RunCPU(context.Background, graph, map[compiler.ValueID]any{x.ID: xt})
	if err != nil {
	panic(err)
	}
	for _, out := range outs {
	defer out.Close
	fmt.Println(out)
	}
}
```
