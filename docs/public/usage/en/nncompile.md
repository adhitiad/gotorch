# `nncompile` package

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/nncompile`

## Summary

`nncompile` lowers an explicitly selected subset of eager `nn` operations to typed compiler IR graphs that the existing compiler execution path can run. It is forward-inference only: no training/backward graphs, no automatic capture of eager execution, and no operations outside the declared matrix.

Supported lowering today: `Linear` (via transpose + matmul + optional bias add, with the bias optional), `Conv2D` (via the `conv2d` IR op plus a reshaped bias add when bias is present), activations `ReLU`/`Sigmoid`/`Tanh` (direct IR ops), `SiLU` (`x*sigmoid(x)`) and `GELU` tanh approximation (composed formula), `Dropout` in eval mode or at probability 0 (identity), `BiasAdd`, `Softmax` (last axis), plus elementwise `Add`/`Mul`, `MatMul`, `Relu`, `Sigmoid`, `Tanh`, `Reshape`, and `Transpose`. Parameters can be lowered as graph constants (snapshot at lowering time) or seeded per execution as marked parameter inputs. Unsupported operations (for example exact erf `GELU`, training-mode `Dropout` with probability > 0) and tensors are rejected at lowering time with explicit errors; dynamic shapes are not supported. Transformer support covers multi-head attention (MHA only, with causal/padding masks, no RoPE/GQA), `LayerNorm`/`RMSNorm` (composed), `FeedForward` with tanh GELU, `SwiGLU`, learned positional embedding (table slice + add), and one selected block, `EncoderBlock` (attention + residuals + norms + feed-forward). Decoder blocks, full models, token embedding (gather), RoPE, and exact erf GELU are not lowered.

## Usage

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
