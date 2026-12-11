# `nncompile` package

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/nncompile`

## Summary

`nncompile` lowers an explicitly selected subset of eager `nn` operations to typed compiler IR graphs that the existing compiler execution path can run. It is forward-inference only: no training/backward graphs, no automatic capture of eager execution, and no operations outside the declared matrix.

Supported lowering today: `Linear` (via transpose + matmul + optional bias add, with the bias optional), `Conv2D` (via the `conv2d` IR op plus a reshaped bias add when bias is present), activations `ReLU`/`Sigmoid`/`Tanh` (direct IR ops), `SiLU` (`x*sigmoid(x)`) and `GELU` tanh approximation (composed formula), `Dropout` in eval mode or at probability 0 (identity), `BiasAdd`, `Softmax` (last axis), plus elementwise `Add`/`Mul`, `MatMul`, `Relu`, `Sigmoid`, `Tanh`, `Reshape`, and `Transpose`. Parameters can be lowered as graph constants (snapshot at lowering time) or seeded per execution as marked parameter inputs. Unsupported operations (for example exact erf `GELU`, training-mode `Dropout` with probability > 0) and tensors are rejected at lowering time with explicit errors; dynamic shapes are not supported. Transformer support covers multi-head attention (MHA only, with causal/padding masks, no RoPE/GQA on that entry point), `LayerNorm`/`RMSNorm` (composed), `FeedForward` with tanh GELU, `SwiGLU`, learned positional embedding (table slice + add), and one selected block, `EncoderBlock` (attention + residuals + norms + feed-forward). Decoder support follows the `DecoderLoweringContract`: token embedding via the `gather` IR op, RoPE and GQA self-attention via `DecoderAttention`, causal decoder blocks, a full decoder-only model for one declared static shape specialization, and the LM head. Incremental execution goes through `DecoderModelWithKV` (graph-input cached K/V concatenated with the new projections via the `concat` IR op, full K/V returned as graph outputs) driven by `CompiledDecoderSession`, which owns a transactional `transformer.KVState` per stream, one compiled graph per static-shape specialization, and optional proven `generation.PrefixCacheKey` identity; padding masks are rejected on the KV path, matching eager `ForwardWithKV`, and exact erf GELU is not lowered.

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

func main() {
	layer, err := nn.NewLinear("fc", nn.LinearConfig{In: 3, Out: 2, DType: dtype.Float64, Bias: true})
	if err != nil {
		panic(err)
	}
	defer layer.Close()

	b := nncompile.NewBuilder("fc")
	x := b.Input(dtype.Float64, []int64{2, 3})
	y := b.Linear(layer, x)
	b.Output(y)
	graph, err := b.Build()
	if err != nil {
		panic(err)
	}

	xt, err := tensor.From([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	if err != nil {
		panic(err)
	}
	defer xt.Close()
	outs, err := compiler.RunCPU(context.Background(), graph, map[compiler.ValueID]any{x.ID: xt})
	if err != nil {
		panic(err)
	}
	for _, out := range outs {
		defer out.Close()
		fmt.Println(out)
	}
}
```

## Decoder session usage

Build a decoder-only model, collect its parameters under the logical names of `DecoderLoweringContract.ExpectedParameterShapes` (via `ParameterNameMap`), and drive incremental steps through `CompiledDecoderSession`. The first `Step` on an empty session is prefill; later steps are decode steps against the session-owned cache. `Step` returns the logits tensor (caller-owned; close it), the session only changes state after a fully successful step, and parameter mutations between steps are observed by later steps because every parameter is seeded per execution (never snapshotted into a cached graph). This snippet is compile- and run-verified by `ExampleCompiledDecoderSession` in `src/nncompile/decoder_session_example_test.go`:

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/nncompile"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

func main() {
	desc, ok := transformer.LookupArchitecture("decoder-only", 0)
	if !ok {
		panic("decoder-only descriptor missing")
	}
	tie := false
	model, err := transformer.NewDecoderOnlyModel("model", desc, transformer.ModelConfig{
		VocabularySize:  11,
		HiddenDim:       8,
		Layers:          2,
		QueryHeads:      2,
		KeyValueHeads:   1,
		IntermediateDim: 16,
		MaxSeqLen:       128,
		RoPETheta:       10000,
		TieWeights:      &tie,
		DType:           dtype.Float64,
		RNG:             nn.NewRNG(1),
	})
	if err != nil {
		panic(err)
	}
	defer model.Close()

	byActual := make(map[string]*nn.Parameter)
	for _, named := range model.Parameters() {
		byActual[named.Name] = named.Parameter
	}
	params := make(map[string]*nn.Parameter)
	for logical, actual := range model.ParameterNameMap() {
		params[logical] = byActual[actual]
	}

	session, err := nncompile.NewCompiledDecoderSession(model, params, generation.PrefixCacheKey{
		ModelRevision:   "rev-1",
		Tokenizer:       "byte-level",
		PositionConfig:  "rope",
		AttentionConfig: "gqa",
		Tenant:          "tenant-a",
	})
	if err != nil {
		panic(err)
	}
	defer session.Close()

	tokens, err := tensor.From([]int64{1, 2}, 1, 2)
	if err != nil {
		panic(err)
	}
	defer tokens.Close()
	logits, err := session.Step(context.Background(), tokens)
	if err != nil {
		panic(err)
	}
	defer logits.Close()
	meta, err := logits.Metadata()
	if err != nil {
		panic(err)
	}
	fmt.Println(session.Len(), meta.Shape().Dims()) // Output: 2 [1 2 11]
}
```

Notes: a zero `PrefixCacheKey` means legacy local mode; a non-zero key must be proven (model revision, tokenizer, position, attention, tenant). Use `NewCompiledDecoderSessionWithOptions` with `DecoderSessionOptions{Optimize: true}` only when the same static shape repeats often — the default pipeline is off because its per-specialization compile cost dominates per-token decode, and on the recorded host the compiled path is functional but not faster than eager (see [compiler benchmarks](../../guides/COMPILER.md)).
