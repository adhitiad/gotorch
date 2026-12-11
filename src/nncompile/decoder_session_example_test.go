package nncompile_test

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

// ExampleCompiledDecoderSession menunjukkan pemakaian publik
// CompiledDecoderSession persis seperti di dokumentasi usage
// docs/public/usage/en/nncompile.md. Contoh ini dikompilasi oleh
// go test (tanpa klausa Output) sehingga snippet dokumentasi tidak
// dapat diam-diam basi terhadap API.
func ExampleCompiledDecoderSession() {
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
	fmt.Println(session.Len(), meta.Shape().Dims())

	// Output: 2 [1 2 11]
}
