# `transformer` package

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/transformer`

## Summary

`transformer` provides Transformer architecture primitives built on `nn` and `autograd`: token embedding with table RoPE, MHA/GQA/MQA, feed-forward and SwiGLU, plus encoder-decoder blocks/stacks.

## Usage

```go
package main

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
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

	rng := nn.NewRNG(11)
	embedding, err := transformer.NewTokenEmbedding("tokens", 16, 8, dtype.Float32, rng, false)
	if err != nil {
 panic(err)
	}
	defer embedding.Close()

	attention, err := transformer.NewMultiHeadAttention("attn", transformer.AttentionConfig{
 ModelDim: 8, QueryHeads: 2, KeyValueHeads: 1, HeadDim: 4,
 Causal: true, DType: dtype.Float32, RNG: rng,
	})
	if err != nil {
 panic(err)
	}
	defer attention.Close()

	tokenTensor, err := tensor.From([]int64{1, 2}, 1, 2)
	if err != nil {
 panic(err)
	}
	tokens, err := tape.NewVariable(tokenTensor, false)
	if err != nil {
 panic(err)
	}
	hidden, err := embedding.Forward(ctx, tokens)
	if err != nil {
 panic(err)
	}
	output, err := attention.Forward(ctx, hidden, hidden, hidden, nil)
	if err != nil {
 panic(err)
	}
	result, err := output.Value()
	if err != nil {
 panic(err)
	}
	defer result.Close()
	metadata, err := result.Metadata()
	if err != nil {
		panic(err)
	}
	fmt.Println(metadata)
}
```

## Contracts

- `KeyValueHeads == 1` means MQA; `KeyValueHeads == QueryHeads` means MHA; values in between mean GQA.
- `paddingMask` contains indices of tokens to ignore; masks are additive and softmax is already max-subtracted.
- `Causal: true` adds a causal mask for the decoder.
- All modules follow the `nn.Module` contract: names, parameters, buffers, `Train(bool)`, and `Close`.
- The RNG is injected through the config so initialization is reproducible.

## Limitations

- These are primitives and blocks, not a complete language model with a tokenizer or weight loader.
- No KV cache inside the blocks yet; see `src/generation` for decoding caches.

## See also

- [Neural networks](../../api/NEURAL_NETWORKS.md)
- [`nn` package](nn.md) · [`generation` package](generation.md) · [`peft` package](peft.md)
