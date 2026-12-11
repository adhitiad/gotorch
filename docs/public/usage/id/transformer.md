# Paket `transformer`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/transformer`

## Ringkasan

`transformer` menyediakan primitive arsitektur Transformer berbasis `nn` dan `autograd`: token embedding dengan RoPE tabel, MHA/GQA/MQA, feed-forward dan SwiGLU, serta blok/stack encoder-dekoder.

## Pemakaian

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

## Kontrak

- `KeyValueHeads == 1` berarti MQA; `KeyValueHeads == QueryHeads` berarti MHA; nilai di antaranya berarti GQA.
- `paddingMask` berisi indeks token yang harus diabaikan; masks bersifat aditif dan softmax sudah dikurangi nilai maksimum.
- `Causal: true` menambahkan mask causal untuk dekoder.
- Semua modul mengikuti kontrak `nn.Module`: nama, parameter, buffer, `Train(bool)`, dan `Close`.
- RNG disuntikkan lewat config sehingga inisialisasi dapat direproduksi.

## Batasan

- Ini adalah primitive dan blok, bukan model bahasa lengkap dengan tokenizer atau loader bobot.
- Belum ada KV cache di dalam blok; lihat `src/generation` untuk cache decoding.

## Lihat juga

- [Neural networks](../../api/NEURAL_NETWORKS.md)
- [Paket `nn`](nn.md) · [Paket `generation`](generation.md) · [Paket `peft`](peft.md)
