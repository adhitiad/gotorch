# Paket `nncompile`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/nncompile`

## Ringkasan

`nncompile` menurunkan himpunan operasi `nn` eager yang dipilih secara eksplisit menjadi graph IR compiler bertipe yang dapat dieksekusi jalur compiler yang sudah ada. Ini hanya forward inference: tidak ada graph backward/training, tidak ada capture otomatis eksekusi eager, dan tidak ada operasi di luar matriks yang dinyatakan.

Lowering yang didukung saat ini: `Linear` (via transpose + matmul + add bias opsional), `Conv2D` (via op IR `conv2d` plus add bias yang direshape bila bias ada), aktivasi `ReLU`/`Sigmoid`/`Tanh` (op IR langsung), `SiLU` (`x*sigmoid(x)`) dan aproksimasi tanh `GELU` (formula komposisi), `Dropout` pada mode eval atau probabilitas 0 (identitas), `BiasAdd`, `Softmax` (sumbu terakhir), plus elementwise `Add`/`Mul`, `MatMul`, `Relu`, `Sigmoid`, `Tanh`, `Reshape`, dan `Transpose`. Parameter dapat diturunkan sebagai konstanta graph (snapshot saat lowering) atau disematkan per eksekusi sebagai input parameter bertanda. Operasi yang tidak didukung (misalnya `GELU` exact erf, `Dropout` mode latih dengan probabilitas > 0) dan tensor ditolak pada waktu lowering dengan error eksplisit; dynamic shape tidak didukung. Dukungan transformer mencakup multi-head attention (hanya MHA; masker kausal/padding; tanpa RoPE/GQA), `LayerNorm`/`RMSNorm` (komposisi), `FeedForward` dengan GELU tanh, `SwiGLU`, embedding posisi terpelajar (irisan tabel + add), dan satu blok terpilih, `EncoderBlock` (attention + residual + norm + feed-forward). Blok dekoder, model penuh, embedding token (gather), RoPE, dan GELU exact erf tidak diturunkan.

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

## Penggunaan sesi decoder

Bangun model decoder-only, kumpulkan parameternya dengan nama logis `DecoderLoweringContract.ExpectedParameterShapes` (lewat `ParameterNameMap`), lalu jalankan langkah inkremental melalui `CompiledDecoderSession`. `Step` pertama pada sesi kosong adalah prefill; langkah berikutnya adalah decode terhadap cache milik sesi. `Step` mengembalikan tensor logits (milik pemanggil; tutup sendiri), sesi hanya berubah state setelah satu langkah berhasil penuh, dan mutasi parameter antar-langkah teramati langkah berikutnya karena setiap parameter di-seed per eksekusi (tidak pernah di-snapshot ke graph ter-cache). Contoh berikut terverifikasi terkompilasi dan berjalan oleh `ExampleCompiledDecoderSession` di `src/nncompile/decoder_session_example_test.go`:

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

Catatan: `PrefixCacheKey` nol berarti mode lokal legacy; kunci non-nol wajib terbukti (model revision, tokenizer, position, attention, tenant). Gunakan `NewCompiledDecoderSessionWithOptions` dengan `DecoderSessionOptions{Optimize: true}` hanya bila bentuk statis yang sama berulang cukup sering — pipeline default mati secara default karena biaya kompilasinya mendominasi decode per token, dan pada host yang tercatat jalur compiled bersifat fungsional tetapi tidak lebih cepat dari eager (lihat benchmark compiler).
