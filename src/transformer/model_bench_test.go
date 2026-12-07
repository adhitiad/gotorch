package transformer

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Benchmark model konstruksi T6.1 pada host pengembangan (catat label di
// docs/public/api/NEURAL_NETWORKS.md). Model konstruksi tidak memiliki
// jalur incremental KV-cache, jadi "decode" di sini diukur sebagai full
// recompute ([batch, seq+1] sekali forward) — bukan cached decode.

func benchModel(b *testing.B) *DecoderOnlyModel {
	b.Helper()
	desc, ok := LookupArchitecture("decoder-only", 0)
	if !ok {
		b.Fatal("decoder-only descriptor missing")
	}
	model, err := NewDecoderOnlyModel("model", desc, ModelConfig{
		VocabularySize: 512, HiddenDim: 256, Layers: 4, QueryHeads: 8, KeyValueHeads: 4,
		IntermediateDim: 1024, MaxSeqLen: 512, DType: dtype.Float32, RNG: nn.NewRNG(1),
	})
	if err != nil {
		b.Fatal(err)
	}
	return model
}

func benchTokens(b *testing.B, batch, seq int64) *tensor.Tensor {
	b.Helper()
	values := make([]int64, batch*seq)
	for i := range values {
		values[i] = int64((i * 7) % 512)
	}
	tok, err := tensor.From(values, batch, seq)
	if err != nil {
		b.Fatal(err)
	}
	return tok
}

func benchForward(b *testing.B, model *DecoderOnlyModel, tokens *tensor.Tensor) {
	b.Helper()
	tape, ctx := newTestTape(&testing.T{})
	defer tape.Close()
	input := newVariable(&testing.T{}, tape, tokens, false)
	if _, err := model.Forward(ctx, input, nil); err != nil {
		b.Fatal(err)
	}
}

func BenchmarkDecoderOnlyPrefill(b *testing.B) {
	model := benchModel(b)
	defer model.Close()
	for _, seq := range []int64{16, 64, 256} {
		tokens := benchTokens(b, 1, seq)
		b.Run(tensorSeqName(seq), func(b *testing.B) {
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				benchForward(b, model, tokens)
			}
		})
		tokens.Close()
	}
}

func BenchmarkDecoderOnlyBatch(b *testing.B) {
	model := benchModel(b)
	defer model.Close()
	for _, batch := range []int64{1, 8, 32} {
		tokens := benchTokens(b, batch, 64)
		b.Run(batchSeqName(batch), func(b *testing.B) {
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				benchForward(b, model, tokens)
			}
		})
		tokens.Close()
	}
}

// BenchmarkDecoderOnlyDecodeFullRecompute mengukur biaya satu token decode
// dengan strategi yang tersedia hari ini untuk model konstruksi: forward
// ulang seluruh konteks (seq=128). Jalur KV-cache incremental untuk model
// ini belum ada; angka ini tidak boleh dibaca sebagai cached decode.
func BenchmarkDecoderOnlyDecodeFullRecompute(b *testing.B) {
	model := benchModel(b)
	defer model.Close()
	tokens := benchTokens(b, 1, 128)
	defer tokens.Close()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		benchForward(b, model, tokens)
	}
}

func BenchmarkDecoderOnlyQuantizedRegimes(b *testing.B) {
	dense := benchModel(b)
	defer dense.Close()
	quantized := benchModel(b)
	defer quantized.Close()
	if _, err := QuantizeDecoderOnlyModel(quantized, QuantizedLinearConfig{Format: QuantizedFormatInt8}); err != nil {
		b.Fatal(err)
	}
	for _, tc := range []struct {
		name  string
		model *DecoderOnlyModel
		batch int64
	}{
		{"DenseBatch1Seq64", dense, 1},
		{"DenseBatch32Seq64", dense, 32},
		{"Int8Batch1Seq64", quantized, 1},
		{"Int8Batch32Seq64", quantized, 32},
	} {
		tokens := benchTokens(b, tc.batch, 64)
		b.Run(tc.name, func(b *testing.B) {
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				benchForward(b, tc.model, tokens)
			}
		})
		tokens.Close()
	}
}

// BenchmarkDecoderOnlyQuantizedFormats membandingkan waktu forward model dense
// dengan setiap format kuantisasi pada bentuk input yang sama. Angka ini
// adalah pengukuran mentah, bukan klaim speedup.
func BenchmarkDecoderOnlyQuantizedFormats(b *testing.B) {
	tokens := benchTokens(b, 1, 64)
	defer tokens.Close()
	for _, format := range []string{
		"dense",
		QuantizedFormatInt8,
		QuantizedFormatInt4,
		QuantizedFormatNF4,
		QuantizedFormatFP4,
	} {
		b.Run(format, func(b *testing.B) {
			model := benchModel(b)
			defer model.Close()
			if format != "dense" {
				if _, err := QuantizeDecoderOnlyModel(model, QuantizedLinearConfig{Format: format}); err != nil {
					b.Fatal(err)
				}
			}
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				benchForward(b, model, tokens)
			}
		})
	}
}

func tensorSeqName(seq int64) string {
	return "Seq" + itoa(seq)
}

func batchSeqName(batch int64) string {
	return "Batch" + itoa(batch) + "Seq64"
}

func itoa(v int64) string {
	if v == 0 {
		return "0"
	}
	digits := []byte{}
	for v > 0 {
		digits = append([]byte{byte('0' + v%10)}, digits...)
		v /= 10
	}
	return string(digits)
}
