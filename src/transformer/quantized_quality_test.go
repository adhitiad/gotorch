package transformer

import (
	"testing"
)

// TestQuantizedVariantLogitSimilarity membandingkan kualitas model (kemiripan
// logits terhadap model dense) untuk setiap format kuantisasi yang didukung.
// Ini adalah perbandingan model-level pada model konstruksi kecil, bukan
// perplexity pada model produksi.
func TestQuantizedVariantLogitSimilarity(t *testing.T) {
	formats := []struct {
		format    string
		threshold float64
	}{
		{QuantizedFormatInt8, 0.999},
		{QuantizedFormatInt4, 0.95},
		{QuantizedFormatNF4, 0.90},
		{QuantizedFormatFP4, 0.85},
	}
	tokens := []int64{1, 4, 2, 7}
	for _, tc := range formats {
		format := tc.format
		t.Run(format, func(t *testing.T) {
			desc, denseCfg := decoderOnlyTestConfig(false)
			dense, err := NewDecoderOnlyModel("model", desc, denseCfg)
			if err != nil {
				t.Fatalf("dense model: %v", err)
			}
			defer dense.Close()
			before := runDecoderOnly(t, dense, tokens, 1, 4)

			desc, quantCfg := decoderOnlyTestConfig(false)
			quantized, err := NewDecoderOnlyModel("model", desc, quantCfg)
			if err != nil {
				t.Fatalf("quantized model: %v", err)
			}
			defer quantized.Close()
			report, err := QuantizeDecoderOnlyModel(quantized, QuantizedLinearConfig{Format: format})
			if err != nil {
				t.Fatalf("quantize %s: %v", format, err)
			}
			if report.BytesAfter >= report.BytesBefore {
				t.Fatalf("%s storage %d -> %d, want smaller", format, report.BytesBefore, report.BytesAfter)
			}
			after := runDecoderOnly(t, quantized, tokens, 1, 4)
			if len(after) != len(before) {
				t.Fatalf("output length %d vs %d", len(after), len(before))
			}
			cos := cosineSimilarity64(after, before)
			t.Logf("%s: cosine=%.6f storage=%d->%d projectors=%d", format, cos, report.BytesBefore, report.BytesAfter, report.ReplacedProjectors)
			if cos < tc.threshold {
				t.Fatalf("%s logit cosine %.6f below %.3f", format, cos, tc.threshold)
			}
		})
	}
}
