package transformer

import (
	"fmt"
	"math"
	"runtime"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

// benchPeakHeapBytes menyampling runtime.ReadMemStats().HeapInuse selama
// benchmark dan melaporkannya sebagai metrik peak-heap-bytes. Nilainya
// adalah heap global proses (bukan per-operasi), mengandung noise dan
// overhead sampling, sehingga hanya dapat dibandingkan dalam konteks
// run/lingkungan yang sama dan bukan pengganti profiling heap per-operasi.
func benchPeakHeapBytes(b *testing.B) (sample func(), report func()) {
	b.Helper()
	var peak uint64
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	peak = ms.HeapInuse
	sample = func() {
		runtime.ReadMemStats(&ms)
		if ms.HeapInuse > peak {
			peak = ms.HeapInuse
		}
	}
	report = func() { b.ReportMetric(float64(peak), "peak-heap-bytes") }
	return sample, report
}

// benchForwardLogits menjalankan satu forward dan mengembalikan nilai
// logits sebagai salinan []float32 (tape dan variabel dibuat per panggilan,
// sama seperti benchForward).
func benchForwardLogits(b *testing.B, model *DecoderOnlyModel, tokens *tensor.Tensor) []float32 {
	b.Helper()
	tape, ctx := newTestTape(&testing.T{})
	defer tape.Close()
	input := newVariable(&testing.T{}, tape, tokens, false)
	out, err := model.Forward(ctx, input, nil)
	if err != nil {
		b.Fatal(err)
	}
	value, err := out.Value()
	if err != nil {
		b.Fatal(err)
	}
	vals, err := tensor.Read[float32](value)
	if err != nil {
		b.Fatal(err)
	}
	return vals
}

// BenchmarkDecoderOnlyQuantizedFidelity mengukur waktu forward per format
// kuantisasi dan, pada setup tak-tertimed yang sama, fidelitas numerik
// logits terhadap model dense bereferensi (bobot identik: seed RNG sama
// untuk dense dan salinan terkuantisasi). Metrik mean/max abs diff
// dilaporkan setelah loop timing. Model fixture adalah konstruksi
// acak-terkontrol, jadi angka ini adalah fidelitas-ke-dense, bukan
// kualitas tugas/perplexity terlatih.
func BenchmarkDecoderOnlyQuantizedFidelity(b *testing.B) {
	tokens := benchTokens(b, 1, 64)
	defer tokens.Close()
	dense := benchModel(b)
	defer dense.Close()
	denseLogits := benchForwardLogits(b, dense, tokens)

	formats := []struct {
		name   string
		format string
	}{
		{"dense", ""},
		{"int8", QuantizedFormatInt8},
		{"int4", QuantizedFormatInt4},
		{"nf4", QuantizedFormatNF4},
		{"fp4", QuantizedFormatFP4},
	}
	for _, tc := range formats {
		b.Run(fmt.Sprintf("format=%s/batch=1/seq=64", tc.name), func(b *testing.B) {
			model := dense
			var quantized *DecoderOnlyModel
			if tc.format != "" {
				quantized = benchModel(b)
				defer quantized.Close()
				if _, err := QuantizeDecoderOnlyModel(quantized, QuantizedLinearConfig{Format: tc.format}); err != nil {
					b.Fatal(err)
				}
				model = quantized
			}
			var maxAbs, sumAbs float64
			if tc.format != "" {
				got := benchForwardLogits(b, model, tokens)
				if len(got) != len(denseLogits) {
					b.Fatalf("logits len = %d, want %d", len(got), len(denseLogits))
				}
				for i := range got {
					d := math.Abs(float64(got[i] - denseLogits[i]))
					sumAbs += d
					if d > maxAbs {
						maxAbs = d
					}
				}
			}
			meanAbs := 0.0
			if len(denseLogits) > 0 {
				meanAbs = sumAbs / float64(len(denseLogits))
			}
			b.ReportAllocs()
			samplePeak, reportPeak := benchPeakHeapBytes(b)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				benchForward(b, model, tokens)
				samplePeak()
			}
			b.ReportMetric(meanAbs, "mean-abs-logit-diff")
			b.ReportMetric(maxAbs, "max-abs-logit-diff")
			reportPeak()
		})
	}
}

// BenchmarkDecoderOnlyConstruction memisahkan biaya konstruksi model
// (dari descriptor+config, bobot acak seed tetap) dari biaya konversi
// kuantisasi weight-only. Keduanya diukur sebagai operasi tersendiri
// karena pada jalur bundle keduanya termasuk biaya load yang selama ini
// berada di luar timer benchmark forward.
func BenchmarkDecoderOnlyConstruction(b *testing.B) {
	b.Run("construction", func(b *testing.B) {
		b.ReportAllocs()
		samplePeak, reportPeak := benchPeakHeapBytes(b)
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			model := benchModel(b)
			samplePeak()
			_ = model.Close()
		}
		reportPeak()
	})
	b.Run("quantize-int8", func(b *testing.B) {
		b.ReportAllocs()
		samplePeak, reportPeak := benchPeakHeapBytes(b)
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			b.StopTimer()
			model := benchModel(b)
			b.StartTimer()
			if _, err := QuantizeDecoderOnlyModel(model, QuantizedLinearConfig{Format: QuantizedFormatInt8}); err != nil {
				b.Fatal(err)
			}
			samplePeak()
			b.StopTimer()
			_ = model.Close()
		}
		reportPeak()
	})
}
