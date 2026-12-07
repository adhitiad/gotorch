package generation

import (
	"context"
	"fmt"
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

// benchPatternTensor membuat tensor pola baru; pemanggil memiliki dan
// menutupnya. Tensor tidak boleh dipakai ulang lintas KVCache: cache
// menutup tensor yang disimpannya saat Close.
func benchPatternTensor(b *testing.B, seq int64, headDim int64) *tensor.Tensor {
	b.Helper()
	values := make([]float32, seq*headDim)
	for i := range values {
		values[i] = float32(i%13) / 16
	}
	tt, err := tensor.From(values, int64(1), seq, headDim)
	if err != nil {
		b.Fatal(err)
	}
	return tt
}

// BenchmarkKVCacheAppendByLength mengukur biaya satu Append langkah decode
// sebagai fungsi panjang konteks yang sudah terisi. Cache diisi ulang
// (TrySet) dan tensor langkah disiapkan di luar timer setiap iterasi,
// sehingga yang terukur murni operasi append pada konteks sepanjang itu;
// biaya append saat ini tumbuh terhadap panjang konteks (concat).
func BenchmarkKVCacheAppendByLength(b *testing.B) {
	const headDim = int64(8)
	for _, length := range []int64{16, 256, 1024} {
		b.Run(fmt.Sprintf("length=%d/head-dim=%d", length, headDim), func(b *testing.B) {
			// Verifikasi sekali sebelum timing: cache segar + satu append.
			probe := NewKVCacheWithCapacity(1, 4096)
			pk := benchPatternTensor(b, length, headDim)
			pv := benchPatternTensor(b, length, headDim)
			sk := benchPatternTensor(b, 1, headDim)
			sv := benchPatternTensor(b, 1, headDim)
			if err := probe.TrySet(0, pk, pv); err != nil {
				b.Fatal(err)
			}
			if err := probe.Append(0, sk, sv); err != nil {
				b.Fatal(err)
			}
			if n, err := probe.LenAt(0); err != nil || n != length+1 {
				b.Fatalf("after append len = %d err=%v, want %d", n, err, length+1)
			}
			_ = probe.Close()
			_ = pk.Close()
			_ = pv.Close()
			_ = sk.Close()
			_ = sv.Close()

			b.ReportAllocs()
			samplePeak, reportPeak := benchPeakHeapBytes(b)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				b.StopTimer()
				cache := NewKVCacheWithCapacity(1, 4096)
				pk := benchPatternTensor(b, length, headDim)
				pv := benchPatternTensor(b, length, headDim)
				sk := benchPatternTensor(b, 1, headDim)
				sv := benchPatternTensor(b, 1, headDim)
				if err := cache.TrySet(0, pk, pv); err != nil {
					b.Fatal(err)
				}
				b.StartTimer()
				if err := cache.Append(0, sk, sv); err != nil {
					b.Fatal(err)
				}
				samplePeak()
				b.StopTimer()
				_ = cache.Close()
				_ = pk.Close()
				_ = pv.Close()
				_ = sk.Close()
				_ = sv.Close()
			}
			b.ReportMetric(float64(length), "seq-len")
			reportPeak()
		})
	}
}

// BenchmarkGeneratorLoopForwardKind mengukur loop generation itu sendiri
// (sampling greedy + scheduling cache sisi Generator) dengan forward mock
// fakeLM yang hitungannya trivial dan identik di kedua jalur; satu-satunya
// perbedaan adalah apakah ForwardFn memakai KV cache (append per token)
// atau full-recompute atas riwayat. Angka ini adalah overhead loop, bukan
// biaya model: biaya model nyata terukur di inference bundle benchmarks.
func BenchmarkGeneratorLoopForwardKind(b *testing.B) {
	const genTokens = 32
	prompt := []int64{1, 4, 2}
	lm := newFakeLM()
	for _, kind := range []string{"cache", "full-recompute"} {
		b.Run(fmt.Sprintf("kind=%s/gen-tokens=%d", kind, genTokens), func(b *testing.B) {
			build := func() *Generator {
				var forwardFn func(context.Context, []int64, *KVCache) (*tensor.Tensor, *KVCache, error)
				if kind == "cache" {
					forwardFn = lm.cacheForward(4096)
				} else {
					history := []int64{}
					forwardFn = lm.fullForward(&history)
				}
				return NewGenerator(forwardFn, SamplingConfig{Temperature: 0, RepetitionPenalty: 1, Seed: 42})
			}
			// Verifikasi sekali: jumlah token hasil generation.
			results, err := build().Generate(context.Background(), prompt, StopOnMaxTokens(genTokens))
			if err != nil || len(results) != genTokens {
				b.Fatalf("probe generate: n=%d err=%v, want %d tokens", len(results), err, genTokens)
			}
			ctx := context.Background()
			b.ReportAllocs()
			samplePeak, reportPeak := benchPeakHeapBytes(b)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				b.StopTimer()
				gen := build()
				b.StartTimer()
				results, err := gen.Generate(ctx, prompt, StopOnMaxTokens(genTokens))
				if err != nil {
					b.Fatal(err)
				}
				if len(results) != genTokens {
					b.Fatalf("generated %d tokens, want %d", len(results), genTokens)
				}
				samplePeak()
				b.StopTimer()
			}
			if elapsed := b.Elapsed().Seconds(); elapsed > 0 {
				b.ReportMetric(float64(genTokens)*float64(b.N)/elapsed, "tokens/s")
			}
			reportPeak()
		})
	}
}
