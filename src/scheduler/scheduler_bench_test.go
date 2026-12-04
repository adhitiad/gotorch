package scheduler

import (
	"context"
	"fmt"
	"runtime"
	"testing"
)

// benchPeakHeapBytes menyampling runtime.ReadMemStats().HeapInuse selama
// benchmark dan melaporkannya sebagai metrik peak-heap-bytes. Nilainya adalah
// heap global proses (bukan per-operasi), mengandung noise dan overhead
// sampling, sehingga hanya dapat dibandingkan dalam konteks run/lingkungan yang
// sama dan bukan pengganti profiling heap per-operasi.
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

func BenchmarkSubmitWait(b *testing.B) {
	for _, workers := range []int{1, 4} {
		b.Run(fmt.Sprintf("workers=%d", workers), func(b *testing.B) {
			s, err := New(testConfig(workers, workers*8))
			if err != nil {
				b.Fatalf("New: %v", err)
			}
			defer func() {
				if err := s.Close(context.Background()); err != nil {
					b.Fatalf("Close: %v", err)
				}
			}()
			ctx := context.Background()
			b.ReportAllocs()
			samplePeak, reportPeak := benchPeakHeapBytes(b)
			b.ResetTimer()
			for index := 0; index < b.N; index++ {
				if err := s.SubmitWait(ctx, func(context.Context) error { return nil }); err != nil {
					b.Fatalf("SubmitWait: %v", err)
				}
				samplePeak()
			}
			reportPeak()
		})
	}
}

func BenchmarkParallelFor(b *testing.B) {
	for _, chunk := range []int{64, 256} {
		b.Run(fmt.Sprintf("chunk=%d", chunk), func(b *testing.B) {
			s, err := New(testConfig(4, 64))
			if err != nil {
				b.Fatalf("New: %v", err)
			}
			defer func() {
				if err := s.Close(context.Background()); err != nil {
					b.Fatalf("Close: %v", err)
				}
			}()
			ctx := context.Background()
			b.SetBytes(4096)
			b.ReportAllocs()
			samplePeak, reportPeak := benchPeakHeapBytes(b)
			b.ResetTimer()
			for index := 0; index < b.N; index++ {
				if err := s.ParallelFor(ctx, 4096, chunk, func(context.Context, int, int) error {
					return nil
				}); err != nil {
					b.Fatalf("ParallelFor: %v", err)
				}
				samplePeak()
			}
			reportPeak()
		})
	}
}

func BenchmarkStats(b *testing.B) {
	s, err := New(testConfig(4, 16))
	if err != nil {
		b.Fatalf("New: %v", err)
	}
	defer func() {
		if err := s.Close(context.Background()); err != nil {
			b.Fatalf("Close: %v", err)
		}
	}()
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	for index := 0; index < b.N; index++ {
		_ = s.Stats()
		samplePeak()
	}
	reportPeak()
}
