package multimodal

import (
	"runtime"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

// benchPeakHeapVideo menyampling runtime.ReadMemStats().HeapInuse selama
// benchmark dan melaporkannya sebagai metrik peak-heap-bytes (heap global
// proses; hanya comparable dalam run/lingkungan yang sama).
func benchPeakHeapVideo(b *testing.B) (sample func(), report func()) {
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

// BenchmarkSampleVideoFrames mengukur pemilihan frame video (30 fps ->
// 10 fps atas tensor [64, 32, 32, 3]) sebagai tahap preprocessing video
// yang terpisah dari eksekusi model. Jumlah frame hasil diverifikasi
// sekali sebelum timing (stride 3 -> 22 frame dari 64).
func BenchmarkSampleVideoFrames(b *testing.B) {
	values := make([]float32, 64*32*32*3)
	for i := range values {
		values[i] = float32(i%251) / 255
	}
	frames, err := tensor.From(values, int64(64), int64(32), int64(32), int64(3))
	if err != nil {
		b.Fatal(err)
	}
	defer frames.Close()
	info := VideoInfo{FPS: 30, FrameCount: 64, Width: 32, Height: 32}

	probe, stamps, err := SampleVideoFrames(frames, info, 10, 0)
	if err != nil {
		b.Fatal(err)
	}
	if len(stamps) != 22 {
		b.Fatalf("sampled frames = %d, want 22 (stride 3 over 64)", len(stamps))
	}
	_ = probe.Close()

	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapVideo(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		out, _, err := SampleVideoFrames(frames, info, 10, 0)
		if err != nil {
			b.Fatal(err)
		}
		samplePeak()
		_ = out.Close()
	}
	reportPeak()
}
