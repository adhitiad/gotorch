package tensor

import (
	"runtime"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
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

func BenchmarkTensorAllocation(b *testing.B) {
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	for i := 0; i < b.N; i++ {
		value, err := NewTensor(dtype.Float32, 128, 128)
		if err != nil {
			b.Fatal(err)
		}
		if err := value.Close(); err != nil {
			b.Fatal(err)
		}
		samplePeak()
	}
	reportPeak()
}

func BenchmarkTensorViewCreation(b *testing.B) {
	source, err := NewTensor(dtype.Float32, 128, 128)
	if err != nil {
		b.Fatal(err)
	}
	defer source.Close()
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		view, err := source.Transpose()
		if err != nil {
			b.Fatal(err)
		}
		if err := view.Close(); err != nil {
			b.Fatal(err)
		}
		samplePeak()
	}
	reportPeak()
}

func BenchmarkTensorIndexing(b *testing.B) {
	source, err := From(make([]float32, 128*128), 128, 128)
	if err != nil {
		b.Fatal(err)
	}
	defer source.Close()
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := At[float32](source, int64(i%128), int64((i/128)%128)); err != nil {
			b.Fatal(err)
		}
		samplePeak()
	}
	reportPeak()
}

func BenchmarkTensorCopy(b *testing.B) {
	source, err := From(make([]float32, 128*128), 128, 128)
	if err != nil {
		b.Fatal(err)
	}
	defer source.Close()
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		copied, err := source.Copy()
		if err != nil {
			b.Fatal(err)
		}
		if err := copied.Close(); err != nil {
			b.Fatal(err)
		}
		samplePeak()
	}
	reportPeak()
}
