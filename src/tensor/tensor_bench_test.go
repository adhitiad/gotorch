package tensor

import (
	"fmt"
	"runtime"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/shape"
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

// BenchmarkTensorContiguousConversion mengukur konversi layout
// sumber contiguous dan view transposed menjadi tensor row-major baru
// lewat Contiguous (selalu menyalin; kepemilikan eksplisit). Nilai sumber
// adalah pola flat float32(i) sehingga nilai logis setiap elemen hasil
// dapat diverifikasi dari rumus sebelum timer berjalan: semua elemen
// untuk 128x128, sampel berjarak tetap untuk 512x512.
func BenchmarkTensorContiguousConversion(b *testing.B) {
	for _, tc := range []struct {
		layout string
		n      int64
	}{
		{"contiguous", 128},
		{"transposed", 128},
		{"contiguous", 512},
		{"transposed", 512},
	} {
		b.Run(fmt.Sprintf("%s/float32/shape=%dx%d", tc.layout, tc.n, tc.n), func(b *testing.B) {
			values := make([]float32, tc.n*tc.n)
			for i := range values {
				values[i] = float32(i)
			}
			source, err := From(values, tc.n, tc.n)
			if err != nil {
				b.Fatal(err)
			}
			defer source.Close()
			input := source
			if tc.layout == "transposed" {
				input, err = source.Transpose()
				if err != nil {
					b.Fatal(err)
				}
				defer input.Close()
			}
			expected := func(r, c int64) float32 {
				if tc.layout == "transposed" {
					return float32(c*tc.n + r)
				}
				return float32(r*tc.n + c)
			}
			verify := func(converted *Tensor) {
				step := int64(1)
				if tc.n > 128 {
					step = 13
				}
				for r := int64(0); r < tc.n; r += step {
					for c := int64(0); c < tc.n; c += step {
						got, err := At[float32](converted, r, c)
						if err != nil {
							b.Fatal(err)
						}
						if got != expected(r, c) {
							b.Fatalf("converted[%d,%d] = %g, want %g", r, c, got, expected(r, c))
						}
					}
				}
			}
			converted, err := input.Contiguous()
			if err != nil {
				b.Fatal(err)
			}
			verify(converted)
			if err := converted.Close(); err != nil {
				b.Fatal(err)
			}
			b.SetBytes(tc.n * tc.n * 4)
			b.ReportAllocs()
			samplePeak, reportPeak := benchPeakHeapBytes(b)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				out, err := input.Contiguous()
				if err != nil {
					b.Fatal(err)
				}
				if err := out.Close(); err != nil {
					b.Fatal(err)
				}
				samplePeak()
			}
			reportPeak()
		})
	}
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

// BenchmarkShapeDimsAllocs membandingkan alokasi per panggilan antara
// Shape.Dims() (selalu menyalin) dan Shape.DimsRef() (pinjaman tanpa salinan).
// Shape dihasilkan sekali di luar timer; setiap iterasi memanggil aksesor yang
// diuji dan mencoba menahan hasilnya agar kompiler tidak menghapus pemanggilan.
func BenchmarkShapeDimsAllocs(b *testing.B) {
	shape, err := shape.New(2, 3, 4, 5)
	if err != nil {
		b.Fatal(err)
	}
	b.Run("Dims", func(b *testing.B) {
		b.ReportAllocs()
		var sink []int64
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			sink = shape.Dims()
			_ = sink
		}
	})
	b.Run("DimsRef", func(b *testing.B) {
		b.ReportAllocs()
		var sink []int64
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			sink = shape.DimsRef()
			_ = sink
		}
	})
}
