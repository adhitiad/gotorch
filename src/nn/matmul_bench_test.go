package nn

import (
	"runtime"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

// TestParallelWorkersReserve memastikan worker paralel selalu menyisakan
// 2–4 thread untuk sistem/aplikasi lain dan tidak pernah memakai semua core.
func TestParallelWorkersReserve(t *testing.T) {
	prev := runtime.GOMAXPROCS(0)
	defer runtime.GOMAXPROCS(prev)
	cases := []struct {
		procs int
		total int64
		want  int
	}{
		{16, 1 << 20, 12},
		{12, 1 << 20, 9},
		{8, 1 << 20, 6},
		{6, 1 << 20, 4},
		{4, 1 << 20, 2},
		{2, 1 << 20, 1},
		{1, 1 << 20, 1},
		{12, 3, 3},
		{12, 1, 1},
	}
	for _, tc := range cases {
		runtime.GOMAXPROCS(tc.procs)
		if got := parallelWorkers(tc.total); got != tc.want {
			t.Errorf("GOMAXPROCS=%d total=%d: workers=%d, want %d", tc.procs, tc.total, got, tc.want)
		}
	}
}

// BenchmarkMatMulDataLarge mengukur kernel matmul skalar nn pada bentuk
// representatif beban inference (LM head GEMV-like dan batched kecil).
// Dipakai untuk mengukur efek paralelisasi baris/output (T30.5 lanjutan).
func BenchmarkMatMulDataLarge(b *testing.B) {
	cases := []struct {
		name              string
		rows, inner, cols int
	}{
		{"gemv-head", 8, 896, 4096},
		{"batched", 64, 512, 2048},
	}
	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			left := tensorData{
				values: make([]float64, tc.rows*tc.inner),
				dtype:  dtype.Float32,
				dims:   []int64{int64(tc.rows), int64(tc.inner)},
			}
			right := tensorData{
				values: make([]float64, tc.inner*tc.cols),
				dtype:  dtype.Float32,
				dims:   []int64{int64(tc.inner), int64(tc.cols)},
			}
			for i := range left.values {
				left.values[i] = float64(i%13) * 0.01
			}
			for i := range right.values {
				right.values[i] = float64(i%7) * 0.02
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				out, err := matMulData(left, right)
				if err != nil {
					b.Fatal(err)
				}
				if len(out.values) != tc.rows*tc.cols {
					b.Fatalf("out values %d", len(out.values))
				}
			}
		})
	}
}
