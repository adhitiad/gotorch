package nn

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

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
