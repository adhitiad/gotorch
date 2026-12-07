package sparse

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

func BenchmarkCSRMatMulDenseVsDense(b *testing.B) {
	// 64x64, ~10% nnz
	rows, cols, n := int64(64), int64(64), int64(64)
	rowPtr := make([]int64, rows+1)
	colIdx := []int64{}
	vals := []float64{}
	for r := int64(0); r < rows; r++ {
		for c := int64(0); c < cols; c++ {
			if (r*7+c*13)%10 == 0 {
				colIdx = append(colIdx, c)
				vals = append(vals, float64(r+c+1))
			}
		}
		rowPtr[r+1] = int64(len(vals))
	}
	csr, err := NewCSR([2]int64{rows, cols}, rowPtr, colIdx, vals, dtype.Float64)
	if err != nil {
		b.Fatal(err)
	}
	denseA, _, _ := csr.ToDense()
	B := make([]float64, cols*n)
	for i := range B {
		B[i] = float64(i%7 + 1)
	}

	b.Run("sparse_csr", func(b *testing.B) {
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			res, _, err := csr.MatMulDense(B, cols, n)
			if err != nil {
				b.Fatal(err)
			}
			_ = res
		}
	})
	b.Run("dense", func(b *testing.B) {
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			out := make([]float64, rows*n)
			for r := int64(0); r < rows; r++ {
				for k := int64(0); k < cols; k++ {
					a := denseA[r*cols+k]
					for j := int64(0); j < n; j++ {
						out[r*n+j] += a * B[k*n+j]
					}
				}
			}
			_ = out
		}
	})
}
