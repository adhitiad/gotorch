// Benchmark Batched MatMul backend referensi (T25.6): pengukuran lokal
// yang dapat direproduksi untuk jalur batched rank>=3, termasuk varian
// worker paralel. Benchmark OpenBLAS yang sudah ada tetap berada di
// compute_benchmark_test.go (membutuhkan library OpenBLAS asli).
package compute

import (
	"context"
	"fmt"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func BenchmarkCPUReferenceBatchedMatMul(b *testing.B) {
	benchmarkEnvironment(b)
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		for _, workers := range []int{1, 4} {
			for _, n := range []int64{32, 64} {
				const batch = 8
				name := fmt.Sprintf("%s/batch=%d/n=%d/workers=%d", dt, batch, n, workers)
				b.Run(name, func(b *testing.B) {
					backend := NewReferenceCPUBackendWithWorkers(workers)
					a := benchmarkArgument(b, benchmarkMeta(b, dt, []int64{batch, n, n}, nil), 1)
					bb := benchmarkArgument(b, benchmarkMeta(b, dt, []int64{batch, n, n}, nil), 2)
					out := benchmarkOutput(b, dt, batch, n, n)
					spec := KernelSpec{Operation: OpMatMul, DType: dt, Layout: tensor.LayoutContiguous}
					call := Invocation{Inputs: []Argument{a, bb}, Outputs: []Argument{out}}
					width, _ := dt.Size()
					b.SetBytes(int64(batch) * (3 * n * n * width))
					b.ReportAllocs()
					samplePeak, reportPeak := benchPeakHeapBytes(b)
					b.ResetTimer()
					for i := 0; i < b.N; i++ {
						if err := Run(context.Background(), backend, spec, call); err != nil {
							b.Fatal(err)
						}
						samplePeak()
					}
					b.ReportMetric(2*float64(batch)*float64(n*n*n)*float64(b.N)/b.Elapsed().Seconds(), "FLOP/s")
					reportPeak()
				})
			}
		}
	}
}
