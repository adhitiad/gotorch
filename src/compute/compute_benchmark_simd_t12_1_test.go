//go:build goexperiment.simd && (amd64 || arm64)

package compute

import (
	"context"
	"fmt"
	"runtime"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

// BenchmarkCPUSIMDKernelOnly mengukur kernel SIMD mentah pada slice yang
// sudah ter-stage, tanpa staging storage baca/tulis, validasi dispatch,
// dan pemeriksaan Supports yang selalu menyertai panggilan backend penuh
// (lihat BenchmarkCPUElementwise jalur archsimd-cpu). Selisih antara
// median keduanya adalah biaya staging+dispatch pada kontrak storage saat
// ini, bukan throughput ISA murni; keduanya dicatat sebagai seri terpisah
// dan tidak pernah dicampur dalam satu klaim.
func BenchmarkCPUSIMDKernelOnly(b *testing.B) {
	features := DetectCPUFeatures()
	supported := false
	switch runtime.GOARCH {
	case "amd64":
		supported = features.Initialized && features.AVX2
	case "arm64":
		supported = features.Initialized && features.ASIMD
	}
	if !supported {
		b.Skip("SIMD kernel requires AVX2 (amd64) or ASIMD (arm64) with GOEXPERIMENT=simd")
	}
	benchmarkEnvironment(b)
	ctx := context.Background()
	for _, size := range []int{4096, 65536} {
		b.Run(fmt.Sprintf("archsimd-cpu-kernel/add/float32/n=%d", size), func(b *testing.B) {
			a := make([]float32, size)
			bb := make([]float32, size)
			dst := make([]float32, size)
			for i := range a {
				a[i] = float32((i%31)-15) / 32
				bb[i] = float32((i%17)-8) / 16
			}
			if err := simdBinaryFloat32(ctx, dst, a, bb, OpAdd); err != nil {
				b.Fatal(err)
			}
			tolerance, ok := DefaultTolerance(OpAdd, dtype.Float32)
			if !ok {
				b.Fatal("missing tolerance for add/float32")
			}
			for i := range dst {
				if want := a[i] + bb[i]; !tolerance.Close(float64(dst[i]), float64(want)) {
					b.Fatalf("kernel-only mismatch at %d: got=%g want=%g", i, dst[i], want)
				}
			}
			b.SetBytes(int64(size) * 4 * 3)
			b.ReportAllocs()
			samplePeak, reportPeak := benchPeakHeapBytes(b)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := simdBinaryFloat32(ctx, dst, a, bb, OpAdd); err != nil {
					b.Fatal(err)
				}
				samplePeak()
			}
			b.ReportMetric(float64(size)*float64(b.N)/b.Elapsed().Seconds(), "elem/s")
			reportPeak()
		})
		b.Run(fmt.Sprintf("archsimd-cpu-kernel/relu/float32/n=%d", size), func(b *testing.B) {
			a := make([]float32, size)
			dst := make([]float32, size)
			for i := range a {
				a[i] = float32((i%31)-15) / 32
			}
			if err := simdUnaryFloat32(ctx, dst, a, OpReLU); err != nil {
				b.Fatal(err)
			}
			tolerance, ok := DefaultTolerance(OpReLU, dtype.Float32)
			if !ok {
				b.Fatal("missing tolerance for relu/float32")
			}
			for i := range dst {
				want := a[i]
				if want < 0 {
					want = 0
				}
				if !tolerance.Close(float64(dst[i]), float64(want)) {
					b.Fatalf("kernel-only mismatch at %d: got=%g want=%g", i, dst[i], want)
				}
			}
			b.SetBytes(int64(size) * 4 * 2)
			b.ReportAllocs()
			samplePeak, reportPeak := benchPeakHeapBytes(b)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := simdUnaryFloat32(ctx, dst, a, OpReLU); err != nil {
					b.Fatal(err)
				}
				samplePeak()
			}
			b.ReportMetric(float64(size)*float64(b.N)/b.Elapsed().Seconds(), "elem/s")
			reportPeak()
		})
		b.Run(fmt.Sprintf("archsimd-cpu-kernel/add/float64/n=%d", size), func(b *testing.B) {
			a := make([]float64, size)
			bb := make([]float64, size)
			dst := make([]float64, size)
			for i := range a {
				a[i] = float64((i%31)-15) / 32
				bb[i] = float64((i%17)-8) / 16
			}
			if err := simdBinaryFloat64(ctx, dst, a, bb, OpAdd); err != nil {
				b.Fatal(err)
			}
			tolerance, ok := DefaultTolerance(OpAdd, dtype.Float64)
			if !ok {
				b.Fatal("missing tolerance for add/float64")
			}
			for i := range dst {
				if want := a[i] + bb[i]; !tolerance.Close(dst[i], want) {
					b.Fatalf("kernel-only mismatch at %d: got=%g want=%g", i, dst[i], want)
				}
			}
			b.SetBytes(int64(size) * 8 * 3)
			b.ReportAllocs()
			samplePeak, reportPeak := benchPeakHeapBytes(b)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := simdBinaryFloat64(ctx, dst, a, bb, OpAdd); err != nil {
					b.Fatal(err)
				}
				samplePeak()
			}
			b.ReportMetric(float64(size)*float64(b.N)/b.Elapsed().Seconds(), "elem/s")
			reportPeak()
		})
	}
}
