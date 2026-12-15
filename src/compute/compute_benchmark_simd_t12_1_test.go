//go:build goexperiment.simd && (amd64 || arm64)

package compute

import (
	"context"
	"fmt"
	"runtime"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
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

// BenchmarkCPUSIMDSumKernelOnly mengukur kernel reduksi SIMD mentah
// (simdReduceSumFloat32/64) tanpa dispatch/staging, sebagai pasangan
// BenchmarkCPUReductionRegistry. Baseline T48.2 diukur dengan benchmark
// ini sebelum/sesudah multi-akumulator.
func BenchmarkCPUSIMDSumKernelOnly(b *testing.B) {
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
	for _, size := range []int{65536, 1048576} {
		b.Run(fmt.Sprintf("archsimd-cpu-kernel/sum/float32/n=%d", size), func(b *testing.B) {
			a := make([]float32, size)
			var want float64
			for i := range a {
				a[i] = float32((i%31)-15) / 32
				want += float64(a[i])
			}
			got, err := simdReduceSumFloat32(ctx, a)
			if err != nil {
				b.Fatal(err)
			}
			tolerance, ok := DefaultTolerance(OpSum, dtype.Float32)
			if !ok || !tolerance.Close(float64(got), want) {
				b.Fatalf("kernel-only sum mismatch: got=%g want=%g ok=%v", got, want, ok)
			}
			b.SetBytes(int64(size) * 4)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				s, err := simdReduceSumFloat32(ctx, a)
				if err != nil {
					b.Fatal(err)
				}
				_ = s
			}
			b.ReportMetric(float64(size)*float64(b.N)/b.Elapsed().Seconds(), "elem/s")
		})
		b.Run(fmt.Sprintf("archsimd-cpu-kernel/sum/float64/n=%d", size), func(b *testing.B) {
			a := make([]float64, size)
			var want float64
			for i := range a {
				a[i] = float64((i%31)-15) / 32
				want += a[i]
			}
			got, err := simdReduceSumFloat64(ctx, a)
			if err != nil {
				b.Fatal(err)
			}
			tolerance, ok := DefaultTolerance(OpSum, dtype.Float64)
			if !ok || !tolerance.Close(got, want) {
				b.Fatalf("kernel-only sum mismatch: got=%g want=%g ok=%v", got, want, ok)
			}
			b.SetBytes(int64(size) * 8)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				s, err := simdReduceSumFloat64(ctx, a)
				if err != nil {
					b.Fatal(err)
				}
				_ = s
			}
			b.ReportMetric(float64(size)*float64(b.N)/b.Elapsed().Seconds(), "elem/s")
		})
	}
}

// BenchmarkCPUReductionRegistry mengukur sum/mean end-to-end lewat
// registry default (seleksi SIMD untuk contiguous >= simdMinElements
// pada build GOEXPERIMENT=simd), sebagai lane Go pada pengukuran
// TASK_48 T48.5. BenchmarkCPUReduction yang lama hanya mengukur backend
// referensi secara langsung dan tetap dipertahankan apa adanya.
func BenchmarkCPUReductionRegistry(b *testing.B) {
	benchmarkEnvironment(b)
	registry, err := NewDefaultCPURegistry()
	if err != nil {
		b.Fatal(err)
	}
	defer registry.Close()
	for _, op := range []string{OpSum, OpMean} {
		for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
			for _, size := range []int64{65536, 1048576} {
				name := fmt.Sprintf("registry/%s/%s/n=%d", op, dt, size)
				b.Run(name, func(b *testing.B) {
					a := benchmarkArgument(b, benchmarkMeta(b, dt, []int64{size}, nil), 1)
					out := benchmarkOutput(b, dt)
					spec := KernelSpec{Operation: op, DType: dt, Layout: tensor.LayoutContiguous}
					call := Invocation{Inputs: []Argument{a}, Outputs: []Argument{out}}
					selected, err := registry.Select(spec, call)
					if err != nil {
						b.Fatal(err)
					}
					if selected.Kind() != BackendSIMD {
						b.Skipf("registry selected %q, want archsimd-cpu for size %d", selected.Name(), size)
					}
					benchmarkCheckDifferential(b, selected, spec, call.Inputs, out)
					width, _ := dt.Size()
					b.SetBytes(size * width)
					b.ReportAllocs()
					samplePeak, reportPeak := benchPeakHeapBytes(b)
					b.ResetTimer()
					for i := 0; i < b.N; i++ {
						if err := registry.Execute(context.Background(), spec, call); err != nil {
							b.Fatal(err)
						}
						samplePeak()
					}
					b.ReportMetric(float64(size)*float64(b.N)/b.Elapsed().Seconds(), "elem/s")
					reportPeak()
				})
			}
		}
	}
}

// BenchmarkCPUSIMDContiguousMatMulDecodeShapes mengukur matmul
// contiguous B pada bentuk decode m=1 (referensi langsung vs
// registry default) sebagai pembanding jalur bobot tertranspos
// saat load (DirectLinear) terhadap kernel dot-product tertranspos.
func BenchmarkCPUSIMDContiguousMatMulDecodeShapes(b *testing.B) {
	benchmarkEnvironment(b)
	ctx := context.Background()
	registry, err := NewDefaultCPURegistry()
	if err != nil {
		b.Fatal(err)
	}
	defer registry.Close()
	shapes := []struct{ m, k, n int64 }{
		{1, 576, 1536},
		{1, 576, 49152},
		{1, 1536, 576},
	}
	for _, s := range shapes {
		aArg := benchmarkArgument(b, benchmarkMeta(b, dtype.Float32, []int64{s.m, s.k}, nil), 1)
		bArg := benchmarkArgument(b, benchmarkMeta(b, dtype.Float32, []int64{s.k, s.n}, nil), 2)
		spec := KernelSpec{Operation: OpMatMul, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
		for _, lane := range []string{"purego-reference", "registry-default"} {
			lane := lane
			b.Run(fmt.Sprintf("%s/float32/m=%d/k=%d/n=%d", lane, s.m, s.k, s.n), func(b *testing.B) {
				out := benchmarkOutput(b, dtype.Float32, s.m, s.n)
				call := Invocation{Inputs: []Argument{aArg, bArg}, Outputs: []Argument{out}}
				if lane == "purego-reference" {
					benchmarkCheckDifferential(b, NewReferenceCPUBackend(), spec, call.Inputs, out)
				}
				b.SetBytes((s.m*s.k + s.k*s.n + s.m*s.n) * 4)
				b.ReportAllocs()
				samplePeak, reportPeak := benchPeakHeapBytes(b)
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					var err error
					if lane == "purego-reference" {
						err = Run(ctx, NewReferenceCPUBackend(), spec, call)
					} else {
						err = registry.Execute(ctx, spec, call)
					}
					if err != nil {
						b.Fatal(err)
					}
					samplePeak()
				}
				b.ReportMetric(float64(s.m*s.k*s.n)*float64(b.N)/b.Elapsed().Seconds(), "MAC/s")
				reportPeak()
			})
		}
	}
}

// BenchmarkCPUSIMDTransposedMatMul mengukur matmul B tertranspos
// (pola bobot Linear [out,in] sebagai view) lewat registry default
// dibandingkan backend referensi langsung pada bentuk yang sama.
// Pada build GOEXPERIMENT=simd amd64 baris registry memilih kernel
// SIMD dot-product; pada arm64 baris registry tetap referensi
// (kernel transposed SIMD belum tersedia di arm64). Kebenaran nilai
// dipin oleh tes diferensial, bukan benchmark ini.
func BenchmarkCPUSIMDTransposedMatMul(b *testing.B) {
	benchmarkEnvironment(b)
	ctx := context.Background()
	registry, err := NewDefaultCPURegistry()
	if err != nil {
		b.Fatal(err)
	}
	defer registry.Close()
	shapes := []struct{ m, k, n int64 }{
		{1, 64, 64},
		{1, 576, 1536},
		{1, 576, 49152},
		{256, 256, 256},
	}
	for _, s := range shapes {
		aArg := benchmarkArgument(b, benchmarkMeta(b, dtype.Float32, []int64{s.m, s.k}, nil), 1)
		wVals := make([]float32, s.n*s.k)
		for i := range wVals {
			wVals[i] = float32((i%13)-6) / 16
		}
		wTensor, err := tensor.From(wVals, s.n, s.k)
		if err != nil {
			b.Fatal(err)
		}
		defer wTensor.Close()
		wtTensor, err := wTensor.Transpose()
		if err != nil {
			b.Fatal(err)
		}
		defer wtTensor.Close()
		spec := KernelSpec{Operation: OpMatMul, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
		for _, lane := range []string{"purego-reference", "registry-default"} {
			lane := lane
			b.Run(fmt.Sprintf("%s/float32/m=%d/k=%d/n=%d", lane, s.m, s.k, s.n), func(b *testing.B) {
				out := benchmarkOutput(b, dtype.Float32, s.m, s.n)
				wtMeta, err := wtTensor.Metadata()
				if err != nil {
					b.Fatal(err)
				}
				wtStorage, wtOffset, err := wtTensor.Storage()
				if err != nil {
					b.Fatal(err)
				}
				wtArg := Argument{Metadata: wtMeta, Storage: wtStorage, Offset: wtOffset}
				call := Invocation{Inputs: []Argument{aArg, wtArg}, Outputs: []Argument{out}}
				if lane == "purego-reference" {
					benchmarkCheckDifferential(b, NewReferenceCPUBackend(), spec, call.Inputs, out)
				}
				b.SetBytes((s.m*s.k + s.k*s.n + s.m*s.n) * 4)
				b.ReportAllocs()
				samplePeak, reportPeak := benchPeakHeapBytes(b)
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					var err error
					if lane == "purego-reference" {
						err = Run(ctx, NewReferenceCPUBackend(), spec, call)
					} else {
						err = registry.Execute(ctx, spec, call)
					}
					if err != nil {
						b.Fatal(err)
					}
					samplePeak()
				}
				b.ReportMetric(float64(s.m*s.k*s.n)*float64(b.N)/b.Elapsed().Seconds(), "MAC/s")
				reportPeak()
			})
		}
	}
}
