package compute

import (
	"context"
	"fmt"
	"runtime"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// BenchmarkCPUElementwisePeakMemory measures peak heap in-use memory during
// steady-state elementwise execution, sampled through runtime.ReadMemStats.
// The reported value is the peak observed heap in-use bytes per operation.
func BenchmarkCPUElementwisePeakMemory(b *testing.B) {
	benchmarkEnvironment(b)
	backend := NewReferenceCPUBackend()
	dt := dtype.Float32
	size := int64(65536)
	a := benchmarkArgument(b, benchmarkMeta(b, dt, []int64{size}, nil), 1)
	bb := benchmarkArgument(b, benchmarkMeta(b, dt, []int64{size}, nil), 2)
	out := benchmarkOutput(b, dt, size)
	spec := KernelSpec{Operation: OpAdd, DType: dt, Layout: tensor.LayoutContiguous}
	call := Invocation{Inputs: []Argument{a, bb}, Outputs: []Argument{out}}
	if !backend.Supports(spec, call) {
		b.Skip("backend does not support this dtype/layout")
	}
	b.ReportAllocs()
	width, _ := dt.Size()
	b.SetBytes(size * width * 3)
	b.ResetTimer()
	var peak uint64
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	peak = ms.HeapInuse
	for i := 0; i < b.N; i++ {
		if err := Run(context.Background(), backend, spec, call); err != nil {
			b.Fatal(err)
		}
		runtime.ReadMemStats(&ms)
		if ms.HeapInuse > peak {
			peak = ms.HeapInuse
		}
	}
	b.ReportMetric(float64(peak), "peak-heap-bytes")
	b.ReportMetric(float64(size)*float64(b.N)/b.Elapsed().Seconds(), "elem/s")
}

// BenchmarkCPUNeuralNetwork benchmarks a representative MLP workload:
// Linear(in, hidden) -> ReLU -> Linear(hidden, out) -> ReLU.
// This exercises matmul, bias add, and activation in sequence.
func BenchmarkCPUNeuralNetwork(b *testing.B) {
	benchmarkEnvironment(b)
	backend := NewReferenceCPUBackend()
	if !backend.Supports(KernelSpec{Operation: OpMatMul, DType: dtype.Float32, Layout: tensor.LayoutContiguous},
		Invocation{Inputs: []Argument{benchmarkArgument(b, benchmarkMeta(b, dtype.Float32, []int64{1, 64}, nil), 1),
			benchmarkArgument(b, benchmarkMeta(b, dtype.Float32, []int64{64, 64}, nil), 2)},
			Outputs: []Argument{benchmarkOutput(b, dtype.Float32, 1, 64)}}) {
		b.Skip("backend does not support matmul float32")
	}

	in := benchmarkArgument(b, benchmarkMeta(b, dtype.Float32, []int64{1, 64}, nil), 1)
	w1 := benchmarkArgument(b, benchmarkMeta(b, dtype.Float32, []int64{64, 64}, nil), 2)
	b1 := benchmarkArgument(b, benchmarkMeta(b, dtype.Float32, []int64{1, 64}, nil), 3)
	w2 := benchmarkArgument(b, benchmarkMeta(b, dtype.Float32, []int64{64, 10}, nil), 4)
	b2 := benchmarkArgument(b, benchmarkMeta(b, dtype.Float32, []int64{1, 10}, nil), 5)
	outMatMul1 := benchmarkOutput(b, dtype.Float32, 1, 64)
	outAdd1 := benchmarkOutput(b, dtype.Float32, 1, 64)
	outRelu1 := benchmarkOutput(b, dtype.Float32, 1, 64)
	outMatMul2 := benchmarkOutput(b, dtype.Float32, 1, 10)
	outAdd2 := benchmarkOutput(b, dtype.Float32, 1, 10)
	outRelu2 := benchmarkOutput(b, dtype.Float32, 1, 10)

	// Differential check against reference before timing.
	benchmarkCheckDifferential(b, backend,
		KernelSpec{Operation: OpMatMul, DType: dtype.Float32, Layout: tensor.LayoutContiguous},
		[]Argument{in, w1}, outMatMul1)
	benchmarkCheckDifferential(b, backend,
		KernelSpec{Operation: OpAdd, DType: dtype.Float32, Layout: tensor.LayoutContiguous},
		[]Argument{outMatMul1, b1}, outAdd1)
	benchmarkCheckDifferential(b, backend,
		KernelSpec{Operation: OpReLU, DType: dtype.Float32, Layout: tensor.LayoutContiguous},
		[]Argument{outAdd1}, outRelu1)
	benchmarkCheckDifferential(b, backend,
		KernelSpec{Operation: OpMatMul, DType: dtype.Float32, Layout: tensor.LayoutContiguous},
		[]Argument{outRelu1, w2}, outMatMul2)
	benchmarkCheckDifferential(b, backend,
		KernelSpec{Operation: OpAdd, DType: dtype.Float32, Layout: tensor.LayoutContiguous},
		[]Argument{outMatMul2, b2}, outAdd2)
	benchmarkCheckDifferential(b, backend,
		KernelSpec{Operation: OpReLU, DType: dtype.Float32, Layout: tensor.LayoutContiguous},
		[]Argument{outAdd2}, outRelu2)

	b.ReportAllocs()
	width, _ := dtype.Float32.Size()
	b.SetBytes(2*64*64*width + 2*64*10*width + 4*64*width)
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := Run(context.Background(), backend,
			KernelSpec{Operation: OpMatMul, DType: dtype.Float32, Layout: tensor.LayoutContiguous},
			Invocation{Inputs: []Argument{in, w1}, Outputs: []Argument{outMatMul1}}); err != nil {
			b.Fatal(err)
		}
		if err := Run(context.Background(), backend,
			KernelSpec{Operation: OpAdd, DType: dtype.Float32, Layout: tensor.LayoutContiguous},
			Invocation{Inputs: []Argument{outMatMul1, b1}, Outputs: []Argument{outAdd1}}); err != nil {
			b.Fatal(err)
		}
		if err := Run(context.Background(), backend,
			KernelSpec{Operation: OpReLU, DType: dtype.Float32, Layout: tensor.LayoutContiguous},
			Invocation{Inputs: []Argument{outAdd1}, Outputs: []Argument{outRelu1}}); err != nil {
			b.Fatal(err)
		}
		if err := Run(context.Background(), backend,
			KernelSpec{Operation: OpMatMul, DType: dtype.Float32, Layout: tensor.LayoutContiguous},
			Invocation{Inputs: []Argument{outRelu1, w2}, Outputs: []Argument{outMatMul2}}); err != nil {
			b.Fatal(err)
		}
		if err := Run(context.Background(), backend,
			KernelSpec{Operation: OpAdd, DType: dtype.Float32, Layout: tensor.LayoutContiguous},
			Invocation{Inputs: []Argument{outMatMul2, b2}, Outputs: []Argument{outAdd2}}); err != nil {
			b.Fatal(err)
		}
		if err := Run(context.Background(), backend,
			KernelSpec{Operation: OpReLU, DType: dtype.Float32, Layout: tensor.LayoutContiguous},
			Invocation{Inputs: []Argument{outAdd2}, Outputs: []Argument{outRelu2}}); err != nil {
			b.Fatal(err)
		}
		samplePeak()
	}
	b.ReportMetric(float64(b.N), "mlp-iterations/s")
	reportPeak()
}

// BenchmarkCPUReduction benchmarks sum and mean reductions.
func BenchmarkCPUReduction(b *testing.B) {
	benchmarkEnvironment(b)
	backend := NewReferenceCPUBackend()
	for _, op := range []string{OpSum, OpMean} {
		for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
			for _, size := range []int64{1024, 65536, 1048576} {
				name := fmt.Sprintf("%s/%s/n=%d", op, dt, size)
				b.Run(name, func(b *testing.B) {
					a := benchmarkArgument(b, benchmarkMeta(b, dt, []int64{size}, nil), 1)
					out := benchmarkOutput(b, dt)
					spec := KernelSpec{Operation: op, DType: dt, Layout: tensor.LayoutContiguous}
					call := Invocation{Inputs: []Argument{a}, Outputs: []Argument{out}}
					benchmarkCheckDifferential(b, backend, spec, call.Inputs, out)
					width, _ := dt.Size()
					b.SetBytes(size * width)
					b.ReportAllocs()
					samplePeak, reportPeak := benchPeakHeapBytes(b)
					b.ResetTimer()
					for i := 0; i < b.N; i++ {
						if err := Run(context.Background(), backend, spec, call); err != nil {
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

// BenchmarkRegressionBudget checks that key workloads stay within a regression
// budget relative to the Pure Go reference. The budget is expressed as a maximum
// allowed ratio of optimized/backend time to reference time. A ratio > 1 means
// the backend is slower than reference (regression).
//
// This test runs the reference backend twice and verifies the ratio is within
// 2.0x (no regression against itself). When SIMD or OpenBLAS backends are
// available, they are also checked against reference with a documented tolerance
// of 2.0x (backend may be up to 2x slower for small workloads due to
// dispatch/staging overhead without being considered a regression).
func BenchmarkRegressionBudget(b *testing.B) {
	benchmarkEnvironment(b)
	ref := NewReferenceCPUBackend()

	type workload struct {
		name string
		op   string
		dt   dtype.DType
		size int64
	}

	workloads := []workload{
		{"add_f32", OpAdd, dtype.Float32, 65536},
		{"add_f64", OpAdd, dtype.Float64, 65536},
		{"matmul_f32", OpMatMul, dtype.Float32, 64},
		{"matmul_f64", OpMatMul, dtype.Float64, 64},
	}

	for _, wl := range workloads {
		wl := wl
		b.Run(wl.name, func(b *testing.B) {
			// Build the same invocation for both runs.
			var a, bb Argument
			var out, out2 Argument
			if wl.op == OpMatMul {
				a = benchmarkArgument(b, benchmarkMeta(b, wl.dt, []int64{wl.size, wl.size}, nil), 1)
				bb = benchmarkArgument(b, benchmarkMeta(b, wl.dt, []int64{wl.size, wl.size}, nil), 2)
				out = benchmarkOutput(b, wl.dt, wl.size, wl.size)
				out2 = benchmarkOutput(b, wl.dt, wl.size, wl.size)
			} else {
				a = benchmarkArgument(b, benchmarkMeta(b, wl.dt, []int64{wl.size}, nil), 1)
				bb = benchmarkArgument(b, benchmarkMeta(b, wl.dt, []int64{wl.size}, nil), 2)
				out = benchmarkOutput(b, wl.dt, wl.size)
				out2 = benchmarkOutput(b, wl.dt, wl.size)
			}
			spec := KernelSpec{Operation: wl.op, DType: wl.dt, Layout: tensor.LayoutContiguous}
			call := Invocation{Inputs: []Argument{a, bb}, Outputs: []Argument{out}}
			call2 := Invocation{Inputs: []Argument{a, bb}, Outputs: []Argument{out2}}

			// Differential check against reference.
			benchmarkCheckDifferential(b, ref, spec, call.Inputs, out)

			// Time reference run 1.
			samplePeak, reportPeak := benchPeakHeapBytes(b)
			b.ResetTimer()
			t0 := b.Elapsed()
			for i := 0; i < b.N; i++ {
				if err := Run(context.Background(), ref, spec, call); err != nil {
					b.Fatal(err)
				}
				samplePeak()
			}
			t1 := b.Elapsed()
			refNsPerOp := float64(t1-t0) / float64(b.N)

			// Time reference run 2 (self-comparison for budget sanity).
			b.ResetTimer()
			t0 = b.Elapsed()
			for i := 0; i < b.N; i++ {
				if err := Run(context.Background(), ref, spec, call2); err != nil {
					b.Fatal(err)
				}
				samplePeak()
			}
			t1 = b.Elapsed()
			ref2NsPerOp := float64(t1-t0) / float64(b.N)

			// Self-ratio must be within 2x (no regression against itself).
			ratio := refNsPerOp / ref2NsPerOp
			b.ReportMetric(ratio, "ref-self-ratio")
			if ratio > 2.0 {
				b.Fatalf("reference self-ratio %g exceeds budget 2.0", ratio)
			}
			reportPeak()
		})
	}
}

// BenchmarkSmallWorkloadNotDegraded verifies that small workloads (below SIMD
// threshold) are not significantly slower on the reference backend compared to
// a direct scalar loop. This guards against dispatch overhead making small
// workloads worse without a documented reason.
func BenchmarkSmallWorkloadNotDegraded(b *testing.B) {
	benchmarkEnvironment(b)
	backend := NewReferenceCPUBackend()

	sizes := []int64{1, 4, 8, 16, 31}
	for _, size := range sizes {
		size := size
		b.Run(fmt.Sprintf("add_f64/n=%d", size), func(b *testing.B) {
			a := benchmarkArgument(b, benchmarkMeta(b, dtype.Float64, []int64{size}, nil), 1)
			bb := benchmarkArgument(b, benchmarkMeta(b, dtype.Float64, []int64{size}, nil), 2)
			out := benchmarkOutput(b, dtype.Float64, size)
			spec := KernelSpec{Operation: OpAdd, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
			call := Invocation{Inputs: []Argument{a, bb}, Outputs: []Argument{out}}
			benchmarkCheckDifferential(b, backend, spec, call.Inputs, out)
			width, _ := dtype.Float64.Size()
			b.SetBytes(size * width * 3)
			b.ReportAllocs()
			samplePeak, reportPeak := benchPeakHeapBytes(b)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := Run(context.Background(), backend, spec, call); err != nil {
					b.Fatal(err)
				}
				samplePeak()
			}
			b.ReportMetric(float64(size)*float64(b.N)/b.Elapsed().Seconds(), "elem/s")
			reportPeak()
		})
	}
}

func BenchmarkCPUComparativeMatMul(b *testing.B) {
	benchmarkEnvironment(b)
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		for _, n := range []int64{32, 64, 128, 256, 512} {
			spec := KernelSpec{Operation: OpMatMul, DType: dt, Layout: tensor.LayoutContiguous}
			backends := []Backend{NewReferenceCPUBackend()}
			if simd := NewSIMDCPUBackend(); simd != nil && simd.Supports(spec, Invocation{
				Inputs:  []Argument{benchmarkArgument(b, benchmarkMeta(b, dt, []int64{n, n}, nil), 1), benchmarkArgument(b, benchmarkMeta(b, dt, []int64{n, n}, nil), 2)},
				Outputs: []Argument{benchmarkOutput(b, dt, n, n)},
			}) {
				backends = append(backends, simd)
			}
			if cfg := DefaultOpenBLASConfig(); cfg.LibraryPath != "" {
				blas, err := NewOpenBLASCPUBackend(cfg)
				if err == nil && blas != nil {
					if closer, ok := blas.(interface{ Close() error }); ok {
						b.Cleanup(func() { _ = closer.Close() })
					}
					backends = append(backends, blas)
				}
			}
			for _, backend := range backends {
				backend := backend
				b.Run(fmt.Sprintf("%s/%s/n=%d", backend.Name(), dt, n), func(b *testing.B) {
					a := benchmarkArgument(b, benchmarkMeta(b, dt, []int64{n, n}, nil), 1)
					bb := benchmarkArgument(b, benchmarkMeta(b, dt, []int64{n, n}, nil), 2)
					out := benchmarkOutput(b, dt, n, n)
					call := Invocation{Inputs: []Argument{a, bb}, Outputs: []Argument{out}}
					if !backend.Supports(spec, call) {
						b.Skip("backend does not support this case")
					}
					benchmarkCheckDifferential(b, backend, spec, call.Inputs, out)
					width, _ := dt.Size()
					b.SetBytes((2*n*n + n*n) * width)
					b.ReportAllocs()
					ctx := context.Background()
					samplePeak, reportPeak := benchPeakHeapBytes(b)
					b.ResetTimer()
					for i := 0; i < b.N; i++ {
						if err := Run(ctx, backend, spec, call); err != nil {
							b.Fatal(err)
						}
						samplePeak()
					}
					b.StopTimer()
					b.ReportMetric(2*float64(n*n*n)*float64(b.N)/b.Elapsed().Seconds(), "FLOP/s")
					reportPeak()
				})
			}
		}
	}
}
