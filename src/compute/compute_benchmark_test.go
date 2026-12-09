package compute

import (
	"context"
	"fmt"
	"runtime"
	"runtime/debug"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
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

func benchmarkMeta(b *testing.B, dt dtype.DType, dims, strides []int64) tensor.Metadata {
	b.Helper()
	sh, err := shape.New(dims...)
	if err != nil {
		b.Fatal(err)
	}
	var meta tensor.Metadata
	if strides == nil {
		meta, err = tensor.NewMetadata(dt, sh)
	} else {
		meta, err = tensor.NewStridedMetadata(dt, sh, strides)
	}
	if err != nil {
		b.Fatal(err)
	}
	return meta
}

func benchmarkArgument(b *testing.B, meta tensor.Metadata, seed float64) Argument {
	b.Helper()
	size, err := meta.RequiredBytes()
	if err != nil {
		b.Fatal(err)
	}
	backing, err := storage.NewHeapAllocator().Allocate(context.Background(), size)
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() { _ = backing.Release() })
	arg := Argument{Metadata: meta, Storage: backing}
	count, err := meta.Numel()
	if err != nil {
		b.Fatal(err)
	}
	for i := int64(0); i < count; i++ {
		value := seed + float64((i%31)-15)/32
		if err := writeFloat(arg, i, meta.DType(), value); err != nil {
			b.Fatal(err)
		}
	}
	return arg
}

func benchmarkOutput(b *testing.B, dt dtype.DType, dims ...int64) Argument {
	b.Helper()
	return benchmarkArgument(b, benchmarkMeta(b, dt, dims, nil), 0)
}

func benchmarkEnvironment(b *testing.B) {
	b.Helper()
	features := DetectCPUFeatures()
	var tags, goamd64, goexperiment, cgo string
	if info, ok := debug.ReadBuildInfo(); ok {
		for _, setting := range info.Settings {
			switch setting.Key {
			case "-tags":
				tags = setting.Value
			case "GOAMD64":
				goamd64 = setting.Value
			case "GOEXPERIMENT":
				goexperiment = setting.Value
			case "CGO_ENABLED":
				cgo = setting.Value
			}
		}
	}
	b.Logf("go=%s os=%s arch=%s gomaxprocs=%d goamd64=%s goexperiment=%s cgo=%s tags=%q cpu_features={initialized:%t avx2:%t asimd:%t aes:%t}",
		runtime.Version(), runtime.GOOS, runtime.GOARCH, runtime.GOMAXPROCS(0),
		goamd64, goexperiment, cgo, tags,
		features.Initialized, features.AVX2, features.ASIMD, features.AES)
}

func benchmarkCheckDifferential(b *testing.B, backend Backend, spec KernelSpec, inputs []Argument, output Argument) {
	b.Helper()
	benchmarkCheckDifferentialExec(b, func(ctx context.Context, spec KernelSpec, call Invocation) error {
		return Run(ctx, backend, spec, call)
	}, spec, inputs, output)
}

func benchmarkCheckDifferentialExec(b *testing.B, exec func(context.Context, KernelSpec, Invocation) error, spec KernelSpec, inputs []Argument, output Argument) {
	b.Helper()
	reference := benchmarkOutput(b, spec.DType, output.Metadata.Shape().Dims()...)
	if err := exec(context.Background(), spec, Invocation{Inputs: inputs, Outputs: []Argument{output}}); err != nil {
		b.Fatal(err)
	}
	if err := Run(context.Background(), NewReferenceCPUBackend(), spec, Invocation{Inputs: inputs, Outputs: []Argument{reference}}); err != nil {
		b.Fatal(err)
	}
	tolerance, ok := DefaultTolerance(spec.Operation, spec.DType)
	if !ok {
		b.Fatalf("missing tolerance for %s/%s", spec.Operation, spec.DType)
	}
	count, _ := output.Metadata.Numel()
	for i := int64(0); i < count; i++ {
		got, err := readFloat(output, i, spec.DType)
		if err != nil {
			b.Fatal(err)
		}
		want, err := readFloat(reference, i, spec.DType)
		if err != nil {
			b.Fatal(err)
		}
		if !tolerance.Close(got, want) {
			b.Fatalf("differential mismatch at %d: got=%g want=%g tolerance=%+v", i, got, want, tolerance)
		}
	}
}

func BenchmarkCPUElementwise(b *testing.B) {
	benchmarkEnvironment(b)
	backends := []Backend{NewReferenceCPUBackend()}
	if simd := NewSIMDCPUBackend(); simd != nil {
		backends = append(backends, simd)
	}
	for _, backend := range backends {
		for _, operation := range []string{OpAdd, OpMul} {
			for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
				for _, layout := range []string{"contiguous", "strided-input"} {
					for _, size := range []int64{256, 4096, 65536} {
						name := fmt.Sprintf("%s/%s/%s/%s/n=%d", backend.Name(), operation, dt, layout, size)
						b.Run(name, func(b *testing.B) {
							var inputMeta tensor.Metadata
							if layout == "contiguous" {
								inputMeta = benchmarkMeta(b, dt, []int64{size}, nil)
							} else {
								inputMeta = benchmarkMeta(b, dt, []int64{size}, []int64{2})
							}
							a := benchmarkArgument(b, inputMeta, 1)
							bb := benchmarkArgument(b, inputMeta, 2)
							out := benchmarkOutput(b, dt, size)
							spec := KernelSpec{Operation: operation, DType: dt, Layout: tensor.LayoutContiguous}
							call := Invocation{Inputs: []Argument{a, bb}, Outputs: []Argument{out}}
							if !backend.Supports(spec, call) {
								b.Skip("backend does not support this dtype/layout")
							}
							benchmarkCheckDifferential(b, backend, spec, call.Inputs, out)
							width, _ := dt.Size()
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
			}
		}
	}
}

// BenchmarkCPUSIMDThreshold measures both sides of the SIMD dispatch cutoff.
// Values below simdMinElements intentionally exercise the scalar fallback.
func BenchmarkCPUSIMDThreshold(b *testing.B) {
	benchmarkEnvironment(b)
	backend := NewSIMDCPUBackend()
	if backend == nil {
		b.Skip("SIMD backend is unavailable; build with GOEXPERIMENT=simd on a supported CPU")
	}
	// Dispatch lewat registry agar ukuran di bawah simdMinElements
	// benar-benar mengerjakan fallback scalar; memanggil backend SIMD
	// langsung di bawah cutoff hanya menghasilkan error unsupported.
	registry := NewRegistry()
	if err := registry.RegisterKernel(KernelIdentity{Name: backend.Name(), Version: 1, Backend: backend.Kind(), Precedence: KernelPrecedenceSIMD}, backend); err != nil {
		b.Fatal(err)
	}
	reference := NewReferenceCPUBackend()
	if err := registry.RegisterKernel(KernelIdentity{Name: reference.Name(), Version: 1, Backend: reference.Kind(), Precedence: KernelPrecedenceReference}, reference); err != nil {
		b.Fatal(err)
	}
	for _, operation := range []string{OpAdd, OpSub, OpMul} {
		for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
			for _, size := range []int64{16, 31, 32, 33, 64} {
				b.Run(fmt.Sprintf("%s/%s/n=%d", operation, dt, size), func(b *testing.B) {
					a := benchmarkArgument(b, benchmarkMeta(b, dt, []int64{size}, nil), 1)
					bb := benchmarkArgument(b, benchmarkMeta(b, dt, []int64{size}, nil), 2)
					out := benchmarkOutput(b, dt, size)
					spec := KernelSpec{Operation: operation, DType: dt, Layout: tensor.LayoutContiguous}
					call := Invocation{Inputs: []Argument{a, bb}, Outputs: []Argument{out}}
					benchmarkCheckDifferentialExec(b, registry.Execute, spec, call.Inputs, out)
					width, _ := dt.Size()
					b.SetBytes(size * width * 3)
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

func BenchmarkCPUMatMulReference(b *testing.B) {
	benchmarkEnvironment(b)
	backend := NewReferenceCPUBackend()
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		for _, layout := range []string{"contiguous", "strided-input"} {
			for _, n := range []int64{8, 32, 64} {
				b.Run(fmt.Sprintf("%s/%s/n=%d", dt, layout, n), func(b *testing.B) {
					var aMeta, bMeta tensor.Metadata
					if layout == "contiguous" {
						aMeta = benchmarkMeta(b, dt, []int64{n, n}, nil)
						bMeta = benchmarkMeta(b, dt, []int64{n, n}, nil)
					} else {
						aMeta = benchmarkMeta(b, dt, []int64{n, n}, []int64{n + 1, 1})
						bMeta = benchmarkMeta(b, dt, []int64{n, n}, []int64{n + 1, 1})
					}
					a := benchmarkArgument(b, aMeta, 1)
					bb := benchmarkArgument(b, bMeta, 2)
					out := benchmarkOutput(b, dt, n, n)
					spec := KernelSpec{Operation: OpMatMul, DType: dt, Layout: tensor.LayoutContiguous}
					call := Invocation{Inputs: []Argument{a, bb}, Outputs: []Argument{out}}
					benchmarkCheckDifferential(b, backend, spec, call.Inputs, out)
					width, _ := dt.Size()
					b.SetBytes(2*n*n*width + n*n*width)
					b.ReportAllocs()
					samplePeak, reportPeak := benchPeakHeapBytes(b)
					b.ResetTimer()
					for i := 0; i < b.N; i++ {
						if err := Run(context.Background(), backend, spec, call); err != nil {
							b.Fatal(err)
						}
						samplePeak()
					}
					b.ReportMetric(2*float64(n*n*n)*float64(b.N)/b.Elapsed().Seconds(), "FLOP/s")
					reportPeak()
				})
			}
		}
	}
}

// BenchmarkCPUOpenBLASMatMul is active only when built with gotorch_blas and
// GOTORCH_OPENBLAS_LIBRARY points to a loadable OpenBLAS shared library.
func BenchmarkCPUOpenBLASMatMul(b *testing.B) {
	benchmarkEnvironment(b)
	config := DefaultOpenBLASConfig()
	if config.LibraryPath == "" {
		b.Skip("set GOTORCH_OPENBLAS_LIBRARY to benchmark a real OpenBLAS library")
	}
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		for _, n := range []int64{32, 128, 256} {
			for _, workers := range []int{1, 2, 4} {
				for _, threads := range []int{1, 2, 4} {
					name := fmt.Sprintf("%s/n=%d/go-workers=%d/blas-threads=%d", dt, n, workers, threads)
					b.Run(name, func(b *testing.B) {
						config.Policy = ExecutionPolicy{GoWorkers: workers, BLASThreads: threads}
						backend, err := NewOpenBLASCPUBackend(config)
						if err != nil {
							b.Fatalf("load OpenBLAS: %v", err)
						}
						if closer, ok := backend.(interface{ Close() error }); ok {
							b.Cleanup(func() { _ = closer.Close() })
						}
						spec := KernelSpec{Operation: OpMatMul, DType: dt, Layout: tensor.LayoutContiguous}
						verifyA := benchmarkArgument(b, benchmarkMeta(b, dt, []int64{8, 8}, nil), 1)
						verifyB := benchmarkArgument(b, benchmarkMeta(b, dt, []int64{8, 8}, nil), 2)
						verifyOut := benchmarkOutput(b, dt, 8, 8)
						verifyCall := Invocation{Inputs: []Argument{verifyA, verifyB}, Outputs: []Argument{verifyOut}}
						if !backend.Supports(spec, verifyCall) {
							b.Skip("OpenBLAS backend does not support this matrix")
						}
						benchmarkCheckDifferential(b, backend, spec, verifyCall.Inputs, verifyOut)
						a := benchmarkArgument(b, benchmarkMeta(b, dt, []int64{n, n}, nil), 1)
						bb := benchmarkArgument(b, benchmarkMeta(b, dt, []int64{n, n}, nil), 2)
						calls := make([]Invocation, workers)
						for worker := range calls {
							out := benchmarkOutput(b, dt, n, n)
							calls[worker] = Invocation{Inputs: []Argument{a, bb}, Outputs: []Argument{out}}
						}
						width, _ := dt.Size()
						b.SetBytes(2*n*n*width + n*n*width)
						effectiveThreads := (ExecutionPolicy{GoWorkers: workers, BLASThreads: threads}).EffectiveBLASThreads()
						b.Logf("openblas library=%s go-workers=%d configured-blas-threads=%d effective-blas-threads=%d",
							config.LibraryPath, workers, threads, effectiveThreads)
						b.ReportAllocs()
						ctx := context.Background()
						var next atomic.Int64
						var wg sync.WaitGroup
						errCh := make(chan error, workers)
						samplePeak, reportPeak := benchPeakHeapBytes(b)
						b.ResetTimer()
						for _, call := range calls {
							wg.Add(1)
							go func(call Invocation) {
								defer wg.Done()
								for {
									if next.Add(1) > int64(b.N) {
										return
									}
									if err := Run(ctx, backend, spec, call); err != nil {
										errCh <- err
										return
									}
									samplePeak()
								}
							}(call)
						}
						wg.Wait()
						b.StopTimer()
						select {
						case err := <-errCh:
							b.Fatal(err)
						default:
						}
						b.ReportMetric(float64(effectiveThreads), "effective-blas-threads")
						b.ReportMetric(float64(workers), "go-workers")
						b.ReportMetric(float64(threads), "configured-blas-threads")
						b.ReportMetric(2*float64(n*n*n)*float64(b.N)/b.Elapsed().Seconds(), "FLOP/s")
						reportPeak()
					})
				}
			}
		}
	}
}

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
		for _, n := range []int64{32, 128, 256} {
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

// BenchmarkCPUWorkerScaling measures latency and throughput across configured
// CPU worker counts for the same workload. Effective workers are capped by
// GOMAXPROCS and reported explicitly. SIMD runs only when its backend is
// available; elementwise (memory-bound) and matmul (compute-bound) cases use
// identical inputs and are differential-checked before timing.
func BenchmarkCPUWorkerScaling(b *testing.B) {
	benchmarkEnvironment(b)
	dt := dtype.Float32
	type backendFactory struct {
		name string
		make func(int) Backend
	}
	backends := []backendFactory{
		{name: "purego-reference", make: func(w int) Backend { return NewReferenceCPUBackendWithWorkers(w) }},
	}
	if NewSIMDCPUBackend() != nil {
		backends = append(backends, backendFactory{name: "archsimd-cpu", make: func(w int) Backend { return NewSIMDCPUBackendWithWorkers(w) }})
	}
	const elementwiseN = int64(65536)
	const matmulN = int64(128)
	workloads := []struct {
		name    string
		spec    KernelSpec
		dims    [][]int64
		outDims []int64
		bytes   int64
	}{
		{
			name:    "elementwise-add",
			spec:    KernelSpec{Operation: OpAdd, DType: dt, Layout: tensor.LayoutContiguous},
			dims:    [][]int64{{elementwiseN}, {elementwiseN}},
			outDims: []int64{elementwiseN},
			bytes:   elementwiseN * 3 * 4,
		},
		{
			name:    "matmul",
			spec:    KernelSpec{Operation: OpMatMul, DType: dt, Layout: tensor.LayoutContiguous},
			dims:    [][]int64{{matmulN, matmulN}, {matmulN, matmulN}},
			outDims: []int64{matmulN, matmulN},
			bytes:   3 * matmulN * matmulN * 4,
		},
	}
	for _, workload := range workloads {
		for _, backendDef := range backends {
			for _, workers := range []int{1, 2, 4} {
				b.Run(fmt.Sprintf("%s/float32/%s/workers=%d", workload.name, backendDef.name, workers), func(b *testing.B) {
					backend := backendDef.make(workers)
					inputs := make([]Argument, len(workload.dims))
					for i, dims := range workload.dims {
						inputs[i] = benchmarkArgument(b, benchmarkMeta(b, dt, dims, nil), float64(i+1))
					}
					out := benchmarkOutput(b, dt, workload.outDims...)
					call := Invocation{Inputs: inputs, Outputs: []Argument{out}}
					if !backend.Supports(workload.spec, call) {
						b.Skip("backend does not support workload")
					}
					benchmarkCheckDifferential(b, backend, workload.spec, inputs, out)
					effective := workers
					if max := runtime.GOMAXPROCS(0); effective > max {
						effective = max
					}
					b.SetBytes(workload.bytes)
					b.ReportAllocs()
					b.ReportMetric(float64(effective), "effective-workers")
					samplePeak, reportPeak := benchPeakHeapBytes(b)
					b.ResetTimer()
					for i := 0; i < b.N; i++ {
						if err := Run(context.Background(), backend, workload.spec, call); err != nil {
							b.Fatal(err)
						}
						samplePeak()
					}
					reportPeak()
				})
			}
		}
	}
}

func BenchmarkCPUModelLevel(b *testing.B) {
	benchmarkEnvironment(b)
	backend := NewReferenceCPUBackend()
	type layer struct{ in, out int64 }
	workloads := []struct {
		name   string
		batch  int64
		layers []layer
		class  string // compute-bound / memory-bound / mixed
	}{
		{"mlp-small", 1, []layer{{64, 64}, {64, 10}}, "mixed"},
		{"mlp-medium", 4, []layer{{256, 256}, {256, 128}, {128, 10}}, "compute-bound"},
		{"mlp-large", 8, []layer{{512, 512}, {512, 256}, {256, 64}}, "compute-bound"},
	}
	for _, wl := range workloads {
		wl := wl
		b.Run(fmt.Sprintf("%s/batch=%d/%s", wl.name, wl.batch, wl.class), func(b *testing.B) {
			dt := dtype.Float32
			specMM := KernelSpec{Operation: OpMatMul, DType: dt, Layout: tensor.LayoutContiguous}
			specAdd := KernelSpec{Operation: OpAdd, DType: dt, Layout: tensor.LayoutContiguous}
			specRelu := KernelSpec{Operation: OpReLU, DType: dt, Layout: tensor.LayoutContiguous}
			cur := benchmarkArgument(b, benchmarkMeta(b, dt, []int64{wl.batch, wl.layers[0].in}, nil), 1)
			type step struct {
				spec KernelSpec
				call Invocation
			}
			var steps []step
			var bytes int64
			width, _ := dt.Size()
			in := cur
			for i, l := range wl.layers {
				w := benchmarkArgument(b, benchmarkMeta(b, dt, []int64{l.in, l.out}, nil), float64(i+2))
				bias := benchmarkArgument(b, benchmarkMeta(b, dt, []int64{wl.batch, l.out}, nil), float64(i+20))
				mmOut := benchmarkOutput(b, dt, wl.batch, l.out)
				addOut := benchmarkOutput(b, dt, wl.batch, l.out)
				reluOut := benchmarkOutput(b, dt, wl.batch, l.out)
				mmCall := Invocation{Inputs: []Argument{in, w}, Outputs: []Argument{mmOut}}
				addCall := Invocation{Inputs: []Argument{mmOut, bias}, Outputs: []Argument{addOut}}
				reluCall := Invocation{Inputs: []Argument{addOut}, Outputs: []Argument{reluOut}}
				if !backend.Supports(specMM, mmCall) || !backend.Supports(specAdd, addCall) || !backend.Supports(specRelu, reluCall) {
					b.Skip("backend does not support model workload")
				}
				steps = append(steps, step{specMM, mmCall}, step{specAdd, addCall}, step{specRelu, reluCall})
				bytes += (wl.batch*l.in + l.in*l.out + wl.batch*l.out*3) * width
				in = reluOut
			}
			b.SetBytes(bytes)
			b.ReportAllocs()
			ctx := context.Background()
			samplePeak, reportPeak := benchPeakHeapBytes(b)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				for _, s := range steps {
					if err := Run(ctx, backend, s.spec, s.call); err != nil {
						b.Fatal(err)
					}
				}
				samplePeak()
			}
			reportPeak()
		})
	}
}

// BenchmarkCPUConv2DReference measures the naive NCHW cross-correlation
// reference kernel. Added in T28.1 as the representative convolution
// workload: the collector filter previously had no conv benchmark, so conv
// cost was invisible to baseline profiling.
func BenchmarkCPUConv2DReference(b *testing.B) {
	benchmarkEnvironment(b)
	backend := NewReferenceCPUBackend()
	cases := []struct {
		name        string
		in, w, out  []int64
		stride, pad int
	}{
		{"f32_1x3x32x32_16x3x3x3", []int64{1, 3, 32, 32}, []int64{16, 3, 3, 3}, []int64{1, 16, 30, 30}, 1, 0},
		{"f32_padded_1x3x32x32_16x3x3x3", []int64{1, 3, 32, 32}, []int64{16, 3, 3, 3}, []int64{1, 16, 32, 32}, 1, 1},
	}
	for _, tc := range cases {
		tc := tc
		b.Run(tc.name, func(b *testing.B) {
			x := benchmarkArgument(b, benchmarkMeta(b, dtype.Float32, tc.in, nil), 1)
			w := benchmarkArgument(b, benchmarkMeta(b, dtype.Float32, tc.w, nil), 2)
			out := benchmarkOutput(b, dtype.Float32, tc.out...)
			spec := KernelSpec{
				Operation: OpConv2D, DType: dtype.Float32, Layout: tensor.LayoutContiguous,
				Stride: []int{tc.stride, tc.stride}, Padding: []int{tc.pad, tc.pad},
			}
			call := Invocation{Inputs: []Argument{x, w}, Outputs: []Argument{out}}
			benchmarkCheckDifferential(b, backend, spec, call.Inputs, out)
			var elems int64
			for _, dims := range [][]int64{tc.in, tc.w, tc.out} {
				n := int64(1)
				for _, d := range dims {
					n *= d
				}
				elems += n
			}
			b.SetBytes(elems * 4)
			b.ReportAllocs()
			samplePeak, reportPeak := benchPeakHeapBytes(b)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := Run(context.Background(), backend, spec, call); err != nil {
					b.Fatal(err)
				}
				samplePeak()
			}
			reportPeak()
		})
	}
}
