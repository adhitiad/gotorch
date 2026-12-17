package compute

import (
	"context"
	"fmt"
	"runtime"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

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
		{
			// Reduction 1M elemen: memory-bound dengan akumulasi sekuensial.
			name:    "reduction-sum",
			spec:    KernelSpec{Operation: OpSum, DType: dt, Layout: tensor.LayoutContiguous},
			dims:    [][]int64{{elementwiseN * 16}},
			outDims: nil,
			bytes:   elementwiseN * 16 * 4,
		},
		{
			// Conv2d NCHW (stride 1, padding 0) pada bentuk benchmark T28.1.
			name:    "conv2d",
			spec:    KernelSpec{Operation: OpConv2D, DType: dt, Layout: tensor.LayoutContiguous},
			dims:    [][]int64{{1, 3, 32, 32}, {16, 3, 3, 3}},
			outDims: []int64{1, 16, 30, 30},
			bytes:   (1*3*32*32 + 16*3*3*3 + 1*16*30*30) * 4,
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
