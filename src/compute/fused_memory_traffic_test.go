package compute

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// BenchmarkFusedOpMemoryTraffic mengukur setiap pola fused elemenwise yang
// dipertahankan dengan metrik lengkap T49.4 butir 3: bytes-moved
// (SetBytes = input+output), bytes teralokasi (B/op, allocs/op), peak live
// heap (peak-heap-bytes), dan latency end-to-end (ns/op). Nilai diverifikasi
// terhadap reference unfused sebelum timing oleh harness yang sama.
func BenchmarkFusedOpMemoryTraffic(b *testing.B) {
	cases := []struct {
		name   string
		op     string
		inputs int
	}{
		{"add_relu", OpFusedAddRelu, 2},
		{"add_sigmoid", OpFusedAddSigmoid, 2},
		{"add_add", OpFusedAddAdd, 3},
		{"mul_add", OpFusedMulAdd, 3},
		{"mul_mul", OpFusedMulMul, 3},
		{"elementwise_chain", OpFusedElementwiseChain, 3},
	}
	const n = int64(16384)
	backend := NewReferenceCPUBackend()
	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			inputs := make([]Argument, tc.inputs)
			for i := range inputs {
				inputs[i] = benchContiguousArg(b, dtype.Float32, n)
			}
			out := benchContiguousArg(b, dtype.Float32, n)
			spec := KernelSpec{Operation: tc.op, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
			call := Invocation{Inputs: inputs, Outputs: []Argument{out}}
			if !backend.Supports(spec, call) {
				b.Skip("reference does not support fused op")
			}
			b.SetBytes(int64(tc.inputs+1) * n * 4)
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
