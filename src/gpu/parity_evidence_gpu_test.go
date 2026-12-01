//go:build gotorch_gpu

package gpu_test

import (
	"context"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/gpu"
	"github.com/adhitiad/gotorch/src/tensor"
)

// paritySeries returns deterministic values in roughly [-1, 1] that are not
// exactly representable in float32, so a reference kernel and the host
// reference path can disagree by a few ULPs.
func paritySeries(n, phase int) []float64 {
	out := make([]float64, n)
	for i := range out {
		out[i] = float64((i*37+phase*11)%201-100) / 100.0
	}
	return out
}

func parityTensor(t *testing.T, dt dtype.DType, values []float64, dims []int64) *tensor.Tensor {
	t.Helper()
	if dt == dtype.Float32 {
		converted := make([]float32, len(values))
		for i, value := range values {
			converted[i] = float32(value)
		}
		return float32Tensor(t, converted, dims...)
	}
	return floatTensor(t, values, dims...)
}

// TestGPUKernelParityEvidence records measured absolute and relative error for
// every operation the reference GPU kernel set declares. It is reproducible on
// any host because the fixtures are deterministic and no device is probed.
func TestGPUKernelParityEvidence(t *testing.T) {
	transferer, err := gpu.NewTransferer(context.Background(), testConfigKernels())
	if err != nil {
		t.Fatal(err)
	}

	cases := []struct {
		name      string
		operation string
		dt        dtype.DType
		a         []float64
		b         []float64
		aDims     []int64
		bDims     []int64
		outDims   []int64
		tolerance compute.Tolerance
	}{
		{
			name:      "add float32",
			operation: compute.OpAdd,
			dt:        dtype.Float32,
			a:         paritySeries(1024, 1),
			b:         paritySeries(1024, 7),
			aDims:     []int64{32, 32},
			bDims:     []int64{32, 32},
			outDims:   []int64{32, 32},
			tolerance: compute.Tolerance{Abs: 1e-5, Rel: 1e-5},
		},
		{
			name:      "mul float32",
			operation: compute.OpMul,
			dt:        dtype.Float32,
			a:         paritySeries(1024, 2),
			b:         paritySeries(1024, 9),
			aDims:     []int64{32, 32},
			bDims:     []int64{32, 32},
			outDims:   []int64{32, 32},
			tolerance: compute.Tolerance{Abs: 1e-5, Rel: 1e-5},
		},
		{
			name:      "relu float32",
			operation: compute.OpReLU,
			dt:        dtype.Float32,
			a:         paritySeries(1024, 3),
			aDims:     []int64{32, 32},
			outDims:   []int64{32, 32},
			tolerance: compute.Tolerance{Abs: 1e-6, Rel: 1e-5},
		},
		{
			name:      "sum float32",
			operation: compute.OpSum,
			dt:        dtype.Float32,
			a:         paritySeries(4096, 4),
			aDims:     []int64{4096},
			outDims:   []int64{},
			tolerance: compute.Tolerance{Abs: 2e-5, Rel: 2e-5},
		},
		{
			name:      "matmul float32",
			operation: compute.OpMatMul,
			dt:        dtype.Float32,
			a:         paritySeries(256, 5),
			b:         paritySeries(256, 6),
			aDims:     []int64{16, 16},
			bDims:     []int64{16, 16},
			outDims:   []int64{16, 16},
			tolerance: compute.Tolerance{Abs: 5e-5, Rel: 5e-5},
		},
		{
			name:      "matmul float64",
			operation: compute.OpMatMul,
			dt:        dtype.Float64,
			a:         paritySeries(256, 8),
			b:         paritySeries(256, 10),
			aDims:     []int64{16, 16},
			bDims:     []int64{16, 16},
			outDims:   []int64{16, 16},
			tolerance: compute.Tolerance{Abs: 1e-10, Rel: 1e-9},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			inA := parityTensor(t, tc.dt, tc.a, tc.aDims)
			defer inA.Close()
			var inB *tensor.Tensor
			if tc.b != nil {
				inB = parityTensor(t, tc.dt, tc.b, tc.bDims)
				defer inB.Close()
			}

			outNumel := int64(1)
			if len(tc.outDims) > 0 {
				outNumel = 1
				for _, dim := range tc.outDims {
					outNumel *= dim
				}
			}

			cpuOut := makeCPUOutputArg(t, tc.dt, tc.outDims...)
			inputArgs := []compute.Argument{makeCPUArgs(t, tc.dt, tc.a, tc.aDims...)}
			if tc.b != nil {
				inputArgs = append(inputArgs, makeCPUArgs(t, tc.dt, tc.b, tc.bDims...))
			}
			runCPUReference(t, tc.operation, tc.dt, inputArgs, cpuOut)
			want := readCPUResult(t, tc.dt, cpuOut, outNumel)

			outGPU := floatTensor(t, make([]float64, outNumel), tc.outDims...)
			defer outGPU.Close()
			inputs := []*tensor.Tensor{inA}
			if inB != nil {
				inputs = append(inputs, inB)
			}
			got := runGPUKernel(t, transferer, tc.operation, tc.dt, inputs, outGPU)

			if len(got) != len(want) {
				t.Fatalf("length mismatch got=%d want=%d", len(got), len(want))
			}
			maxAbs, maxRel := 0.0, 0.0
			for i := range got {
				absolute := math.Abs(got[i] - want[i])
				relative := absolute / math.Max(math.Abs(want[i]), 1e-12)
				if absolute > maxAbs {
					maxAbs = absolute
				}
				if relative > maxRel {
					maxRel = relative
				}
				if !tc.tolerance.Close(got[i], want[i]) {
					t.Errorf("element %d out of tolerance: got=%v want=%v", i, got[i], want[i])
				}
			}
			t.Logf("PARITY op=%s dtype=%s n=%d max_abs=%.6g max_rel=%.6g tol_abs=%g tol_rel=%g",
				tc.operation, tc.dt, len(got), maxAbs, maxRel, tc.tolerance.Abs, tc.tolerance.Rel)
		})
	}
}
