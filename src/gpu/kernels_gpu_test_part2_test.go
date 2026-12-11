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

func TestGPUKernelElementwiseDifferential(t *testing.T) {
	transferer, err := gpu.NewTransferer(context.Background(), testConfigKernels())
	if err != nil {
		t.Fatal(err)
	}

	tests := []struct {
		name      string
		operation string
		dt        dtype.DType
		valuesA   []float64
		valuesB   []float64
		dims      []int64
		tolerance compute.Tolerance
	}{
		{
			name:      "Add float64",
			operation: compute.OpAdd,
			dt:        dtype.Float64,
			valuesA:   []float64{1, 2, 3, 4, 5, 6},
			valuesB:   []float64{10, 20, 30, 40, 50, 60},
			dims:      []int64{2, 3},
			tolerance: compute.Tolerance{Abs: 1e-12, Rel: 1e-10},
		},
		{
			name:      "Sub float64",
			operation: compute.OpSub,
			dt:        dtype.Float64,
			valuesA:   []float64{10, 20, 30, 40, 50, 60},
			valuesB:   []float64{1, 2, 3, 4, 5, 6},
			dims:      []int64{2, 3},
			tolerance: compute.Tolerance{Abs: 1e-12, Rel: 1e-10},
		},
		{
			name:      "Mul float64",
			operation: compute.OpMul,
			dt:        dtype.Float64,
			valuesA:   []float64{1, 2, 3, 4, 5, 6},
			valuesB:   []float64{2, 3, 4, 5, 6, 7},
			dims:      []int64{2, 3},
			tolerance: compute.Tolerance{Abs: 1e-12, Rel: 1e-10},
		},
		{
			name:      "Div float64",
			operation: compute.OpDiv,
			dt:        dtype.Float64,
			valuesA:   []float64{10, 20, 30, 40, 50, 60},
			valuesB:   []float64{2, 4, 5, 8, 10, 12},
			dims:      []int64{2, 3},
			tolerance: compute.Tolerance{Abs: 1e-12, Rel: 1e-10},
		},
		{
			name:      "Add float32",
			operation: compute.OpAdd,
			dt:        dtype.Float32,
			valuesA:   []float64{1, 2, 3, 4, 5, 6},
			valuesB:   []float64{10, 20, 30, 40, 50, 60},
			dims:      []int64{2, 3},
			tolerance: compute.Tolerance{Abs: 1e-6, Rel: 1e-5},
		},
		{
			name:      "Neg float64",
			operation: compute.OpNeg,
			dt:        dtype.Float64,
			valuesA:   []float64{1, -2, 3, -4, 5, -6},
			valuesB:   nil,
			dims:      []int64{2, 3},
			tolerance: compute.Tolerance{Abs: 1e-12, Rel: 1e-10},
		},
		{
			name:      "Exp float64",
			operation: compute.OpExp,
			dt:        dtype.Float64,
			valuesA:   []float64{0, 0.5, 1, 1.5, 2, 2.5},
			valuesB:   nil,
			dims:      []int64{2, 3},
			tolerance: compute.Tolerance{Abs: 2e-12, Rel: 2e-10},
		},
		{
			name:      "Log float64",
			operation: compute.OpLog,
			dt:        dtype.Float64,
			valuesA:   []float64{1, math.E, math.E * math.E, 0.5, 2, 10},
			valuesB:   nil,
			dims:      []int64{2, 3},
			tolerance: compute.Tolerance{Abs: 2e-12, Rel: 2e-10},
		},
		{
			name:      "ReLU float64",
			operation: compute.OpReLU,
			dt:        dtype.Float64,
			valuesA:   []float64{-3, -1, 0, 1, 2, 3},
			valuesB:   nil,
			dims:      []int64{2, 3},
			tolerance: compute.Tolerance{Abs: 1e-12, Rel: 1e-10},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			// Create input tensors for GPU path
			var inA, inB *tensor.Tensor
			if tc.dt == dtype.Float32 {
				a32 := make([]float32, len(tc.valuesA))
				for i, v := range tc.valuesA {
					a32[i] = float32(v)
				}
				inA = float32Tensor(t, a32, tc.dims...)
				if tc.valuesB != nil {
					b32 := make([]float32, len(tc.valuesB))
					for i, v := range tc.valuesB {
						b32[i] = float32(v)
					}
					inB = float32Tensor(t, b32, tc.dims...)
				}
			} else {
				inA = floatTensor(t, tc.valuesA, tc.dims...)
				if tc.valuesB != nil {
					inB = floatTensor(t, tc.valuesB, tc.dims...)
				}
			}
			defer inA.Close()
			if inB != nil {
				defer inB.Close()
			}

			// CPU reference using storage-based Arguments
			numel := int64(len(tc.valuesA))
			cpuOut := makeCPUOutputArg(t, tc.dt, tc.dims...)
			inputArgs := []compute.Argument{makeCPUArgs(t, tc.dt, tc.valuesA, tc.dims...)}
			if tc.valuesB != nil {
				inputArgs = append(inputArgs, makeCPUArgs(t, tc.dt, tc.valuesB, tc.dims...))
			}
			runCPUReference(t, tc.operation, tc.dt, inputArgs, cpuOut)
			cpuResult := readCPUResult(t, tc.dt, cpuOut, numel)

			// GPU kernel
			outGPU := floatTensor(t, make([]float64, numel), tc.dims...)
			defer outGPU.Close()
			inputs := []*tensor.Tensor{inA}
			if inB != nil {
				inputs = append(inputs, inB)
			}
			gpuResult := runGPUKernel(t, transferer, tc.operation, tc.dt, inputs, outGPU)

			assertClose(t, tc.operation, gpuResult, cpuResult, tc.tolerance)
		})
	}
}

func TestGPUKernelReductionDifferential(t *testing.T) {
	transferer, err := gpu.NewTransferer(context.Background(), testConfigKernels())
	if err != nil {
		t.Fatal(err)
	}

	tests := []struct {
		name      string
		operation string
		dt        dtype.DType
		values    []float64
		dims      []int64
		tolerance compute.Tolerance
	}{
		{
			name:      "Sum float64",
			operation: compute.OpSum,
			dt:        dtype.Float64,
			values:    []float64{1, 2, 3, 4, 5, 6},
			dims:      []int64{2, 3},
			tolerance: compute.Tolerance{Abs: 2e-11, Rel: 2e-10},
		},
		{
			name:      "Mean float64",
			operation: compute.OpMean,
			dt:        dtype.Float64,
			values:    []float64{1, 2, 3, 4, 5, 6},
			dims:      []int64{2, 3},
			tolerance: compute.Tolerance{Abs: 2e-11, Rel: 2e-10},
		},
		{
			name:      "Sum float32",
			operation: compute.OpSum,
			dt:        dtype.Float32,
			values:    []float64{1, 2, 3, 4, 5, 6},
			dims:      []int64{2, 3},
			tolerance: compute.Tolerance{Abs: 2e-5, Rel: 2e-5},
		},
		{
			name:      "Mean float32",
			operation: compute.OpMean,
			dt:        dtype.Float32,
			values:    []float64{1, 2, 3, 4, 5, 6},
			dims:      []int64{2, 3},
			tolerance: compute.Tolerance{Abs: 2e-5, Rel: 2e-5},
		},
		{
			name:      "Sum 1D float64",
			operation: compute.OpSum,
			dt:        dtype.Float64,
			values:    []float64{10, 20, 30, 40, 50},
			dims:      []int64{5},
			tolerance: compute.Tolerance{Abs: 2e-11, Rel: 2e-10},
		},
		{
			name:      "Mean 3D float64",
			operation: compute.OpMean,
			dt:        dtype.Float64,
			values:    []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24},
			dims:      []int64{2, 3, 4},
			tolerance: compute.Tolerance{Abs: 2e-11, Rel: 2e-10},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var in *tensor.Tensor
			if tc.dt == dtype.Float32 {
				v32 := make([]float32, len(tc.values))
				for i, v := range tc.values {
					v32[i] = float32(v)
				}
				in = float32Tensor(t, v32, tc.dims...)
			} else {
				in = floatTensor(t, tc.values, tc.dims...)
			}
			defer in.Close()

			// CPU reference
			cpuOut := makeCPUOutputArg(t, tc.dt) // scalar
			runCPUReference(t, tc.operation, tc.dt, []compute.Argument{makeCPUArgs(t, tc.dt, tc.values, tc.dims...)}, cpuOut)
			cpuResult := readCPUResult(t, tc.dt, cpuOut, 1)

			// GPU kernel
			outGPU := floatTensor(t, []float64{0}, []int64{}...)
			defer outGPU.Close()
			gpuResult := runGPUKernel(t, transferer, tc.operation, tc.dt, []*tensor.Tensor{in}, outGPU)

			assertClose(t, tc.operation, gpuResult, cpuResult, tc.tolerance)
		})
	}
}

func TestGPUKernelMatMulDifferential(t *testing.T) {
	transferer, err := gpu.NewTransferer(context.Background(), testConfigKernels())
	if err != nil {
		t.Fatal(err)
	}

	tests := []struct {
		name      string
		dt        dtype.DType
		aValues   []float64
		aDims     []int64
		bValues   []float64
		bDims     []int64
		tolerance compute.Tolerance
	}{
		{
			name:      "MatMul 2x3 @ 3x2 float64",
			dt:        dtype.Float64,
			aValues:   []float64{1, 2, 3, 4, 5, 6},
			aDims:     []int64{2, 3},
			bValues:   []float64{7, 8, 9, 10, 11, 12},
			bDims:     []int64{3, 2},
			tolerance: compute.Tolerance{Abs: 1e-10, Rel: 1e-9},
		},
		{
			name:      "MatMul 3x2 @ 2x3 float64",
			dt:        dtype.Float64,
			aValues:   []float64{1, 2, 3, 4, 5, 6},
			aDims:     []int64{3, 2},
			bValues:   []float64{7, 8, 9, 10, 11, 12},
			bDims:     []int64{2, 3},
			tolerance: compute.Tolerance{Abs: 1e-10, Rel: 1e-9},
		},
		{
			name:      "MatMul 2x2 @ 2x2 float64",
			dt:        dtype.Float64,
			aValues:   []float64{1, 2, 3, 4},
			aDims:     []int64{2, 2},
			bValues:   []float64{5, 6, 7, 8},
			bDims:     []int64{2, 2},
			tolerance: compute.Tolerance{Abs: 1e-10, Rel: 1e-9},
		},
		{
			name:      "MatMul 2x3 @ 3x2 float32",
			dt:        dtype.Float32,
			aValues:   []float64{1, 2, 3, 4, 5, 6},
			aDims:     []int64{2, 3},
			bValues:   []float64{7, 8, 9, 10, 11, 12},
			bDims:     []int64{3, 2},
			tolerance: compute.Tolerance{Abs: 5e-5, Rel: 5e-5},
		},
		{
			name: "MatMul 4x3 @ 3x5 float64",
			dt:   dtype.Float64,
			aValues: []float64{
				1, 2, 3,
				4, 5, 6,
				7, 8, 9,
				10, 11, 12,
			},
			aDims: []int64{4, 3},
			bValues: []float64{
				1, 2, 3, 4, 5,
				6, 7, 8, 9, 10,
				11, 12, 13, 14, 15,
			},
			bDims:     []int64{3, 5},
			tolerance: compute.Tolerance{Abs: 1e-10, Rel: 1e-9},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var inA, inB *tensor.Tensor
			if tc.dt == dtype.Float32 {
				a32 := make([]float32, len(tc.aValues))
				for i, v := range tc.aValues {
					a32[i] = float32(v)
				}
				b32 := make([]float32, len(tc.bValues))
				for i, v := range tc.bValues {
					b32[i] = float32(v)
				}
				inA = float32Tensor(t, a32, tc.aDims...)
				inB = float32Tensor(t, b32, tc.bDims...)
			} else {
				inA = floatTensor(t, tc.aValues, tc.aDims...)
				inB = floatTensor(t, tc.bValues, tc.bDims...)
			}
			defer inA.Close()
			defer inB.Close()

			// Output shape: aDims[0] x bDims[1]
			outDims := []int64{tc.aDims[0], tc.bDims[1]}
			outNumel := outDims[0] * outDims[1]

			// CPU reference
			cpuOut := makeCPUOutputArg(t, tc.dt, outDims...)
			runCPUReference(t, compute.OpMatMul, tc.dt, []compute.Argument{
				makeCPUArgs(t, tc.dt, tc.aValues, tc.aDims...),
				makeCPUArgs(t, tc.dt, tc.bValues, tc.bDims...),
			}, cpuOut)
			cpuResult := readCPUResult(t, tc.dt, cpuOut, outNumel)

			// GPU kernel
			outGPU := floatTensor(t, make([]float64, outNumel), outDims...)
			defer outGPU.Close()
			gpuResult := runGPUKernel(t, transferer, compute.OpMatMul, tc.dt, []*tensor.Tensor{inA, inB}, outGPU)

			assertClose(t, "MatMul", gpuResult, cpuResult, tc.tolerance)
		})
	}
}
