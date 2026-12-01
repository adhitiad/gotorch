//go:build gotorch_gpu

package gpu_test

import (
	"context"
	"encoding/binary"
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/gpu"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

// testConfigKernels returns a valid GPU test configuration for kernel tests.
func testConfigKernels() gpu.Config {
	config := gpu.DefaultConfig()
	config.Enabled = true
	config.Device = accelerator.Device{Kind: accelerator.DeviceKindGPU, ID: "cuda:0"}
	return config
}

// floatTensor creates a float64 tensor from values and shape.
func floatTensor(t *testing.T, values []float64, dims ...int64) *tensor.Tensor {
	t.Helper()
	tens, err := tensor.From(values, dims...)
	if err != nil {
		t.Fatal(err)
	}
	return tens
}

// float32Tensor creates a float32 tensor from values and shape.
func float32Tensor(t *testing.T, values []float32, dims ...int64) *tensor.Tensor {
	t.Helper()
	tens, err := tensor.From(values, dims...)
	if err != nil {
		t.Fatal(err)
	}
	return tens
}

// readFloat64 returns a copy of tensor values as float64 slice.
func readFloat64(t *testing.T, tens *tensor.Tensor) []float64 {
	t.Helper()
	values, err := tensor.Read[float64](tens)
	if err != nil {
		t.Fatal(err)
	}
	return values
}

// makeCPUArgs creates compute.Arguments from raw float64 values for the reference backend.
func makeCPUArgs(t *testing.T, dt dtype.DType, values []float64, dims ...int64) compute.Argument {
	t.Helper()
	sh, err := shape.New(dims...)
	if err != nil {
		t.Fatal(err)
	}
	meta, err := tensor.NewMetadata(dt, sh)
	if err != nil {
		t.Fatal(err)
	}
	size, err := meta.RequiredBytes()
	if err != nil {
		t.Fatal(err)
	}
	s, err := storage.NewHeapAllocator().Allocate(context.Background(), size)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = s.Release() })

	var raw []byte
	if dt == dtype.Float32 {
		raw = make([]byte, len(values)*4)
		for i, v := range values {
			binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(float32(v)))
		}
	} else {
		raw = make([]byte, len(values)*8)
		for i, v := range values {
			binary.LittleEndian.PutUint64(raw[i*8:], math.Float64bits(v))
		}
	}
	if len(raw) > 0 {
		if n, e := s.WriteAt(raw, 0); e != nil || n != len(raw) {
			t.Fatalf("write fixture: %d %v", n, e)
		}
	}
	return compute.Argument{Metadata: meta, Storage: s}
}

// makeCPUOutputArg creates an output compute.Argument with zeroed storage.
func makeCPUOutputArg(t *testing.T, dt dtype.DType, dims ...int64) compute.Argument {
	t.Helper()
	sh, err := shape.New(dims...)
	if err != nil {
		t.Fatal(err)
	}
	meta, err := tensor.NewMetadata(dt, sh)
	if err != nil {
		t.Fatal(err)
	}
	size, err := meta.RequiredBytes()
	if err != nil {
		t.Fatal(err)
	}
	s, err := storage.NewHeapAllocator().Allocate(context.Background(), size)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = s.Release() })
	return compute.Argument{Metadata: meta, Storage: s}
}

// readCPUResult reads float64 values from a compute.Argument's storage.
func readCPUResult(t *testing.T, dt dtype.DType, arg compute.Argument, n int64) []float64 {
	t.Helper()
	raw := make([]byte, 0)
	if dt == dtype.Float32 {
		raw = make([]byte, int(n*4))
	} else {
		raw = make([]byte, int(n*8))
	}
	if n > 0 {
		if got, err := arg.Storage.ReadAt(raw, 0); err != nil || got != len(raw) {
			t.Fatalf("read fixture: %d %v", got, err)
		}
	}
	out := make([]float64, n)
	if dt == dtype.Float32 {
		for i := int64(0); i < n; i++ {
			out[i] = float64(math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:])))
		}
	} else {
		for i := int64(0); i < n; i++ {
			out[i] = math.Float64frombits(binary.LittleEndian.Uint64(raw[i*8:]))
		}
	}
	return out
}

// runCPUReference executes the operation on the Pure Go CPU reference backend.
func runCPUReference(t *testing.T, operation string, dt dtype.DType, inputArgs []compute.Argument, outputArg compute.Argument) {
	t.Helper()
	backend := compute.NewReferenceCPUBackend()
	spec := compute.KernelSpec{
		Operation: operation,
		DType:     dt,
		Layout:    tensor.LayoutContiguous,
	}
	call := compute.Invocation{
		Inputs:  inputArgs,
		Outputs: []compute.Argument{outputArg},
	}
	err := compute.Run(context.Background(), backend, spec, call)
	if err != nil {
		t.Fatalf("CPU reference %s failed: %v", operation, err)
	}
}

// runGPUKernel executes the operation on the GPU reference kernel set and returns decoded result.
func runGPUKernel(t *testing.T, transferer *gpu.Transferer, operation string, dt dtype.DType, inputs []*tensor.Tensor, output *tensor.Tensor) []float64 {
	t.Helper()
	kernels := gpu.NewKernelSet()

	// Transfer inputs to device as raw element bytes (no serialization header)
	deviceInputs := make([]*gpu.DeviceTensor, len(inputs))
	defer func() {
		for _, d := range deviceInputs {
			if d != nil {
				_ = d.Close()
			}
		}
	}()

	for i, in := range inputs {
		// Get raw element bytes from tensor by reading values and encoding
		inMeta, err := in.Metadata()
		if err != nil {
			t.Fatalf("input %d Metadata failed: %v", i, err)
		}
		requiredBytes, err := inMeta.RequiredBytes()
		if err != nil {
			t.Fatalf("input %d RequiredBytes failed: %v", i, err)
		}
		_ = requiredBytes

		// Use tensor.Read to get values, then encode as raw bytes
		var rawBytes []byte
		if dt == dtype.Float32 {
			values, err := tensor.Read[float32](in)
			if err != nil {
				t.Fatalf("input %d Read failed: %v", i, err)
			}
			rawBytes = make([]byte, len(values)*4)
			for j, v := range values {
				binary.LittleEndian.PutUint32(rawBytes[j*4:], math.Float32bits(v))
			}
		} else {
			values, err := tensor.Read[float64](in)
			if err != nil {
				t.Fatalf("input %d Read failed: %v", i, err)
			}
			rawBytes = make([]byte, len(values)*8)
			for j, v := range values {
				binary.LittleEndian.PutUint64(rawBytes[j*8:], math.Float64bits(v))
			}
		}

		buf, receipt, err := transferer.WriteDeviceBuffer(context.Background(), dt, rawBytes)
		if err != nil {
			t.Fatalf("WriteDeviceBuffer input %d failed: %v", i, err)
		}
		if receipt.FallbackUsed {
			t.Fatalf("input %d used fallback unexpectedly", i)
		}
		deviceInputs[i] = buf
	}

	// Create output buffer on device with raw element bytes (no serialization header)
	outMeta, err := output.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	numel, err := outMeta.Numel()
	if err != nil {
		t.Fatal(err)
	}
	outBuf, _, err := transferer.AllocateDeviceBuffer(context.Background(), dt, numel)
	if err != nil {
		t.Fatalf("AllocateDeviceBuffer failed: %v", err)
	}
	defer outBuf.Close()

	// Get shapes
	inShapes := make([]shape.Shape, len(inputs))
	for i, in := range inputs {
		meta, err := in.Metadata()
		if err != nil {
			t.Fatal(err)
		}
		inShapes[i] = meta.Shape()
	}
	outShape := outMeta.Shape()

	// Execute kernel
	switch operation {
	case compute.OpAdd, compute.OpSub, compute.OpMul, compute.OpDiv, compute.OpNeg, compute.OpExp, compute.OpLog, compute.OpReLU:
		var second *gpu.DeviceTensor
		var secondShape shape.Shape
		if len(deviceInputs) > 1 {
			second = deviceInputs[1]
			secondShape = inShapes[1]
		}
		err = kernels.Elementwise(context.Background(), operation, dt, deviceInputs[0], inShapes[0], second, secondShape, outBuf, outShape)
	case compute.OpSum, compute.OpMean:
		err = kernels.Reduce(context.Background(), operation, dt, deviceInputs[0], inShapes[0], outBuf, outShape)
	case compute.OpMatMul:
		err = kernels.MatMul(context.Background(), dt, deviceInputs[0], inShapes[0], deviceInputs[1], inShapes[1], outBuf, outShape)
	default:
		t.Fatalf("unsupported operation for GPU test: %s", operation)
	}
	if err != nil {
		t.Fatalf("GPU kernel %s failed: %v", operation, err)
	}

	// Read raw result bytes from device buffer
	resultBytes, err := outBuf.SnapshotBytes(context.Background())
	if err != nil {
		t.Fatalf("SnapshotBytes failed: %v", err)
	}

	// Decode raw bytes to float64 slice
	return decodeRawBytes(t, dt, resultBytes, numel)
}

// assertClose compares two float64 slices within tolerance.
func assertClose(t *testing.T, operation string, got, want []float64, tol compute.Tolerance) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: length mismatch got=%d want=%d", operation, len(got), len(want))
	}
	for i := range got {
		if !tol.Close(got[i], want[i]) {
			t.Errorf("%s[%d]: got=%v want=%v (abs=%v rel=%v)", operation, i, got[i], want[i], tol.Abs, tol.Rel)
		}
	}
}

// decodeRawBytes decodes raw element bytes (no serialization header) to float64 slice.
func decodeRawBytes(t *testing.T, dt dtype.DType, data []byte, n int64) []float64 {
	t.Helper()
	out := make([]float64, n)
	if dt == dtype.Float32 {
		for i := int64(0); i < n; i++ {
			out[i] = float64(math.Float32frombits(binary.LittleEndian.Uint32(data[i*4:])))
		}
	} else {
		for i := int64(0); i < n; i++ {
			out[i] = math.Float64frombits(binary.LittleEndian.Uint64(data[i*8:]))
		}
	}
	return out
}

func TestGPUKernelElementwiseDifferential(t *testing.T) {
	transferer, err := gpu.NewTransferer(context.Background(), testConfigKernels())
	if err != nil {
		t.Fatal(err)
	}

	tests := []struct {
		name       string
		operation  string
		dt         dtype.DType
		valuesA    []float64
		valuesB    []float64
		dims       []int64
		tolerance  compute.Tolerance
	}{
		{
			name:       "Add float64",
			operation:  compute.OpAdd,
			dt:         dtype.Float64,
			valuesA:    []float64{1, 2, 3, 4, 5, 6},
			valuesB:    []float64{10, 20, 30, 40, 50, 60},
			dims:       []int64{2, 3},
			tolerance:  compute.Tolerance{Abs: 1e-12, Rel: 1e-10},
		},
		{
			name:       "Sub float64",
			operation:  compute.OpSub,
			dt:         dtype.Float64,
			valuesA:    []float64{10, 20, 30, 40, 50, 60},
			valuesB:    []float64{1, 2, 3, 4, 5, 6},
			dims:       []int64{2, 3},
			tolerance:  compute.Tolerance{Abs: 1e-12, Rel: 1e-10},
		},
		{
			name:       "Mul float64",
			operation:  compute.OpMul,
			dt:         dtype.Float64,
			valuesA:    []float64{1, 2, 3, 4, 5, 6},
			valuesB:    []float64{2, 3, 4, 5, 6, 7},
			dims:       []int64{2, 3},
			tolerance:  compute.Tolerance{Abs: 1e-12, Rel: 1e-10},
		},
		{
			name:       "Div float64",
			operation:  compute.OpDiv,
			dt:         dtype.Float64,
			valuesA:    []float64{10, 20, 30, 40, 50, 60},
			valuesB:    []float64{2, 4, 5, 8, 10, 12},
			dims:       []int64{2, 3},
			tolerance:  compute.Tolerance{Abs: 1e-12, Rel: 1e-10},
		},
		{
			name:       "Add float32",
			operation:  compute.OpAdd,
			dt:         dtype.Float32,
			valuesA:    []float64{1, 2, 3, 4, 5, 6},
			valuesB:    []float64{10, 20, 30, 40, 50, 60},
			dims:       []int64{2, 3},
			tolerance:  compute.Tolerance{Abs: 1e-6, Rel: 1e-5},
		},
		{
			name:       "Neg float64",
			operation:  compute.OpNeg,
			dt:         dtype.Float64,
			valuesA:    []float64{1, -2, 3, -4, 5, -6},
			valuesB:    nil,
			dims:       []int64{2, 3},
			tolerance:  compute.Tolerance{Abs: 1e-12, Rel: 1e-10},
		},
		{
			name:       "Exp float64",
			operation:  compute.OpExp,
			dt:         dtype.Float64,
			valuesA:    []float64{0, 0.5, 1, 1.5, 2, 2.5},
			valuesB:    nil,
			dims:       []int64{2, 3},
			tolerance:  compute.Tolerance{Abs: 2e-12, Rel: 2e-10},
		},
		{
			name:       "Log float64",
			operation:  compute.OpLog,
			dt:         dtype.Float64,
			valuesA:    []float64{1, math.E, math.E * math.E, 0.5, 2, 10},
			valuesB:    nil,
			dims:       []int64{2, 3},
			tolerance:  compute.Tolerance{Abs: 2e-12, Rel: 2e-10},
		},
		{
			name:       "ReLU float64",
			operation:  compute.OpReLU,
			dt:         dtype.Float64,
			valuesA:    []float64{-3, -1, 0, 1, 2, 3},
			valuesB:    nil,
			dims:       []int64{2, 3},
			tolerance:  compute.Tolerance{Abs: 1e-12, Rel: 1e-10},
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
		name       string
		operation  string
		dt         dtype.DType
		values     []float64
		dims       []int64
		tolerance  compute.Tolerance
	}{
		{
			name:       "Sum float64",
			operation:  compute.OpSum,
			dt:         dtype.Float64,
			values:     []float64{1, 2, 3, 4, 5, 6},
			dims:       []int64{2, 3},
			tolerance:  compute.Tolerance{Abs: 2e-11, Rel: 2e-10},
		},
		{
			name:       "Mean float64",
			operation:  compute.OpMean,
			dt:         dtype.Float64,
			values:     []float64{1, 2, 3, 4, 5, 6},
			dims:       []int64{2, 3},
			tolerance:  compute.Tolerance{Abs: 2e-11, Rel: 2e-10},
		},
		{
			name:       "Sum float32",
			operation:  compute.OpSum,
			dt:         dtype.Float32,
			values:     []float64{1, 2, 3, 4, 5, 6},
			dims:       []int64{2, 3},
			tolerance:  compute.Tolerance{Abs: 2e-5, Rel: 2e-5},
		},
		{
			name:       "Mean float32",
			operation:  compute.OpMean,
			dt:         dtype.Float32,
			values:     []float64{1, 2, 3, 4, 5, 6},
			dims:       []int64{2, 3},
			tolerance:  compute.Tolerance{Abs: 2e-5, Rel: 2e-5},
		},
		{
			name:       "Sum 1D float64",
			operation:  compute.OpSum,
			dt:         dtype.Float64,
			values:     []float64{10, 20, 30, 40, 50},
			dims:       []int64{5},
			tolerance:  compute.Tolerance{Abs: 2e-11, Rel: 2e-10},
		},
		{
			name:       "Mean 3D float64",
			operation:  compute.OpMean,
			dt:         dtype.Float64,
			values:     []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24},
			dims:       []int64{2, 3, 4},
			tolerance:  compute.Tolerance{Abs: 2e-11, Rel: 2e-10},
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
		name       string
		dt         dtype.DType
		aValues    []float64
		aDims      []int64
		bValues    []float64
		bDims      []int64
		tolerance  compute.Tolerance
	}{
		{
			name:       "MatMul 2x3 @ 3x2 float64",
			dt:         dtype.Float64,
			aValues:    []float64{1, 2, 3, 4, 5, 6},
			aDims:      []int64{2, 3},
			bValues:    []float64{7, 8, 9, 10, 11, 12},
			bDims:      []int64{3, 2},
			tolerance:  compute.Tolerance{Abs: 1e-10, Rel: 1e-9},
		},
		{
			name:       "MatMul 3x2 @ 2x3 float64",
			dt:         dtype.Float64,
			aValues:    []float64{1, 2, 3, 4, 5, 6},
			aDims:      []int64{3, 2},
			bValues:    []float64{7, 8, 9, 10, 11, 12},
			bDims:      []int64{2, 3},
			tolerance:  compute.Tolerance{Abs: 1e-10, Rel: 1e-9},
		},
		{
			name:       "MatMul 2x2 @ 2x2 float64",
			dt:         dtype.Float64,
			aValues:    []float64{1, 2, 3, 4},
			aDims:      []int64{2, 2},
			bValues:    []float64{5, 6, 7, 8},
			bDims:      []int64{2, 2},
			tolerance:  compute.Tolerance{Abs: 1e-10, Rel: 1e-9},
		},
		{
			name:       "MatMul 2x3 @ 3x2 float32",
			dt:         dtype.Float32,
			aValues:    []float64{1, 2, 3, 4, 5, 6},
			aDims:      []int64{2, 3},
			bValues:    []float64{7, 8, 9, 10, 11, 12},
			bDims:      []int64{3, 2},
			tolerance:  compute.Tolerance{Abs: 5e-5, Rel: 5e-5},
		},
		{
			name:       "MatMul 4x3 @ 3x5 float64",
			dt:         dtype.Float64,
			aValues:    []float64{
				1, 2, 3,
				4, 5, 6,
				7, 8, 9,
				10, 11, 12,
			},
			aDims:      []int64{4, 3},
			bValues:    []float64{
				1, 2, 3, 4, 5,
				6, 7, 8, 9, 10,
				11, 12, 13, 14, 15,
			},
			bDims:      []int64{3, 5},
			tolerance:  compute.Tolerance{Abs: 1e-10, Rel: 1e-9},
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

func TestGPUKernelRejectsUnsupportedDType(t *testing.T) {
	transferer, err := gpu.NewTransferer(context.Background(), testConfigKernels())
	if err != nil {
		t.Fatal(err)
	}

	kernels := gpu.NewKernelSet()
	inA := floatTensor(t, []float64{1, 2}, 2)
	defer inA.Close()
	inB := floatTensor(t, []float64{3, 4}, 2)
	defer inB.Close()
	out := floatTensor(t, []float64{0, 0}, 2)
	defer out.Close()

	// Transfer to device
	bufA, _, err := transferer.ToDevice(context.Background(), inA)
	if err != nil {
		t.Fatal(err)
	}
	defer bufA.Close()
	bufB, _, err := transferer.ToDevice(context.Background(), inB)
	if err != nil {
		t.Fatal(err)
	}
	defer bufB.Close()
	bufOut, _, err := transferer.ToDevice(context.Background(), out)
	if err != nil {
		t.Fatal(err)
	}
	defer bufOut.Close()

	// Int32 should be rejected
	shape2, err := shape.New(2)
	if err != nil {
		t.Fatal(err)
	}
	err = kernels.Elementwise(context.Background(), compute.OpAdd, dtype.Int32, bufA, shape2, bufB, shape2, bufOut, shape2)
	if !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("expected ErrUnsupportedDType, got %v", err)
	}
}

func TestGPUKernelRejectsInvalidShapes(t *testing.T) {
	transferer, err := gpu.NewTransferer(context.Background(), testConfigKernels())
	if err != nil {
		t.Fatal(err)
	}

	kernels := gpu.NewKernelSet()
	inA := floatTensor(t, []float64{1, 2, 3}, 3)
	defer inA.Close()
	inB := floatTensor(t, []float64{4, 5}, 2) // wrong shape
	defer inB.Close()
	out := floatTensor(t, []float64{0, 0, 0}, 3)
	defer out.Close()

	bufA, _, err := transferer.ToDevice(context.Background(), inA)
	if err != nil {
		t.Fatal(err)
	}
	defer bufA.Close()
	bufB, _, err := transferer.ToDevice(context.Background(), inB)
	if err != nil {
		t.Fatal(err)
	}
	defer bufB.Close()
	bufOut, _, err := transferer.ToDevice(context.Background(), out)
	if err != nil {
		t.Fatal(err)
	}
	defer bufOut.Close()

	// Shape mismatch should be rejected
	shape3, err := shape.New(3)
	if err != nil {
		t.Fatal(err)
	}
	shape2b, err := shape.New(2)
	if err != nil {
		t.Fatal(err)
	}
	err = kernels.Elementwise(context.Background(), compute.OpAdd, dtype.Float64, bufA, shape3, bufB, shape2b, bufOut, shape3)
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument, got %v", err)
	}

	// Reduction output must be scalar
	outNonScalar := floatTensor(t, []float64{0, 0}, 2)
	defer outNonScalar.Close()
	bufOutNS, _, err := transferer.ToDevice(context.Background(), outNonScalar)
	if err != nil {
		t.Fatal(err)
	}
	defer bufOutNS.Close()
	shape3b, err := shape.New(3)
	if err != nil {
		t.Fatal(err)
	}
	shape2c, err := shape.New(2)
	if err != nil {
		t.Fatal(err)
	}
	err = kernels.Reduce(context.Background(), compute.OpSum, dtype.Float64, bufA, shape3b, bufOutNS, shape2c)
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument for non-scalar reduction output, got %v", err)
	}

	// MatMul rank check
	shape3c, err := shape.New(3)
	if err != nil {
		t.Fatal(err)
	}
	shape2d, err := shape.New(2)
	if err != nil {
		t.Fatal(err)
	}
	err = kernels.MatMul(context.Background(), dtype.Float64, bufA, shape3c, bufB, shape2d, bufOutNS, shape2d)
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument for rank mismatch, got %v", err)
	}
}

func TestGPUKernelHandlesContextCancellation(t *testing.T) {
	transferer, err := gpu.NewTransferer(context.Background(), testConfigKernels())
	if err != nil {
		t.Fatal(err)
	}

	kernels := gpu.NewKernelSet()
	inA := floatTensor(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	defer inA.Close()
	inB := floatTensor(t, []float64{10, 20, 30, 40, 50, 60}, 2, 3)
	defer inB.Close()
	out := floatTensor(t, make([]float64, 6), 2, 3)
	defer out.Close()

	bufA, _, err := transferer.ToDevice(context.Background(), inA)
	if err != nil {
		t.Fatal(err)
	}
	defer bufA.Close()
	bufB, _, err := transferer.ToDevice(context.Background(), inB)
	if err != nil {
		t.Fatal(err)
	}
	defer bufB.Close()
	bufOut, _, err := transferer.ToDevice(context.Background(), out)
	if err != nil {
		t.Fatal(err)
	}
	defer bufOut.Close()

	ctx, cancel := context.WithCancel(context.Background())
	cancel() // cancel immediately
	shape23, err := shape.New(2, 3)
	if err != nil {
		t.Fatal(err)
	}
	err = kernels.Elementwise(ctx, compute.OpAdd, dtype.Float64, bufA, shape23, bufB, shape23, bufOut, shape23)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", err)
	}
}