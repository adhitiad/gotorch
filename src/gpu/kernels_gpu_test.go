//go:build gotorch_gpu

package gpu_test

import (
	"context"
	"encoding/binary"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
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
	var raw []byte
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
