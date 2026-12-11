package interop

import (
	"context"
	"encoding/binary"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// testCPUBackend adalah backend compute referensi untuk tes executor.
// Membaca float32 dari storage, menjalankan operasi, dan menulis hasilnya.
type testCPUBackend struct{}

func (b testCPUBackend) Name() string { return "test-cpu" }
func (b testCPUBackend) Kind() compute.BackendKind {
	return compute.BackendReference
}
func (b testCPUBackend) Supports(spec compute.KernelSpec, invocation compute.Invocation) bool {
	return spec.DType == dtype.Float32
}
func (b testCPUBackend) Execute(ctx context.Context, spec compute.KernelSpec, invocation compute.Invocation) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if len(invocation.Inputs) == 0 || len(invocation.Outputs) == 0 {
		return errs.ErrInvalidArgument
	}

	// Baca input 0.
	in0 := invocation.Inputs[0]
	in0Meta := in0.Metadata
	in0Dims := in0Meta.Shape().Dims()
	in0Numel := 1
	for _, d := range in0Dims {
		in0Numel *= int(d)
	}
	in0Bytes := make([]byte, in0Numel*4)
	if _, err := in0.Storage.ReadAt(in0Bytes, in0.Offset); err != nil {
		return err
	}
	in0Vals := make([]float32, in0Numel)
	for i := 0; i < in0Numel; i++ {
		in0Vals[i] = float32FromBits(binary.LittleEndian.Uint32(in0Bytes[i*4:]))
	}

	// Baca input 1 bila ada.
	var in1Vals []float32
	if len(invocation.Inputs) > 1 && invocation.Inputs[1].Storage != nil {
		in1 := invocation.Inputs[1]
		in1Dims := in1.Metadata.Shape().Dims()
		in1Numel := 1
		for _, d := range in1Dims {
			in1Numel *= int(d)
		}
		in1Bytes := make([]byte, in1Numel*4)
		if _, err := in1.Storage.ReadAt(in1Bytes, in1.Offset); err != nil {
			return err
		}
		in1Vals = make([]float32, in1Numel)
		for i := 0; i < in1Numel; i++ {
			in1Vals[i] = float32FromBits(binary.LittleEndian.Uint32(in1Bytes[i*4:]))
		}
	}

	// Eksekusi operasi.
	out := invocation.Outputs[0]
	outMeta := out.Metadata
	outDims := outMeta.Shape().Dims()
	outNumel := 1
	for _, d := range outDims {
		outNumel *= int(d)
	}
	outVals := make([]float32, outNumel)

	switch spec.Operation {
	case compute.OpAdd:
		for i := 0; i < outNumel; i++ {
			v2 := float32(0)
			if len(in1Vals) > 0 {
				j := i % len(in1Vals)
				v2 = in1Vals[j]
			}
			outVals[i] = in0Vals[i] + v2
		}
	case compute.OpMul:
		for i := 0; i < outNumel; i++ {
			v2 := float32(1)
			if len(in1Vals) > 0 {
				j := i % len(in1Vals)
				v2 = in1Vals[j]
			}
			outVals[i] = in0Vals[i] * v2
		}
	case compute.OpSub:
		for i := 0; i < outNumel; i++ {
			v2 := float32(0)
			if len(in1Vals) > 0 {
				j := i % len(in1Vals)
				v2 = in1Vals[j]
			}
			outVals[i] = in0Vals[i] - v2
		}
	case compute.OpDiv:
		for i := 0; i < outNumel; i++ {
			v2 := float32(1)
			if len(in1Vals) > 0 {
				j := i % len(in1Vals)
				v2 = in1Vals[j]
			}
			if v2 == 0 {
				return errs.ErrInvalidArgument
			}
			outVals[i] = in0Vals[i] / v2
		}
	case compute.OpNeg:
		for i := 0; i < outNumel; i++ {
			outVals[i] = -in0Vals[i]
		}
	case compute.OpExp:
		for i := 0; i < outNumel; i++ {
			outVals[i] = float32(math.Exp(float64(in0Vals[i])))
		}
	case compute.OpLog:
		for i := 0; i < outNumel; i++ {
			outVals[i] = float32(math.Log(float64(in0Vals[i])))
		}
	case compute.OpMatMul:
		if len(invocation.Inputs) < 2 {
			return errs.ErrInvalidArgument
		}
		in1 := invocation.Inputs[1]
		in1Meta := in1.Metadata
		in1Dims := in1Meta.Shape().Dims()
		in1Numel := 1
		for _, d := range in1Dims {
			in1Numel *= int(d)
		}
		in1Bytes := make([]byte, in1Numel*4)
		if _, err := in1.Storage.ReadAt(in1Bytes, in1.Offset); err != nil {
			return err
		}
		in1Vals := make([]float32, in1Numel)
		for i := 0; i < in1Numel; i++ {
			in1Vals[i] = float32FromBits(binary.LittleEndian.Uint32(in1Bytes[i*4:]))
		}
		m, k := int(in0Dims[0]), int(in0Dims[1])
		n := int(in1Dims[1])
		for i := 0; i < m; i++ {
			for j := 0; j < n; j++ {
				sum := float32(0)
				for p := 0; p < k; p++ {
					sum += in0Vals[i*k+p] * in1Vals[p*n+j]
				}
				outVals[i*n+j] = sum
			}
		}
	default:
		return errs.ErrUnsupportedOperation
	}

	// Tulis output.
	outBytes := make([]byte, outNumel*4)
	for i := 0; i < outNumel; i++ {
		binary.LittleEndian.PutUint32(outBytes[i*4:], math.Float32bits(outVals[i]))
	}
	if _, err := out.Storage.WriteAt(outBytes, out.Offset); err != nil {
		return err
	}
	return nil
}

func float32FromBits(b uint32) float32 {
	return math.Float32frombits(b)
}

// newTestONNXModelAdd membuat model ONNX Add sederhana untuk tes.
func newTestONNXModelAdd() *ONNXModel {
	return &ONNXModel{
		IRVersion: 8,
		Opsets:    map[string]int64{"": 13},
		Name:      "test-add",
		Inputs: []ONNXValueInfo{
			{Name: "x", DType: dtype.Float32, Shape: []int64{2, 2}, ShapeKnown: true},
		},
		Outputs: []ONNXValueInfo{
			{Name: "y", DType: dtype.Float32, Shape: []int64{2, 2}, ShapeKnown: true},
		},
		Nodes: []ONNXNode{
			{
				Name:       "add",
				OpType:     "Add",
				Inputs:     []string{"x", "w"},
				Outputs:    []string{"y"},
				Attributes: map[string]ONNXAttribute{},
				GoTorchOp:  compute.OpAdd,
				Status:     StatusExperimental,
			},
		},
		initializers: map[string]*tensor.Tensor{},
		limits:       DefaultONNXLimits(),
	}
}

func TestONNXExecutorAdd(t *testing.T) {
	model := newTestONNXModelAdd()
	w, err := tensor.NewTensor(dtype.Float32, 2, 2)
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	if err := tensor.Write(w, []float32{1, 2, 3, 4}); err != nil {
		t.Fatalf("Write: %v", err)
	}
	model.initializers["w"] = w

	executor, err := NewONNXExecutor(model, testCPUBackend{})
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	defer executor.Close()

	x, err := tensor.NewTensor(dtype.Float32, 2, 2)
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	if err := tensor.Write(x, []float32{10, 20, 30, 40}); err != nil {
		t.Fatalf("Write: %v", err)
	}

	outputs, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"x": x})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	out, ok := outputs["y"]
	if !ok {
		t.Fatal("output y not found")
	}
	vals, err := tensor.Read[float32](out)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	expected := []float32{11, 22, 33, 44}
	for i := range expected {
		if vals[i] != expected[i] {
			t.Fatalf("vals[%d] = %f, want %f", i, vals[i], expected[i])
		}
	}
}

func TestONNXExecutorQuantizeLinear(t *testing.T) {
	model := &ONNXModel{
		IRVersion: 8,
		Opsets:    map[string]int64{"": 13},
		Name:      "qdq-test",
		Inputs: []ONNXValueInfo{
			{Name: "x", DType: dtype.Float32, Shape: []int64{4}, ShapeKnown: true},
		},
		Outputs: []ONNXValueInfo{
			{Name: "y_q", DType: dtype.Int8, Shape: []int64{4}, ShapeKnown: true},
		},
		Nodes: []ONNXNode{
			{
				Name:    "quantize",
				OpType:  "QuantizeLinear",
				Inputs:  []string{"x", "scale", "zero_point"},
				Outputs: []string{"y_q"},
				Attributes: map[string]ONNXAttribute{
					"axis": {Kind: ONNXAttributeInt, Int: 0},
				},
				GoTorchOp: compute.OpMul,
				Status:    StatusExperimental,
			},
		},
		initializers: map[string]*tensor.Tensor{},
		limits:       DefaultONNXLimits(),
	}

	scale, err := tensor.NewTensor(dtype.Float32, 1)
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	if err := tensor.Write(scale, []float32{0.1}); err != nil {
		t.Fatalf("Write scale: %v", err)
	}
	model.initializers["scale"] = scale

	zp, err := tensor.NewTensor(dtype.Int8, 1)
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	if err := tensor.Write(zp, []int8{5}); err != nil {
		t.Fatalf("Write zp: %v", err)
	}
	model.initializers["zero_point"] = zp

	executor, err := NewONNXExecutor(model, testCPUBackend{})
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	defer executor.Close()

	x, err := tensor.NewTensor(dtype.Float32, 4)
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	if err := tensor.Write(x, []float32{0.5, 1.5, 2.5, 3.5}); err != nil {
		t.Fatalf("Write x: %v", err)
	}

	outputs, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"x": x})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	out, ok := outputs["y_q"]
	if !ok {
		t.Fatal("output y_q not found")
	}
	vals, err := tensor.Read[int8](out)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	expected := []int8{10, 20, 30, 40}
	for i := range expected {
		if vals[i] != expected[i] {
			t.Fatalf("vals[%d] = %d, want %d", i, vals[i], expected[i])
		}
	}
}
