package interop

import (
	"context"
	"encoding/binary"
	"errors"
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

func TestONNXExecutorDequantizeLinear(t *testing.T) {
	model := &ONNXModel{
		IRVersion: 8,
		Opsets:    map[string]int64{"": 13},
		Name:      "dq-test",
		Inputs: []ONNXValueInfo{
			{Name: "x_q", DType: dtype.Int8, Shape: []int64{4}, ShapeKnown: true},
		},
		Outputs: []ONNXValueInfo{
			{Name: "y_f", DType: dtype.Float32, Shape: []int64{4}, ShapeKnown: true},
		},
		Nodes: []ONNXNode{
			{
				Name:    "dequantize",
				OpType:  "DequantizeLinear",
				Inputs:  []string{"x_q", "scale", "zero_point"},
				Outputs: []string{"y_f"},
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

	xq, err := tensor.NewTensor(dtype.Int8, 4)
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	if err := tensor.Write(xq, []int8{10, 20, 30, 40}); err != nil {
		t.Fatalf("Write x_q: %v", err)
	}

	outputs, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"x_q": xq})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	out, ok := outputs["y_f"]
	if !ok {
		t.Fatal("output y_f not found")
	}
	vals, err := tensor.Read[float32](out)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	expected := []float32{0.5, 1.5, 2.5, 3.5}
	for i := range expected {
		if math.Abs(float64(vals[i]-expected[i])) > 1e-6 {
			t.Fatalf("vals[%d] = %f, want %f", i, vals[i], expected[i])
		}
	}
}

func TestONNXExecutorQDQRoundTrip(t *testing.T) {
	model := &ONNXModel{
		IRVersion: 8,
		Opsets:    map[string]int64{"": 13},
		Name:      "qdq-roundtrip",
		Inputs: []ONNXValueInfo{
			{Name: "x", DType: dtype.Float32, Shape: []int64{4}, ShapeKnown: true},
		},
		Outputs: []ONNXValueInfo{
			{Name: "y_f", DType: dtype.Float32, Shape: []int64{4}, ShapeKnown: true},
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
			{
				Name:    "dequantize",
				OpType:  "DequantizeLinear",
				Inputs:  []string{"y_q", "scale", "zero_point"},
				Outputs: []string{"y_f"},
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
	if err := tensor.Write(scale, []float32{0.01}); err != nil {
		t.Fatalf("Write scale: %v", err)
	}
	model.initializers["scale"] = scale

	zp, err := tensor.NewTensor(dtype.Int8, 1)
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	if err := tensor.Write(zp, []int8{0}); err != nil {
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
	if err := tensor.Write(x, []float32{0.05, 0.15, 0.25, 0.35}); err != nil {
		t.Fatalf("Write x: %v", err)
	}

	outputs, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"x": x})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	out, ok := outputs["y_f"]
	if !ok {
		t.Fatal("output y_f not found")
	}
	vals, err := tensor.Read[float32](out)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	expected := []float32{0.05, 0.15, 0.25, 0.35}
	for i := range expected {
		if math.Abs(float64(vals[i]-expected[i])) > 1e-6 {
			t.Fatalf("vals[%d] = %f, want %f", i, vals[i], expected[i])
		}
	}
}

func TestONNXExecutorRejectsNilContext(t *testing.T) {
	model := newTestONNXModelAdd()
	executor, err := NewONNXExecutor(model, testCPUBackend{})
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	defer executor.Close()
	if _, err := executor.Run(nil, nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil context: got %v, want ErrInvalidArgument", err)
	}
}

func TestONNXExecutorRejectsMissingInput(t *testing.T) {
	model := newTestONNXModelAdd()
	executor, err := NewONNXExecutor(model, testCPUBackend{})
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	defer executor.Close()
	if _, err := executor.Run(context.Background(), nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("missing input: got %v, want ErrInvalidArgument", err)
	}
}

func TestNewONNXExecutorRejects(t *testing.T) {
	if _, err := NewONNXExecutor(nil, testCPUBackend{}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil model: got %v, want ErrInvalidArgument", err)
	}
	if _, err := NewONNXExecutor(newTestONNXModelAdd(), nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil backend: got %v, want ErrInvalidArgument", err)
	}
}

func TestONNXExecutorQuantizeLinearSaturation(t *testing.T) {
	// Uji saturasi int8: nilai yang melebihi 127 harus dipotong.
	model := &ONNXModel{
		IRVersion: 8,
		Opsets:    map[string]int64{"": 13},
		Name:      "qdq-sat",
		Inputs: []ONNXValueInfo{
			{Name: "x", DType: dtype.Float32, Shape: []int64{2}, ShapeKnown: true},
		},
		Outputs: []ONNXValueInfo{
			{Name: "y_q", DType: dtype.Int8, Shape: []int64{2}, ShapeKnown: true},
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
	if err := tensor.Write(scale, []float32{1.0}); err != nil {
		t.Fatalf("Write scale: %v", err)
	}
	model.initializers["scale"] = scale

	zp, err := tensor.NewTensor(dtype.Int8, 1)
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	if err := tensor.Write(zp, []int8{0}); err != nil {
		t.Fatalf("Write zp: %v", err)
	}
	model.initializers["zero_point"] = zp

	executor, err := NewONNXExecutor(model, testCPUBackend{})
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	defer executor.Close()

	x, err := tensor.NewTensor(dtype.Float32, 2)
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	// 200.0 * 1.0 = 200 -> saturate to 127; -200.0 -> saturate to -128
	if err := tensor.Write(x, []float32{200.0, -200.0}); err != nil {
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
	if vals[0] != 127 {
		t.Fatalf("saturation high: vals[0] = %d, want 127", vals[0])
	}
	if vals[1] != -128 {
		t.Fatalf("saturation low: vals[1] = %d, want -128", vals[1])
	}
}

func TestONNXExecutorQuantizeLinearAxisOutOfRange(t *testing.T) {
	// Skala per-channel dengan 2 elemen pada input 1-D tanpa atribut axis:
	// axis default adalah 1, yang di luar rentang rank 1. Executor harus
	// menolak dengan error, bukan panic index.
	model := &ONNXModel{
		IRVersion: 8,
		Opsets:    map[string]int64{"": 13},
		Name:      "qdq-axis",
		Inputs: []ONNXValueInfo{
			{Name: "x", DType: dtype.Float32, Shape: []int64{4}, ShapeKnown: true},
		},
		Outputs: []ONNXValueInfo{
			{Name: "y_q", DType: dtype.Int8, Shape: []int64{4}, ShapeKnown: true},
		},
		Nodes: []ONNXNode{
			{
				Name:       "quantize",
				OpType:     "QuantizeLinear",
				Inputs:     []string{"x", "scale"},
				Outputs:    []string{"y_q"},
				Attributes: map[string]ONNXAttribute{},
				GoTorchOp:  compute.OpMul,
				Status:     StatusExperimental,
			},
		},
		initializers: map[string]*tensor.Tensor{},
		limits:       DefaultONNXLimits(),
	}
	scale, err := tensor.NewTensor(dtype.Float32, 2)
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	if err := tensor.Write(scale, []float32{0.1, 0.2}); err != nil {
		t.Fatalf("Write scale: %v", err)
	}
	model.initializers["scale"] = scale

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
	if _, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"x": x}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("axis out of range: got %v, want ErrInvalidArgument", err)
	}
}

func TestONNXExecutorQuantizeLinearEmptyScale(t *testing.T) {
	model := &ONNXModel{
		IRVersion: 8,
		Opsets:    map[string]int64{"": 13},
		Name:      "qdq-empty-scale",
		Inputs: []ONNXValueInfo{
			{Name: "x", DType: dtype.Float32, Shape: []int64{2}, ShapeKnown: true},
		},
		Outputs: []ONNXValueInfo{
			{Name: "y_q", DType: dtype.Int8, Shape: []int64{2}, ShapeKnown: true},
		},
		Nodes: []ONNXNode{
			{
				Name:       "quantize",
				OpType:     "QuantizeLinear",
				Inputs:     []string{"x", "scale"},
				Outputs:    []string{"y_q"},
				Attributes: map[string]ONNXAttribute{},
				GoTorchOp:  compute.OpMul,
				Status:     StatusExperimental,
			},
		},
		initializers: map[string]*tensor.Tensor{},
		limits:       DefaultONNXLimits(),
	}
	scale, err := tensor.NewTensor(dtype.Float32, 0)
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	model.initializers["scale"] = scale

	executor, err := NewONNXExecutor(model, testCPUBackend{})
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	defer executor.Close()
	x, err := tensor.NewTensor(dtype.Float32, 2)
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	if err := tensor.Write(x, []float32{1, 2}); err != nil {
		t.Fatalf("Write x: %v", err)
	}
	if _, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"x": x}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("empty scale: got %v, want ErrInvalidArgument", err)
	}
}

func TestNewONNXExecutorRejectsDynamicShape(t *testing.T) {
	model := newTestONNXModelAdd()
	model.Inputs[0].Shape[0] = -1
	if _, err := NewONNXExecutor(model, testCPUBackend{}); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("dynamic shape declaration: got %v, want ErrUnsupportedOperation", err)
	}
}

func TestONNXExecutorRejectsControlFlow(t *testing.T) {
	for _, op := range []string{"If", "Loop", "Scan"} {
		model := &ONNXModel{
			IRVersion: 8,
			Opsets:    map[string]int64{"": 13},
			Name:      "cf-test",
			Inputs: []ONNXValueInfo{
				{Name: "x", DType: dtype.Float32, Shape: []int64{2}, ShapeKnown: true},
			},
			Outputs: []ONNXValueInfo{
				{Name: "y", DType: dtype.Float32, Shape: []int64{2}, ShapeKnown: true},
			},
			Nodes: []ONNXNode{
				{
					Name:       "cf",
					OpType:     op,
					Inputs:     []string{"x"},
					Outputs:    []string{"y"},
					Attributes: map[string]ONNXAttribute{},
					Status:     StatusExperimental,
				},
			},
			initializers: map[string]*tensor.Tensor{},
			limits:       DefaultONNXLimits(),
		}
		executor, err := NewONNXExecutor(model, testCPUBackend{})
		if err != nil {
			t.Fatalf("NewONNXExecutor %s: %v", op, err)
		}
		x, err := tensor.NewTensor(dtype.Float32, 2)
		if err != nil {
			t.Fatalf("NewTensor: %v", err)
		}
		if err := tensor.Write(x, []float32{1, 2}); err != nil {
			t.Fatalf("Write x: %v", err)
		}
		if _, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"x": x}); !errors.Is(err, errs.ErrUnsupportedOperation) {
			t.Fatalf("control flow %s: got %v, want ErrUnsupportedOperation", op, err)
		}
		_ = executor.Close()
		_ = x.Close()
	}
}

// TestONNXExecutorComputeOpsParity menjalankan seluruh operator float yang
// dipromosikan registry eksekusi (kernel compute) melalui ONNXExecutor
// dengan backend referensi Pure Go dan membandingkannya dengan nilai
// referensi yang dihitung manual dalam tes. Ini adalah bukti paritas
// untuk butir Definition of Done T14.7 ("every promoted operation").
func TestONNXExecutorComputeOpsParity(t *testing.T) {
	cases := []struct {
		name    string
		op      string
		x       []float32
		xDims   []int64
		w       []float32
		wDims   []int64
		outDims []int64
		want    []float32
	}{
		{"Neg", "Neg", []float32{1, -2, 3}, []int64{3}, nil, nil, []int64{3}, []float32{-1, 2, -3}},
		{"Exp", "Exp", []float32{0, 1, -1}, []int64{3}, nil, nil, []int64{3}, []float32{1, math.E, 1 / math.E}},
		{"Log", "Log", []float32{1, math.E, 2.718281828}, []int64{3}, nil, nil, []int64{3}, []float32{0, 1, 1}},
		{"Sigmoid", "Sigmoid", []float32{0, 2, -2}, []int64{3}, nil, nil, []int64{3}, []float32{0.5, 0.8807970779778823, 0.11920292202211755}},
		{"Tanh", "Tanh", []float32{0, 1, -1}, []int64{3}, nil, nil, []int64{3}, []float32{0, 0.7615941559557649, -0.7615941559557649}},
		{"Sub", "Sub", []float32{5, 3}, []int64{2}, []float32{1, 4}, []int64{2}, []int64{2}, []float32{4, -1}},
		{"Div", "Div", []float32{8, 9}, []int64{2}, []float32{2, 3}, []int64{2}, []int64{2}, []float32{4, 3}},
		{"MatMul", "MatMul", []float32{1, 2, 3, 4, 5, 6}, []int64{2, 3}, []float32{7, 8, 9, 10, 11, 12}, []int64{3, 2}, []int64{2, 2}, []float32{58, 64, 139, 154}},
		{"MatMulBatched", "MatMul", []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, []int64{2, 2, 3}, []float32{7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18}, []int64{2, 3, 2}, []int64{2, 2, 2}, []float32{58, 64, 139, 154, 364, 388, 499, 532}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			nodeInputs := []string{"x"}
			inits := map[string]*tensor.Tensor{}
			if tc.w != nil {
				nodeInputs = append(nodeInputs, "w")
				w, err := tensor.From(tc.w, tc.wDims...)
				if err != nil {
					t.Fatalf("tensor.From w: %v", err)
				}
				defer w.Close()
				inits["w"] = w
			}
			model := &ONNXModel{
				IRVersion: 8,
				Opsets:    map[string]int64{"": 13},
				Name:      "parity-" + tc.name,
				Inputs: []ONNXValueInfo{
					{Name: "x", DType: dtype.Float32, Shape: tc.xDims, ShapeKnown: true},
				},
				Outputs: []ONNXValueInfo{
					{Name: "y", DType: dtype.Float32, Shape: tc.outDims, ShapeKnown: true},
				},
				Nodes: []ONNXNode{
					{
						Name:       "n",
						OpType:     tc.op,
						Inputs:     nodeInputs,
						Outputs:    []string{"y"},
						Attributes: map[string]ONNXAttribute{},
						Status:     StatusExperimental,
					},
				},
				initializers: inits,
				limits:       DefaultONNXLimits(),
			}
			executor, err := NewONNXExecutor(model, compute.NewReferenceCPUBackend())
			if err != nil {
				t.Fatalf("NewONNXExecutor: %v", err)
			}
			defer executor.Close()
			x, err := tensor.From(tc.x, tc.xDims...)
			if err != nil {
				t.Fatalf("tensor.From x: %v", err)
			}
			defer x.Close()
			outputs, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"x": x})
			if err != nil {
				t.Fatalf("Run %s: %v", tc.op, err)
			}
			got, err := tensor.Read[float32](outputs["y"])
			if err != nil {
				t.Fatalf("Read y: %v", err)
			}
			if len(got) != len(tc.want) {
				t.Fatalf("%s: got %d values, want %d", tc.op, len(got), len(tc.want))
			}
			for i := range tc.want {
				if math.Abs(float64(got[i]-tc.want[i])) > 1e-5 {
					t.Fatalf("%s[%d] = %v, want %v (tol 1e-5)", tc.op, i, got[i], tc.want[i])
				}
			}
		})
	}
}
