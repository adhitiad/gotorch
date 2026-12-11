package interop

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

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
	//lint:ignore SA1012 nil context is the behavior under test (must be rejected)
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
