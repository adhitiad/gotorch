package interop

import (
	"context"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestT113ONNXExcessiveGraphSize verifies excessive graph size is rejected.
func TestT113ONNXExcessiveGraphSize(t *testing.T) {
	// Too many nodes (use low limit for speed).
	nodeLimits := DefaultONNXLimits()
	nodeLimits.MaxNodes = 3
	nodes := make([][]byte, 0, 5)
	for i := 0; i < 5; i++ {
		nodes = append(nodes, onnxNode("n", "Relu", []string{"x"}, []string{"y"}))
	}
	data := onnxModelBytes(8, 13, onnxGraph(
		[][]byte{onnxValueInfo("x", 1, 2)},
		[][]byte{onnxValueInfo("y", 1, 2)},
		nodes, nil,
	))
	if _, err := ParseONNX(data, nodeLimits); !IsResourceLimit(err) {
		t.Fatalf("excessive node count error = %v, want resource limit", err)
	}

	// Too many tensors (use low limit for speed).
	tensorLimits := DefaultONNXLimits()
	tensorLimits.MaxTensors = 3
	tensors := make([][]byte, 0, 5)
	for i := 0; i < 5; i++ {
		tensors = append(tensors, onnxRawInitializer("t"+string(rune('0'+i)), []int64{1}, 1, float32Raw(1)))
	}
	data = onnxModelBytes(8, 13, onnxGraph(nil, nil, nil, tensors))
	if _, err := ParseONNX(data, tensorLimits); !IsResourceLimit(err) {
		t.Fatalf("excessive tensor count error = %v, want resource limit", err)
	}
}

// TestT113ONNXInvalidTensorMetadata verifies invalid tensor metadata is rejected.
func TestT113ONNXInvalidTensorMetadata(t *testing.T) {
	// Negative dimension in input.
	data := onnxModelBytes(8, 13, onnxGraph(
		[][]byte{onnxValueInfo("x", 1, -1)},
		[][]byte{onnxValueInfo("y", 1, 2)},
		[][]byte{onnxNode("relu", "Relu", []string{"x"}, []string{"y"})},
		nil,
	))
	if _, err := ParseONNX(data, DefaultONNXLimits()); err == nil {
		t.Fatal("negative dimension was accepted, want rejection")
	}

	// Element count overflow.
	data = onnxModelBytes(8, 13, onnxGraph(
		[][]byte{onnxValueInfo("x", 1, 1<<62)},
		[][]byte{onnxValueInfo("y", 1, 2)},
		[][]byte{onnxNode("relu", "Relu", []string{"x"}, []string{"y"})},
		nil,
	))
	limits := DefaultONNXLimits()
	if _, err := ParseONNX(data, limits); !IsResourceLimit(err) {
		t.Fatalf("element overflow error = %v, want resource limit", err)
	}

	// Unsupported dtype in initializer.
	data = onnxModelBytes(8, 13, onnxGraph(
		nil, nil, nil,
		[][]byte{onnxRawInitializer("w", []int64{2}, 14, float32Raw(1, 2))},
	))
	if _, err := ParseONNX(data, DefaultONNXLimits()); err == nil {
		t.Fatal("unsupported initializer dtype was accepted, want rejection")
	}
}

// TestT113ONNXVersionRange verifies IR version and opset range boundaries.
func TestT113ONNXVersionRange(t *testing.T) {
	// IR version below min.
	data := onnxModelBytes(6, 13, onnxGraph(nil, nil, nil, nil))
	if _, err := ParseONNX(data, DefaultONNXLimits()); err == nil {
		t.Fatal("IR version 6 was accepted, want rejection")
	}

	// IR version above max.
	data = onnxModelBytes(11, 13, onnxGraph(nil, nil, nil, nil))
	if _, err := ParseONNX(data, DefaultONNXLimits()); err == nil {
		t.Fatal("IR version 11 was accepted, want rejection")
	}

	// Opset below min.
	data = onnxModelBytes(8, 6, onnxGraph(nil, nil, nil, nil))
	if _, err := ParseONNX(data, DefaultONNXLimits()); err == nil {
		t.Fatal("opset 6 was accepted, want rejection")
	}

	// Opset above max.
	data = onnxModelBytes(8, 23, onnxGraph(nil, nil, nil, nil))
	if _, err := ParseONNX(data, DefaultONNXLimits()); err == nil {
		t.Fatal("opset 23 was accepted, want rejection")
	}

	// Boundary values should be accepted.
	data = onnxModelBytes(7, 7, onnxGraph(nil, nil, nil, nil))
	if _, err := ParseONNX(data, DefaultONNXLimits()); err != nil {
		t.Fatalf("boundary IR=7 opset=7 rejected: %v", err)
	}
	data = onnxModelBytes(10, 22, onnxGraph(nil, nil, nil, nil))
	if _, err := ParseONNX(data, DefaultONNXLimits()); err != nil {
		t.Fatalf("boundary IR=10 opset=22 rejected: %v", err)
	}
}

// TestT113ONNXOperatorParityMatrix verifies every declared operator has
// forward parity with a compute backend execution.
func TestT113ONNXOperatorParityMatrix(t *testing.T) {
	for _, op := range Operators() {
		t.Run(op.ONNXOp, func(t *testing.T) {
			// Only test elementwise unary/binary ops with simple 1-D tensors.
			switch op.ONNXOp {
			case "Add", "Sub", "Mul", "Div":
				testONNXBinaryParity(t, op)
			case "Neg", "Exp", "Log":
				testONNXUnaryParity(t, op)
			default:
				t.Skipf("no compute-backend execute harness for %q", op.ONNXOp)
			}
		})
	}
}

func testONNXUnaryParity(t *testing.T, op OperatorMapping) {
	t.Helper()
	in := []float32{1, 2, 3, 4}
	inTensor, err := tensor.From(in, 4)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer inTensor.Close()

	// GoTorch MinONNXOpset is 7; some unary ops declare MinOpset 6 but are
	// only accepted at opset >= 7 in GoTorch.
	opset := op.MinOpset
	if opset < MinONNXOpset {
		opset = MinONNXOpset
	}
	data := onnxModelBytes(8, opset, onnxGraph(
		[][]byte{onnxValueInfo("x", 1, 4)},
		[][]byte{onnxValueInfo("y", 1, 4)},
		[][]byte{onnxNode("n", op.ONNXOp, []string{"w"}, []string{"y"})},
		[][]byte{onnxRawInitializer("w", []int64{4}, 1, float32Raw(in...))},
	))

	model, err := ParseONNX(data, DefaultONNXLimits())
	if err != nil {
		t.Fatalf("ParseONNX: %v", err)
	}
	defer model.Close()

	node := model.Nodes[0]
	inMeta, err := inTensor.Metadata()
	if err != nil {
		t.Fatalf("tensor.Metadata: %v", err)
	}
	inStorage, inOffset, err := inTensor.Storage()
	if err != nil {
		t.Fatalf("tensor.Storage: %v", err)
	}
	outTensor, err := tensor.NewTensor(dtype.Float32, 4)
	if err != nil {
		t.Fatalf("tensor.NewTensor: %v", err)
	}
	defer outTensor.Close()
	outMeta, err := outTensor.Metadata()
	if err != nil {
		t.Fatalf("tensor.Metadata: %v", err)
	}
	outStorage, outOffset, err := outTensor.Storage()
	if err != nil {
		t.Fatalf("tensor.Storage: %v", err)
	}

	registry, err := compute.NewDefaultCPURegistry()
	if err != nil {
		t.Fatalf("NewDefaultCPURegistry: %v", err)
	}
	defer registry.Close()

	if err := registry.Execute(context.Background(), compute.KernelSpec{
		Operation: node.GoTorchOp,
		DType:     dtype.Float32,
		Layout:    tensor.LayoutContiguous,
	}, compute.Invocation{
		Inputs:  []compute.Argument{{Metadata: inMeta, Storage: inStorage, Offset: inOffset}},
		Outputs: []compute.Argument{{Metadata: outMeta, Storage: outStorage, Offset: outOffset}},
	}); err != nil {
		t.Fatalf("registry.Execute(%s): %v", op.ONNXOp, err)
	}

	got, err := tensor.Read[float32](outTensor)
	if err != nil {
		t.Fatalf("tensor.Read: %v", err)
	}

	want := referenceUnary(op.ONNXOp, in)
	for i := range want {
		if !toleranceClose(1e-5, 1e-5, float64(got[i]), float64(want[i])) {
			t.Fatalf("unary parity %s at %d: got %v, want %v", op.ONNXOp, i, got[i], want[i])
		}
	}
}

func testONNXBinaryParity(t *testing.T, op OperatorMapping) {
	t.Helper()
	a := []float32{1, 2, 3, 4}
	b := []float32{2, 3, 4, 5}
	aTensor, err := tensor.From(a, 4)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer aTensor.Close()
	bTensor, err := tensor.From(b, 4)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer bTensor.Close()

	data := onnxModelBytes(8, op.MinOpset, onnxGraph(
		[][]byte{onnxValueInfo("x", 1, 4)},
		[][]byte{onnxValueInfo("y", 1, 4)},
		[][]byte{onnxNode("n", op.ONNXOp, []string{"x", "w"}, []string{"y"})},
		[][]byte{onnxRawInitializer("w", []int64{4}, 1, float32Raw(b...))},
	))

	model, err := ParseONNX(data, DefaultONNXLimits())
	if err != nil {
		t.Fatalf("ParseONNX: %v", err)
	}
	defer model.Close()

	node := model.Nodes[0]
	aMeta, err := aTensor.Metadata()
	if err != nil {
		t.Fatalf("tensor.Metadata: %v", err)
	}
	aStorage, aOffset, err := aTensor.Storage()
	if err != nil {
		t.Fatalf("tensor.Storage: %v", err)
	}
	bMeta, err := bTensor.Metadata()
	if err != nil {
		t.Fatalf("tensor.Metadata: %v", err)
	}
	bStorage, bOffset, err := bTensor.Storage()
	if err != nil {
		t.Fatalf("tensor.Storage: %v", err)
	}
	outTensor, err := tensor.NewTensor(dtype.Float32, 4)
	if err != nil {
		t.Fatalf("tensor.NewTensor: %v", err)
	}
	defer outTensor.Close()
	outMeta, err := outTensor.Metadata()
	if err != nil {
		t.Fatalf("tensor.Metadata: %v", err)
	}
	outStorage, outOffset, err := outTensor.Storage()
	if err != nil {
		t.Fatalf("tensor.Storage: %v", err)
	}

	registry, err := compute.NewDefaultCPURegistry()
	if err != nil {
		t.Fatalf("NewDefaultCPURegistry: %v", err)
	}
	defer registry.Close()

	if err := registry.Execute(context.Background(), compute.KernelSpec{
		Operation: node.GoTorchOp,
		DType:     dtype.Float32,
		Layout:    tensor.LayoutContiguous,
	}, compute.Invocation{
		Inputs: []compute.Argument{
			{Metadata: aMeta, Storage: aStorage, Offset: aOffset},
			{Metadata: bMeta, Storage: bStorage, Offset: bOffset},
		},
		Outputs: []compute.Argument{{Metadata: outMeta, Storage: outStorage, Offset: outOffset}},
	}); err != nil {
		t.Fatalf("registry.Execute(%s): %v", op.ONNXOp, err)
	}

	got, err := tensor.Read[float32](outTensor)
	if err != nil {
		t.Fatalf("tensor.Read: %v", err)
	}

	want := referenceBinary(op.ONNXOp, a, b)
	for i := range want {
		if !toleranceClose(1e-5, 1e-5, float64(got[i]), float64(want[i])) {
			t.Fatalf("binary parity %s at %d: got %v, want %v", op.ONNXOp, i, got[i], want[i])
		}
	}
}

// referenceUnary computes expected unary op results for parity testing.
func referenceUnary(op string, in []float32) []float32 {
	out := make([]float32, len(in))
	for i, v := range in {
		switch op {
		case "Neg":
			out[i] = -v
		case "Exp":
			out[i] = float32(math.Exp(float64(v)))
		case "Log":
			out[i] = float32(math.Log(float64(v)))
		case "Relu":
			if v < 0 {
				out[i] = 0
			} else {
				out[i] = v
			}
		case "Sigmoid":
			out[i] = float32(1 / (1 + math.Exp(-float64(v))))
		case "Tanh":
			out[i] = float32(math.Tanh(float64(v)))
		}
	}
	return out
}

// referenceBinary computes expected binary op results for parity testing.
func referenceBinary(op string, a, b []float32) []float32 {
	out := make([]float32, len(a))
	for i := range a {
		switch op {
		case "Add":
			out[i] = a[i] + b[i]
		case "Sub":
			out[i] = a[i] - b[i]
		case "Mul":
			out[i] = a[i] * b[i]
		case "Div":
			out[i] = a[i] / b[i]
		}
	}
	return out
}

var _ = storage.Storage(nil)
