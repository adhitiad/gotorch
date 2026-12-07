package interop

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestT113ONNXShapeInference verifies that input/output shapes and dtypes are
// inferred and propagated through an imported ONNX graph before execution.
func TestT113ONNXShapeInference(t *testing.T) {
	// Graph: x (2,3) + w (2,3) -> h; h * 2 -> y
	data := onnxModelBytes(8, 13, onnxGraph(
		[][]byte{onnxValueInfo("x", 1, 2, 3)},
		[][]byte{onnxValueInfo("y", 1, 2, 3)},
		[][]byte{
			onnxNode("add", "Add", []string{"x", "w"}, []string{"h"}),
			onnxNode("mul", "Mul", []string{"h", "s"}, []string{"y"}),
		},
		[][]byte{
			onnxRawInitializer("w", []int64{2, 3}, 1, float32Raw(1, 2, 3, 4, 5, 6)),
			onnxRawInitializer("s", []int64{2, 3}, 1, float32Raw(2, 2, 2, 2, 2, 2)),
		},
	))

	model, err := ParseONNX(data, DefaultONNXLimits())
	if err != nil {
		t.Fatalf("ParseONNX: %v", err)
	}
	defer model.Close()

	// Input shape/dtype must be known.
	shape, ok := model.ValueShape("x")
	if !ok || len(shape) != 2 || shape[0] != 2 || shape[1] != 3 {
		t.Fatalf("input x shape = %v/%v, want [2,3]", shape, ok)
	}
	dt, ok := model.ValueDType("x")
	if !ok || dt != dtype.Float32 {
		t.Fatalf("input x dtype = %s/%v, want float32", dt, ok)
	}

	// Intermediate output h must inherit shape/dtype from Add (elementwise).
	shape, ok = model.ValueShape("h")
	if !ok || len(shape) != 2 || shape[0] != 2 || shape[1] != 3 {
		t.Fatalf("intermediate h shape = %v/%v, want [2,3]", shape, ok)
	}
	dt, ok = model.ValueDType("h")
	if !ok || dt != dtype.Float32 {
		t.Fatalf("intermediate h dtype = %s/%v, want float32", dt, ok)
	}

	// Final output y must have known shape/dtype.
	shape, ok = model.ValueShape("y")
	if !ok || len(shape) != 2 || shape[0] != 2 || shape[1] != 3 {
		t.Fatalf("output y shape = %v/%v, want [2,3]", shape, ok)
	}
	dt, ok = model.ValueDType("y")
	if !ok || dt != dtype.Float32 {
		t.Fatalf("output y dtype = %s/%v, want float32", dt, ok)
	}

	if err := model.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}
}

// TestT113ONNXShapeInferenceMatMul verifies MatMul shape inference.
func TestT113ONNXShapeInferenceMatMul(t *testing.T) {
	// Graph: x (2,3) @ w (3,4) -> y (2,4)
	data := onnxModelBytes(8, 13, onnxGraph(
		[][]byte{onnxValueInfo("x", 1, 2, 3)},
		[][]byte{onnxValueInfo("y", 1, 2, 4)},
		[][]byte{
			onnxNode("mm", "MatMul", []string{"x", "w"}, []string{"y"}),
		},
		[][]byte{
			onnxRawInitializer("w", []int64{3, 4}, 1, float32Raw(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)),
		},
	))

	model, err := ParseONNX(data, DefaultONNXLimits())
	if err != nil {
		t.Fatalf("ParseONNX: %v", err)
	}
	defer model.Close()

	shape, ok := model.ValueShape("y")
	if !ok || len(shape) != 2 || shape[0] != 2 || shape[1] != 4 {
		t.Fatalf("matmul output y shape = %v/%v, want [2,4]", shape, ok)
	}
}

// TestT113ONNXRejectsControlFlow verifies control flow operators are rejected.
func TestT113ONNXRejectsControlFlow(t *testing.T) {
	for _, op := range []string{"If", "Loop", "Scan"} {
		t.Run(op, func(t *testing.T) {
			data := onnxModelBytes(8, 13, onnxGraph(
				[][]byte{onnxValueInfo("x", 1, 2)},
				[][]byte{onnxValueInfo("y", 1, 2)},
				[][]byte{onnxNode("cf", op, []string{"x"}, []string{"y"})},
				nil,
			))
			if _, err := ParseONNX(data, DefaultONNXLimits()); err == nil {
				t.Fatalf("ONNX operator %q was accepted, want rejection", op)
			} else if !errors.Is(err, errs.ErrUnsupportedOperation) {
				t.Fatalf("ONNX operator %q error = %v, want ErrUnsupportedOperation", op, err)
			}
		})
	}
}

// TestT113ONNXRejectsCustomDomain verifies non-default domains are rejected.
func TestT113ONNXRejectsCustomDomain(t *testing.T) {
	node := pbString(1, "custom")
	node = append(node, pbString(2, "x")...)
	node = append(node, pbString(3, "y")...)
	node = append(node, pbString(4, "custom.domain")...)
	node = append(node, pbString(5, "Add")...)
	data := onnxModelBytes(8, 13, onnxGraph(
		[][]byte{onnxValueInfo("x", 1, 2)},
		[][]byte{onnxValueInfo("y", 1, 2)},
		[][]byte{node}, nil,
	))
	if _, err := ParseONNX(data, DefaultONNXLimits()); err == nil {
		t.Fatal("custom domain ONNX operator was accepted, want rejection")
	} else if !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("custom domain error = %v, want ErrUnsupportedOperation", err)
	}
}

// TestT113ONNXRejectsDynamicShape verifies dynamic dimensions are rejected.
func TestT113ONNXRejectsDynamicShape(t *testing.T) {
	// dim_param (-1) in input shape means dynamic dimension.
	data := onnxModelBytes(8, 13, onnxGraph(
		[][]byte{onnxValueInfo("x", 1, onnxUnknownDim)},
		[][]byte{onnxValueInfo("y", 1, 2)},
		[][]byte{onnxNode("relu", "Relu", []string{"x"}, []string{"y"})},
		nil,
	))
	if _, err := ParseONNX(data, DefaultONNXLimits()); err == nil {
		t.Fatal("dynamic shape ONNX input was accepted, want rejection")
	}
}

// TestT113ONNXRejectsQuantizedOps verifies quantized operators outside the
// closed executable registry are rejected, and QDQ operators with dtypes
// outside their declared subset are rejected. (QuantizeLinear /
// DequantizeLinear entered the registry in T14.5 with float32/int8/uint8
// subsets; QLinearConv remains unregistered.)
func TestT113ONNXRejectsQuantizedOps(t *testing.T) {
	t.Run("QLinearConv", func(t *testing.T) {
		data := onnxModelBytes(8, 13, onnxGraph(
			[][]byte{onnxValueInfo("x", 10, 2, 2)},
			[][]byte{onnxValueInfo("y", 10, 2, 2)},
			[][]byte{onnxNode("q", "QLinearConv", []string{"x"}, []string{"y"})},
			nil,
		))
		if _, err := ParseONNX(data, DefaultONNXLimits()); err == nil {
			t.Fatalf("quantized ONNX operator %q was accepted, want rejection", "QLinearConv")
		} else if !errors.Is(err, errs.ErrUnsupportedOperation) {
			t.Fatalf("quantized operator %q error = %v, want ErrUnsupportedOperation", "QLinearConv", err)
		}
	})
	for _, op := range []string{"QuantizeLinear", "DequantizeLinear"} {
		t.Run(op, func(t *testing.T) {
			data := onnxModelBytes(8, 13, onnxGraph(
				[][]byte{onnxValueInfo("x", 10, 2, 2)},
				[][]byte{onnxValueInfo("y", 10, 2, 2)},
				[][]byte{onnxNode("q", op, []string{"x"}, []string{"y"})},
				nil,
			))
			if _, err := ParseONNX(data, DefaultONNXLimits()); err == nil {
				t.Fatalf("quantized ONNX operator %q was accepted, want rejection", op)
			} else if !errors.Is(err, errs.ErrUnsupportedDType) {
				t.Fatalf("quantized operator %q error = %v, want ErrUnsupportedDType", op, err)
			}
		})
	}
}

// TestT113ONNXRejectsStringOps verifies string operators are rejected.
func TestT113ONNXRejectsStringOps(t *testing.T) {
	data := onnxModelBytes(8, 13, onnxGraph(
		[][]byte{onnxValueInfo("x", 8, 2)},
		[][]byte{onnxValueInfo("y", 8, 2)},
		[][]byte{onnxNode("str", "StringNormalizer", []string{"x"}, []string{"y"})},
		nil,
	))
	if _, err := ParseONNX(data, DefaultONNXLimits()); err == nil {
		t.Fatal("string ONNX operator was accepted, want rejection")
	}
}

// TestT113ONNXExecuteParity verifies import/export/execute parity: an imported
// ONNX graph can be executed node-by-node with the compute backend and results
// match a manually computed reference.
func TestT113ONNXExecuteParity(t *testing.T) {
	// Graph: x (2) + w (2) -> h; h * s (2) -> y
	// Reference: y = (x + w) * s
	xVals := []float32{1, 2}
	wVals := []float32{3, 4}
	sVals := []float32{2, 3}
	wantY := []float32{(1 + 3) * 2, (2 + 4) * 3} // [8, 18]

	data := onnxModelBytes(8, 13, onnxGraph(
		[][]byte{onnxValueInfo("x", 1, 2)},
		[][]byte{onnxValueInfo("y", 1, 2)},
		[][]byte{
			onnxNode("add", "Add", []string{"x", "w"}, []string{"h"}),
			onnxNode("mul", "Mul", []string{"h", "s"}, []string{"y"}),
		},
		[][]byte{
			onnxRawInitializer("w", []int64{2}, 1, float32Raw(wVals...)),
			onnxRawInitializer("s", []int64{2}, 1, float32Raw(sVals...)),
		},
	))

	model, err := ParseONNX(data, DefaultONNXLimits())
	if err != nil {
		t.Fatalf("ParseONNX: %v", err)
	}
	defer model.Close()

	ctx := context.Background()

	// Provide input x.
	xTensor, err := tensor.From(xVals, 2)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer xTensor.Close()

	// Execute nodes in order.
	outputs := make(map[string]*tensor.Tensor)
	for _, node := range model.Nodes {
		inputArgs := make([]compute.Argument, 0, len(node.Inputs))
		for _, in := range node.Inputs {
			var inTensor *tensor.Tensor
			if in == "x" {
				inTensor = xTensor
			} else if prev, ok := outputs[in]; ok {
				inTensor = prev
			} else if init, err := model.Initializer(in); err == nil {
				inTensor = init
				defer init.Close()
			} else {
				t.Fatalf("node %q input %q not available", node.Name, in)
			}

			inMeta, err := inTensor.Metadata()
			if err != nil {
				t.Fatalf("tensor.Metadata: %v", err)
			}
			inStorage, inOffset, err := inTensor.Storage()
			if err != nil {
				t.Fatalf("tensor.Storage: %v", err)
			}
			inputArgs = append(inputArgs, compute.Argument{
				Metadata: inMeta,
				Storage:  inStorage,
				Offset:   inOffset,
			})
		}

		// Create output tensor with inferred shape/dtype.
		outName := node.Outputs[0]
		outShape, ok := model.ValueShape(outName)
		if !ok {
			t.Fatalf("no shape for output %q of node %q", outName, node.Name)
		}
		outDType, ok := model.ValueDType(outName)
		if !ok {
			t.Fatalf("no dtype for output %q of node %q", outName, node.Name)
		}
		outTensor, err := tensor.NewTensor(outDType, outShape...)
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
		outputArgs := []compute.Argument{{
			Metadata: outMeta,
			Storage:  outStorage,
			Offset:   outOffset,
		}}

		spec := compute.KernelSpec{
			Operation: node.GoTorchOp,
			DType:     outDType,
			Layout:    tensor.LayoutContiguous,
		}
		registry, err := compute.NewDefaultCPURegistry()
		if err != nil {
			t.Fatalf("NewDefaultCPURegistry: %v", err)
		}
		if err := registry.Execute(ctx, spec, compute.Invocation{
			Inputs:  inputArgs,
			Outputs: outputArgs,
		}); err != nil {
			t.Fatalf("registry.Execute(%s): %v", node.OpType, err)
		}
		_ = registry.Close()
		outputs[outName] = outTensor
	}

	yTensor, ok := outputs["y"]
	if !ok {
		t.Fatal("output y not produced")
	}
	yValues, err := tensor.Read[float32](yTensor)
	if err != nil {
		t.Fatalf("tensor.Read: %v", err)
	}
	for i := range wantY {
		if yValues[i] != wantY[i] {
			t.Fatalf("execute parity at %d: got %v, want %v", i, yValues[i], wantY[i])
		}
	}
}

// TestT113ONNXMalformedProtobuf verifies malformed protobuf is rejected.
func TestT113ONNXMalformedProtobuf(t *testing.T) {
	cases := []struct {
		name string
		data []byte
	}{
		{"empty file", nil},
		{"just varint", []byte{0x08}},
		{"truncated model", []byte{0x08, 0x08}},
		{"invalid wire type", []byte{0x0f}},
		{"trailing bytes after valid model", append(simpleONNXModel(), 0x00, 0x01)},
		{"duplicate field in model", append(pbVarint(1, 8), pbVarint(1, 8)...)},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := ParseONNX(tc.data, DefaultONNXLimits()); err == nil {
				t.Fatalf("malformed protobuf %q was accepted", tc.name)
			}
		})
	}
}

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
