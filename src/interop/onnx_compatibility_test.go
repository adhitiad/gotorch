package interop

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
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
