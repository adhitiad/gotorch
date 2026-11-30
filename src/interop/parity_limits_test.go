package interop

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func richONNXBytes() []byte {
	attribute := append(pbString(1, "axis"), pbVarint(3, 1)...)
	secondAttribute := append(pbString(1, "axis2"), pbVarint(3, 2)...)
	nodes := [][]byte{
		onnxNodeWithAttrs("relu", "Relu", []string{"x"}, []string{"y"}, [][]byte{attribute, secondAttribute}),
		onnxNode("relu2", "Relu", []string{"x2"}, []string{"y2"}),
	}
	graph := onnxGraph(
		[][]byte{onnxValueInfo("x", 1, 2, 2), onnxValueInfo("x2", 1, 2)},
		[][]byte{onnxValueInfo("y", 1, 2, 2), onnxValueInfo("y2", 1, 2)},
		nodes,
		[][]byte{
			onnxRawInitializer("w", []int64{2}, 1, float32Raw(1, 2)),
			onnxRawInitializer("w2", []int64{2}, 1, float32Raw(3, 4)),
		},
	)
	return onnxModelBytes(8, 13, graph)
}

func TestONNXEveryLimitFieldIsEnforced(t *testing.T) {
	data := richONNXBytes()
	cases := []struct {
		name string
		edit func(*ONNXLimits)
	}{
		{"file bytes", func(l *ONNXLimits) { l.MaxFileBytes = 16; l.MaxMessageBytes = 16 }},
		{"message bytes", func(l *ONNXLimits) { l.MaxMessageBytes = 4 }},
		{"nodes", func(l *ONNXLimits) { l.MaxNodes = 1 }},
		{"tensors", func(l *ONNXLimits) { l.MaxTensors = 1 }},
		{"attributes", func(l *ONNXLimits) { l.MaxAttributes = 1 }},
		{"dims", func(l *ONNXLimits) { l.MaxDims = 1 }},
		{"elements", func(l *ONNXLimits) { l.MaxElements = 3 }},
		{"strings", func(l *ONNXLimits) { l.MaxStringBytes = 1 }},
		{"depth", func(l *ONNXLimits) { l.MaxDepth = 2 }},
		{"inputs", func(l *ONNXLimits) { l.MaxInputs = 1 }},
		{"outputs", func(l *ONNXLimits) { l.MaxOutputs = 1 }},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			limits := DefaultONNXLimits()
			tc.edit(&limits)
			model, err := ParseONNX(data, limits)
			if model != nil {
				_ = model.Close()
			}
			if !IsResourceLimit(err) {
				t.Fatalf("ParseONNX error = %v, want resource limit", err)
			}
		})
	}
}

func TestMalformedONNXGraphFields(t *testing.T) {
	duplicateOpset := pbVarint(1, 8)
	duplicateOpset = append(duplicateOpset, pbMessage(2, append(pbString(1, ""), pbVarint(2, 13)...))...)
	duplicateOpset = append(duplicateOpset, pbMessage(2, append(pbString(1, ""), pbVarint(2, 13)...))...)
	duplicateOpset = append(duplicateOpset, pbMessage(7, onnxGraph(nil, nil, nil, nil))...)

	duplicateInput := onnxModelBytes(8, 13, onnxGraph(
		[][]byte{onnxValueInfo("x", 1, 2), onnxValueInfo("x", 1, 2)},
		[][]byte{onnxValueInfo("y", 1, 2)},
		[][]byte{onnxNode("relu", "Relu", []string{"x"}, []string{"y"})}, nil,
	))

	missingType := onnxModelBytes(8, 13, onnxGraph(
		[][]byte{pbString(1, "x")},
		[][]byte{onnxValueInfo("y", 1, 2)},
		[][]byte{onnxNode("relu", "Relu", []string{"x"}, []string{"y"})}, nil,
	))

	negativeDim := onnxModelBytes(8, 13, onnxGraph(
		[][]byte{onnxValueInfo("x", 1, 1<<62)},
		[][]byte{onnxValueInfo("y", 1, 2)},
		[][]byte{onnxNode("relu", "Relu", []string{"x"}, []string{"y"})}, nil,
	))

	first := append(pbString(1, "axis"), pbVarint(3, 1)...)
	second := append(pbString(1, "axis"), pbVarint(3, 2)...)
	duplicateAttribute := onnxModelBytes(8, 13, onnxGraph(
		[][]byte{onnxValueInfo("x", 1, 2)},
		[][]byte{onnxValueInfo("y", 1, 2)},
		[][]byte{onnxNodeWithAttrs("relu", "Relu", []string{"x"}, []string{"y"}, [][]byte{first, second})}, nil,
	))

	cases := []struct {
		name     string
		data     []byte
		want     error
		resource bool
	}{
		{name: "duplicate opset", data: duplicateOpset, want: errs.ErrInvalidSerialization},
		{name: "duplicate input", data: duplicateInput, want: errs.ErrInvalidSerialization},
		{name: "missing value type", data: missingType, want: errs.ErrInvalidSerialization},
		{name: "dimension overflow", data: negativeDim, resource: true},
		{name: "duplicate attribute", data: duplicateAttribute, want: errs.ErrInvalidSerialization},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			model, err := ParseONNX(tc.data, DefaultONNXLimits())
			if model != nil {
				_ = model.Close()
			}
			if tc.resource {
				if !IsResourceLimit(err) {
					t.Fatalf("ParseONNX error = %v, want resource limit", err)
				}
				return
			}
			if !errors.Is(err, tc.want) {
				t.Fatalf("ParseONNX error = %v, want %v", err, tc.want)
			}
		})
	}
}
