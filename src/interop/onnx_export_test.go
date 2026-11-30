package interop

import (
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func builtONNXModel(t *testing.T, opset int64) *ONNXModel {
	t.Helper()
	model, err := NewONNXModel(8, opset, "built")
	if err != nil {
		t.Fatalf("NewONNXModel: %v", err)
	}
	t.Cleanup(func() { _ = model.Close() })
	weight, err := tensor.From([]float32{2, 3}, 2)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer weight.Close()
	if err := model.SetInitializer("w", weight); err != nil {
		t.Fatalf("SetInitializer: %v", err)
	}
	if err := model.AddInput(ONNXValueInfo{Name: "x", DType: dtype.Float32, Shape: []int64{2}}); err != nil {
		t.Fatalf("AddInput: %v", err)
	}
	return model
}

func TestMarshalONNXRoundTrip(t *testing.T) {
	model := builtONNXModel(t, 13)
	node := ONNXNode{
		Name: "add", OpType: "Add", Inputs: []string{"x", "w"}, Outputs: []string{"y"},
		Attributes: map[string]ONNXAttribute{
			"i":  {Name: "i", Kind: ONNXAttributeInt, Int: 7},
			"f":  {Name: "f", Kind: ONNXAttributeFloat, Float: 1.5},
			"s":  {Name: "s", Kind: ONNXAttributeString, Text: "teks"},
			"is": {Name: "is", Kind: ONNXAttributeInts, Ints: []int64{1, 2, 3}},
			"fs": {Name: "fs", Kind: ONNXAttributeFloats, Floats: []float32{1, 2.5}},
		},
	}
	if err := model.AddNode(node); err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	if err := model.AddOutput(ONNXValueInfo{Name: "y", DType: dtype.Float32, Shape: []int64{2}}); err != nil {
		t.Fatalf("AddOutput: %v", err)
	}
	data, err := MarshalONNX(model)
	if err != nil {
		t.Fatalf("MarshalONNX: %v", err)
	}
	parsed, err := ParseONNX(data, DefaultONNXLimits())
	if err != nil {
		t.Fatalf("ParseONNX: %v", err)
	}
	defer parsed.Close()

	if parsed.Name != "built" || parsed.IRVersion != 8 {
		t.Fatalf("parsed header = %q/%d", parsed.Name, parsed.IRVersion)
	}
	if version, ok := parsed.Opset(""); !ok || version != 13 {
		t.Fatalf("opset = %d/%v", version, ok)
	}
	if len(parsed.Nodes) != 1 {
		t.Fatalf("nodes = %d", len(parsed.Nodes))
	}
	got := parsed.Nodes[0]
	if got.OpType != "Add" || got.GoTorchOp != "add" || got.Status != StatusExperimental {
		t.Fatalf("mapped node = %+v", got)
	}
	if !reflect.DeepEqual(got.Attributes, node.Attributes) {
		t.Fatalf("attributes = %+v, want %+v", got.Attributes, node.Attributes)
	}
	if shape, ok := parsed.ValueShape("x"); !ok || !reflect.DeepEqual(shape, []int64{2}) {
		t.Fatalf("input shape = %v/%v", shape, ok)
	}
	weight, err := parsed.Initializer("w")
	if err != nil {
		t.Fatalf("Initializer: %v", err)
	}
	defer weight.Close()
	values, err := tensor.Read[float32](weight)
	if err != nil {
		t.Fatalf("tensor.Read: %v", err)
	}
	if !reflect.DeepEqual(values, []float32{2, 3}) {
		t.Fatalf("weight values = %v", values)
	}
}

func TestExportONNXFileRoundTrip(t *testing.T) {
	model := builtONNXModel(t, 13)
	if err := model.AddNode(ONNXNode{Name: "relu", OpType: "Relu", Inputs: []string{"x"}, Outputs: []string{"y"}}); err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	if err := model.AddOutput(ONNXValueInfo{Name: "y", DType: dtype.Float32, Shape: []int64{2}}); err != nil {
		t.Fatalf("AddOutput: %v", err)
	}
	path := filepath.Join(t.TempDir(), "nested", "model.onnx")
	if err := ExportONNX(path, model); err != nil {
		t.Fatalf("ExportONNX: %v", err)
	}
	if _, err := os.Stat(path); err != nil {
		t.Fatalf("stat exported file: %v", err)
	}
	parsed, err := ImportONNX(path, DefaultONNXLimits())
	if err != nil {
		t.Fatalf("ImportONNX: %v", err)
	}
	defer parsed.Close()
	if len(parsed.Nodes) != 1 || parsed.Nodes[0].OpType != "Relu" {
		t.Fatalf("imported nodes = %+v", parsed.Nodes)
	}
}

func TestExportONNXPropagatesIntermediateValues(t *testing.T) {
	model := builtONNXModel(t, 13)
	if err := model.AddNode(ONNXNode{Name: "relu", OpType: "Relu", Inputs: []string{"x"}, Outputs: []string{"h"}}); err != nil {
		t.Fatalf("AddNode relu: %v", err)
	}
	if err := model.AddNode(ONNXNode{Name: "add", OpType: "Add", Inputs: []string{"h", "w"}, Outputs: []string{"y"}}); err != nil {
		t.Fatalf("AddNode add: %v", err)
	}
	if err := model.AddOutput(ONNXValueInfo{Name: "y", DType: dtype.Float32, Shape: []int64{2}}); err != nil {
		t.Fatalf("AddOutput: %v", err)
	}
	data, err := MarshalONNX(model)
	if err != nil {
		t.Fatalf("MarshalONNX: %v", err)
	}
	parsed, err := ParseONNX(data, DefaultONNXLimits())
	if err != nil {
		t.Fatalf("ParseONNX: %v", err)
	}
	defer parsed.Close()
	value, ok := parsed.ValueDType("h")
	if !ok || value != dtype.Float32 {
		t.Fatalf("intermediate dtype = %s/%v", value, ok)
	}
	shape, ok := parsed.ValueShape("h")
	if !ok || !reflect.DeepEqual(shape, []int64{2}) {
		t.Fatalf("intermediate shape = %v/%v", shape, ok)
	}
}

func TestExportONNXRejectsInvalidGraph(t *testing.T) {
	cases := []struct {
		name string
		edit func(*testing.T, *ONNXModel)
		want error
	}{
		{
			name: "unknown operator",
			want: errs.ErrUnsupportedOperation,
			edit: func(t *testing.T, model *ONNXModel) {
				if err := model.AddNode(ONNXNode{Name: "bad", OpType: "Unknown", Inputs: []string{"x"}, Outputs: []string{"y"}}); !errors.Is(err, errs.ErrUnsupportedOperation) {
					t.Fatalf("AddNode error = %v", err)
				}
			},
		},
		{
			name: "wrong GoTorch op",
			want: errs.ErrInvalidArgument,
			edit: func(t *testing.T, model *ONNXModel) {
				node := ONNXNode{Name: "bad", OpType: "Add", GoTorchOp: "sub", Inputs: []string{"x", "w"}, Outputs: []string{"y"}}
				if err := model.AddNode(node); !errors.Is(err, errs.ErrInvalidArgument) {
					t.Fatalf("AddNode error = %v", err)
				}
			},
		},
		{
			name: "unsupported dtype",
			want: errs.ErrUnsupportedDType,
			edit: func(t *testing.T, model *ONNXModel) {
				if err := model.AddInput(ONNXValueInfo{Name: "bad", DType: dtype.Complex64, Shape: []int64{2}}); !errors.Is(err, errs.ErrUnsupportedDType) {
					t.Fatalf("AddInput error = %v", err)
				}
			},
		},
		{
			name: "negative dimension",
			want: errs.ErrInvalidArgument,
			edit: func(t *testing.T, model *ONNXModel) {
				if err := model.AddInput(ONNXValueInfo{Name: "bad", DType: dtype.Float32, Shape: []int64{-1}}); !errors.Is(err, errs.ErrInvalidArgument) {
					t.Fatalf("AddInput error = %v", err)
				}
			},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			model := builtONNXModel(t, 13)
			tc.edit(t, model)
		})
	}
	if _, err := MarshalONNX(nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("MarshalONNX(nil) error = %v", err)
	}
}

func TestMarshalONNXAfterImport(t *testing.T) {
	original, err := ParseONNX(simpleONNXModel(), DefaultONNXLimits())
	if err != nil {
		t.Fatalf("ParseONNX: %v", err)
	}
	defer original.Close()
	data, err := MarshalONNX(original)
	if err != nil {
		t.Fatalf("MarshalONNX: %v", err)
	}
	parsed, err := ParseONNX(data, DefaultONNXLimits())
	if err != nil {
		t.Fatalf("ParseONNX re-import: %v", err)
	}
	defer parsed.Close()
	if len(parsed.Nodes) != 1 || parsed.Nodes[0].OpType != "Add" {
		t.Fatalf("re-imported nodes = %+v", parsed.Nodes)
	}
	weight, err := parsed.Initializer("w")
	if err != nil {
		t.Fatalf("Initializer: %v", err)
	}
	defer weight.Close()
	values, err := tensor.Read[float32](weight)
	if err != nil {
		t.Fatalf("tensor.Read: %v", err)
	}
	if !reflect.DeepEqual(values, []float32{2, 3}) {
		t.Fatalf("weight values = %v", values)
	}
}

func TestExportONNXPreservesRawInitializerBits(t *testing.T) {
	f16, err := tensor.From([]tensor.Float16Bits{0, 15360, 20224}, 3)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer f16.Close()
	model, err := NewONNXModel(8, 13, "f16")
	if err != nil {
		t.Fatalf("NewONNXModel: %v", err)
	}
	defer model.Close()
	if err := model.SetInitializer("w", f16); err != nil {
		t.Fatalf("SetInitializer: %v", err)
	}
	if err := model.AddOutput(ONNXValueInfo{Name: "w", DType: dtype.Float16, Shape: []int64{3}}); err != nil {
		t.Fatalf("AddOutput: %v", err)
	}
	data, err := MarshalONNX(model)
	if err != nil {
		t.Fatalf("MarshalONNX: %v", err)
	}
	parsed, err := ParseONNX(data, DefaultONNXLimits())
	if err != nil {
		t.Fatalf("ParseONNX: %v", err)
	}
	defer parsed.Close()
	weight, err := parsed.Initializer("w")
	if err != nil {
		t.Fatalf("Initializer: %v", err)
	}
	defer weight.Close()
	values, err := tensor.Read[tensor.Float16Bits](weight)
	if err != nil {
		t.Fatalf("tensor.Read: %v", err)
	}
	if !reflect.DeepEqual(values, []tensor.Float16Bits{0, 15360, 20224}) {
		t.Fatalf("float16 bits = %v", values)
	}
}

func TestExportONNXEnforcesLimits(t *testing.T) {
	model := builtONNXModel(t, 13)
	if err := model.AddNode(ONNXNode{Name: "relu", OpType: "Relu", Inputs: []string{"x"}, Outputs: []string{"y"}}); err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	if err := model.AddOutput(ONNXValueInfo{Name: "y", DType: dtype.Float32, Shape: []int64{2}}); err != nil {
		t.Fatalf("AddOutput: %v", err)
	}
	limits := DefaultONNXLimits()
	limits.MaxFileBytes = 16
	limits.MaxMessageBytes = 16
	if err := model.SetLimits(limits); err != nil {
		t.Fatalf("SetLimits: %v", err)
	}
	if _, err := MarshalONNX(model); !IsResourceLimit(err) {
		t.Fatalf("file limit error = %v", err)
	}

	limits = DefaultONNXLimits()
	limits.MaxNodes = 1
	if err := model.SetLimits(limits); err != nil {
		t.Fatalf("SetLimits: %v", err)
	}
	if err := model.AddNode(ONNXNode{Name: "second", OpType: "Relu", Inputs: []string{"y"}, Outputs: []string{"z"}}); !IsResourceLimit(err) {
		t.Fatalf("node limit error = %v", err)
	}
}
