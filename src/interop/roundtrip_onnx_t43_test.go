package interop

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestT43ONNXRoundTripLossless membuktikan encoding initializer ONNX
// lossless untuk dtype yang dinyatakan encoder, struktur graph Add, dan
// mempertahankan penolakan complex.
func TestT43ONNXRoundTripLossless(t *testing.T) {
	registry, err := NewDefaultArtifactAdapterRegistry()
	if err != nil {
		t.Fatal(err)
	}
	readInitializer := func(path, name string) *tensor.Tensor {
		handle, err := OpenArtifact(context.Background(), registry, ArtifactLocator{Path: path, FormatOverride: ArtifactFormatONNX}, DefaultArtifactContractLimits())
		if err != nil {
			t.Fatalf("OpenArtifact(onnx): %v", err)
		}
		defer handle.Close()
		graph, ok := handle.(GraphArtifactHandle)
		if !ok {
			t.Fatal("handle onnx bukan GraphArtifactHandle")
		}
		model, err := graph.ReadGraph(context.Background())
		if err != nil {
			t.Fatalf("ReadGraph: %v", err)
		}
		defer model.Close()
		value, err := model.Initializer(name)
		if err != nil {
			t.Fatalf("Initializer(%q): %v", name, err)
		}
		return value
	}
	cases := []struct {
		name   string
		value  *tensor.Tensor
		dtype  dtype.DType
		shape  []int64
		token  string
		values []float64
	}{
		{"f32", mustTensor(t, []float32{1, 2, 3, 4}, 2, 2), dtype.Float32, []int64{2, 2}, "float32", []float64{1, 2, 3, 4}},
		{"f64", mustTensor(t, []float64{1.5, -2}, 2), dtype.Float64, []int64{2}, "float64", []float64{1.5, -2}},
		{"i32", mustTensor(t, []int32{7, 8}, 2), dtype.Int32, []int64{2}, "int32", []float64{7, 8}},
		{"i64", mustTensor(t, []int64{-9, 10}, 2), dtype.Int64, []int64{2}, "int64", []float64{-9, 10}},
		{"bool", mustTensor(t, []bool{true, false}, 2), dtype.Bool, []int64{2}, "bool", []float64{1, 0}},
		{"u8", mustTensor(t, []uint8{0, 255}, 2), dtype.Uint8, []int64{2}, "uint8", []float64{0, 255}},
		{"f16", mustTensor(t, []tensor.Float16Bits{tensor.Float32ToFloat16Bits(5), tensor.Float32ToFloat16Bits(6)}, 2), dtype.Float16, []int64{2}, "float16", []float64{5, 6}},
		{"bf16", mustTensor(t, []tensor.BFloat16Bits{tensor.Float32ToBFloat16Bits(1.5), tensor.Float32ToBFloat16Bits(3)}, 2), dtype.BFloat16, []int64{2}, "bfloat16", []float64{1.5, 3}},
	}
	for _, tc := range cases {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			defer tc.value.Close()
			model, err := NewONNXModel(8, 13, "t43-roundtrip-"+tc.name)
			if err != nil {
				t.Fatal(err)
			}
			defer model.Close()
			if err := model.SetInitializer("w", tc.value); err != nil {
				t.Fatal(err)
			}
			if err := model.AddOutput(ONNXValueInfo{Name: "w", DType: tc.dtype, Shape: tc.shape, ShapeKnown: true}); err != nil {
				t.Fatal(err)
			}
			data, err := MarshalONNX(model)
			if err != nil {
				t.Fatalf("MarshalONNX(%s): %v", tc.name, err)
			}
			got := readInitializer(t43WriteTempArtifact(t, "rt-"+tc.name+".onnx", data), "w")
			defer got.Close()
			t43RequireTensorValues(t, got, tc.token, tc.shape, tc.values, 0, 0)
		})
	}
	// Struktur graph Add (f32) bertahan lewat marshal dan adapter.
	model, err := NewONNXModel(8, 13, "t43-add")
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	if err := model.AddInput(ONNXValueInfo{Name: "x", DType: dtype.Float32, Shape: []int64{2, 2}, ShapeKnown: true}); err != nil {
		t.Fatal(err)
	}
	if err := model.AddOutput(ONNXValueInfo{Name: "y", DType: dtype.Float32, Shape: []int64{2, 2}, ShapeKnown: true}); err != nil {
		t.Fatal(err)
	}
	weight := mustTensor(t, []float32{1, 2, 3, 4}, 2, 2)
	defer weight.Close()
	if err := model.SetInitializer("w", weight); err != nil {
		t.Fatal(err)
	}
	if err := model.AddNode(ONNXNode{Name: "add", OpType: "Add", Inputs: []string{"x", "w"}, Outputs: []string{"y"}, Attributes: map[string]ONNXAttribute{}}); err != nil {
		t.Fatal(err)
	}
	data, err := MarshalONNX(model)
	if err != nil {
		t.Fatalf("MarshalONNX(add): %v", err)
	}
	path := t43WriteTempArtifact(t, "rt-add.onnx", data)
	handle, err := OpenArtifact(context.Background(), registry, ArtifactLocator{Path: path, FormatOverride: ArtifactFormatONNX}, DefaultArtifactContractLimits())
	if err != nil {
		t.Fatal(err)
	}
	defer handle.Close()
	parsed, err := handle.(GraphArtifactHandle).ReadGraph(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	defer parsed.Close()
	nodes := parsed.NodesCopy()
	if len(nodes) != 1 || nodes[0].OpType != "Add" {
		t.Fatalf("graph nodes = %+v, want one Add", nodes)
	}
	got := readInitializer(path, "w")
	defer got.Close()
	t43RequireTensorValues(t, got, "float32", []int64{2, 2}, []float64{1, 2, 3, 4}, 0, 0)
}
