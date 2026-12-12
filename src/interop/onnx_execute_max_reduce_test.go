package interop

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Test registry ONNX Max/Min/ReduceMax/ReduceMin (dibutuhkan pemetaan
// JAX T42.3 untuk maximum/minimum dan reduksi softmax): paritas
// terhadap perhitungan independen di test.

func TestONNXExecutorMaxMinElementwise(t *testing.T) {
	model := tranche1Model(t, "max-min", func(m *ONNXModel) {
		mustAddInput(t, m, ONNXValueInfo{Name: "A", DType: dtype.Float32, Shape: []int64{2, 3}, ShapeKnown: true})
		mustAddInput(t, m, ONNXValueInfo{Name: "B", DType: dtype.Float32, Shape: []int64{3}, ShapeKnown: true})
		mustAddOutput(t, m, ONNXValueInfo{Name: "Mx", DType: dtype.Float32, Shape: []int64{2, 3}, ShapeKnown: true})
		mustAddOutput(t, m, ONNXValueInfo{Name: "Mn", DType: dtype.Float32, Shape: []int64{2, 3}, ShapeKnown: true})
		mustAddNode(t, m, ONNXNode{Name: "mx", OpType: "Max", Inputs: []string{"A", "B"}, Outputs: []string{"Mx"}})
		mustAddNode(t, m, ONNXNode{Name: "mn", OpType: "Min", Inputs: []string{"A", "B"}, Outputs: []string{"Mn"}})
	})
	a := tranche1Tensor(t, []float32{1, 5, -2, 0, 3, 4}, 2, 3)
	b := tranche1Tensor(t, []float32{2, 4, -1}, 3)
	outputs := tranche1Run(t, model, map[string]*tensor.Tensor{"A": a, "B": b})
	tranche1CloseTo(t, tranche1Read(t, outputs["Mx"]), []float32{2, 5, -1, 2, 4, 4})
	tranche1CloseTo(t, tranche1Read(t, outputs["Mn"]), []float32{1, 4, -2, 0, 3, -1})
}

func TestONNXExecutorReduceMaxMin(t *testing.T) {
	axes := func(values ...int64) *tensor.Tensor {
		value, err := tensor.From(values, int64(len(values)))
		if err != nil {
			t.Fatalf("tensor.From axes: %v", err)
		}
		t.Cleanup(func() { _ = value.Close() })
		return value
	}
	model := tranche1Model(t, "reduce-extreme", func(m *ONNXModel) {
		mustAddInput(t, m, ONNXValueInfo{Name: "X", DType: dtype.Float32, Shape: []int64{2, 3, 2}, ShapeKnown: true})
		mustSetInitializer(t, m, "axes1", axes(1))
		mustSetInitializer(t, m, "axes02", axes(0, 2))
		mustAddOutput(t, m, ONNXValueInfo{Name: "RMax", DType: dtype.Float32, Shape: []int64{2, 2}, ShapeKnown: true})
		mustAddOutput(t, m, ONNXValueInfo{Name: "RMinK", DType: dtype.Float32, Shape: []int64{1, 3, 1}, ShapeKnown: true})
		mustAddNode(t, m, ONNXNode{Name: "rmax", OpType: "ReduceMax", Inputs: []string{"X", "axes1"}, Outputs: []string{"RMax"}})
		mustAddNode(t, m, ONNXNode{
			Name: "rmin", OpType: "ReduceMin", Inputs: []string{"X", "axes02"}, Outputs: []string{"RMinK"},
			Attributes: map[string]ONNXAttribute{"keepdims": {Name: "keepdims", Kind: ONNXAttributeInt, Int: 1}},
		})
	})
	x := tranche1Tensor(t, []float32{
		1, 9, 3, 4, -5, 2, // batch 0
		8, 0, -1, 7, 6, 2, // batch 1
	}, 2, 3, 2)
	outputs := tranche1Run(t, model, map[string]*tensor.Tensor{"X": x})
	// ReduceMax axis 1: per (batch, last): max(1,3,-5)=3, max(9,4,2)=9, max(8,-1,6)=8, max(0,7,2)=7
	tranche1CloseTo(t, tranche1Read(t, outputs["RMax"]), []float32{3, 9, 8, 7})
	// ReduceMin axes 0,2 keepdims: per middle j: min over batch & last:
	// j0: min(1,9,8,0)=0; j1: min(3,4,-1,7)=-1; j2: min(-5,2,6,2)=-5
	tranche1CloseTo(t, tranche1Read(t, outputs["RMinK"]), []float32{0, -1, -5})
	metadata, err := outputs["RMinK"].Metadata()
	if err != nil {
		t.Fatal(err)
	}
	dims := metadata.Shape().Dims()
	if len(dims) != 3 || dims[0] != 1 || dims[1] != 3 || dims[2] != 1 {
		t.Fatalf("keepdims output dims = %v, want [1 3 1]", dims)
	}
}
