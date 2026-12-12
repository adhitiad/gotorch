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

// Test ONNX tranche kedua T42.1: Concat arbitrér, Conv, MaxPool,
// AveragePool, LayerNorm, dan Gelu dieksekusi dengan paritas terhadap
// formula manual yang dihitung langsung di test.

func TestONNXExecutorConcatArbitraryAxis(t *testing.T) {
	model := tranche1Model(t, "concat", func(m *ONNXModel) {
		mustAddInput(t, m, ONNXValueInfo{Name: "A", DType: dtype.Float32, Shape: []int64{2, 2}, ShapeKnown: true})
		mustAddOutput(t, m, ONNXValueInfo{Name: "Y", DType: dtype.Float32, Shape: []int64{2, 3}, ShapeKnown: true})
		mustSetInitializer(t, m, "B", tranche1Tensor(t, []float32{5, 6}, 2, 1))
		mustAddNode(t, m, ONNXNode{
			Name: "cat", OpType: "Concat", Inputs: []string{"A", "B"}, Outputs: []string{"Y"},
			Attributes: map[string]ONNXAttribute{"axis": {Name: "axis", Kind: ONNXAttributeInt, Int: 1}},
		})
	})
	out := tranche1Run(t, model, map[string]*tensor.Tensor{
		"A": tranche1Tensor(t, []float32{1, 2, 3, 4}, 2, 2),
	})
	tranche1CloseTo(t, tranche1Read(t, out["Y"]), []float32{1, 2, 5, 3, 4, 6})
}

func TestONNXExecutorConvWithBiasAndSymmetricPads(t *testing.T) {
	x := []float32{1, 2, 3, 4, 5, 6, 7, 8, 9}
	w := []float32{1, 0, 0, 1}
	model := tranche1Model(t, "conv", func(m *ONNXModel) {
		mustAddInput(t, m, ONNXValueInfo{Name: "X", DType: dtype.Float32, Shape: []int64{1, 1, 3, 3}, ShapeKnown: true})
		mustAddOutput(t, m, ONNXValueInfo{Name: "Y", DType: dtype.Float32, Shape: []int64{1, 1, 4, 4}, ShapeKnown: true})
		mustSetInitializer(t, m, "W", tranche1Tensor(t, w, 1, 1, 2, 2))
		mustSetInitializer(t, m, "B", tranche1Tensor(t, []float32{100}, 1))
		mustAddNode(t, m, ONNXNode{
			Name: "conv", OpType: "Conv", Inputs: []string{"X", "W", "B"}, Outputs: []string{"Y"},
			Attributes: map[string]ONNXAttribute{
				"pads": {Name: "pads", Kind: ONNXAttributeInts, Ints: []int64{1, 1, 1, 1}},
			},
		})
	})
	out := tranche1Run(t, model, map[string]*tensor.Tensor{"X": tranche1Tensor(t, x, 1, 1, 3, 3)})

	// Ekspektasi manual: korelasi silang 2x2 dengan padding nol 1 di semua sisi + bias 100.
	want := make([]float32, 16)
	at := func(i, j int) float64 {
		if i < 0 || i >= 3 || j < 0 || j >= 3 {
			return 0
		}
		return float64(x[i*3+j])
	}
	for oy := 0; oy < 4; oy++ {
		for ox := 0; ox < 4; ox++ {
			sum := 0.0
			for ky := 0; ky < 2; ky++ {
				for kx := 0; kx < 2; kx++ {
					sum += at(oy+ky-1, ox+kx-1) * float64(w[ky*2+kx])
				}
			}
			want[oy*4+ox] = float32(sum + 100)
		}
	}
	tranche1CloseTo(t, tranche1Read(t, out["Y"]), want)
}

func TestONNXExecutorConvAsymmetricPadsRejected(t *testing.T) {
	model := tranche1Model(t, "conv-asym", func(m *ONNXModel) {
		mustAddInput(t, m, ONNXValueInfo{Name: "X", DType: dtype.Float32, Shape: []int64{1, 1, 3, 3}, ShapeKnown: true})
		mustAddOutput(t, m, ONNXValueInfo{Name: "Y", DType: dtype.Float32, ShapeKnown: false})
		mustSetInitializer(t, m, "W", tranche1Tensor(t, []float32{1, 0, 0, 1}, 1, 1, 2, 2))
		mustAddNode(t, m, ONNXNode{
			Name: "conv", OpType: "Conv", Inputs: []string{"X", "W"}, Outputs: []string{"Y"},
			Attributes: map[string]ONNXAttribute{
				"pads": {Name: "pads", Kind: ONNXAttributeInts, Ints: []int64{1, 0, 0, 0}},
			},
		})
	})
	executor, err := NewONNXExecutor(model, compute.NewReferenceCPUBackend())
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	defer executor.Close()
	_, err = executor.Run(context.Background(), map[string]*tensor.Tensor{
		"X": tranche1Tensor(t, []float32{1, 2, 3, 4, 5, 6, 7, 8, 9}, 1, 1, 3, 3),
	})
	if !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("asymmetric pads error = %v, want ErrUnsupportedOperation", err)
	}
}

func tranche2PoolModel(t *testing.T, op string, extra map[string]ONNXAttribute) *ONNXModel {
	t.Helper()
	return tranche1Model(t, op, func(m *ONNXModel) {
		mustAddInput(t, m, ONNXValueInfo{Name: "X", DType: dtype.Float32, Shape: []int64{1, 1, 4, 4}, ShapeKnown: true})
		mustAddOutput(t, m, ONNXValueInfo{Name: "Y", DType: dtype.Float32, Shape: []int64{1, 1, 2, 2}, ShapeKnown: true})
		attrs := map[string]ONNXAttribute{
			"kernel_shape": {Name: "kernel_shape", Kind: ONNXAttributeInts, Ints: []int64{2, 2}},
			"strides":      {Name: "strides", Kind: ONNXAttributeInts, Ints: []int64{2, 2}},
		}
		for k, v := range extra {
			attrs[k] = v
		}
		mustAddNode(t, m, ONNXNode{Name: "pool", OpType: op, Inputs: []string{"X"}, Outputs: []string{"Y"}, Attributes: attrs})
	})
}

func TestONNXExecutorPools(t *testing.T) {
	x := []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}
	out := tranche1Run(t, tranche2PoolModel(t, "MaxPool", nil), map[string]*tensor.Tensor{"X": tranche1Tensor(t, x, 1, 1, 4, 4)})
	tranche1CloseTo(t, tranche1Read(t, out["Y"]), []float32{6, 8, 14, 16})

	out = tranche1Run(t, tranche2PoolModel(t, "AveragePool", nil), map[string]*tensor.Tensor{"X": tranche1Tensor(t, x, 1, 1, 4, 4)})
	tranche1CloseTo(t, tranche1Read(t, out["Y"]), []float32{3.5, 5.5, 11.5, 13.5})

	// count_include_pad=true tetap ditolak executor (juga validator impor).
	model := tranche2PoolModel(t, "AveragePool", map[string]ONNXAttribute{
		"count_include_pad": {Name: "count_include_pad", Kind: ONNXAttributeInt, Int: 1},
	})
	executor, err := NewONNXExecutor(model, compute.NewReferenceCPUBackend())
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	defer executor.Close()
	if _, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"X": tranche1Tensor(t, x, 1, 1, 4, 4)}); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("count_include_pad error = %v, want ErrUnsupportedOperation", err)
	}
}

func TestONNXExecutorLayerNorm(t *testing.T) {
	model, err := NewONNXModel(8, 17, "layernorm")
	if err != nil {
		t.Fatalf("NewONNXModel: %v", err)
	}
	mustAddInput(t, model, ONNXValueInfo{Name: "X", DType: dtype.Float32, Shape: []int64{2, 3}, ShapeKnown: true})
	mustAddOutput(t, model, ONNXValueInfo{Name: "Y", DType: dtype.Float32, Shape: []int64{2, 3}, ShapeKnown: true})
	mustSetInitializer(t, model, "scale", tranche1Tensor(t, []float32{1, 2, 1}, 3))
	mustSetInitializer(t, model, "B", tranche1Tensor(t, []float32{0.5, 0, -0.5}, 3))
	mustAddNode(t, model, ONNXNode{Name: "ln", OpType: "LayerNorm", Inputs: []string{"X", "scale", "B"}, Outputs: []string{"Y"}})

	x := []float32{1, 2, 3, 4, 5, 6}
	want := make([]float32, 6)
	for row := 0; row < 2; row++ {
		mean := float64(x[row*3]+x[row*3+1]+x[row*3+2]) / 3
		variance := 0.0
		for j := 0; j < 3; j++ {
			d := float64(x[row*3+j]) - mean
			variance += d * d
		}
		variance /= 3
		scale := []float64{1, 2, 1}
		bias := []float64{0.5, 0, -0.5}
		for j := 0; j < 3; j++ {
			want[row*3+j] = float32((float64(x[row*3+j])-mean)/math.Sqrt(variance+1e-5)*scale[j] + bias[j])
		}
	}
	out := tranche1Run(t, model, map[string]*tensor.Tensor{"X": tranche1Tensor(t, x, 2, 3)})
	tranche1CloseTo(t, tranche1Read(t, out["Y"]), want)
}

func TestONNXExecutorGeluExact(t *testing.T) {
	model, err := NewONNXModel(8, 20, "gelu")
	if err != nil {
		t.Fatalf("NewONNXModel: %v", err)
	}
	mustAddInput(t, model, ONNXValueInfo{Name: "X", DType: dtype.Float32, Shape: []int64{4}, ShapeKnown: true})
	mustAddOutput(t, model, ONNXValueInfo{Name: "Y", DType: dtype.Float32, Shape: []int64{4}, ShapeKnown: true})
	mustAddNode(t, model, ONNXNode{Name: "gelu", OpType: "Gelu", Inputs: []string{"X"}, Outputs: []string{"Y"}})

	x := []float32{-1, 0, 1, 2}
	want := make([]float32, 4)
	for i, v := range x {
		want[i] = float32(0.5 * float64(v) * (1 + math.Erf(float64(v)/math.Sqrt2)))
	}
	out := tranche1Run(t, model, map[string]*tensor.Tensor{"X": tranche1Tensor(t, x, 4)})
	tranche1CloseTo(t, tranche1Read(t, out["Y"]), want)
}

func TestONNXTranche2RegistryAndNegotiation(t *testing.T) {
	for _, tc := range []struct {
		op    string
		opset int64
		below int64
	}{
		{"Concat", 13, 10},
		{"Conv", 13, 10},
		{"MaxPool", 13, 10},
		{"AveragePool", 13, 10},
		{"LayerNorm", 17, 16},
		{"Gelu", 20, 19},
	} {
		if _, ok := LookupExecutableOperator("", tc.op, tc.opset); !ok {
			t.Fatalf("operator %s not executable at opset %d", tc.op, tc.opset)
		}
		if _, ok := LookupExecutableOperator("", tc.op, tc.below); ok {
			t.Fatalf("operator %s must not be executable below opset %d", tc.op, tc.opset)
		}
	}

	// Negosiasi Concat dan Conv pada graf satu node dengan bentuk
	// terdeklarasi melaporkan backend referensi fully-capable.
	concatModel := tranche1Model(t, "concat-neg", func(m *ONNXModel) {
		mustAddInput(t, m, ONNXValueInfo{Name: "A", DType: dtype.Float32, Shape: []int64{2, 2}, ShapeKnown: true})
		mustAddOutput(t, m, ONNXValueInfo{Name: "Y", DType: dtype.Float32, Shape: []int64{2, 3}, ShapeKnown: true})
		mustSetInitializer(t, m, "B", tranche1Tensor(t, []float32{5, 6}, 2, 1))
		mustAddNode(t, m, ONNXNode{
			Name: "cat", OpType: "Concat", Inputs: []string{"A", "B"}, Outputs: []string{"Y"},
			Attributes: map[string]ONNXAttribute{"axis": {Name: "axis", Kind: ONNXAttributeInt, Int: 1}},
		})
	})
	negotiation, err := NegotiateONNXCapabilities(concatModel, []compute.Backend{compute.NewReferenceCPUBackend()})
	if err != nil {
		t.Fatalf("NegotiateONNXCapabilities concat: %v", err)
	}
	if negotiation.Recommended == "" || !negotiation.Backends[0].FullyCapable {
		t.Fatalf("concat negotiation = %+v, want fully capable", negotiation)
	}
}
