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

// Test ONNX tranche T42.1: Gemm/Reshape/Transpose/Softmax/LogSoftmax
// dieksekusi oleh registry tertutup dengan paritas terhadap formula
// independen yang dihitung langsung di test (bukan lewat operasi
// GoTorch yang sama dengan executor).

func tranche1Tensor(t *testing.T, values []float32, dims ...int64) *tensor.Tensor {
	t.Helper()
	value, err := tensor.From(values, dims...)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	t.Cleanup(func() { _ = value.Close() })
	return value
}

func tranche1Run(t *testing.T, model *ONNXModel, inputs map[string]*tensor.Tensor) map[string]*tensor.Tensor {
	t.Helper()
	executor, err := NewONNXExecutor(model, compute.NewReferenceCPUBackend())
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	defer executor.Close()
	outputs, err := executor.Run(context.Background(), inputs)
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	t.Cleanup(func() {
		for _, out := range outputs {
			_ = out.Close()
		}
	})
	return outputs
}

func tranche1Read(t *testing.T, value *tensor.Tensor) []float32 {
	t.Helper()
	values, err := tensor.Read[float32](value)
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	return values
}

func tranche1CloseTo(t *testing.T, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("len got %d want %d (%v vs %v)", len(got), len(want), got, want)
	}
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > 1e-5+1e-5*math.Abs(float64(want[i])) {
			t.Fatalf("value[%d] = %v, want %v (all got %v want %v)", i, got[i], want[i], got, want)
		}
	}
}

func tranche1Model(t *testing.T, name string, build func(m *ONNXModel)) *ONNXModel {
	t.Helper()
	model, err := NewONNXModel(8, 13, name)
	if err != nil {
		t.Fatalf("NewONNXModel: %v", err)
	}
	build(model)
	return model
}

func mustAddInput(t *testing.T, m *ONNXModel, info ONNXValueInfo) {
	t.Helper()
	if err := m.AddInput(info); err != nil {
		t.Fatalf("AddInput %s: %v", info.Name, err)
	}
}

func mustAddOutput(t *testing.T, m *ONNXModel, info ONNXValueInfo) {
	t.Helper()
	if err := m.AddOutput(info); err != nil {
		t.Fatalf("AddOutput %s: %v", info.Name, err)
	}
}

func mustSetInitializer(t *testing.T, m *ONNXModel, name string, value *tensor.Tensor) {
	t.Helper()
	if err := m.SetInitializer(name, value); err != nil {
		t.Fatalf("SetInitializer %s: %v", name, err)
	}
}

func mustAddNode(t *testing.T, m *ONNXModel, node ONNXNode) {
	t.Helper()
	if err := m.AddNode(node); err != nil {
		t.Fatalf("AddNode %s (%s): %v", node.Name, node.OpType, err)
	}
}

func TestONNXExecutorGemm(t *testing.T) {
	model := tranche1Model(t, "gemm-basic", func(m *ONNXModel) {
		if err := m.AddInput(ONNXValueInfo{Name: "A", DType: dtype.Float32, Shape: []int64{2, 2}, ShapeKnown: true}); err != nil {
			t.Fatal(err)
		}
		if err := m.AddOutput(ONNXValueInfo{Name: "Y", DType: dtype.Float32, Shape: []int64{2, 2}, ShapeKnown: true}); err != nil {
			t.Fatal(err)
		}
		if err := m.SetInitializer("B", tranche1Tensor(t, []float32{5, 6, 7, 8}, 2, 2)); err != nil {
			t.Fatal(err)
		}
		if err := m.AddNode(ONNXNode{Name: "gemm", OpType: "Gemm", Inputs: []string{"A", "B"}, Outputs: []string{"Y"}}); err != nil {
			t.Fatal(err)
		}
	})
	out := tranche1Run(t, model, map[string]*tensor.Tensor{
		"A": tranche1Tensor(t, []float32{1, 2, 3, 4}, 2, 2),
	})
	tranche1CloseTo(t, tranche1Read(t, out["Y"]), []float32{19, 22, 43, 50})
}

func TestONNXExecutorGemmTransBAlphaBetaBias(t *testing.T) {
	// A [2,3], B disimpan transposed [N=2,K=3] = [[1,2,3],[4,5,6]],
	// C=[10,20], alpha=2, beta=0.5.
	// B efektif [3,2] = [[1,4],[2,5],[3,6]].
	// A@B = [[1+0+3, 4+0+6], [0+2+0, 0+5+0]] dengan A=[[1,0,1],[0,1,0]]
	//     = [[4,10],[2,5]]; Y = 2*AB + 0.5*C = [[8+5,20+10],[4+5,10+10]].
	model := tranche1Model(t, "gemm-transb", func(m *ONNXModel) {
		mustAddInput(t, m, ONNXValueInfo{Name: "A", DType: dtype.Float32, Shape: []int64{2, 3}, ShapeKnown: true})
		mustAddOutput(t, m, ONNXValueInfo{Name: "Y", DType: dtype.Float32, Shape: []int64{2, 2}, ShapeKnown: true})
		mustSetInitializer(t, m, "B", tranche1Tensor(t, []float32{1, 2, 3, 4, 5, 6}, 2, 3))
		mustSetInitializer(t, m, "C", tranche1Tensor(t, []float32{10, 20}, 2))
		mustAddNode(t, m, ONNXNode{
			Name: "gemm", OpType: "Gemm", Inputs: []string{"A", "B", "C"}, Outputs: []string{"Y"},
			Attributes: map[string]ONNXAttribute{
				"transB": {Name: "transB", Kind: ONNXAttributeInt, Int: 1},
				"alpha":  {Name: "alpha", Kind: ONNXAttributeFloat, Float: 2},
				"beta":   {Name: "beta", Kind: ONNXAttributeFloat, Float: 0.5},
			},
		})
	})
	out := tranche1Run(t, model, map[string]*tensor.Tensor{
		"A": tranche1Tensor(t, []float32{1, 0, 1, 0, 1, 0}, 2, 3),
	})
	tranche1CloseTo(t, tranche1Read(t, out["Y"]), []float32{13, 30, 9, 20})
}

func TestONNXExecutorGemmTransARejected(t *testing.T) {
	model := tranche1Model(t, "gemm-transa", func(m *ONNXModel) {
		mustAddInput(t, m, ONNXValueInfo{Name: "A", DType: dtype.Float32, Shape: []int64{2, 2}, ShapeKnown: true})
		mustAddOutput(t, m, ONNXValueInfo{Name: "Y", DType: dtype.Float32, Shape: []int64{2, 2}, ShapeKnown: true})
		mustSetInitializer(t, m, "B", tranche1Tensor(t, []float32{1, 0, 0, 1}, 2, 2))
		mustAddNode(t, m, ONNXNode{
			Name: "gemm", OpType: "Gemm", Inputs: []string{"A", "B"}, Outputs: []string{"Y"},
			Attributes: map[string]ONNXAttribute{"transA": {Name: "transA", Kind: ONNXAttributeInt, Int: 1}},
		})
	})
	executor, err := NewONNXExecutor(model, compute.NewReferenceCPUBackend())
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	defer executor.Close()
	_, err = executor.Run(context.Background(), map[string]*tensor.Tensor{
		"A": tranche1Tensor(t, []float32{1, 2, 3, 4}, 2, 2),
	})
	if !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("transA run error = %v, want ErrUnsupportedOperation", err)
	}
}

func TestONNXExecutorReshape(t *testing.T) {
	build := func(shapeVals []int64) *ONNXModel {
		return tranche1Model(t, "reshape", func(m *ONNXModel) {
			mustAddInput(t, m, ONNXValueInfo{Name: "X", DType: dtype.Float32, Shape: []int64{2, 6}, ShapeKnown: true})
			mustAddOutput(t, m, ONNXValueInfo{Name: "Y", DType: dtype.Float32, ShapeKnown: false})
			shapeTensor, err := tensor.From(shapeVals, int64(len(shapeVals)))
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = shapeTensor.Close() })
			if err := m.SetInitializer("shape", shapeTensor); err != nil {
				t.Fatal(err)
			}
			if err := m.AddNode(ONNXNode{Name: "rs", OpType: "Reshape", Inputs: []string{"X", "shape"}, Outputs: []string{"Y"}}); err != nil {
				t.Fatal(err)
			}
		})
	}
	in := []float32{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}

	out := tranche1Run(t, build([]int64{3, -1}), map[string]*tensor.Tensor{"X": tranche1Tensor(t, in, 2, 6)})
	tranche1CloseTo(t, tranche1Read(t, out["Y"]), in)
	if dims, err := out["Y"].Metadata(); err != nil || dims.Shape().Dims()[0] != 3 || dims.Shape().Dims()[1] != 4 {
		t.Fatalf("reshape [3,-1] dims = %v err=%v, want [3 4]", dims.Shape().Dims(), err)
	}

	out = tranche1Run(t, build([]int64{0, -1}), map[string]*tensor.Tensor{"X": tranche1Tensor(t, in, 2, 6)})
	if dims, err := out["Y"].Metadata(); err != nil || dims.Shape().Dims()[0] != 2 || dims.Shape().Dims()[1] != 6 {
		t.Fatalf("reshape [0,-1] dims = %v err=%v, want [2 6] (0 copies input dim)", dims.Shape().Dims(), err)
	}
	tranche1CloseTo(t, tranche1Read(t, out["Y"]), in)

	// Jumlah elemen tidak cocok harus ditolak.
	executor, err := NewONNXExecutor(build([]int64{5}), compute.NewReferenceCPUBackend())
	if err != nil {
		t.Fatalf("NewONNXExecutor bad reshape: %v", err)
	}
	defer executor.Close()
	if _, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"X": tranche1Tensor(t, in, 2, 6)}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("bad reshape numel error = %v, want ErrInvalidArgument", err)
	}
}

func TestONNXExecutorTranspose(t *testing.T) {
	model := tranche1Model(t, "transpose", func(m *ONNXModel) {
		mustAddInput(t, m, ONNXValueInfo{Name: "X", DType: dtype.Float32, Shape: []int64{2, 3}, ShapeKnown: true})
		mustAddOutput(t, m, ONNXValueInfo{Name: "Y", DType: dtype.Float32, Shape: []int64{3, 2}, ShapeKnown: true})
		mustAddNode(t, m, ONNXNode{
			Name: "tr", OpType: "Transpose", Inputs: []string{"X"}, Outputs: []string{"Y"},
			Attributes: map[string]ONNXAttribute{"perm": {Name: "perm", Kind: ONNXAttributeInts, Ints: []int64{1, 0}}},
		})
	})
	out := tranche1Run(t, model, map[string]*tensor.Tensor{
		"X": tranche1Tensor(t, []float32{0, 1, 2, 3, 4, 5}, 2, 3),
	})
	tranche1CloseTo(t, tranche1Read(t, out["Y"]), []float32{0, 3, 1, 4, 2, 5})
}

func TestONNXExecutorSoftmaxAndLogSoftmax(t *testing.T) {
	input := []float32{1, 2, 3, 4, 5, 6}
	build := func(op string, axis int64) *ONNXModel {
		return tranche1Model(t, op, func(m *ONNXModel) {
			mustAddInput(t, m, ONNXValueInfo{Name: "X", DType: dtype.Float32, Shape: []int64{2, 3}, ShapeKnown: true})
			mustAddOutput(t, m, ONNXValueInfo{Name: "Y", DType: dtype.Float32, Shape: []int64{2, 3}, ShapeKnown: true})
			mustAddNode(t, m, ONNXNode{
				Name: "act", OpType: op, Inputs: []string{"X"}, Outputs: []string{"Y"},
				Attributes: map[string]ONNXAttribute{"axis": {Name: "axis", Kind: ONNXAttributeInt, Int: axis}},
			})
		})
	}
	expectedSoftmax := make([]float32, 6)
	expectedLog := make([]float32, 6)
	for row := 0; row < 2; row++ {
		max := float64(input[row*3])
		for j := 0; j < 3; j++ {
			if v := float64(input[row*3+j]); v > max {
				max = v
			}
		}
		sum := 0.0
		for j := 0; j < 3; j++ {
			sum += math.Exp(float64(input[row*3+j]) - max)
		}
		logSum := max + math.Log(sum)
		for j := 0; j < 3; j++ {
			expectedSoftmax[row*3+j] = float32(math.Exp(float64(input[row*3+j]) - logSum))
			expectedLog[row*3+j] = float32(float64(input[row*3+j]) - logSum)
		}
	}

	out := tranche1Run(t, build("Softmax", 1), map[string]*tensor.Tensor{"X": tranche1Tensor(t, input, 2, 3)})
	tranche1CloseTo(t, tranche1Read(t, out["Y"]), expectedSoftmax)

	out = tranche1Run(t, build("LogSoftmax", -1), map[string]*tensor.Tensor{"X": tranche1Tensor(t, input, 2, 3)})
	tranche1CloseTo(t, tranche1Read(t, out["Y"]), expectedLog)
}

func TestONNXTranche1RegistryAndRoundTrip(t *testing.T) {
	for _, op := range []string{"Gemm", "Reshape", "Transpose", "Softmax", "LogSoftmax"} {
		if _, ok := LookupExecutableOperator("", op, 13); !ok {
			t.Fatalf("operator %s not in executable registry at opset 13", op)
		}
	}
	if err := ValidateExecutableOperator("", "Gemm", 13, dtype.Int32); !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("Gemm int32 validate error = %v, want ErrUnsupportedDType", err)
	}

	// Round-trip: Gemm -> Softmax model dibangun, dimarshal, di-parse ulang,
	// dan dieksekusi dengan hasil identik.
	model := tranche1Model(t, "roundtrip", func(m *ONNXModel) {
		mustAddInput(t, m, ONNXValueInfo{Name: "A", DType: dtype.Float32, Shape: []int64{2, 2}, ShapeKnown: true})
		mustAddOutput(t, m, ONNXValueInfo{Name: "Y", DType: dtype.Float32, Shape: []int64{2, 2}, ShapeKnown: true})
		mustSetInitializer(t, m, "B", tranche1Tensor(t, []float32{1, 0, 0, 1}, 2, 2))
		if err := m.AddValueInfo(ONNXValueInfo{Name: "H", DType: dtype.Float32, Shape: []int64{2, 2}, ShapeKnown: true}); err != nil {
			t.Fatal(err)
		}
		mustAddNode(t, m, ONNXNode{Name: "gemm", OpType: "Gemm", Inputs: []string{"A", "B"}, Outputs: []string{"H"}})
		mustAddNode(t, m, ONNXNode{
			Name: "sm", OpType: "Softmax", Inputs: []string{"H"}, Outputs: []string{"Y"},
			Attributes: map[string]ONNXAttribute{"axis": {Name: "axis", Kind: ONNXAttributeInt, Int: 1}},
		})
	})
	data, err := MarshalONNX(model)
	if err != nil {
		t.Fatalf("MarshalONNX: %v", err)
	}
	parsed, err := ParseONNX(data, DefaultONNXLimits())
	if err != nil {
		t.Fatalf("ParseONNX round-trip: %v", err)
	}
	defer parsed.Close()
	direct := tranche1Run(t, model, map[string]*tensor.Tensor{"A": tranche1Tensor(t, []float32{1, 2, 3, 4}, 2, 2)})
	roundTripped := tranche1Run(t, parsed, map[string]*tensor.Tensor{"A": tranche1Tensor(t, []float32{1, 2, 3, 4}, 2, 2)})
	tranche1CloseTo(t, tranche1Read(t, roundTripped["Y"]), tranche1Read(t, direct["Y"]))

	negotiation, err := NegotiateONNXCapabilities(parsed, []compute.Backend{compute.NewReferenceCPUBackend()})
	if err != nil {
		t.Fatalf("NegotiateONNXCapabilities: %v", err)
	}
	if negotiation.Recommended == "" || len(negotiation.Backends) != 1 || !negotiation.Backends[0].FullyCapable {
		t.Fatalf("negotiation = %+v, want fully capable reference backend for Gemm+Softmax graph", negotiation)
	}
}
