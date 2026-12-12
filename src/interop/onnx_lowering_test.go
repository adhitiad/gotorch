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

// Test lowering T42.4: graf ONNX yang sama dieksekusi lewat IR compiler
// (RunCompiledONNX) dan lewat ONNXExecutor harus menghasilkan nilai yang
// sama; operator di luar subset compiler harus gagal lowering sebelum
// eksekusi, dan hanya berjalan lewat fallback bila diminta eksplisit.

func loweringRunExecutor(t *testing.T, model *ONNXModel, inputs map[string]*tensor.Tensor) map[string]*tensor.Tensor {
	t.Helper()
	executor, err := NewONNXExecutor(model, compute.NewReferenceCPUBackend())
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	defer executor.Close()
	outputs, err := executor.Run(context.Background(), inputs)
	if err != nil {
		t.Fatalf("executor Run: %v", err)
	}
	t.Cleanup(func() {
		for _, out := range outputs {
			_ = out.Close()
		}
	})
	return outputs
}

func loweringCloseOutputs(t *testing.T, outputs map[string]*tensor.Tensor) {
	t.Helper()
	for _, out := range outputs {
		_ = out.Close()
	}
}

func TestRunCompiledONNXParityWithExecutor(t *testing.T) {
	// Gemm(transB, alpha, beta+bias) -> Softmax; dan Reshape+Transpose chain.
	model := tranche1Model(t, "lower-parity", func(m *ONNXModel) {
		mustAddInput(t, m, ONNXValueInfo{Name: "A", DType: dtype.Float32, Shape: []int64{2, 3}, ShapeKnown: true})
		mustAddOutput(t, m, ONNXValueInfo{Name: "Y", DType: dtype.Float32, Shape: []int64{2, 2}, ShapeKnown: true})
		mustSetInitializer(t, m, "B", tranche1Tensor(t, []float32{1, 2, 3, 4, 5, 6}, 2, 3))
		mustSetInitializer(t, m, "C", tranche1Tensor(t, []float32{10, 20}, 2))
		if err := m.AddValueInfo(ONNXValueInfo{Name: "H", DType: dtype.Float32, Shape: []int64{2, 2}, ShapeKnown: true}); err != nil {
			t.Fatal(err)
		}
		mustAddNode(t, m, ONNXNode{
			Name: "gemm", OpType: "Gemm", Inputs: []string{"A", "B", "C"}, Outputs: []string{"H"},
			Attributes: map[string]ONNXAttribute{
				"transB": {Name: "transB", Kind: ONNXAttributeInt, Int: 1},
				"alpha":  {Name: "alpha", Kind: ONNXAttributeFloat, Float: 2},
				"beta":   {Name: "beta", Kind: ONNXAttributeFloat, Float: 0.5},
			},
		})
		mustAddNode(t, m, ONNXNode{
			Name: "sm", OpType: "Softmax", Inputs: []string{"H"}, Outputs: []string{"Y"},
			Attributes: map[string]ONNXAttribute{"axis": {Name: "axis", Kind: ONNXAttributeInt, Int: 1}},
		})
	})

	a1 := tranche1Tensor(t, []float32{1, 0, 1, 0, 1, 0}, 2, 3)
	compiled, report, err := RunCompiledONNX(context.Background(), model, map[string]*tensor.Tensor{"A": a1}, ONNXLoweringOptions{})
	if err != nil {
		t.Fatalf("RunCompiledONNX: %v (report %+v)", err, report)
	}
	defer loweringCloseOutputs(t, compiled)
	if report.FallbackUsed {
		t.Fatalf("fallback must not be used for fully lowerable graph: %+v", report)
	}
	if len(report.LoweredOps) != 2 {
		t.Fatalf("LoweredOps = %v, want [Gemm Softmax]", report.LoweredOps)
	}

	a2 := tranche1Tensor(t, []float32{1, 0, 1, 0, 1, 0}, 2, 3)
	direct := loweringRunExecutor(t, model, map[string]*tensor.Tensor{"A": a2})
	tranche1CloseTo(t, tranche1Read(t, compiled["Y"]), tranche1Read(t, direct["Y"]))

	// Determinisme pemetaan: lowering kedua kali menghasilkan mapping sama.
	_, report2, err := LowerONNXModel(model)
	if err != nil {
		t.Fatalf("second LowerONNXModel: %v", err)
	}
	if len(report2.ValueMapping) != len(report.ValueMapping) {
		t.Fatalf("value mapping size differs between lowerings: %v vs %v", report2.ValueMapping, report.ValueMapping)
	}
	for name, id := range report.ValueMapping {
		if report2.ValueMapping[name] != id {
			t.Fatalf("value %q id differs: %d vs %d", name, id, report2.ValueMapping[name])
		}
	}
}

func TestRunCompiledONNXReshapeTransposeConvChain(t *testing.T) {
	model := tranche1Model(t, "lower-chain", func(m *ONNXModel) {
		mustAddInput(t, m, ONNXValueInfo{Name: "X", DType: dtype.Float32, Shape: []int64{1, 1, 4, 4}, ShapeKnown: true})
		mustAddOutput(t, m, ONNXValueInfo{Name: "Y", DType: dtype.Float32, Shape: []int64{1, 3, 3, 1}, ShapeKnown: true})
		mustSetInitializer(t, m, "W", tranche1Tensor(t, []float32{1, 0, 0, 1}, 1, 1, 2, 2))
		mustSetInitializer(t, m, "B", tranche1Tensor(t, []float32{100}, 1))
		shapeTensor, err := tensor.From([]int64{1, 1, 3, 3}, 4)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = shapeTensor.Close() })
		mustSetInitializer(t, m, "shape", shapeTensor)
		if err := m.AddValueInfo(ONNXValueInfo{Name: "C", DType: dtype.Float32, Shape: []int64{1, 1, 3, 3}, ShapeKnown: true}); err != nil {
			t.Fatal(err)
		}
		if err := m.AddValueInfo(ONNXValueInfo{Name: "R", DType: dtype.Float32, Shape: []int64{1, 1, 3, 3}, ShapeKnown: true}); err != nil {
			t.Fatal(err)
		}
		mustAddNode(t, m, ONNXNode{Name: "conv", OpType: "Conv", Inputs: []string{"X", "W", "B"}, Outputs: []string{"C"}})
		mustAddNode(t, m, ONNXNode{Name: "rs", OpType: "Reshape", Inputs: []string{"C", "shape"}, Outputs: []string{"R"}})
		mustAddNode(t, m, ONNXNode{
			Name: "tr", OpType: "Transpose", Inputs: []string{"R"}, Outputs: []string{"Y"},
			Attributes: map[string]ONNXAttribute{"perm": {Name: "perm", Kind: ONNXAttributeInts, Ints: []int64{0, 2, 3, 1}}},
		})
	})
	xVals := make([]float32, 16)
	for i := range xVals {
		xVals[i] = float32(i + 1)
	}
	compiled, _, err := RunCompiledONNX(context.Background(), model, map[string]*tensor.Tensor{"X": tranche1Tensor(t, xVals, 1, 1, 4, 4)}, ONNXLoweringOptions{})
	if err != nil {
		t.Fatalf("RunCompiledONNX chain: %v", err)
	}
	defer loweringCloseOutputs(t, compiled)
	direct := loweringRunExecutor(t, model, map[string]*tensor.Tensor{"X": tranche1Tensor(t, xVals, 1, 1, 4, 4)})
	tranche1CloseTo(t, tranche1Read(t, compiled["Y"]), tranche1Read(t, direct["Y"]))
}

func TestLowerONNXUnsupportedFailsBeforeExecution(t *testing.T) {
	// QLinearAdd tidak punya lowering compiler: harus gagal di muka dengan
	// daftar UnsupportedOps, dan hanya berjalan lewat fallback eksplisit.
	// Model dibangun sebagai literal (pola test registry): builder
	// AddNode menolak QLinearAdd karena tidak ada di matriks kompatibilitas,
	// padahal executor registry menerimanya.
	model := &ONNXModel{
		IRVersion: 8,
		Opsets:    map[string]int64{"": 13},
		Name:      "qladd",
		Inputs: []ONNXValueInfo{
			{Name: "A", DType: dtype.Uint8, Shape: []int64{2}, ShapeKnown: true},
		},
		Outputs: []ONNXValueInfo{
			{Name: "Y", DType: dtype.Uint8, Shape: []int64{2}, ShapeKnown: true},
		},
		Nodes: []ONNXNode{
			{
				// Urutan input mengikuti konvensi executor yang ada:
				// A, B, a_scale, b_scale, [a_zp, b_zp, c_scale, c_zp];
				// c_scale default a_scale+b_scale = 1 di sini.
				Name: "qadd", OpType: "QLinearAdd",
				Inputs: []string{"A", "B", "a_scale", "b_scale"}, Outputs: []string{"Y"},
			},
		},
		initializers: map[string]*tensor.Tensor{
			"B":       mustUint8Tensor(t, []uint8{10, 20}, 2),
			"a_scale": tranche1Tensor(t, []float32{0.5}, 1),
			"b_scale": tranche1Tensor(t, []float32{0.5}, 1),
		},
		limits: DefaultONNXLimits(),
	}

	_, report, err := LowerONNXModel(model)
	if !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("LowerONNXModel error = %v, want ErrUnsupportedOperation", err)
	}
	if len(report.UnsupportedOps) != 1 || report.UnsupportedOps[0] != "QLinearAdd" {
		t.Fatalf("UnsupportedOps = %v, want [QLinearAdd]", report.UnsupportedOps)
	}

	// Tanpa fallback: gagal sebelum eksekusi.
	a := mustUint8Tensor(t, []uint8{30, 40}, 2)
	if _, _, err := RunCompiledONNX(context.Background(), model, map[string]*tensor.Tensor{"A": a}, ONNXLoweringOptions{}); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("RunCompiledONNX without fallback error = %v, want ErrUnsupportedOperation", err)
	}

	// Dengan fallback eksplisit: berhasil lewat ONNXExecutor dan dilaporkan.
	a2 := mustUint8Tensor(t, []uint8{30, 40}, 2)
	outputs, report2, err := RunCompiledONNX(context.Background(), model, map[string]*tensor.Tensor{"A": a2}, ONNXLoweringOptions{AllowExecutorFallback: true})
	if err != nil {
		t.Fatalf("RunCompiledONNX with fallback: %v", err)
	}
	defer loweringCloseOutputs(t, outputs)
	if !report2.FallbackUsed || report2.FallbackReason == "" {
		t.Fatalf("fallback report = %+v, want FallbackUsed with reason", report2)
	}
	// (30*0.5 + 10*0.5)/1 = 20; (40*0.5+20*0.5)/1 = 30 (tanpa zero-point).
	values, err := tensor.Read[uint8](outputs["Y"])
	if err != nil {
		t.Fatalf("Read fallback output: %v", err)
	}
	if len(values) != 2 || values[0] != 20 || values[1] != 30 {
		t.Fatalf("fallback output = %v, want [20 30]", values)
	}
}

func mustUint8Tensor(t *testing.T, values []uint8, dims ...int64) *tensor.Tensor {
	t.Helper()
	value, err := tensor.From(values, dims...)
	if err != nil {
		t.Fatalf("tensor.From uint8: %v", err)
	}
	t.Cleanup(func() { _ = value.Close() })
	return value
}

func TestLowerONNXDynamicShapeRejected(t *testing.T) {
	// Literal model: builder AddInput sendiri menolak dimensi -1, padahal
	// importer ONNX menerimanya sebagai dim_param — jalur inilah yang
	// harus ditolak lowering secara eksplisit.
	model := &ONNXModel{
		IRVersion: 8,
		Opsets:    map[string]int64{"": 13},
		Name:      "dyn",
		Inputs: []ONNXValueInfo{
			{Name: "X", DType: dtype.Float32, Shape: []int64{-1, 8}, ShapeKnown: true},
		},
		Outputs: []ONNXValueInfo{
			{Name: "Y", DType: dtype.Float32, Shape: []int64{-1, 8}, ShapeKnown: true},
		},
		Nodes: []ONNXNode{
			{Name: "relu", OpType: "Relu", Inputs: []string{"X"}, Outputs: []string{"Y"}},
		},
		initializers: map[string]*tensor.Tensor{},
		limits:       DefaultONNXLimits(),
	}
	if _, _, err := LowerONNXModel(model); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("dynamic shape lowering error = %v, want ErrUnsupportedOperation", err)
	}
}
