package interop

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

func mustTensorF32(t *testing.T, values []float32, dims ...int64) *tensor.Tensor {
	t.Helper()
	v, err := tensor.From(values, dims...)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	return v
}

func TestExecutableRegistryClosedAndValid(t *testing.T) {
	if err := ValidateMatrix(); err != nil {
		t.Fatalf("ValidateMatrix: %v", err)
	}
	ops := ExecutableOperators()
	if len(ops) == 0 {
		t.Fatal("executable registry must not be empty")
	}
	seen := make(map[string]struct{}, len(ops))
	for _, op := range ops {
		if err := op.Validate(); err != nil {
			t.Fatalf("registry entry %q invalid: %v", op.ONNXOp, err)
		}
		if _, dup := seen[op.ONNXOp]; dup {
			t.Fatalf("duplicate executable operator %q", op.ONNXOp)
		}
		seen[op.ONNXOp] = struct{}{}
		if op.Domain != "" {
			t.Fatalf("executable operator %q domain = %q, want default", op.ONNXOp, op.Domain)
		}
	}
	// Ops yang diparsing tetapi belum dapat dieksekusi tidak boleh ada di
	// registry (tertutup): Conv, MaxPool, LayerNorm, Gelu, dan kawanannya
	// harus ditolak executor secara eksplisit. (Gemm/Reshape/Transpose/
	// Softmax/LogSoftmax menjadi executable pada tranche T42.1.)
	for _, op := range []string{"Concat", "Conv", "MaxPool", "AveragePool", "LayerNorm", "Gelu", "QLinearConv"} {
		if _, ok := LookupExecutableOperator("", op, 22); ok {
			t.Fatalf("operator %q must not be in the closed executable registry", op)
		}
		if err := ValidateExecutableOperator("", op, 22, dtype.Float32); !errors.Is(err, errs.ErrUnsupportedOperation) {
			t.Fatalf("ValidateExecutableOperator(%q): got %v, want ErrUnsupportedOperation", op, err)
		}
	}
}

func TestExecutableRegistryOpsetAndDomain(t *testing.T) {
	if _, ok := LookupExecutableOperator("", "QuantizeLinear", 12); ok {
		t.Fatal("QuantizeLinear at opset 12 must not be found (min 13)")
	}
	if _, ok := LookupExecutableOperator("", "QuantizeLinear", 13); !ok {
		t.Fatal("QuantizeLinear at opset 13 must be found")
	}
	if _, ok := LookupExecutableOperator("custom.domain", "Add", 13); ok {
		t.Fatal("custom domain must never be executable")
	}
	if err := ValidateExecutableOperator("custom.domain", "Add", 13, dtype.Float32); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("custom domain validation: got %v, want ErrUnsupportedOperation", err)
	}
	if err := ValidateExecutableOperator("", "QuantizeLinear", 13, dtype.Float64); !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("QuantizeLinear f64: got %v, want ErrUnsupportedDType", err)
	}
	if err := ValidateExecutableOperator("", "QuantizeLinear", 13, dtype.Float32); err != nil {
		t.Fatalf("QuantizeLinear f32: %v", err)
	}
	if err := ValidateExecutableOperator("", "DequantizeLinear", 13, dtype.Int8); err != nil {
		t.Fatalf("DequantizeLinear int8: %v", err)
	}
}

func TestExecutableOperatorsDefensiveCopy(t *testing.T) {
	ops := ExecutableOperators()
	ops[0].ONNXOp = "Mutated"
	ops[0].InputDTypes[0] = dtype.Int64
	ops[0].AllowedAttributes = append(ops[0].AllowedAttributes, "bogus")
	second := ExecutableOperators()
	if second[0].ONNXOp == "Mutated" || second[0].InputDTypes[0] == dtype.Int64 {
		t.Fatal("ExecutableOperators returned mutable registry state")
	}
}

func TestONNXExecutorRejectsNonRegistryOperator(t *testing.T) {
	model := &ONNXModel{
		IRVersion: 8,
		Opsets:    map[string]int64{"": 13},
		Name:      "gemm-test",
		Inputs: []ONNXValueInfo{
			{Name: "x", DType: dtype.Float32, Shape: []int64{2, 2}, ShapeKnown: true},
		},
		Outputs: []ONNXValueInfo{
			{Name: "y", DType: dtype.Float32, Shape: []int64{2, 2}, ShapeKnown: true},
		},
		Nodes: []ONNXNode{
			{
				// Conv tetap parse-only setelah tranche T42.1 (Gemm kini
				// executable); uji ini menjaga penolakan registry tertutup.
				Name:       "conv",
				OpType:     "Conv",
				Inputs:     []string{"x", "w"},
				Outputs:    []string{"y"},
				Attributes: map[string]ONNXAttribute{},
				GoTorchOp:  nn.OpConv2D,
				Status:     StatusExperimental,
			},
		},
		initializers: map[string]*tensor.Tensor{},
		limits:       DefaultONNXLimits(),
	}
	w := mustTensorF32(t, []float32{1, 0, 0, 1}, 2, 2)
	defer w.Close()
	model.initializers["w"] = w

	executor, err := NewONNXExecutor(model, compute.NewReferenceCPUBackend())
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	defer executor.Close()
	x := mustTensorF32(t, []float32{1, 2, 3, 4}, 2, 2)
	defer x.Close()
	if _, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"x": x}); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("Conv via executor: got %v, want ErrUnsupportedOperation (closed registry)", err)
	}
}

func TestONNXExecutorRejectsUnknownAttribute(t *testing.T) {
	model := newTestONNXModelAdd()
	model.Nodes[0].Attributes["bogus"] = ONNXAttribute{Name: "bogus", Kind: ONNXAttributeInt, Int: 1}
	w := mustTensorF32(t, []float32{1, 2, 3, 4}, 2, 2)
	defer w.Close()
	model.initializers["w"] = w

	executor, err := NewONNXExecutor(model, compute.NewReferenceCPUBackend())
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	defer executor.Close()
	x := mustTensorF32(t, []float32{1, 2, 3, 4}, 2, 2)
	defer x.Close()
	if _, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"x": x}); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("unknown attribute: got %v, want ErrUnsupportedOperation", err)
	}
}

func TestONNXExecutorReluViaReferenceBackend(t *testing.T) {
	model := &ONNXModel{
		IRVersion: 8,
		Opsets:    map[string]int64{"": 13},
		Name:      "relu-test",
		Inputs: []ONNXValueInfo{
			{Name: "x", DType: dtype.Float32, Shape: []int64{4}, ShapeKnown: true},
		},
		Outputs: []ONNXValueInfo{
			{Name: "y", DType: dtype.Float32, Shape: []int64{4}, ShapeKnown: true},
		},
		Nodes: []ONNXNode{
			{
				Name:       "relu",
				OpType:     "Relu",
				Inputs:     []string{"x"},
				Outputs:    []string{"y"},
				Attributes: map[string]ONNXAttribute{},
				GoTorchOp:  nn.OpReLU,
				Status:     StatusExperimental,
			},
		},
		initializers: map[string]*tensor.Tensor{},
		limits:       DefaultONNXLimits(),
	}
	executor, err := NewONNXExecutor(model, compute.NewReferenceCPUBackend())
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	defer executor.Close()
	x := mustTensorF32(t, []float32{-1, 2, -3, 4}, 4)
	defer x.Close()
	outputs, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"x": x})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	vals, err := tensor.Read[float32](outputs["y"])
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	want := []float32{0, 2, 0, 4}
	for i := range want {
		if vals[i] != want[i] {
			t.Fatalf("vals[%d] = %f, want %f", i, vals[i], want[i])
		}
	}
}

func TestONNXExecutorReduceSumAxesInput(t *testing.T) {
	model := &ONNXModel{
		IRVersion: 8,
		Opsets:    map[string]int64{"": 13},
		Name:      "reduce-test",
		Inputs: []ONNXValueInfo{
			{Name: "x", DType: dtype.Float32, Shape: []int64{2, 2}, ShapeKnown: true},
		},
		Outputs: []ONNXValueInfo{
			{Name: "y", DType: dtype.Float32, Shape: []int64{2, 1}, ShapeKnown: true},
		},
		Nodes: []ONNXNode{
			{
				Name:    "reduce",
				OpType:  "ReduceSum",
				Inputs:  []string{"x", "axes"},
				Outputs: []string{"y"},
				Attributes: map[string]ONNXAttribute{
					"keepdims": {Name: "keepdims", Kind: ONNXAttributeInt, Int: 1},
				},
				GoTorchOp: compute.OpSum,
				Status:    StatusExperimental,
			},
		},
		initializers: map[string]*tensor.Tensor{},
		limits:       DefaultONNXLimits(),
	}
	axes, err := tensor.From([]int64{1}, 1)
	if err != nil {
		t.Fatalf("tensor.From axes: %v", err)
	}
	defer axes.Close()
	model.initializers["axes"] = axes

	executor, err := NewONNXExecutor(model, compute.NewReferenceCPUBackend())
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	defer executor.Close()
	x := mustTensorF32(t, []float32{1, 2, 3, 4}, 2, 2)
	defer x.Close()
	outputs, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"x": x})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	vals, err := tensor.Read[float32](outputs["y"])
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	want := []float32{3, 7}
	for i := range want {
		if vals[i] != want[i] {
			t.Fatalf("vals[%d] = %f, want %f", i, vals[i], want[i])
		}
	}
	meta, err := outputs["y"].Metadata()
	if err != nil {
		t.Fatalf("Metadata: %v", err)
	}
	dims := meta.Shape().Dims()
	if len(dims) != 2 || dims[0] != 2 || dims[1] != 1 {
		t.Fatalf("output shape = %v, want [2 1]", dims)
	}
}

func TestParseONNXAcceptsQuantizeLinearAndExecutes(t *testing.T) {
	// Model terurai dari protobuf: x f32 [4] -> QuantizeLinear -> y_q int8 [4],
	// dengan scale=0.1 dan zero_point=5 sebagai initializer.
	data := onnxModelBytes(8, 13, onnxGraph(
		[][]byte{onnxValueInfo("x", 1, 4)},
		[][]byte{onnxValueInfo("y_q", 3, 4)},
		[][]byte{onnxNode("q", "QuantizeLinear", []string{"x", "scale", "zero_point"}, []string{"y_q"})},
		[][]byte{
			onnxRawInitializer("scale", []int64{1}, 1, float32Raw(0.1)),
			onnxRawInitializer("zero_point", []int64{1}, 3, []byte{5}),
		},
	))
	model, err := ParseONNX(data, DefaultONNXLimits())
	if err != nil {
		t.Fatalf("ParseONNX QDQ model: %v", err)
	}
	defer model.Close()

	if model.Nodes[0].GoTorchOp != onnxKernelQuantizeLinear {
		t.Fatalf("node GoTorchOp = %q, want %q", model.Nodes[0].GoTorchOp, onnxKernelQuantizeLinear)
	}
	if dt, ok := model.ValueDType("y_q"); !ok || dt != dtype.Int8 {
		t.Fatalf("y_q dtype = %s, %v; want int8", dt, ok)
	}

	executor, err := NewONNXExecutor(model, compute.NewReferenceCPUBackend())
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	defer executor.Close()
	x := mustTensorF32(t, []float32{0.5, 1.5, 2.5, 3.5}, 4)
	defer x.Close()
	outputs, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"x": x})
	if err != nil {
		t.Fatalf("Run parsed QDQ model: %v", err)
	}
	vals, err := tensor.Read[int8](outputs["y_q"])
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	want := []int8{10, 20, 30, 40}
	for i := range want {
		if vals[i] != want[i] {
			t.Fatalf("vals[%d] = %d, want %d", i, vals[i], want[i])
		}
	}
}
