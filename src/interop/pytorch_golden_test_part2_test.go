package interop

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func testForwardLog(t *testing.T, ref pytorchReferenceForward) {
	t.Helper()
	tape := autograd.NewTape()
	x, err := tape.NewVariable(mustTensorFromFloats(t, ref.Input, ref.InputShape...), true)
	if err != nil {
		t.Fatalf("tape.NewVariable: %v", err)
	}
	y, err := tape.Log(x)
	if err != nil {
		t.Fatalf("tape.Log: %v", err)
	}
	out, err := y.Value()
	if err != nil {
		t.Fatalf("y.Value: %v", err)
	}
	defer out.Close()
	values, err := tensor.Read[float64](out)
	if err != nil {
		t.Fatalf("tensor.Read: %v", err)
	}
	assertCloseSlice(t, values, ref.Output, ref.AbsTol, ref.RelTol, "log forward")
}

func testGradientAdd(t *testing.T, ref pytorchReferenceGradient) {
	t.Helper()
	ctx := context.Background()
	tape := autograd.NewTape()
	x, err := tape.NewVariable(mustTensorFromFloats(t, ref.Input, ref.InputShape...), true)
	if err != nil {
		t.Fatalf("tape.NewVariable: %v", err)
	}
	y, err := tape.Add(x, x)
	if err != nil {
		t.Fatalf("tape.Add: %v", err)
	}
	if err := tape.Backward(ctx, y); err != nil {
		t.Fatalf("tape.Backward: %v", err)
	}
	grad, err := x.Grad()
	if err != nil {
		t.Fatalf("x.Grad: %v", err)
	}
	defer grad.Close()
	values, err := tensor.Read[float64](grad)
	if err != nil {
		t.Fatalf("tensor.Read: %v", err)
	}
	assertCloseSlice(t, values, ref.GradInput, ref.AbsTol, ref.RelTol, "add gradient")
}

func testGradientMul(t *testing.T, ref pytorchReferenceGradient) {
	t.Helper()
	ctx := context.Background()
	tape := autograd.NewTape()
	x, err := tape.NewVariable(mustTensorFromFloats(t, ref.Input, ref.InputShape...), true)
	if err != nil {
		t.Fatalf("tape.NewVariable: %v", err)
	}
	y, err := tape.Mul(x, x)
	if err != nil {
		t.Fatalf("tape.Mul: %v", err)
	}
	if err := tape.Backward(ctx, y); err != nil {
		t.Fatalf("tape.Backward: %v", err)
	}
	grad, err := x.Grad()
	if err != nil {
		t.Fatalf("x.Grad: %v", err)
	}
	defer grad.Close()
	values, err := tensor.Read[float64](grad)
	if err != nil {
		t.Fatalf("tensor.Read: %v", err)
	}
	assertCloseSlice(t, values, ref.GradInput, ref.AbsTol, ref.RelTol, "mul gradient")
}

func testGradientReLU(t *testing.T, ref pytorchReferenceGradient) {
	t.Helper()
	ctx := context.Background()
	tape := autograd.NewTape()
	x, err := tape.NewVariable(mustTensorFromFloats(t, ref.Input, ref.InputShape...), true)
	if err != nil {
		t.Fatalf("tape.NewVariable: %v", err)
	}
	y, err := tape.ReLU(x)
	if err != nil {
		t.Fatalf("tape.ReLU: %v", err)
	}
	if err := tape.Backward(ctx, y); err != nil {
		t.Fatalf("tape.Backward: %v", err)
	}
	grad, err := x.Grad()
	if err != nil {
		t.Fatalf("x.Grad: %v", err)
	}
	defer grad.Close()
	values, err := tensor.Read[float64](grad)
	if err != nil {
		t.Fatalf("tensor.Read: %v", err)
	}
	assertCloseSlice(t, values, ref.GradInput, ref.AbsTol, ref.RelTol, "relu gradient")
}

func testGradientMatMul(t *testing.T, ref pytorchReferenceGradient) {
	t.Helper()
	ctx := context.Background()
	tape := autograd.NewTape()
	x, err := tape.NewVariable(mustTensorFromFloats(t, ref.Input, ref.InputShape...), true)
	if err != nil {
		t.Fatalf("tape.NewVariable: %v", err)
	}
	y, err := tape.MatMul(x, x)
	if err != nil {
		t.Fatalf("tape.MatMul: %v", err)
	}
	if err := tape.Backward(ctx, y); err != nil {
		t.Fatalf("tape.Backward: %v", err)
	}
	grad, err := x.Grad()
	if err != nil {
		t.Fatalf("x.Grad: %v", err)
	}
	defer grad.Close()
	values, err := tensor.Read[float64](grad)
	if err != nil {
		t.Fatalf("tensor.Read: %v", err)
	}
	assertCloseSlice(t, values, ref.GradInput, ref.AbsTol, ref.RelTol, "matmul gradient")
}

// mustTensorFromFloats membuat tensor float64 dari slice nilai dengan dimensi yang ditentukan.
func mustTensorFromFloats(t *testing.T, values []float64, dims ...int64) *tensor.Tensor {
	t.Helper()
	tensor, err := tensor.From[float64](values, dims...)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	return tensor
}

func TestPytorchSemanticsMatrixValid(t *testing.T) {
	if err := validatePytorchOperatorMatrix(); err != nil {
		t.Fatalf("validatePytorchOperatorMatrix: %v", err)
	}
	ops := PTOperators()
	if len(ops) == 0 {
		t.Fatal("PyTorch operator matrix must not be empty")
	}
	seen := make(map[string]struct{}, len(ops))
	for _, op := range ops {
		if err := op.Validate(); err != nil {
			t.Fatalf("operator %q validation: %v", op.TorchOp, err)
		}
		if op.Status != StatusExperimental {
			t.Fatalf("operator %q status = %s, want experimental", op.TorchOp, op.Status)
		}
		if len(op.DTypes) == 0 {
			t.Fatalf("operator %q has no dtypes", op.TorchOp)
		}
		if _, ok := seen[op.TorchOp]; ok {
			t.Fatalf("duplicate operator %q", op.TorchOp)
		}
		seen[op.TorchOp] = struct{}{}
	}
}

func TestPytorchDTypeMatrixComplete(t *testing.T) {
	dtypes := PTDTypes()
	if len(dtypes) == 0 {
		t.Fatal("PyTorch dtype matrix must not be empty")
	}
	expected := map[PTDType]dtype.DType{
		PTFloat32:    dtype.Float32,
		PTFloat64:    dtype.Float64,
		PTFloat16:    dtype.Float16,
		PTBFloat16:   dtype.BFloat16,
		PTInt8:       dtype.Int8,
		PTInt16:      dtype.Int16,
		PTInt32:      dtype.Int32,
		PTInt64:      dtype.Int64,
		PTUInt8:      dtype.Uint8,
		PTBool:       dtype.Bool,
		PTComplex64:  dtype.Complex64,
		PTComplex128: dtype.Complex128,
	}
	seen := make(map[PTDType]struct{}, len(dtypes))
	for _, m := range dtypes {
		if _, ok := expected[m.Torch]; !ok {
			t.Fatalf("unexpected PyTorch dtype %q", m.Torch)
		}
		if m.GoTorch != expected[m.Torch] {
			t.Fatalf("PyTorch %q maps to %s, want %s", m.Torch, m.GoTorch, expected[m.Torch])
		}
		seen[m.Torch] = struct{}{}
	}
	if len(seen) != len(expected) {
		t.Fatalf("PyTorch dtype matrix has %d entries, want %d", len(seen), len(expected))
	}
	// Complex types must be unsupported.
	complex64, ok := LookupPTDType(PTComplex64)
	if !ok || complex64.Status != StatusUnsupported {
		t.Fatalf("PyTorch complex64 must be unsupported, got %+v", complex64)
	}
	complex128, ok := LookupPTDType(PTComplex128)
	if !ok || complex128.Status != StatusUnsupported {
		t.Fatalf("PyTorch complex128 must be unsupported, got %+v", complex128)
	}
}

func TestPytorchLayoutSemantics(t *testing.T) {
	layouts := PTLayouts()
	if len(layouts) == 0 {
		t.Fatal("layout semantics must not be empty")
	}
	strided := false
	channelsLast := false
	for _, l := range layouts {
		if l.TorchLayout == PTStrided {
			strided = true
			if !l.Supported {
				t.Fatal("strided layout must be supported")
			}
		}
		if l.TorchLayout == PTChannelsLast {
			channelsLast = true
			if l.Supported {
				t.Fatal("channels_last layout must be unsupported")
			}
		}
	}
	if !strided || !channelsLast {
		t.Fatal("layout semantics missing strided or channels_last")
	}
}

func TestPytorchDeviceSemantics(t *testing.T) {
	devices := PTDevices()
	if len(devices) == 0 {
		t.Fatal("device semantics must not be empty")
	}
	cpu := false
	cuda := false
	for _, d := range devices {
		if d.TorchDevice == "cpu" {
			cpu = true
			if !d.Supported {
				t.Fatal("cpu device must be supported")
			}
		}
		if d.TorchDevice == "cuda" {
			cuda = true
			if d.Supported {
				t.Fatal("cuda device must be unsupported")
			}
		}
	}
	if !cpu || !cuda {
		t.Fatal("device semantics missing cpu or cuda")
	}
}

func TestPytorchViewSemantics(t *testing.T) {
	views := PTViews()
	if len(views) == 0 {
		t.Fatal("view semantics must not be empty")
	}
	inplace := false
	for _, v := range views {
		if v.Operation == "in-place (add_)" {
			inplace = true
			if v.Compatible {
				t.Fatal("in-place mutation must be incompatible")
			}
		}
	}
	if !inplace {
		t.Fatal("view semantics missing in-place")
	}
}

func TestPytorchBroadcastSemantics(t *testing.T) {
	broadcasts := PTBroadcasts()
	if len(broadcasts) == 0 {
		t.Fatal("broadcast semantics must not be empty")
	}
	matmul := false
	for _, b := range broadcasts {
		if b.Operation == "matmul" {
			matmul = true
			if b.Compatible {
				t.Fatal("matmul broadcasting must be incompatible")
			}
		}
	}
	if !matmul {
		t.Fatal("broadcast semantics missing matmul")
	}
}

func TestPytorchRejectedOps(t *testing.T) {
	if len(PTRejectedOps) == 0 {
		t.Fatal("rejected ops list must not be empty")
	}
	// A rejected op must produce an actionable error.
	if err := PTRejectOperator("torch.cond (control flow)"); err == nil {
		t.Fatal("torch.cond must be rejected")
	}
	// A known experimental op must not be rejected by PTRejectOperator.
	if err := PTRejectOperator("torch.add"); err != nil {
		t.Fatalf("torch.add must not be rejected: %v", err)
	}
}
