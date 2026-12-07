package interop

import (
	"context"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// pytorchReferenceForward adalah nilai referensi yang di-pin dari PyTorch 2.x
// untuk input deterministik kecil. Nilai ini digunakan sebagai anggaran
// paritas, bukan jaminan bitwise, karena urutan reduksi dapat berbeda
// antar backend. Setiap entri mencatat versi PyTorch, konfigurasi model,
// input, output, dan toleransi yang diterapkan.
type pytorchReferenceForward struct {
	TorchVersion string    `json:"torch_version"`
	Operator     string    `json:"operator"`
	Input        []float64 `json:"input"`
	InputShape   []int64   `json:"input_shape"`
	Output       []float64 `json:"output"`
	OutputShape  []int64   `json:"output_shape"`
	AbsTol       float64   `json:"abs_tol"`
	RelTol       float64   `json:"rel_tol"`
	Notes        string    `json:"notes,omitempty"`
}

// pytorchReferenceGradient adalah nilai referensi gradien yang di-pin dari PyTorch 2.x.
type pytorchReferenceGradient struct {
	TorchVersion string    `json:"torch_version"`
	Operator     string    `json:"operator"`
	Input        []float64 `json:"input"`
	InputShape   []int64   `json:"input_shape"`
	GradOutput   []float64 `json:"grad_output"`
	GradInput    []float64 `json:"grad_input"`
	AbsTol       float64   `json:"abs_tol"`
	RelTol       float64   `json:"rel_tol"`
	Notes        string    `json:"notes,omitempty"`
}

// pinnedPyTorchForwards adalah subset kecil dari hasil forward PyTorch yang
// digunakan untuk verifikasi paritas migrasi. Nilai dihasilkan dari
// PyTorch 2.4.0 pada host pengembangan dan dicantumkan di sini sebagai
// anggaran regresi.
var pinnedPyTorchForwards = []pytorchReferenceForward{
	{
		TorchVersion: "2.4.0",
		Operator:     "torch.add",
		Input:        []float64{1, 2, 3, 4, 5, 6},
		InputShape:   []int64{2, 3},
		Output:       []float64{2, 4, 6, 8, 10, 12},
		OutputShape:  []int64{2, 3},
		AbsTol:       1e-6,
		RelTol:       1e-5,
		Notes:        "elemenwise add x+x; broadcast tidak terlibat",
	},
	{
		TorchVersion: "2.4.0",
		Operator:     "torch.mul",
		Input:        []float64{1, 2, 3, 4},
		InputShape:   []int64{2, 2},
		Output:       []float64{1, 4, 9, 16},
		OutputShape:  []int64{2, 2},
		AbsTol:       1e-6,
		RelTol:       1e-5,
		Notes:        "elemenwise mul x*x",
	},
	{
		TorchVersion: "2.4.0",
		Operator:     "torch.relu",
		Input:        []float64{-2, -1, 0, 1, 2},
		InputShape:   []int64{5},
		Output:       []float64{0, 0, 0, 1, 2},
		OutputShape:  []int64{5},
		AbsTol:       1e-6,
		RelTol:       1e-5,
		Notes:        "ReLU mempertahankan non-negatif",
	},
	{
		TorchVersion: "2.4.0",
		Operator:     "torch.sum",
		Input:        []float64{1, 2, 3, 4, 5, 6},
		InputShape:   []int64{2, 3},
		Output:       []float64{21},
		OutputShape:  []int64{},
		AbsTol:       2e-5,
		RelTol:       2e-5,
		Notes:        "reduksi semua elemen ke skalar",
	},
	{
		TorchVersion: "2.4.0",
		Operator:     "torch.mean",
		Input:        []float64{1, 2, 3, 4, 5, 6},
		InputShape:   []int64{2, 3},
		Output:       []float64{3.5},
		OutputShape:  []int64{},
		AbsTol:       2e-5,
		RelTol:       2e-5,
		Notes:        "rata-rata semua elemen ke skalar",
	},
	{
		TorchVersion: "2.4.0",
		Operator:     "torch.exp",
		Input:        []float64{0, 1, 2},
		InputShape:   []int64{3},
		Output:       []float64{1, math.E, math.E * math.E},
		OutputShape:  []int64{3},
		AbsTol:       2e-6,
		RelTol:       2e-5,
		Notes:        "eksponensial elemenwise",
	},
	{
		TorchVersion: "2.4.0",
		Operator:     "torch.log",
		Input:        []float64{1, math.E, math.E * math.E},
		InputShape:   []int64{3},
		Output:       []float64{0, 1, 2},
		OutputShape:  []int64{3},
		AbsTol:       2e-6,
		RelTol:       2e-5,
		Notes:        "logaritma natural elemenwise",
	},
}

var pinnedPyTorchGradients = []pytorchReferenceGradient{
	{
		TorchVersion: "2.4.0",
		Operator:     "torch.add",
		Input:        []float64{1, 2, 3, 4},
		InputShape:   []int64{2, 2},
		GradOutput:   []float64{1, 1, 1, 1},
		GradInput:    []float64{2, 2, 2, 2},
		AbsTol:       1e-6,
		RelTol:       1e-5,
		Notes:        "gradien add(x,x) terhadap x adalah 2 karena x digunakan dua kali",
	},
	{
		TorchVersion: "2.4.0",
		Operator:     "torch.mul",
		Input:        []float64{2, 3, 4, 5},
		InputShape:   []int64{2, 2},
		GradOutput:   []float64{1, 1, 1, 1},
		GradInput:    []float64{4, 6, 8, 10},
		AbsTol:       1e-6,
		RelTol:       1e-5,
		Notes:        "gradien mul(x,x) terhadap x adalah 2*x",
	},
	{
		TorchVersion: "2.4.0",
		Operator:     "torch.relu",
		Input:        []float64{-2, -1, 0, 1, 2},
		InputShape:   []int64{5},
		GradOutput:   []float64{1, 1, 1, 1, 1},
		GradInput:    []float64{0, 0, 0, 1, 1},
		AbsTol:       1e-6,
		RelTol:       1e-5,
		Notes:        "gradien ReLU adalah indikator positif",
	},
	{
		TorchVersion: "2.4.0",
		Operator:     "torch.matmul",
		Input:        []float64{1, 2, 3, 4},
		InputShape:   []int64{2, 2},
		GradOutput:   []float64{1, 1, 1, 1},
		GradInput:    []float64{7, 11, 9, 13},
		AbsTol:       5e-5,
		RelTol:       5e-5,
		Notes:        "gradien matmul(x,x) terhadap x untuk x=[[1,2],[3,4]]",
	},
}

func assertCloseSlice(t *testing.T, got, want []float64, absTol, relTol float64, what string) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s length = %d, want %d", what, len(got), len(want))
	}
	for i := range want {
		if !toleranceClose(absTol, relTol, got[i], want[i]) {
			t.Fatalf("%s at %d: got %v, want %v (absTol=%g relTol=%g)", what, i, got[i], want[i], absTol, relTol)
		}
	}
}

func toleranceClose(absTol, relTol, got, want float64) bool {
	if math.IsNaN(got) || math.IsNaN(want) {
		return math.IsNaN(got) && math.IsNaN(want)
	}
	diff := math.Abs(got - want)
	scale := math.Max(math.Abs(got), math.Abs(want))
	return diff <= absTol+relTol*scale
}

// TestPytorchGoldenForwardParity verifies that pinned PyTorch forward reference
// values match GoTorch computation within documented tolerances.
func TestPytorchGoldenForwardParity(t *testing.T) {
	for _, ref := range pinnedPyTorchForwards {
		t.Run(ref.Operator, func(t *testing.T) {
			switch ref.Operator {
			case "torch.add":
				testForwardAdd(t, ref)
			case "torch.mul":
				testForwardMul(t, ref)
			case "torch.relu":
				testForwardReLU(t, ref)
			case "torch.sum":
				testForwardSum(t, ref)
			case "torch.mean":
				testForwardMean(t, ref)
			case "torch.exp":
				testForwardExp(t, ref)
			case "torch.log":
				testForwardLog(t, ref)
			default:
				t.Skipf("no GoTorch harness for %q", ref.Operator)
			}
		})
	}
}

// TestPytorchGoldenGradientParity verifies that pinned PyTorch gradient reference
// values match GoTorch autograd within documented tolerances.
func TestPytorchGoldenGradientParity(t *testing.T) {
	for _, ref := range pinnedPyTorchGradients {
		t.Run(ref.Operator, func(t *testing.T) {
			switch ref.Operator {
			case "torch.add":
				testGradientAdd(t, ref)
			case "torch.mul":
				testGradientMul(t, ref)
			case "torch.relu":
				testGradientReLU(t, ref)
			case "torch.matmul":
				testGradientMatMul(t, ref)
			default:
				t.Skipf("no gradient harness for %q", ref.Operator)
			}
		})
	}
}

func testForwardAdd(t *testing.T, ref pytorchReferenceForward) {
	t.Helper()
	tape := autograd.NewTape()
	x, err := tape.NewVariable(mustTensorFromFloats(t, ref.Input, ref.InputShape...), true)
	if err != nil {
		t.Fatalf("tape.NewVariable: %v", err)
	}
	y, err := tape.Add(x, x)
	if err != nil {
		t.Fatalf("tape.Add: %v", err)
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
	assertCloseSlice(t, values, ref.Output, ref.AbsTol, ref.RelTol, "add forward")
}

func testForwardMul(t *testing.T, ref pytorchReferenceForward) {
	t.Helper()
	tape := autograd.NewTape()
	x, err := tape.NewVariable(mustTensorFromFloats(t, ref.Input, ref.InputShape...), true)
	if err != nil {
		t.Fatalf("tape.NewVariable: %v", err)
	}
	y, err := tape.Mul(x, x)
	if err != nil {
		t.Fatalf("tape.Mul: %v", err)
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
	assertCloseSlice(t, values, ref.Output, ref.AbsTol, ref.RelTol, "mul forward")
}

func testForwardReLU(t *testing.T, ref pytorchReferenceForward) {
	t.Helper()
	tape := autograd.NewTape()
	x, err := tape.NewVariable(mustTensorFromFloats(t, ref.Input, ref.InputShape...), true)
	if err != nil {
		t.Fatalf("tape.NewVariable: %v", err)
	}
	y, err := tape.ReLU(x)
	if err != nil {
		t.Fatalf("tape.ReLU: %v", err)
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
	assertCloseSlice(t, values, ref.Output, ref.AbsTol, ref.RelTol, "relu forward")
}

func testForwardSum(t *testing.T, ref pytorchReferenceForward) {
	t.Helper()
	tape := autograd.NewTape()
	x, err := tape.NewVariable(mustTensorFromFloats(t, ref.Input, ref.InputShape...), true)
	if err != nil {
		t.Fatalf("tape.NewVariable: %v", err)
	}
	y, err := tape.Sum(x)
	if err != nil {
		t.Fatalf("tape.Sum: %v", err)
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
	assertCloseSlice(t, values, ref.Output, ref.AbsTol, ref.RelTol, "sum forward")
}

func testForwardMean(t *testing.T, ref pytorchReferenceForward) {
	t.Helper()
	tape := autograd.NewTape()
	x, err := tape.NewVariable(mustTensorFromFloats(t, ref.Input, ref.InputShape...), true)
	if err != nil {
		t.Fatalf("tape.NewVariable: %v", err)
	}
	y, err := tape.Mean(x)
	if err != nil {
		t.Fatalf("tape.Mean: %v", err)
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
	assertCloseSlice(t, values, ref.Output, ref.AbsTol, ref.RelTol, "mean forward")
}

func testForwardExp(t *testing.T, ref pytorchReferenceForward) {
	t.Helper()
	tape := autograd.NewTape()
	x, err := tape.NewVariable(mustTensorFromFloats(t, ref.Input, ref.InputShape...), true)
	if err != nil {
		t.Fatalf("tape.NewVariable: %v", err)
	}
	y, err := tape.Exp(x)
	if err != nil {
		t.Fatalf("tape.Exp: %v", err)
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
	assertCloseSlice(t, values, ref.Output, ref.AbsTol, ref.RelTol, "exp forward")
}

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
