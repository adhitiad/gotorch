package interop

import (
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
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
