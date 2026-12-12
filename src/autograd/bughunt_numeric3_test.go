package autograd

import (
	"context"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

// Regresi A8: backward least-squares lewat persamaan normal menolak
// masalah full-rank berkondisi ~3e8 (pivot A^T A ~5e-17 di bawah
// toleransi 1e-12*scale), padahal forward SVD berhasil dan gradien
// eksaknya finite.
func TestLeastSquaresBackwardIllConditionedFullRank(t *testing.T) {
	tape := NewTape()
	defer tape.Close()
	aTensor := factorTensor(t, []float64{1, 1, 1, 1 + 1e-8}, 2, 2)
	defer aTensor.Close()
	bTensor := factorTensor(t, []float64{1, 1}, 2)
	defer bTensor.Close()
	a, err := tape.NewVariable(aTensor, true)
	if err != nil {
		t.Fatal(err)
	}
	b, err := tape.NewVariable(bTensor, true)
	if err != nil {
		t.Fatal(err)
	}
	x, err := tape.LeastSquares(a, b)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := tape.Sum(x)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.Backward(context.Background(), loss); err != nil {
		t.Fatalf("Backward on ill-conditioned full-rank least squares: %v", err)
	}
	gradB, err := b.Grad()
	if err != nil {
		t.Fatal(err)
	}
	defer gradB.Close()
	gotB, err := tensor.Read[float64](gradB)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(gotB[0]-1) > 1e-4 || math.Abs(gotB[1]) > 1e-4 {
		t.Fatalf("grad_B = %v, want approx [1 0]", gotB)
	}
	gradA, err := a.Grad()
	if err != nil {
		t.Fatal(err)
	}
	defer gradA.Close()
	gotA, err := tensor.Read[float64](gradA)
	if err != nil {
		t.Fatal(err)
	}
	wantA := []float64{-1, 0, 0, 0}
	for i := range wantA {
		if math.Abs(gotA[i]-wantA[i]) > 1e-4 {
			t.Fatalf("grad_A = %v, want approx %v", gotA, wantA)
		}
	}
}

// Regresi A10: JVP least-squares menolak tangent B berbentuk [m,1]
// karena bdims dipatok [m] saat cols==1.
func TestLeastSquaresJVPColumnVectorTangent(t *testing.T) {
	tape := NewTape()
	defer tape.Close()
	aTensor := factorTensor(t, []float64{1, 0, 0, 1, 1, 1}, 3, 2)
	defer aTensor.Close()
	bTensor := factorTensor(t, []float64{1, 2, 3}, 3, 1)
	defer bTensor.Close()
	a, err := tape.NewVariable(aTensor, true)
	if err != nil {
		t.Fatal(err)
	}
	b, err := tape.NewVariable(bTensor, true)
	if err != nil {
		t.Fatal(err)
	}
	x, err := tape.LeastSquares(a, b)
	if err != nil {
		t.Fatal(err)
	}
	seed := factorTensor(t, []float64{1, 0, 0}, 3, 1)
	defer seed.Close()
	tangent, err := tape.JVP(context.Background(), x, map[*Variable]*tensor.Tensor{b: seed})
	if err != nil {
		t.Fatalf("JVP with [m,1] tangent: %v", err)
	}
	defer tangent.Close()
	got, err := tensor.Read[float64](tangent)
	if err != nil {
		t.Fatal(err)
	}
	// A^+ [1,0,0]^T = (A^T A)^{-1} A^T e1 = [[2,1],[1,2]]^{-1} [1,0] = [2/3, -1/3].
	want := []float64{2.0 / 3, -1.0 / 3}
	for i := range want {
		if math.Abs(got[i]-want[i]) > 1e-12 {
			t.Fatalf("JVP tangent = %v, want %v", got, want)
		}
	}
}

// Regresi A11: step finite-difference tetap 1e-6 tidak diskalakan
// terhadap ulp input; pada x=1e16 perturbation hilang total dan
// CheckGradient memvonis rule yang benar sebagai salah.
func TestCheckGradientScalesStepWithMagnitude(t *testing.T) {
	input, err := tensor.From([]float64{1e16}, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer input.Close()
	fn := func(ctx context.Context, tape *Tape, x *Variable) (*Variable, error) {
		squared, err := tape.Mul(x, x)
		if err != nil {
			return nil, err
		}
		return tape.Sum(squared)
	}
	result, err := CheckGradient(context.Background(), input, fn, GradientCheckOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if !result.Passed {
		t.Fatalf("CheckGradient at 1e16 failed: elements=%+v", result.Elements)
	}
	if len(result.Elements) != 1 || math.Abs(result.Elements[0].Numerical-2e16)/2e16 > 1e-6 {
		t.Fatalf("numerical derivative = %+v, want approx 2e16", result.Elements)
	}
}
