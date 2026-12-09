package autograd

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// T27.5: scope dtype gradien — hanya float32/float64 yang boleh menjadi leaf
// requiresGrad; semua dtype lain (termasuk complex dan low-precision float)
// ditolak ErrUnsupportedDType, tetapi tetap diterima sebagai input kontrol
// non-diferensiabel.
func TestT275UnsupportedDTypesRejected(t *testing.T) {
	tape := NewTape()
	defer tape.Close()
	unsupported := []dtype.DType{
		dtype.Bool,
		dtype.Int8, dtype.Int16, dtype.Int32, dtype.Int64,
		dtype.Uint8, dtype.Uint16, dtype.Uint32, dtype.Uint64,
		dtype.Float16, dtype.BFloat16,
		dtype.Complex64, dtype.Complex128,
	}
	for _, dt := range unsupported {
		tn, err := tensor.NewTensor(dt, 2)
		if err != nil {
			t.Fatalf("NewTensor(%s): %v", dt, err)
		}
		if _, err := tape.NewVariable(tn, true); !errors.Is(err, errs.ErrUnsupportedDType) {
			t.Fatalf("requiresGrad %s leaf = %v, want ErrUnsupportedDType", dt, err)
		}
		_ = tn.Close()
	}
	// Input kontrol non-diferensiabel (mis. indeks Int64, tabel Complex128)
	// tetap dapat menjadi leaf requiresGrad=false.
	for _, dt := range []dtype.DType{dtype.Int64, dtype.Complex128, dtype.Float16} {
		tn, err := tensor.NewTensor(dt, 2)
		if err != nil {
			t.Fatal(err)
		}
		v, err := tape.NewVariable(tn, false)
		if err != nil {
			t.Fatalf("non-grad %s leaf: %v", dt, err)
		}
		_ = v
		_ = tn.Close()
	}

	// Operasi atas operand beda dtype ditolak kernel broadcast.
	a32, err := tensor.From([]float32{1, 2}, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer a32.Close()
	va, err := tape.NewVariable(a32, true)
	if err != nil {
		t.Fatal(err)
	}
	b64T := mustTensorF64(t, []float64{1, 2}, 2)
	defer b64T.Close()
	vb, err := tape.NewVariable(b64T, true)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := tape.Add(va, vb); !errors.Is(err, errs.ErrGradientShapeMismatch) {
		t.Fatalf("mixed-dtype Add = %v, want ErrGradientShapeMismatch", err)
	}
}

// t275ScalarGrad evaluates Sum(fn(x)) and its gradient wrt the scalar input.
func t275ScalarGrad(t *testing.T, xVal float64, fn func(tape *Tape, x, konst *Variable) (*Variable, error)) (forward, grad float64) {
	t.Helper()
	tape := NewTape()
	defer tape.Close()
	xT := mustTensorF64(t, []float64{xVal}, 1)
	defer xT.Close()
	x, err := tape.NewVariable(xT, true)
	if err != nil {
		t.Fatal(err)
	}
	kT := mustTensorF64(t, []float64{10}, 1)
	defer kT.Close()
	konst, err := tape.NewVariable(kT, false)
	if err != nil {
		t.Fatal(err)
	}
	out, err := fn(tape, x, konst)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := tape.Sum(out)
	if err != nil {
		t.Fatal(err)
	}
	lv, err := loss.Value()
	if err != nil {
		t.Fatal(err)
	}
	forward = readF64(t, lv)[0]
	_ = lv.Close()
	if err := tape.Backward(context.Background(), loss); err != nil {
		t.Fatal(err)
	}
	g, err := x.Grad()
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	return forward, readF64(t, g)[0]
}

func TestT275OverflowUnderflowAnalytic(t *testing.T) {
	exp := func(tape *Tape, x, _ *Variable) (*Variable, error) { return tape.Exp(x) }
	if fwd, grad := t275ScalarGrad(t, 1000, exp); !math.IsInf(fwd, 1) || !math.IsInf(grad, 1) {
		t.Fatalf("exp(1000): fwd=%v grad=%v, want +Inf/+Inf", fwd, grad)
	}
	if fwd, grad := t275ScalarGrad(t, -1000, exp); fwd != 0 || grad != 0 {
		t.Fatalf("exp(-1000): fwd=%v grad=%v, want 0/0 (underflow)", fwd, grad)
	}

	sigmoid := func(tape *Tape, x, _ *Variable) (*Variable, error) { return tape.Sigmoid(x) }
	if fwd, grad := t275ScalarGrad(t, -1000, sigmoid); fwd != 0 || grad != 0 {
		t.Fatalf("sigmoid(-1000): fwd=%v grad=%v, want 0/0", fwd, grad)
	}
	if fwd, grad := t275ScalarGrad(t, 1000, sigmoid); fwd != 1 || grad != 0 {
		t.Fatalf("sigmoid(1000): fwd=%v grad=%v, want 1/0 (saturated)", fwd, grad)
	}

	// Forward overflow tidak menyebar ke gradien Mul terhadap operand kiri:
	// grad = konstanta pengali (10), tetap finite.
	mul := func(tape *Tape, x, konst *Variable) (*Variable, error) { return tape.Mul(x, konst) }
	if fwd, grad := t275ScalarGrad(t, 1e308, mul); !math.IsInf(fwd, 1) || grad != 10 {
		t.Fatalf("mul overflow: fwd=%v grad=%v, want +Inf/10", fwd, grad)
	}

	// Div dengan penyebut sangat kecil: forward finite besar, gradien
	// terhadap penyebut -1/x^2 meluap ke -Inf (x*x underflow ke 0).
	div := func(tape *Tape, x, konst *Variable) (*Variable, error) {
		oneT := mustTensorF64(t, []float64{1}, 1)
		defer oneT.Close()
		one, err := tape.NewVariable(oneT, false)
		if err != nil {
			return nil, err
		}
		return tape.Div(one, x)
	}
	if fwd, grad := t275ScalarGrad(t, 1e-200, div); math.IsInf(fwd, 0) || fwd <= 0 || !math.IsInf(grad, -1) {
		t.Fatalf("1/1e-200: fwd=%v grad=%v, want finite>0 / -Inf", fwd, grad)
	}

	// Log pada subnormal positif kecil: forward finite, gradien 1/x meluap.
	log := func(tape *Tape, x, _ *Variable) (*Variable, error) { return tape.Log(x) }
	if fwd, grad := t275ScalarGrad(t, 1e-320, log); math.IsInf(fwd, 0) || fwd >= 0 || !math.IsInf(grad, 1) {
		t.Fatalf("log(1e-320): fwd=%v grad=%v, want finite<0 / +Inf", fwd, grad)
	}

	// Cancellation: ((x + 1e16) - 1e16) pada x=1 bernilai 0 dalam float64
	// (spacing di 1e16 adalah 2), tetapi turunan grafnya persis 1.
	cancel := func(tape *Tape, x, konst *Variable) (*Variable, error) {
		added, err := tape.Add(x, konst)
		if err != nil {
			return nil, err
		}
		return tape.Sub(added, konst)
	}
	if fwd, grad := t275ScalarGrad(t, 1, func(tape *Tape, x, _ *Variable) (*Variable, error) {
		bigT := mustTensorF64(t, []float64{1e16}, 1)
		defer bigT.Close()
		big, err := tape.NewVariable(bigT, false)
		if err != nil {
			return nil, err
		}
		return cancel(tape, x, big)
	}); fwd != 0 || grad != 1 {
		t.Fatalf("cancellation: fwd=%v grad=%v, want 0/1", fwd, grad)
	}
}

// T27.5: Solve nyaris-singular — gradien terhadap B memenuhi identitas
// residu A^T·gradB = ones secara analitik; A singular persis ditolak.
func TestT275NearSingularSolveAnalytic(t *testing.T) {
	ctx := context.Background()
	tape := NewTape()
	defer tape.Close()
	aT := mustTensorF64(t, []float64{1, 1, 1, 1 + 1e-8}, 2, 2)
	defer aT.Close()
	bT := mustTensorF64(t, []float64{1, 2}, 2, 1)
	defer bT.Close()
	a, err := tape.NewVariable(aT, true)
	if err != nil {
		t.Fatal(err)
	}
	b, err := tape.NewVariable(bT, true)
	if err != nil {
		t.Fatal(err)
	}
	sol, err := tape.Solve(a, b)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := tape.Sum(sol)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.Backward(ctx, loss); err != nil {
		t.Fatal(err)
	}
	gb, err := b.Grad()
	if err != nil {
		t.Fatal(err)
	}
	defer gb.Close()
	g := readF64(t, gb)
	if len(g) != 2 || math.IsNaN(g[0]) || math.IsNaN(g[1]) || math.IsInf(g[0], 0) || math.IsInf(g[1], 0) {
		t.Fatalf("near-singular gradB = %v, want finite", g)
	}
	// A^T·gradB harus sama dengan ones(2,1).
	r0 := g[0] + g[1]
	r1 := g[0] + (1+1e-8)*g[1]
	if math.Abs(r0-1) > 1e-6 || math.Abs(r1-1) > 1e-6 {
		t.Fatalf("residual A^T g = [%v %v], want [1 1]", r0, r1)
	}

	tape2 := NewTape()
	defer tape2.Close()
	saT := mustTensorF64(t, []float64{1, 1, 1, 1}, 2, 2)
	defer saT.Close()
	sbT := mustTensorF64(t, []float64{1, 2}, 2, 1)
	defer sbT.Close()
	sa, err := tape2.NewVariable(saT, true)
	if err != nil {
		t.Fatal(err)
	}
	sb, err := tape2.NewVariable(sbT, true)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := tape2.Solve(sa, sb); err == nil {
		t.Fatal("exactly singular Solve: expected error")
	}
}
