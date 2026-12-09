package autograd

import (
	"context"
	"errors"
	"math"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// T27.6: JVP berulang murni — tangent identik, dan JVP tidak pernah
// meng-commit gradien pada leaf.
func TestT276RepeatedJVPPurity(t *testing.T) {
	tape := NewTape()
	defer tape.Close()
	xT := mustTensorF64(t, []float64{0.5, -1.0, 2.0}, 3)
	defer xT.Close()
	x, err := tape.NewVariable(xT, true)
	if err != nil {
		t.Fatal(err)
	}
	exp, err := tape.Exp(x)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := tape.Sum(exp)
	if err != nil {
		t.Fatal(err)
	}
	seedT := mustTensorF64(t, []float64{1, 1, 1}, 3)
	defer seedT.Close()
	var first []float64
	for i := 0; i < 2; i++ {
		tangent, err := tape.JVP(context.Background(), loss, map[*Variable]*tensor.Tensor{x: seedT})
		if err != nil {
			t.Fatal(err)
		}
		values := readF64(t, tangent)
		_ = tangent.Close()
		if i == 0 {
			first = values
		} else {
			assertCloseSlice(t, values, first, 1e-12)
		}
		// Tangent dari loss skalar Sum(Exp(x)) adalah skalar
		// exp(0.5) + exp(-1) + exp(2) untuk seed ones.
		assertCloseSlice(t, values, []float64{math.Exp(0.5) + math.Exp(-1.0) + math.Exp(2.0)}, 1e-12)
	}
	if _, err := x.Grad(); !errors.Is(err, errs.ErrNoGradient) {
		t.Fatalf("grad after JVPs = %v, want ErrNoGradient (JVP must not commit)", err)
	}
}

// T27.6: Hessian berulang murni — matriks identik, dan gradien primal yang
// sudah ter-commit tidak berubah oleh konstruksi gradient graph.
func TestT276RepeatedHessianPurity(t *testing.T) {
	ctx := context.Background()
	leaf := higherOrderInput(t, []float64{0.4, -0.6, 0.9}, 3)
	tape := leaf.tape
	squared, err := tape.Mul(leaf, leaf)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := tape.Sum(squared)
	if err != nil {
		t.Fatal(err)
	}
	// Commit gradien orde-1 dulu: d/dx sum(x^2) = 2x.
	if err := tape.Backward(ctx, loss); err != nil {
		t.Fatal(err)
	}
	committed, err := leaf.Grad()
	if err != nil {
		t.Fatal(err)
	}
	committedVals := readF64(t, committed)
	_ = committed.Close()
	assertCloseSlice(t, committedVals, []float64{0.8, -1.2, 1.8}, 1e-12)

	var first []float64
	for i := 0; i < 2; i++ {
		h, err := tape.Hessian(ctx, loss, leaf)
		if err != nil {
			t.Fatal(err)
		}
		values := readF64(t, h)
		_ = h.Close()
		if i == 0 {
			first = values
		} else {
			assertCloseSlice(t, values, first, 1e-12)
		}
	}
	// Hessian dari sum(x^2) adalah 2*I.
	assertCloseSlice(t, first, []float64{2, 0, 0, 0, 2, 0, 0, 0, 2}, 1e-12)

	after, err := leaf.Grad()
	if err != nil {
		t.Fatal(err)
	}
	defer after.Close()
	assertCloseSlice(t, readF64(t, after), committedVals, 1e-12)
}

// T27.6: cancellation di tengah Backward (bukan hanya ctx yang sudah batal
// sebelum mulai) menggagalkan commit: tidak ada gradien parsial yang tampak.
func TestT276MidFlightCancellationAtomic(t *testing.T) {
	tape := NewTape()
	defer tape.Close()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	if err := tape.RegisterOperation(Operation{
		Name: "t276_cancel",
		Backward: func(_ context.Context, upstream *tensor.Tensor, _ []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
			cancel()
			g, err := upstream.Copy()
			return []*tensor.Tensor{g}, err
		},
	}); err != nil {
		t.Fatal(err)
	}
	xT := mustTensorF64(t, []float64{1, 2}, 2)
	defer xT.Close()
	x, err := tape.NewVariable(xT, true)
	if err != nil {
		t.Fatal(err)
	}
	outT := mustTensorF64(t, []float64{3, 4}, 2)
	defer outT.Close()
	y, err := tape.Apply("t276_cancel", []*Variable{x}, outT)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := tape.Sum(y)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.Backward(ctx, loss); !errors.Is(err, context.Canceled) {
		t.Fatalf("mid-flight cancel Backward = %v, want context.Canceled", err)
	}
	if _, err := x.Grad(); !errors.Is(err, errs.ErrNoGradient) {
		t.Fatalf("grad after mid-flight cancel = %v, want ErrNoGradient", err)
	}
}

// T27.6: Close bersifat terminal dan idempotent; semua eksekusi dan mutasi
// sesudahnya ditolak.
func TestT276TapeCloseTerminal(t *testing.T) {
	tape := NewTape()
	xT := mustTensorF64(t, []float64{1, 2}, 2)
	defer xT.Close()
	x, err := tape.NewVariable(xT, true)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := tape.Sum(x)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.Close(); err != nil {
		t.Fatal(err)
	}
	if err := tape.Close(); err != nil {
		t.Fatalf("second Close = %v, want nil (idempotent)", err)
	}
	ctx := context.Background()
	if err := tape.Backward(ctx, loss); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Backward after Close = %v, want ErrInvalidState", err)
	}
	seedT := mustTensorF64(t, []float64{1, 1}, 2)
	defer seedT.Close()
	if _, err := tape.JVP(ctx, loss, map[*Variable]*tensor.Tensor{x: seedT}); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("JVP after Close = %v, want ErrInvalidState", err)
	}
	// Hessian membaca snapshot target lebih dulu; pada Tape tertutup itu
	// gagal di validateVariableLocked dengan ErrInvalidArgument sebelum
	// pemeriksaan state di gradientGraph.
	if _, err := tape.Hessian(ctx, loss, x); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Hessian after Close = %v, want ErrInvalidArgument", err)
	}
	if _, err := tape.NewVariable(xT, true); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("NewVariable after Close = %v, want ErrInvalidState", err)
	}
	if err := tape.ZeroGrad(); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("ZeroGrad after Close = %v, want ErrInvalidState", err)
	}
}

// T27.6: panggilan Backward/JVP konkuren pada Tape yang sama ditolak saat
// eksekusi lain sedang berjalan, tanpa menggantung; eksekusi pertama lalu
// selesai dengan gradien yang benar.
func TestT276ConcurrentExecutionRejected(t *testing.T) {
	tape := NewTape()
	defer tape.Close()
	entered := make(chan struct{})
	release := make(chan struct{})
	if err := tape.RegisterOperation(Operation{
		Name: "t276_blocking",
		Backward: func(_ context.Context, upstream *tensor.Tensor, _ []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
			close(entered)
			<-release
			g, err := upstream.Copy()
			return []*tensor.Tensor{g}, err
		},
	}); err != nil {
		t.Fatal(err)
	}
	xT := mustTensorF64(t, []float64{3, 4}, 2)
	defer xT.Close()
	x, err := tape.NewVariable(xT, true)
	if err != nil {
		t.Fatal(err)
	}
	outT := mustTensorF64(t, []float64{3, 4}, 2)
	defer outT.Close()
	y, err := tape.Apply("t276_blocking", []*Variable{x}, outT)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := tape.Sum(y)
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	done := make(chan error, 1)
	go func() { done <- tape.Backward(ctx, loss) }()
	<-entered

	seedT := mustTensorF64(t, []float64{1, 1}, 2)
	defer seedT.Close()
	concurrent := []struct {
		name string
		call func() error
	}{
		{"second_backward", func() error { return tape.Backward(ctx, loss) }},
		{"jvp_during_backward", func() error { _, err := tape.JVP(ctx, loss, map[*Variable]*tensor.Tensor{x: seedT}); return err }},
		{"hessian_during_backward", func() error { _, err := tape.Hessian(ctx, loss, x); return err }},
	}
	for _, tc := range concurrent {
		result := make(chan error, 1)
		go func(call func() error) { result <- call() }(tc.call)
		select {
		case err := <-result:
			if !errors.Is(err, errs.ErrInvalidState) {
				t.Fatalf("%s during backward = %v, want ErrInvalidState", tc.name, err)
			}
		case <-time.After(5 * time.Second):
			t.Fatalf("%s during backward did not return promptly", tc.name)
		}
	}
	close(release)
	if err := <-done; err != nil {
		t.Fatalf("first backward after release = %v", err)
	}
	g, err := x.Grad()
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	assertCloseSlice(t, readF64(t, g), []float64{1, 1}, 1e-12)
}
