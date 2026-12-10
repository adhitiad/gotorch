package optim

import (
	"testing"
)

// bughuntBadParam membuat parameter yang sudah ditutup: Value()
// bernilai nil sehingga Step harus gagal tanpa meng-commit
// parameter valid lain dalam panggilan yang sama. (Trigger int32
// asli tidak terjangkau: konstruktor nn.Parameter menolaknya.)
func bughuntBadParam(t *testing.T, name string) Param {
	t.Helper()
	p := testParam(t, name, []float64{5, 6}, 2)
	if err := p.Parameter.Close(); err != nil {
		t.Fatal(err)
	}
	return p
}

// Step yang gagal pada parameter yang lebih baru tidak boleh
// meng-commit parameter sebelumnya (weight, momentum/velocity,
// maupun step counter): operasi gagal bersifat atomik.
func TestBughuntAdamStepAtomicOnLaterParamFailure(t *testing.T) {
	good := testParam(t, "a", []float64{1, -2}, 2)
	defer good.Parameter.Close()
	bad := bughuntBadParam(t, "b")

	optimizer, err := NewAdam(AdamConfig{LearningRate: 0.1, Beta1: 0.9, Beta2: 0.999, Epsilon: 1e-8})
	if err != nil {
		t.Fatal(err)
	}
	defer optimizer.Close()
	ctx, release := newGradientContext(t)
	defer release()
	applyGradientUsingMul(t, ctx, &good, []float64{0.2, -0.1})

	before, err := optimizer.MarshalState([]Param{good})
	if err != nil {
		t.Fatal(err)
	}
	if err := optimizer.Step(ctx, []Param{good, bad}); err == nil {
		t.Fatal("Step dengan parameter tertutup diterima")
	}
	assertClose(t, "param a tidak berubah setelah Step gagal", valuesOf(t, &good), []float64{1, -2}, 0)
	after, err := optimizer.MarshalState([]Param{good})
	if err != nil {
		t.Fatal(err)
	}
	if string(before) != string(after) {
		t.Fatal("state optimizer berubah sesudah Step gagal (partial commit)")
	}
}

func TestBughuntSGDStepAtomicOnLaterParamFailure(t *testing.T) {
	good := testParam(t, "a", []float64{1, -2}, 2)
	defer good.Parameter.Close()
	bad := bughuntBadParam(t, "b")

	optimizer, err := NewSGD(SGDConfig{LearningRate: 0.1, Momentum: 0.9})
	if err != nil {
		t.Fatal(err)
	}
	defer optimizer.Close()
	ctx, release := newGradientContext(t)
	defer release()
	applyGradientUsingMul(t, ctx, &good, []float64{0.2, -0.1})

	before, err := optimizer.MarshalState([]Param{good})
	if err != nil {
		t.Fatal(err)
	}
	if err := optimizer.Step(ctx, []Param{good, bad}); err == nil {
		t.Fatal("Step dengan parameter tertutup diterima")
	}
	assertClose(t, "param a tidak berubah setelah Step gagal", valuesOf(t, &good), []float64{1, -2}, 0)
	after, err := optimizer.MarshalState([]Param{good})
	if err != nil {
		t.Fatal(err)
	}
	if string(before) != string(after) {
		t.Fatal("state optimizer berubah sesudah Step gagal (partial commit)")
	}
}
