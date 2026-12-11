package optim

import (
	"testing"
)

// TestLinearScheduleStepRollsBackOnRejectedRate mempin bug-hunt B5:
// jadwal linear ke 0 menabrak penolakan SetLearningRate(0) dari
// optimizer sungguhan; Step harus error TANPA memajukan
// step/current scheduler secara permanen.
func TestLinearScheduleStepRollsBackOnRejectedRate(t *testing.T) {
	scheduler, err := LinearSchedule(0.1, 0, 1)
	if err != nil {
		t.Fatalf("LinearSchedule: %v", err)
	}
	optimizer, err := NewSGD(SGDConfig{LearningRate: 0.1})
	if err != nil {
		t.Fatal(err)
	}
	defer optimizer.Close()
	if err := scheduler.Step(optimizer); err == nil {
		t.Fatal("Step ke LR 0 harus ditolak optimizer sungguhan")
	}
	if got := scheduler.LastLearningRate(); got != 0.1 {
		t.Fatalf("LastLearningRate setelah kegagalan = %g, want rollback 0.1", got)
	}
	if got := optimizer.LearningRate(); got != 0.1 {
		t.Fatalf("LR optimizer berubah: %g, want 0.1", got)
	}
	// Percobaan ulang mengevaluasi langkah yang sama (bukan langkah
	// berikutnya yang macet di 0).
	if err := scheduler.Step(optimizer); err == nil {
		t.Fatal("Step ulangan juga harus gagal dengan cara yang sama")
	}
	if got := scheduler.LastLearningRate(); got != 0.1 {
		t.Fatalf("LastLearningRate setelah ulangan = %g, want 0.1", got)
	}
}

// TestAdamMismatchedMomentsResetStep mempin bug-hunt B7: momen dari
// snapshot yang panjangnya tidak cocok dengan parameter dibuang,
// dan jumlah langkah ikut direset sehingga koreksi bias memakai
// state segar (update langkah pertama ≈ lr·sign(g)).
func TestAdamMismatchedMomentsResetStep(t *testing.T) {
	parameter := testParam(t, "weight", []float64{0, 0}, 2)
	defer parameter.Parameter.Close()
	optimizer, err := NewAdamWithState(
		AdamConfig{LearningRate: 0.1, Beta1: 0.9, Beta2: 0.999, Epsilon: 1e-8},
		AdamStateSnapshot{
			Steps:         map[string]int64{"weight": 10},
			FirstMoments:  map[string][]float64{"weight": {0, 0, 0}},
			SecondMoments: map[string][]float64{"weight": {0, 0, 0}},
		},
	)
	if err != nil {
		t.Fatalf("NewAdamWithState: %v", err)
	}
	defer optimizer.Close()

	// Marshal sebelum step: momen mismatch ditulis sebagai state
	// segar yang konsisten (step 0), bukan nol dengan step lama.
	state, err := optimizer.MarshalState([]Param{parameter})
	if err != nil {
		t.Fatal(err)
	}
	decoded, err := decodeState(state)
	if err != nil {
		t.Fatal(err)
	}
	if got := decoded["weight"].scalars[0]; got != 0 {
		t.Fatalf("step marshal mismatch = %v, want 0", got)
	}

	ctx, release := newGradientContext(t)
	defer release()
	applyGradientUsingMul(t, ctx, &parameter, []float64{1, 1})
	if err := optimizer.Step(ctx, []Param{parameter}); err != nil {
		t.Fatalf("Step: %v", err)
	}
	// Momen segar + koreksi bias langkah-1: Δ ≈ lr·sign(g) = 0.1.
	assertClose(t, "update pertama setelah mismatch", valuesOf(t, &parameter), []float64{-0.1, -0.1}, 1e-6)
}
