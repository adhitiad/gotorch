package optim

import (
	"math"
	"testing"
)

// Regression sesi bug-hunt 2026-12-12 (compiler hunter C8/C12): state
// checkpoint dengan momen NaN/Inf harus ditolak saat UnmarshalState, dan
// scheduler pada Step=MaxInt64 tidak boleh wrap negatif.
func TestAdamUnmarshalRejectsNonFiniteState(t *testing.T) {
	parameter := testParam(t, "weight", []float64{1, -2}, 2)
	defer parameter.Parameter.Close()
	optimizer, err := NewAdam(AdamConfig{LearningRate: 0.1})
	if err != nil {
		t.Fatalf("NewAdam: %v", err)
	}
	defer optimizer.Close()
	ctx, release := newGradientContext(t)
	defer release()
	applyGradientUsingMul(t, ctx, &parameter, []float64{0.2, -0.1})
	if err := optimizer.Step(ctx, []Param{parameter}); err != nil {
		t.Fatalf("Step: %v", err)
	}
	state, err := optimizer.MarshalState([]Param{parameter})
	if err != nil {
		t.Fatalf("MarshalState: %v", err)
	}
	decoded, err := decodeState(state)
	if err != nil {
		t.Fatalf("decodeState: %v", err)
	}
	entry := decoded["weight"]
	entry.vectors[0][0] = math.NaN()
	poisoned, err := encodeState(decoded)
	if err != nil {
		t.Fatalf("encodeState: %v", err)
	}
	restored, err := NewAdam(AdamConfig{LearningRate: 0.1})
	if err != nil {
		t.Fatalf("NewAdam restored: %v", err)
	}
	defer restored.Close()
	if err := restored.UnmarshalState([]Param{parameter}, poisoned); err == nil {
		t.Fatal("UnmarshalState dengan momen NaN harus ditolak")
	}
}

func TestSchedulerStepOverflowRejected(t *testing.T) {
	sched, err := ConstantSchedule(0.1)
	if err != nil {
		t.Fatalf("ConstantSchedule: %v", err)
	}
	base, ok := sched.(*baseScheduler)
	if !ok {
		t.Fatalf("scheduler tipe %T, ingin *baseScheduler", sched)
	}
	base.step = math.MaxInt64
	adam, err := NewAdam(AdamConfig{LearningRate: 0.1})
	if err != nil {
		t.Fatalf("NewAdam: %v", err)
	}
	defer adam.Close()
	if err := sched.Step(adam); err == nil {
		t.Fatal("Step pada MaxInt64 harus ditolak, bukan wrap negatif")
	}
	if _, err := sched.(StatefulScheduler).MarshalState(); err != nil {
		t.Fatalf("MarshalState sesudah Step ditolak harus tetap valid: %v", err)
	}
}
