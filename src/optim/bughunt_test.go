package optim

import (
	"math"
	"testing"
)

// Bug hunt H10: hiperparameter NaN/Inf harus ditolak semua konstruktor
// optimizer/scheduler (perbandingan < 0 / >= 1 tidak menangkap NaN).
func TestBughuntRejectNonFiniteHyperparameters(t *testing.T) {
	if _, err := NewSGD(SGDConfig{LearningRate: 0.1, Momentum: math.NaN()}); err == nil {
		t.Fatal("SGD NaN momentum accepted")
	}
	if _, err := NewSGD(SGDConfig{LearningRate: 0.1, WeightDecay: math.NaN()}); err == nil {
		t.Fatal("SGD NaN weight decay accepted")
	}
	if _, err := NewSGD(SGDConfig{LearningRate: 0.1, WeightDecay: math.Inf(1)}); err == nil {
		t.Fatal("SGD Inf weight decay accepted")
	}
	if _, err := NewAdam(AdamConfig{LearningRate: 0.1, Beta1: math.NaN()}); err == nil {
		t.Fatal("Adam NaN beta1 accepted")
	}
	if _, err := NewAdam(AdamConfig{LearningRate: 0.1, Beta2: math.NaN()}); err == nil {
		t.Fatal("Adam NaN beta2 accepted")
	}
	if _, err := NewAdam(AdamConfig{LearningRate: 0.1, Epsilon: math.NaN()}); err == nil {
		t.Fatal("Adam NaN epsilon accepted")
	}
	if _, err := NewAdam(AdamConfig{LearningRate: 0.1, WeightDecay: math.Inf(1)}); err == nil {
		t.Fatal("Adam Inf weight decay accepted")
	}
	if _, err := ConstantSchedule(math.NaN()); err == nil {
		t.Fatal("ConstantSchedule NaN base accepted")
	}
	if _, err := ConstantSchedule(math.Inf(1)); err == nil {
		t.Fatal("ConstantSchedule Inf base accepted")
	}
	if _, err := ExponentialSchedule(0.1, math.NaN()); err == nil {
		t.Fatal("ExponentialSchedule NaN gamma accepted")
	}
	if _, err := StepLR(0.1, 10, math.NaN()); err == nil {
		t.Fatal("StepLR NaN gamma accepted")
	}
	if _, err := LinearSchedule(0.1, math.NaN(), 10); err == nil {
		t.Fatal("LinearSchedule NaN end accepted")
	}
	if _, err := CosineSchedule(0.1, math.NaN(), 10); err == nil {
		t.Fatal("CosineSchedule NaN minimum accepted")
	}
	if _, err := WarmupSchedule(math.NaN(), 0.1, 10); err == nil {
		t.Fatal("WarmupSchedule NaN start accepted")
	}
	// Nilai valid tetap diterima.
	if _, err := NewAdam(AdamConfig{LearningRate: 0.1}); err != nil {
		t.Fatalf("valid Adam rejected: %v", err)
	}
	if _, err := ExponentialSchedule(0.1, 0.9); err != nil {
		t.Fatalf("valid ExponentialSchedule rejected: %v", err)
	}
}
