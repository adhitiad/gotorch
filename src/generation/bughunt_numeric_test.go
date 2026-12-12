package generation

import (
	"math"
	"testing"
)

// Regresi C8: nilai RNG tepat 0 tidak boleh memilih token
// berprobabilitas nol di awal distribusi (cumulative tetap 0 pada
// token bermasker), dan fallback tidak boleh memilih token nol
// terakhir saat total probabilitas ter-rounding di bawah 1.
func TestPickByCumulativeSkipsZeroProbAtZero(t *testing.T) {
	probs := []float64{0, 0.5, 0.5}
	if got := pickByCumulative(probs, 0); got != 1 {
		t.Fatalf("pick(probs[0,0.5,0.5], 0) = %d, want 1", got)
	}
	// Batas interval: nilai tepat di batas kumulatif termasuk
	// token positif berikutnya.
	if got := pickByCumulative(probs, 0.5); got != 2 {
		t.Fatalf("pick(probs, 0.5) = %d, want 2", got)
	}
	maskedTail := []float64{0.5, 0.5, 0}
	if got := pickByCumulative(maskedTail, 0.9999999); got != 1 {
		t.Fatalf("pick(probs[0.5,0.5,0], ~1) = %d, want 1", got)
	}
}

// Regresi C3 (generation): log-probabilitas dari softmaxLogProbs
// harus tetap finite untuk logit yang underflow menjadi
// probabilitas 0 pada float64.
func TestSoftmaxLogProbsExtremeFinite(t *testing.T) {
	probs, logProbs := softmaxLogProbs([]float64{-1000, 0})
	if probs[0] != 0 {
		t.Fatalf("prob(-1000) = %g, want 0 (underflow representasi)", probs[0])
	}
	if math.IsInf(logProbs[0], 0) || math.Abs(logProbs[0]+1000) > 1e-9 {
		t.Fatalf("logProb(-1000) = %g, want finite -1000", logProbs[0])
	}
}
