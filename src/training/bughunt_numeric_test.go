package training

import (
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
)

// Regresi C4: loss DPO -log(sigmoid(logRatio)) overflow ke +Inf
// untuk logRatio yang sangat negatif karena sigmoid underflow ke
// 0; bentuk softplus yang stabil tetap finite dan benar.
func TestDPOLossExtremeLogRatioFinite(t *testing.T) {
	tape := autograd.NewTape()
	defer tape.Close()

	dims := []int64{1, 3, 4}
	chosenIDs := []int64{9, 1, 2}
	rejectedIDs := []int64{9, 3, 1}
	chosenVar := float32Var(t, tape, []float64{0.2, 1.0, -0.5, 0.3, -1.0, 0.4, 1.7, 0.1, 0.6, -0.2, 0.9, 0.0}, dims...)
	rejectedVar := float32Var(t, tape, []float64{-0.3, 0.7, 0.2, 1.1, 0.9, -0.6, 0.1, 0.5, 0.0, 1.3, -0.4, 0.8}, dims...)

	// logRatio = 1 * ((0-0) - (1000-0)) = -1000; loss benar = 1000.
	loss, gradChosen, gradRejected, err := computeDPOLoss(
		0, 1000, 0, 0, chosenVar, rejectedVar, dims, dims,
		chosenIDs, rejectedIDs, 1, 1.0)
	if err != nil {
		t.Fatal(err)
	}
	if math.IsInf(loss, 0) || math.IsNaN(loss) || math.Abs(loss-1000) > 1e-9 {
		t.Fatalf("DPO loss(logRatio=-1000) = %g, want finite 1000", loss)
	}
	for i, g := range gradChosen {
		if math.IsInf(float64(g), 0) || math.IsNaN(float64(g)) {
			t.Fatalf("gradChosen[%d] = %g, want finite", i, g)
		}
	}
	for i, g := range gradRejected {
		if math.IsInf(float64(g), 0) || math.IsNaN(float64(g)) {
			t.Fatalf("gradRejected[%d] = %g, want finite", i, g)
		}
	}
	// Bobot gradien pada logRatio -1000: (1-sigmoid) = 1, jadi
	// gradien chosen/rejected tidak boleh nol di semua elemen.
	anyChosen, anyRejected := false, false
	for _, g := range gradChosen {
		anyChosen = anyChosen || g != 0
	}
	for _, g := range gradRejected {
		anyRejected = anyRejected || g != 0
	}
	if !anyChosen || !anyRejected {
		t.Fatalf("gradien DPO ekstrem nol: chosen nonzero=%v rejected nonzero=%v", anyChosen, anyRejected)
	}
}

// Regresi C5: entropi yang dilaporkan loss PPO harus dirata-rata
// atas posisi completion yang sama dengan yang dipakai gradien
// (s = promptLen-1 .. ), bukan atas semua posisi termasuk prompt.
func TestPPOEntropyScoredPositionsOnly(t *testing.T) {
	// Posisi 0: hampir one-hot (entropi ~0). Posisi 1: uniform
	// (entropi ln 3). Posisi 2: one-hot. promptLen=2 membuat
	// posisi yang dinilai hanya s=1, sehingga entropi yang benar
	// adalah ln 3, bukan rata-rata ketiga posisi.
	logits := []float32{10, 0, 0, 0, 0, 0, 10, 0, 0}
	dims := []int64{1, 3, 3}
	got := computePolicyEntropy(logits, dims, 2, 3)
	want := math.Log(3)
	if math.Abs(got-want) > 1e-9 {
		t.Fatalf("computePolicyEntropy = %g, want ln3=%g (posisi prompt ikut terhitung)", got, want)
	}
}
