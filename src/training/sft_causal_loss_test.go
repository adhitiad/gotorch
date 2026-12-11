package training

import (
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/errs"
)

func TestT34CausalLossShiftOracle(t *testing.T) {
	// Label sejajar posisi: prompt 2 token, target [1,2] pada posisi 2,3.
	labels := []int64{data.LabelIgnoreIndex, data.LabelIgnoreIndex, 1, 2}
	oneHot := func(pos, idx int) []float32 {
		out := make([]float32, 16)
		out[pos*4+idx] = 10
		return out
	}
	causal := oneHot(1, 1)
	for i, v := range oneHot(2, 2) {
		causal[i] += v
	}
	identity := oneHot(2, 1)
	for i, v := range oneHot(3, 2) {
		identity[i] += v
	}
	lossCausal, _, tokC, err := computeCausalCrossEntropyLoss(causal, []int64{1, 4, 4}, labels)
	if err != nil {
		t.Fatal(err)
	}
	lossIdentity, _, tokI, err := computeCausalCrossEntropyLoss(identity, []int64{1, 4, 4}, labels)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("causal loss=%g tokens=%d; identity loss=%g tokens=%d", lossCausal, tokC, lossIdentity, tokI)
	if tokC != 2 || tokI != 2 {
		t.Fatalf("tokens causal=%d identity=%d, want 2/2", tokC, tokI)
	}
	if lossCausal > 0.01 {
		t.Fatalf("causal-correct loss=%g, want ~0", lossCausal)
	}
	if lossIdentity < 1 {
		t.Fatalf("identity loss=%g, want besar (model tidak boleh dibayar karena menyalin token saat ini)", lossIdentity)
	}
}

func TestT34CausalLossAnalyticGradient(t *testing.T) {
	// Logits deterministik [1,3,4]; target tunggal di posisi 2 label 2,
	// diprediksi baris logit 1.
	logits := []float32{0.3, -1.0, 2.0, 0.5, 1.5, -0.5, 0.25, 2.5, -2.0, 1.0, 0.0, -1.0}
	labels := []int64{data.LabelIgnoreIndex, data.LabelIgnoreIndex, 2}
	loss, grad, tokens, err := computeCausalCrossEntropyLoss(logits, []int64{1, 3, 4}, labels)
	if err != nil {
		t.Fatal(err)
	}
	if tokens != 1 {
		t.Fatalf("tokens=%d, want 1", tokens)
	}
	row := logits[4:8]
	maxLogit := row[0]
	for _, v := range row[1:] {
		if v > maxLogit {
			maxLogit = v
		}
	}
	sum := 0.0
	probs := make([]float64, 4)
	for i, v := range row {
		probs[i] = math.Exp(float64(v - maxLogit))
		sum += probs[i]
	}
	wantLoss := float64(maxLogit) + math.Log(sum) - float64(row[2])
	if math.Abs(loss-wantLoss) > 1e-12 {
		t.Fatalf("loss=%g want %g", loss, wantLoss)
	}
	for i := 0; i < 12; i++ {
		want := 0.0
		if i >= 4 && i < 8 {
			want = probs[i-4] / sum
			if i-4 == 2 {
				want--
			}
		}
		if diff := math.Abs(float64(grad[i]) - want); diff > 1e-6 {
			t.Fatalf("grad[%d]=%g want %g (diff %g)", i, grad[i], want, diff)
		}
	}
}

func TestT34CausalLossRejections(t *testing.T) {
	ignore := data.LabelIgnoreIndex
	cases := []struct {
		name   string
		logits []float32
		dims   []int64
		labels []int64
		want   error
	}{
		{"label pada posisi nol", []float32{0, 0, 0, 0}, []int64{1, 2, 2}, []int64{1, ignore}, errs.ErrInvalidArgument},
		{"label di luar vocab", []float32{0, 0, 0, 0}, []int64{1, 2, 2}, []int64{ignore, 2}, errs.ErrOutOfBounds},
		{"label di bawah ignore", []float32{0, 0, 0, 0}, []int64{1, 2, 2}, []int64{ignore, -101}, errs.ErrOutOfBounds},
		{"label negatif bukan ignore", []float32{0, 0, 0, 0}, []int64{1, 2, 2}, []int64{ignore, -5}, errs.ErrOutOfBounds},
		{"logit NaN", []float32{float32(math.NaN()), 0, 0, 0}, []int64{1, 2, 2}, []int64{ignore, 0}, errs.ErrNonFiniteGradient},
		{"logit Inf", []float32{float32(math.Inf(1)), 0, 1, 0}, []int64{1, 2, 2}, []int64{ignore, 0}, errs.ErrNonFiniteGradient},
		{"semua ignore", []float32{0, 0, 0, 0}, []int64{1, 2, 2}, []int64{ignore, ignore}, errs.ErrInvalidArgument},
		{"panjang labels salah", []float32{0, 0, 0, 0}, []int64{1, 2, 2}, []int64{ignore}, errs.ErrInvalidArgument},
		{"panjang logits salah", []float32{0, 0}, []int64{1, 2, 2}, []int64{ignore, 0}, errs.ErrInvalidArgument},
		{"rank salah", []float32{0, 0}, []int64{1, 2}, []int64{ignore, 0}, errs.ErrInvalidArgument},
	}
	for _, tc := range cases {
		loss, grad, tokens, err := computeCausalCrossEntropyLoss(tc.logits, tc.dims, tc.labels)
		if !errors.Is(err, tc.want) {
			t.Fatalf("%s: err=%v, want %v (loss=%g tokens=%d gradnil=%v)", tc.name, err, tc.want, loss, tokens, grad == nil)
		}
	}
}

func TestT34CausalLossMaskIndependence(t *testing.T) {
	ignore := data.LabelIgnoreIndex
	// Batch 2 baris: baris 0 satu target di posisi 3; baris 1 semua ignore.
	// Gradien hanya boleh hidup di baris prediktor baris 0.
	logits := make([]float32, 2*4*3)
	for i := range logits {
		logits[i] = float32(i%5) * 0.25
	}
	labels := []int64{ignore, ignore, ignore, 2, ignore, ignore, ignore, ignore}
	_, grad, tokens, err := computeCausalCrossEntropyLoss(logits, []int64{2, 4, 3}, labels)
	if err != nil {
		t.Fatal(err)
	}
	if tokens != 1 {
		t.Fatalf("tokens=%d, want 1", tokens)
	}
	for i, g := range grad {
		predictorRow := i / 3
		if predictorRow == 2 {
			continue
		}
		if g != 0 {
			t.Fatalf("grad[%d]=%g pada baris non-prediktor %d, want 0", i, g, predictorRow)
		}
	}
	// Padding (label ignore di posisi akhir baris 0 yang diprediksi hanya
	// jika berlabel) tidak mengubah gradien prediktor ketika labelnya ignore.
	labelsPadded := append([]int64(nil), labels...)
	labelsPadded[2] = ignore // sudah ignore; posisi 1 tetap prediktor kosong
	_, grad2, tokens2, err := computeCausalCrossEntropyLoss(logits, []int64{2, 4, 3}, labelsPadded)
	if err != nil {
		t.Fatal(err)
	}
	if tokens2 != 1 {
		t.Fatalf("tokens padded=%d, want 1", tokens2)
	}
	for i := range grad {
		if grad[i] != grad2[i] {
			t.Fatalf("grad berubah pada [%d]: %g vs %g", i, grad[i], grad2[i])
		}
	}
}
